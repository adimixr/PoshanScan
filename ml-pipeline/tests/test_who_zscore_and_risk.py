"""Tests for WHO 2006 Child Growth Standards LMS Z-scores and triage fusion."""

from __future__ import annotations

import json

import pytest

from contracts import HbTier, OverallRiskTier
from nutrition_rules import build_triage_recommendation
from who_zscore import (
    WHO_LMS_TABLES,
    assess_anthropometry,
    compute_lms_zscore,
    export_who_lms_json,
    interpolate_lms,
)

# Measurements printed in WHO's published tables at -3, -2, 0 and +2 SD (kg or cm, rounded to 0.1).
# These come from WHO's SD columns, not from the L, M and S values the code uses.
# (table, sex, months or cm, -3 SD, -2 SD, median, +2 SD)
WHO_PUBLISHED = [
    ("wfa", "M", 3, 4.4, 5, 6.4, 8),
    ("wfa", "M", 12, 6.9, 7.7, 9.6, 12),
    ("wfa", "M", 24, 8.6, 9.7, 12.2, 15.3),
    ("wfa", "M", 48, 11.2, 12.7, 16.3, 21.2),
    ("wfa", "F", 3, 4, 4.5, 5.8, 7.5),
    ("wfa", "F", 12, 6.3, 7, 8.9, 11.5),
    ("wfa", "F", 24, 8.1, 9, 11.5, 14.8),
    ("wfa", "F", 48, 10.9, 12.3, 16.1, 21.5),
    ("lhfa", "M", 3, 55.3, 57.3, 61.4, 65.5),
    ("lhfa", "M", 12, 68.6, 71, 75.7, 80.5),
    ("lhfa", "M", 23, 78, 81, 86.9, 92.9),
    ("lhfa", "F", 3, 53.5, 55.6, 59.8, 64),
    ("lhfa", "F", 12, 66.3, 68.9, 74, 79.2),
    ("lhfa", "F", 23, 76, 79.2, 85.5, 91.9),
    ("lhfa", "M", 24, 78, 81, 87.1, 93.2),
    ("lhfa", "M", 42, 88, 91.9, 99.9, 107.8),
    ("lhfa", "M", 60, 96.1, 100.7, 110, 119.2),
    ("lhfa", "F", 24, 76, 79.3, 85.7, 92.2),
    ("lhfa", "F", 42, 86.8, 90.9, 99, 107.2),
    ("lhfa", "F", 60, 95.2, 99.9, 109.4, 118.9),
    ("wfl", "M", 52.5, 3, 3.3, 3.9, 4.6),
    ("wfl", "M", 70, 6.6, 7.2, 8.4, 10),
    ("wfl", "M", 85, 9.1, 9.8, 11.5, 13.6),
    ("wfl", "F", 52.5, 3, 3.3, 3.9, 4.7),
    ("wfl", "F", 70, 6.3, 6.9, 8.2, 9.9),
    ("wfl", "F", 85, 8.7, 9.4, 11.2, 13.5),
    ("wfh", "M", 75.5, 7.7, 8.3, 9.7, 11.6),
    ("wfh", "M", 85, 9.2, 10, 11.7, 13.8),
    ("wfh", "M", 105, 13.2, 14.3, 16.8, 20.1),
    ("wfh", "F", 75.5, 7.2, 7.9, 9.4, 11.3),
    ("wfh", "F", 85, 8.8, 9.6, 11.4, 13.7),
    ("wfh", "F", 105, 12.9, 14, 16.8, 20.3),
]


@pytest.mark.parametrize("table,sex,key,sd3neg,sd2neg,median,sd2", WHO_PUBLISHED)
def test_scores_match_who_published_tables(table, sex, key, sd3neg, sd2neg, median, sd2) -> None:
    lms = interpolate_lms(WHO_LMS_TABLES[table][sex], key)
    for measured, expected_z in ((sd3neg, -3), (sd2neg, -2), (median, 0), (sd2, 2)):
        # WHO rounds to 0.1, so allow the z-score change that 0.05 kg or cm makes.
        rounding = compute_lms_zscore(measured + 0.051, *lms) - compute_lms_zscore(measured - 0.051, *lms)
        assert compute_lms_zscore(measured, *lms) == pytest.approx(expected_z, abs=rounding / 2 + 0.002)


@pytest.mark.parametrize("table,sex,cm,sd3neg,sd2neg,median,sd2", [r for r in WHO_PUBLISHED if r[0] in ("wfl", "wfh")])
def test_malnutrition_tier_matches_who_cutoffs(table, sex, cm, sd3neg, sd2neg, median, sd2) -> None:
    age = 12 if table == "wfl" else 30
    expected = (
        (sd3neg - 0.1, OverallRiskTier.SEVERE_SAM),
        ((sd3neg + sd2neg) / 2, OverallRiskTier.MAM),
        (sd2neg + 0.1, OverallRiskTier.NORMAL),
        (median, OverallRiskTier.NORMAL),
    )
    for weight, tier in expected:
        assert assess_anthropometry(age, sex, weight, cm).overall_risk_tier == tier, (weight, tier)


def test_length_table_is_used_below_24_months_and_height_table_from_24() -> None:
    for age, table in ((23, "wfl"), (24, "wfh")):
        lms = interpolate_lms(WHO_LMS_TABLES[table]["M"], 85.0)
        assert assess_anthropometry(age, "M", 10.0, 85.0).whz_score == compute_lms_zscore(10.0, *lms)


def test_height_outside_who_tables_is_refused() -> None:
    with pytest.raises(ValueError, match="outside WHO's table"):
        assess_anthropometry(30, "M", 7.0, 64.0)
    with pytest.raises(ValueError, match="outside WHO's table"):
        assess_anthropometry(60, "F", 25.0, 121.0)


def test_exported_table_matches_the_one_used_here(tmp_path) -> None:
    exported = json.loads(export_who_lms_json(tmp_path / "who_lms.json").read_text(encoding="utf-8"))
    assert exported["tables"] == WHO_LMS_TABLES


@pytest.mark.parametrize("tier", list(OverallRiskTier))
@pytest.mark.parametrize("hb_tier", list(HbTier))
def test_advice_recommends_referral_as_specified(tier, hb_tier) -> None:
    advice = build_triage_recommendation("en", 18, tier, hb_tier)
    expected = tier != OverallRiskTier.NORMAL or hb_tier in (HbTier.MODERATE, HbTier.SEVERE)
    assert advice.referral_recommended is expected


def test_who_median_zscores_near_zero() -> None:
    # 24-month boy: median weight 12.1515 kg, median length/height 87.12 cm
    res = assess_anthropometry(
        age_months=24,
        sex="M",
        weight_kg=12.1515,
        height_cm=87.12,
        muac_cm=14.2,
        bilateral_pitting_edema=False,
    )
    assert abs(res.waz_score) < 0.05
    assert abs(res.haz_score) < 0.05
    assert res.overall_risk_tier == OverallRiskTier.NORMAL
    assert not res.referral_recommended


def test_mam_and_severe_sam_thresholds() -> None:
    # 24-month girl, height 85 cm (median 11.4 kg, -2 SD 9.6 kg, -3 SD 8.8 kg): weight 9.2 kg -> MAM
    mam = assess_anthropometry(
        age_months=24,
        sex="F",
        weight_kg=9.2,
        height_cm=85.0,
        muac_cm=12.1,
        bilateral_pitting_edema=False,
    )
    assert -3.0 <= mam.whz_score < -2.0
    assert mam.overall_risk_tier == OverallRiskTier.MAM
    assert mam.referral_recommended

    # Same child with MUAC < 11.5 cm -> SEVERE_SAM
    sam_muac = assess_anthropometry(
        age_months=24,
        sex="F",
        weight_kg=9.8,
        height_cm=85.0,
        muac_cm=11.2,
        bilateral_pitting_edema=False,
    )
    assert sam_muac.overall_risk_tier == OverallRiskTier.SEVERE_SAM
    assert sam_muac.referral_recommended

    # Normal weight/height but bilateral pitting edema -> SEVERE_SAM
    sam_edema = assess_anthropometry(
        age_months=24,
        sex="F",
        weight_kg=11.6,
        height_cm=85.0,
        muac_cm=13.5,
        bilateral_pitting_edema=True,
    )
    assert sam_edema.overall_risk_tier == OverallRiskTier.SEVERE_SAM
    assert sam_edema.referral_recommended


def test_who_tail_adjustment_beyond_3sd() -> None:
    # Check smooth monotonicity beyond -3 SD
    z_m35 = compute_lms_zscore(y=6.5, l_val=-0.3521, m_val=11.86, s_val=0.0804)
    z_m40 = compute_lms_zscore(y=5.8, l_val=-0.3521, m_val=11.86, s_val=0.0804)
    assert z_m35 < -3.0
    assert z_m40 < z_m35
