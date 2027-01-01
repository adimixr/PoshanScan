"""WHO 2006 Child Growth Standards LMS Z-score & malnutrition triage engine.

Computes Weight-for-Age (WAZ), Length/Height-for-Age (HAZ), and
Weight-for-Length/Height (WHZ) Z-scores using the WHO LMS method with
exact WHO tail-adjustment for |Z| > 3, and classifies malnutrition into
the frozen OverallRiskTier enum (NORMAL | MAM | SEVERE_SAM).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from contracts import OverallRiskTier

# WHO's published 2006 tables, one row per month or per 0.5 cm: [key, L, M, S].
# Rebuild with scripts/build_who_lms.py; do not edit by hand.
WHO_LMS_PATH = Path(__file__).with_name("who_lms_2006.json")
WHO_LMS: dict = json.loads(WHO_LMS_PATH.read_text(encoding="utf-8"))
WHO_LMS_TABLES: dict[str, dict[str, list[list[float]]]] = WHO_LMS["tables"]

# WHO measures children lying down (length) before this age and standing (height) from it.
STANDING_HEIGHT_FROM_MONTHS = 24


@dataclass(frozen=True)
class AnthropometryAssessment:
    """Computed WHO Z-scores and deterministic malnutrition triage tier."""

    whz_score: float
    waz_score: float
    haz_score: float
    overall_risk_tier: OverallRiskTier
    secondary_flags: list[str] = field(default_factory=list)
    referral_recommended: bool = False


def interpolate_lms(table: list[list[float]], x_val: float) -> tuple[float, float, float]:
    """Piecewise-linear interpolation of (L, M, S) between WHO's published rows.

    Raises ValueError outside the table: WHO gives no reference there, so any score
    would be invented.
    """
    if not (table[0][0] <= x_val <= table[-1][0]):
        raise ValueError(f"{x_val} is outside WHO's table ({table[0][0]:g} to {table[-1][0]:g}).")

    for i in range(len(table) - 1):
        x0, l0, m0, s0 = table[i]
        x1, l1, m1, s1 = table[i + 1]
        if x0 <= x_val <= x1:
            t = (x_val - x0) / (x1 - x0)
            return (
                l0 + t * (l1 - l0),
                m0 + t * (m1 - m0),
                s0 + t * (s1 - s0),
            )
    raise ValueError(f"Failed to interpolate LMS for value={x_val}")


def _sd_value(l_val: float, m_val: float, s_val: float, z: float) -> float:
    if abs(l_val) < 1e-6:
        return m_val * math.exp(s_val * z)
    return m_val * ((1.0 + l_val * s_val * z) ** (1.0 / l_val))


def compute_lms_zscore(y: float, l_val: float, m_val: float, s_val: float) -> float:
    """Compute WHO LMS Z-score with official WHO tail adjustment for |Z| > 3."""
    if y <= 0 or m_val <= 0 or s_val <= 0:
        raise ValueError("Measurement, M, and S must be positive.")

    if abs(l_val) < 1e-6:
        z = math.log(y / m_val) / s_val
    else:
        z = (((y / m_val) ** l_val) - 1.0) / (l_val * s_val)

    if z > 3.0:
        sd3_pos = _sd_value(l_val, m_val, s_val, 3.0)
        sd2_pos = _sd_value(l_val, m_val, s_val, 2.0)
        sd23_pos = sd3_pos - sd2_pos
        z = 3.0 + (y - sd3_pos) / sd23_pos
    elif z < -3.0:
        sd3_neg = _sd_value(l_val, m_val, s_val, -3.0)
        sd2_neg = _sd_value(l_val, m_val, s_val, -2.0)
        sd23_neg = sd2_neg - sd3_neg
        z = -3.0 + (y - sd3_neg) / sd23_neg

    return round(z, 3)


def assess_anthropometry(
    age_months: int,
    sex: str,
    weight_kg: float,
    height_cm: float,
    muac_cm: float | None = None,
    bilateral_pitting_edema: bool = False,
) -> AnthropometryAssessment:
    """Calculate WAZ, HAZ, WHZ and classify into frozen OverallRiskTier.

    height_cm is length measured lying down below 24 months, and standing height from
    24 months. Raises ValueError if it falls outside WHO's weight-for-length table
    (45-110 cm) or weight-for-height table (65-120 cm).
    """
    sex_norm = sex.strip().upper()
    if sex_norm not in ("M", "F"):
        raise ValueError(f"Unsupported sex '{sex}'; expected 'M' or 'F'.")
    if not (0 <= age_months <= 60):
        raise ValueError(f"age_months={age_months} outside WHO 0-60 months range.")
    if not (1.0 <= weight_kg <= 45.0):
        raise ValueError(f"weight_kg={weight_kg} out of physiological bounds (1-45 kg).")
    if not (40.0 <= height_cm <= 135.0):
        raise ValueError(f"height_cm={height_cm} out of physiological bounds (40-135 cm).")

    wfa_lms = interpolate_lms(WHO_LMS_TABLES["wfa"][sex_norm], float(age_months))
    haz_lms = interpolate_lms(WHO_LMS_TABLES["lhfa"][sex_norm], float(age_months))
    whz_table = "wfh" if age_months >= STANDING_HEIGHT_FROM_MONTHS else "wfl"
    whz_lms = interpolate_lms(WHO_LMS_TABLES[whz_table][sex_norm], float(height_cm))

    waz = compute_lms_zscore(weight_kg, *wfa_lms)
    haz = compute_lms_zscore(height_cm, *haz_lms)
    whz = compute_lms_zscore(weight_kg, *whz_lms)

    secondary_flags: list[str] = []
    if waz < -2.0:
        secondary_flags.append("underweight_waz_lt_minus2")
    if haz < -2.0:
        secondary_flags.append("stunted_haz_lt_minus2")

    # WHO / ICDS CMAM Triage Rules
    is_sam_muac = muac_cm is not None and muac_cm < 11.5 and age_months >= 6
    is_mam_muac = muac_cm is not None and (11.5 <= muac_cm < 12.5) and age_months >= 6

    if bilateral_pitting_edema or whz < -3.0 or is_sam_muac:
        tier = OverallRiskTier.SEVERE_SAM
        referral = True
    elif (-3.0 <= whz < -2.0) or is_mam_muac:
        tier = OverallRiskTier.MAM
        referral = True
    else:
        tier = OverallRiskTier.NORMAL
        referral = False

    return AnthropometryAssessment(
        whz_score=whz,
        waz_score=waz,
        haz_score=haz,
        overall_risk_tier=tier,
        secondary_flags=secondary_flags,
        referral_recommended=referral,
    )


def export_who_lms_json(output_path: Path) -> Path:
    """Write who_lms.json for mobile-app offline WHO Z-score calculation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(WHO_LMS_PATH.read_bytes())
    return output_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = export_who_lms_json(root / "ml-pipeline" / "assets" / "who_lms.json")
    print(f"Exported WHO LMS JSON: {out}")
