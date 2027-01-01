"""Tests for TFLite pallor classifier and trilingual (en, hi, or) safety/nutrition rules."""

from __future__ import annotations

import json

import numpy as np

from contracts import (
    CLINICAL_SAFETY_DISCLAIMERS,
    HbTier,
    LanguageCode,
    OverallRiskTier,
)
from nutrition_rules import (
    LOCALE_BUNDLES,
    build_triage_recommendation,
    export_locale_bundles,
)
from pallor_model import predict_hb_tier_tflite, train_and_export_pallor_tflite


def test_tflite_training_parity_and_inference(tmp_path) -> None:
    report = train_and_export_pallor_tflite(
        models_dir=tmp_path / "models",
        samples_per_class=200,
        epochs=25,
    )
    assert report.tflite_path.exists()
    assert report.meta_path.exists()
    assert report.tflite_accuracy >= 0.90
    assert report.max_keras_tflite_prob_diff < 0.05

    # Severe pallor synthetic feature profile: high L*, very low a*
    severe_feat = np.array(
        [81.0, 2.8, 6.0, 2.3, 16.5, 2.0, 4.4, 6.0, 7.6, -2.25, 2.25, 0.073],
        dtype=np.float32,
    )
    tier, probs = predict_hb_tier_tflite(severe_feat, report.tflite_path, report.meta_path)
    assert tier in (HbTier.SEVERE, HbTier.MODERATE)
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_trilingual_locales_and_clinical_safety_guardrail(tmp_path) -> None:
    exported = export_locale_bundles(tmp_path / "locales")
    assert len(exported) == 3

    en_keys = set(LOCALE_BUNDLES["en"]["ui"].keys())
    for lang in LanguageCode:
        path = tmp_path / "locales" / f"{lang.value}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["clinical_safety_disclaimer"] == CLINICAL_SAFETY_DISCLAIMERS[lang.value]
        assert set(data["ui"].keys()) == en_keys

        rec = build_triage_recommendation(
            language=lang.value,
            age_months=18,
            overall_risk_tier=OverallRiskTier.MAM,
            estimated_hb_tier=HbTier.MODERATE,
        )
        assert rec.clinical_safety_disclaimer == CLINICAL_SAFETY_DISCLAIMERS[lang.value]
        assert rec.clinical_safety_disclaimer in rec.tts_summary
        assert rec.referral_recommended is True
        assert len(rec.diet_points) >= 3
