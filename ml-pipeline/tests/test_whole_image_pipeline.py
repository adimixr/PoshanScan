"""Whole-image tests: synthetic tissue on the card, through correction, features and the shipped model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from calibration_card import cielab_float_to_rgb_image, render_canonical_card_rgb
from cielab_calibrator import CalibrationResult, _fit_channel_curves, calibrate_and_extract
from contracts import HbTier
from pallor_model import predict_hb_tier_tflite
from test_calibration_and_cielab import _apply_perspective_pad

MODELS = Path(__file__).resolve().parents[1] / "models"

# Centre of each tier's assumed colour range (L*, a*, b*) in the synthetic training data.
TISSUE = {
    HbTier.NORMAL: (58.0, 31.0, 14.0),
    HbTier.MILD: (65.5, 22.0, 15.0),
    HbTier.MODERATE: (72.5, 14.5, 16.0),
    HbTier.SEVERE: (80.0, 6.5, 16.5),
}
LIGHT = {"daylight": (1.0, 1.0, 1.0), "tungsten": (1.05, 0.88, 0.62), "shade": (0.72, 0.82, 1.02)}


def _card_with_tissue(tier: HbTier, texture: float) -> np.ndarray:
    noise = np.random.default_rng(11).normal(0.0, texture, (240, 420, 3))
    roi = cielab_float_to_rgb_image((np.array(TISSUE[tier]) + noise).astype(np.float32))
    return render_canonical_card_rgb(roi_rgb=roi)


def _calibrate(image: np.ndarray) -> CalibrationResult:
    return calibrate_and_extract(_apply_perspective_pad(np.clip(image, 0, 255).astype(np.uint8)))


@pytest.mark.parametrize("texture", [0.5, 1.0, 2.3, 4.0, 7.0])
@pytest.mark.parametrize("light", list(LIGHT))
@pytest.mark.parametrize("tier", list(TISSUE))
def test_shipped_model_reads_whole_images(tier, light, texture) -> None:
    result = _calibrate(_card_with_tissue(tier, texture).astype(np.float32) * np.float32(LIGHT[light]))
    assert result.accepted, result.rejection_reasons
    predicted, _ = predict_hb_tier_tflite(
        result.features, MODELS / "pallor_classifier.tflite", MODELS / "pallor_model_meta.json"
    )
    assert predicted == tier


def _random_camera(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Photograph a card under random light, with colour mixing and a tone curve.

    The correction treats each channel alone, so it cannot undo the mixing exactly. That
    makes this a harder test than simply tinting the image.
    """
    light = np.exp(rng.uniform((-0.9, -0.6, -1.3), (0.05, 0.0, 0.05)))
    mixing = np.eye(3) + rng.normal(0.0, 0.04, (3, 3))
    mixing /= mixing.sum(axis=1, keepdims=True)
    linear = np.clip((image / 255.0) ** 2.2 @ mixing.T * light, 0.0, None)
    return 255.0 * linear ** (rng.uniform(0.8, 1.25) / 2.2)


@pytest.mark.parametrize("tier", list(TISSUE))
def test_tissue_colour_is_recovered_under_random_cameras(tier) -> None:
    """Every photo is either corrected well or rejected, and few are rejected.

    Checks tissue, not the card's patches: a correction can fit those well and tissue badly.
    """
    card = _card_with_tissue(tier, 1.0)
    true_a = _calibrate(card).normalized_roi_lab[:, :, 1].mean()
    rng = np.random.default_rng(21)
    photos = [_calibrate(_random_camera(card, rng)) for _ in range(25)]
    errors = [p.normalized_roi_lab[:, :, 1].mean() - true_a for p in photos if p.accepted]
    assert len(errors) >= 23
    assert np.mean(np.abs(errors)) < 1.5
    assert np.max(np.abs(errors)) < 4.0


def test_correction_changes_nothing_when_patches_carry_no_information() -> None:
    flat = np.full((8, 3), 128.0, dtype=np.float32)
    power, log_gain = _fit_channel_curves(flat, flat)
    assert power == pytest.approx(1.0)
    assert log_gain == pytest.approx(0.0, abs=1e-5)
