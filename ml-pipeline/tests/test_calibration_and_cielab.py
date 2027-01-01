"""Tests for ArUco calibration card generation and CIELAB lighting invariance."""

from __future__ import annotations

import cv2
import numpy as np

from calibration_card import (
    generate_calibration_card_assets,
    render_canonical_card_rgb,
    rgb_image_to_cielab_float,
)
from cielab_calibrator import calibrate_and_extract


def _make_conjunctiva_roi(rgb_color: tuple[int, int, int]) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = np.full((240, 420, 3), rgb_color, dtype=np.float32)
    noise = rng.normal(0.0, 2.5, size=base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _apply_perspective_pad(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    canvas = np.full((h + 160, w + 160, 3), 180, dtype=np.uint8)
    canvas[80 : 80 + h, 80 : 80 + w] = img
    src = np.float32([[80, 80], [80 + w, 80], [80 + w, 80 + h], [80, 80 + h]])
    dst = np.float32([[95, 70], [65 + w, 90], [75 + w, 75 + h], [70, 65 + h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(canvas, M, (w + 160, h + 160), borderValue=(180, 180, 180))


def test_calibration_card_generation(tmp_path) -> None:
    outputs = generate_calibration_card_assets(
        assets_dir=tmp_path / "assets",
        pdf_output_path=tmp_path / "card.pdf",
    )
    assert outputs["png"].exists() and outputs["png"].stat().st_size > 10_000
    assert outputs["spec"].exists()
    assert outputs["pdf"].exists() and outputs["pdf"].stat().st_size > 10_000


def test_cielab_lighting_invariance_under_illuminant_shifts() -> None:
    roi_rgb = _make_conjunctiva_roi((206, 118, 122))
    canonical_card = render_canonical_card_rgb(roi_rgb=roi_rgb)
    ref_lab = rgb_image_to_cielab_float(roi_rgb)
    ref_a = float(np.mean(ref_lab[:, :, 1]))

    # Baseline canonical image
    baseline_res = calibrate_and_extract(_apply_perspective_pad(canonical_card))
    assert baseline_res.accepted, f"Baseline rejected: {baseline_res.rejection_reasons}"
    assert baseline_res.features is not None

    # 1. Warm tungsten indoor bulb shift (strong yellow/red cast, dimmer)
    tungsten = np.clip(
        canonical_card.astype(np.float32) * np.array([1.05, 0.88, 0.62], dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)
    tungsten_res = calibrate_and_extract(_apply_perspective_pad(tungsten))
    assert tungsten_res.accepted, f"Tungsten rejected: {tungsten_res.rejection_reasons}"
    assert tungsten_res.delta_e_after < tungsten_res.delta_e_before
    assert abs(float(np.mean(tungsten_res.normalized_roi_lab[:, :, 1])) - ref_a) < 4.5

    # 2. Cool fluorescent / shade shift (blue cast, dimmer)
    cool = np.clip(
        canonical_card.astype(np.float32) * np.array([0.72, 0.82, 1.02], dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)
    cool_res = calibrate_and_extract(_apply_perspective_pad(cool))
    assert cool_res.accepted, f"Cool shift rejected: {cool_res.rejection_reasons}"
    assert cool_res.delta_e_after < cool_res.delta_e_before
    assert abs(float(np.mean(cool_res.normalized_roi_lab[:, :, 1])) - ref_a) < 4.5


def test_calibrator_rejects_missing_markers_blur_and_glare() -> None:
    roi_rgb = _make_conjunctiva_roi((206, 118, 122))
    card = render_canonical_card_rgb(roi_rgb=roi_rgb)

    # Missing marker 0
    occluded = card.copy()
    occluded[20:180, 20:180] = 240
    res_missing = calibrate_and_extract(_apply_perspective_pad(occluded))
    assert not res_missing.accepted
    assert any("aruco" in r or "missing" in r for r in res_missing.rejection_reasons)

    # Moderate blur (markers still detectable, inner card/ROI out of focus)
    blurred = cv2.GaussianBlur(_apply_perspective_pad(card), (15, 15), sigmaX=3.0)
    res_blur = calibrate_and_extract(blurred)
    assert not res_blur.accepted
    assert any("blur" in r for r in res_blur.rejection_reasons)

    # Severe specular glare over patches & ROI
    glared = _apply_perspective_pad(card).copy()
    glared[100:650, 280:920] = 255
    res_glare = calibrate_and_extract(glared)
    assert not res_glare.accepted
    assert any("glare" in r or "quality" in r for r in res_glare.rejection_reasons)
