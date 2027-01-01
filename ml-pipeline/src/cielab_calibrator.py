"""CIELAB illumination-invariant calibration & feature extraction for PoshanScan.

Detects the printable ArUco + Color Calibration Card, rectifies perspective,
corrects the lighting using the 8 matte reference patches, validates capture
quality, and extracts CIELAB features from the central anatomical ROI.

The correction works on red, green and blue separately, because that is how light
and cameras change colour. Measurement and quality checks are in CIELAB.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from calibration_card import (
    ARUCO_DICT_ID,
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    COLOR_PATCHES,
    MARKER_BOXES,
    ROI_BOX,
    cielab_float_to_rgb_image,
    rgb_image_to_cielab_float,
)

FEATURE_NAMES: tuple[str, ...] = (
    "l_mean",
    "l_std",
    "a_mean",
    "a_std",
    "b_mean",
    "b_std",
    "a_p25",
    "a_p50",
    "a_p75",
    "erythema_index",
    "pallor_ratio",
    "red_l_ratio",
)

# Photos whose patches are still this far off after correction (mean delta E) are rejected.
# In simulations, tissue colour is least reliable in exactly these photos. Revisit this
# limit with real photos.
MAX_RESIDUAL_DELTA_E = 8.0


@dataclass
class CalibrationResult:
    """Output of the CIELAB calibration pipeline."""

    accepted: bool
    quality_score: float
    delta_e_before: float
    delta_e_after: float
    blur_score: float
    clipped_ratio: float
    rejection_reasons: list[str] = field(default_factory=list)
    normalized_roi_rgb: np.ndarray | None = None
    normalized_roi_lab: np.ndarray | None = None
    features: np.ndarray | None = None  # shape (12,) float32


def _canonical_marker_corners(box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def _sample_patch(
    warped_rgb: np.ndarray, warped_lab: np.ndarray, box: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray, float]:
    """Median RGB and CIELAB of the inner 60% of a patch, plus its clipped fraction."""
    x1, y1, x2, y2 = box
    dx = int((x2 - x1) * 0.2)
    dy = int((y2 - y1) * 0.2)
    inner = (slice(y1 + dy, y2 - dy), slice(x1 + dx, x2 - dx))
    lab = warped_lab[inner].reshape(-1, 3)
    # Clipping fraction: L* near saturation (>97) or shadow (<2)
    clipped = float(np.mean((lab[:, 0] > 97.5) | (lab[:, 0] < 1.5)))
    return np.median(warped_rgb[inner].reshape(-1, 3), axis=0), np.median(lab, axis=0), clipped


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert 0-255 sRGB values to linear light, 0-1."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _log_light(rgb: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(_srgb_to_linear(rgb), 1e-4))


def _fit_channel_curves(
    observed_rgb: np.ndarray,
    target_rgb: np.ndarray,
    ridge_lambda: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit corrected = gain * observed ** power in linear light, separately for R, G and B.

    The gain undoes the colour and brightness of the light; the power undoes the camera's
    tone curve. Returns (power, log_gain), each of shape (3,).

    Six parameters on eight patches is deliberately few. A freer fit, such as an affine
    transform in CIELAB, matches the patches better but tissue colours worse.
    """
    # A channel at the top of its range no longer says how bright the patch was.
    usable = observed_rgb.max(axis=1) < 254.0
    if usable.sum() < 5:
        usable[:] = True
    x, y = _log_light(observed_rgb[usable]), _log_light(target_rgb[usable])
    dx, dy = x - x.mean(axis=0), y - y.mean(axis=0)
    # The small ridge pulls towards power = 1 (no tone change) if the patches carry no contrast.
    power = ((dx * dy).sum(axis=0) + ridge_lambda) / ((dx * dx).sum(axis=0) + ridge_lambda)
    return power, y.mean(axis=0) - power * x.mean(axis=0)


def _apply_channel_curves(rgb: np.ndarray, power: np.ndarray, log_gain: np.ndarray) -> np.ndarray:
    """Correct an HxWx3 image of 0-255 sRGB values and return it as float CIELAB."""
    linear = np.exp(power * _log_light(rgb) + log_gain)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return cv2.cvtColor(np.clip(srgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)


def extract_roi_features(roi_lab: np.ndarray) -> np.ndarray:
    """Extract deterministic 12-dim lighting-invariant CIELAB feature vector from normalized ROI."""
    l_ch = roi_lab[:, :, 0].reshape(-1)
    a_ch = roi_lab[:, :, 1].reshape(-1)
    b_ch = roi_lab[:, :, 2].reshape(-1)

    l_mean = float(np.mean(l_ch))
    l_std = float(np.std(l_ch))
    a_mean = float(np.mean(a_ch))
    a_std = float(np.std(a_ch))
    b_mean = float(np.mean(b_ch))
    b_std = float(np.std(b_ch))

    a_p25, a_p50, a_p75 = [float(x) for x in np.percentile(a_ch, [25.0, 50.0, 75.0])]
    erythema_index = float(np.mean(a_ch - 0.5 * b_ch))
    pallor_ratio = float(np.mean(l_ch / np.maximum(a_ch + 30.0, 5.0)))
    red_l_ratio = float(np.mean(a_ch / np.maximum(l_ch + 1.0, 5.0)))

    return np.array(
        [
            l_mean,
            l_std,
            a_mean,
            a_std,
            b_mean,
            b_std,
            a_p25,
            a_p50,
            a_p75,
            erythema_index,
            pallor_ratio,
            red_l_ratio,
        ],
        dtype=np.float32,
    )


def calibrate_and_extract(
    image_rgb: np.ndarray,
    min_quality_score: float = 0.60,
    min_blur_score: float = 20.0,
    max_clipped_ratio: float = 0.20,
) -> CalibrationResult:
    """Detect ArUco card, normalize ROI in CIELAB space, and compute quality + features."""
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        return CalibrationResult(
            accepted=False,
            quality_score=0.0,
            delta_e_before=999.0,
            delta_e_after=999.0,
            blur_score=0.0,
            clipped_ratio=1.0,
            rejection_reasons=["invalid_image_buffer"],
        )

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        return CalibrationResult(
            accepted=False,
            quality_score=0.0,
            delta_e_before=999.0,
            delta_e_after=999.0,
            blur_score=0.0,
            clipped_ratio=0.0,
            rejection_reasons=["aruco_markers_not_detected"],
        )

    found_ids = {int(mid): corners[i][0] for i, mid in enumerate(ids.flatten())}
    required_ids = set(MARKER_BOXES.keys())
    if not required_ids.issubset(found_ids.keys()):
        missing = sorted(required_ids - set(found_ids.keys()))
        return CalibrationResult(
            accepted=False,
            quality_score=0.0,
            delta_e_before=999.0,
            delta_e_after=999.0,
            blur_score=0.0,
            clipped_ratio=0.0,
            rejection_reasons=[f"missing_aruco_markers:{missing}"],
        )

    src_pts = []
    dst_pts = []
    for mid in sorted(required_ids):
        src_pts.append(found_ids[mid])
        dst_pts.append(_canonical_marker_corners(MARKER_BOXES[mid]))

    src_arr = np.vstack(src_pts).astype(np.float32)
    dst_arr = np.vstack(dst_pts).astype(np.float32)

    homography, _ = cv2.findHomography(src_arr, dst_arr, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if homography is None:
        return CalibrationResult(
            accepted=False,
            quality_score=0.0,
            delta_e_before=999.0,
            delta_e_after=999.0,
            blur_score=0.0,
            clipped_ratio=0.0,
            rejection_reasons=["homography_failed"],
        )

    warped_rgb = cv2.warpPerspective(
        image_rgb,
        homography,
        (CANONICAL_WIDTH, CANONICAL_HEIGHT),
        flags=cv2.INTER_LINEAR,
    )
    warped_gray = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY)
    # Measure focus on the inner card text & ROI frame (excluding binary ArUco squares)
    blur_score = float(cv2.Laplacian(warped_gray[145:560, 210:790], cv2.CV_64F).var())
    warped_lab = rgb_image_to_cielab_float(warped_rgb)

    observed_rgb = []
    observed_patches = []
    target_patches = []
    patch_clips = []
    for patch in COLOR_PATCHES:
        obs_rgb, obs_lab, clip_frac = _sample_patch(warped_rgb, warped_lab, patch.box)
        observed_rgb.append(obs_rgb)
        observed_patches.append(obs_lab)
        target_patches.append(np.array(patch.target_lab, dtype=np.float32))
        patch_clips.append(clip_frac)

    obs_arr = np.vstack(observed_patches)
    tgt_arr = np.vstack(target_patches)
    delta_e_before = float(np.mean(np.linalg.norm(obs_arr - tgt_arr, axis=1)))

    obs_rgb_arr = np.vstack(observed_rgb)
    power, log_gain = _fit_channel_curves(obs_rgb_arr, np.array([p.srgb for p in COLOR_PATCHES], dtype=np.float32))
    corrected_patches = _apply_channel_curves(obs_rgb_arr[None], power, log_gain)[0]
    delta_e_after = float(np.mean(np.linalg.norm(corrected_patches - tgt_arr, axis=1)))

    # Extract inner ROI (18px inset to avoid the blue border line)
    rx1, ry1, rx2, ry2 = ROI_BOX
    roi_lab_raw = warped_lab[ry1 + 18 : ry2 - 18, rx1 + 18 : rx2 - 18]
    roi_clipped = float(np.mean((roi_lab_raw[:, :, 0] > 97.5) | (roi_lab_raw[:, :, 0] < 1.5)))
    clipped_ratio = max(float(np.mean(patch_clips)), roi_clipped)

    # Apply the same correction to the ROI
    roi_norm_lab = _apply_channel_curves(
        warped_rgb[ry1 + 18 : ry2 - 18, rx1 + 18 : rx2 - 18], power, log_gain
    )
    roi_norm_rgb = cielab_float_to_rgb_image(roi_norm_lab)

    # Quality score combines color residual, sharpness, and non-clipping
    color_score = float(np.clip(1.0 - (delta_e_after / 18.0), 0.0, 1.0))
    sharpness_score = float(np.clip(blur_score / 80.0, 0.0, 1.0))
    exposure_score = float(np.clip(1.0 - (clipped_ratio / max_clipped_ratio), 0.0, 1.0))
    quality_score = round(0.55 * color_score + 0.25 * sharpness_score + 0.20 * exposure_score, 4)

    rejection_reasons: list[str] = []
    if blur_score < min_blur_score:
        rejection_reasons.append(f"blur_too_high:{blur_score:.1f}")
    if clipped_ratio > max_clipped_ratio:
        rejection_reasons.append(f"glare_or_exposure_clipped:{clipped_ratio:.2f}")
    if delta_e_after > MAX_RESIDUAL_DELTA_E:
        rejection_reasons.append(f"residual_color_error_high:{delta_e_after:.2f}")
    if quality_score < min_quality_score:
        rejection_reasons.append(f"quality_below_threshold:{quality_score:.2f}")

    accepted = len(rejection_reasons) == 0
    features = extract_roi_features(roi_norm_lab)

    return CalibrationResult(
        accepted=accepted,
        quality_score=quality_score,
        delta_e_before=round(delta_e_before, 4),
        delta_e_after=round(delta_e_after, 4),
        blur_score=round(blur_score, 2),
        clipped_ratio=round(clipped_ratio, 4),
        rejection_reasons=rejection_reasons,
        normalized_roi_rgb=roi_norm_rgb,
        normalized_roi_lab=roi_norm_lab,
        features=features,
    )
