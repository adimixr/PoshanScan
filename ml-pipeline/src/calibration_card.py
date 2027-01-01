"""Printable ArUco + Color Reference Calibration Card generator for PoshanScan.

Generates a laminated-ready A6 card (two per A4 print sheet PDF + PNG + JSON spec)
with 4 corner ArUco markers (DICT_4X4_50, IDs 0..3), 8 calibrated matte color
reference patches, and a central anatomical ROI alignment window.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 700
ARUCO_DICT_NAME = "DICT_4X4_50"
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

# Marker centers / bounding boxes in canonical 1000x700 coordinate space
MARKER_SIZE = 130
MARKER_BOXES: dict[int, tuple[int, int, int, int]] = {
    0: (35, 35, 35 + MARKER_SIZE, 35 + MARKER_SIZE),  # Top-left
    1: (CANONICAL_WIDTH - 35 - MARKER_SIZE, 35, CANONICAL_WIDTH - 35, 35 + MARKER_SIZE),  # Top-right
    2: (
        CANONICAL_WIDTH - 35 - MARKER_SIZE,
        CANONICAL_HEIGHT - 35 - MARKER_SIZE,
        CANONICAL_WIDTH - 35,
        CANONICAL_HEIGHT - 35,
    ),  # Bottom-right
    3: (35, CANONICAL_HEIGHT - 35 - MARKER_SIZE, 35 + MARKER_SIZE, CANONICAL_HEIGHT - 35),  # Bottom-left
}

# Central ROI alignment box (inside the physical cutout / capture frame)
ROI_BOX: tuple[int, int, int, int] = (235, 195, 765, 505)


@dataclass(frozen=True)
class ColorPatchSpec:
    """Definition of a single matte color reference patch on the calibration card."""

    name: str
    srgb: tuple[int, int, int]
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) in canonical space
    target_lab: tuple[float, float, float]


def srgb_to_cielab_float(rgb: Iterable[int]) -> tuple[float, float, float]:
    """Convert an sRGB 8-bit triplet (R, G, B) to standard CIELAB (L* 0..100, a*, b* -128..127)."""
    arr = np.uint8([[list(rgb)]])
    lab_u8 = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0]
    l_star = float(lab_u8[0]) * (100.0 / 255.0)
    a_star = float(lab_u8[1]) - 128.0
    b_star = float(lab_u8[2]) - 128.0
    return (round(l_star, 4), round(a_star, 4), round(b_star, 4))


def rgb_image_to_cielab_float(rgb_img: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 uint8 RGB image to float32 CIELAB (L* [0..100], a*, b* [-128..127])."""
    lab_u8 = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_u8[:, :, 0] *= 100.0 / 255.0
    lab_u8[:, :, 1] -= 128.0
    lab_u8[:, :, 2] -= 128.0
    return lab_u8


def cielab_float_to_rgb_image(lab_img: np.ndarray) -> np.ndarray:
    """Convert float32 CIELAB (L* [0..100], a*, b* [-128..127]) back to uint8 RGB."""
    lab_u8 = np.empty_like(lab_img, dtype=np.float32)
    lab_u8[:, :, 0] = np.clip(lab_img[:, :, 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_u8[:, :, 1] = np.clip(lab_img[:, :, 1] + 128.0, 0.0, 255.0)
    lab_u8[:, :, 2] = np.clip(lab_img[:, :, 2] + 128.0, 0.0, 255.0)
    return cv2.cvtColor(lab_u8.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _build_default_patches() -> list[ColorPatchSpec]:
    """Build 8 calibrated color patches: 4 neutrals + 4 erythema/skin-tone references."""
    raw_defs = [
        # Top strip (y: 45..135)
        ("neutral_white", (240, 240, 240), (225, 45, 335, 135)),
        ("neutral_light_gray", (195, 195, 195), (365, 45, 475, 135)),
        ("neutral_mid_gray", (135, 135, 135), (525, 45, 635, 135)),
        ("neutral_dark_gray", (75, 75, 75), (665, 45, 775, 135)),
        # Bottom strip (y: 565..655)
        ("pale_conjunctiva_ref", (222, 182, 178), (225, 565, 335, 655)),
        ("mild_erythema_ref", (214, 148, 146), (365, 565, 475, 655)),
        ("healthy_erythema_ref", (202, 108, 112), (525, 565, 635, 655)),
        ("deep_red_ref", (175, 68, 74), (665, 565, 775, 655)),
    ]
    patches: list[ColorPatchSpec] = []
    for name, srgb, box in raw_defs:
        patches.append(
            ColorPatchSpec(
                name=name,
                srgb=srgb,
                box=box,
                target_lab=srgb_to_cielab_float(srgb),
            )
        )
    return patches


COLOR_PATCHES: list[ColorPatchSpec] = _build_default_patches()


def render_canonical_card_rgb(roi_rgb: np.ndarray | None = None) -> np.ndarray:
    """Render the canonical 1000x700 RGB calibration card image.

    If `roi_rgb` is provided, it is resized into `ROI_BOX` to simulate a live capture
    looking through the card's alignment window.
    """
    card = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH, 3), 248, dtype=np.uint8)
    # Subtle matte card border
    cv2.rectangle(card, (10, 10), (CANONICAL_WIDTH - 11, CANONICAL_HEIGHT - 11), (40, 40, 40), 3)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    for marker_id, (x1, y1, x2, y2) in MARKER_BOXES.items():
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, x2 - x1)
        marker_rgb = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2RGB)
        card[y1:y2, x1:x2] = marker_rgb

    # Draw calibrated matte patches with thin neutral border
    for patch in COLOR_PATCHES:
        x1, y1, x2, y2 = patch.box
        cv2.rectangle(card, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (50, 50, 50), 2)
        card[y1:y2, x1:x2] = np.array(patch.srgb, dtype=np.uint8)

    # Draw ROI alignment frame
    rx1, ry1, rx2, ry2 = ROI_BOX
    if roi_rgb is not None:
        resized_roi = cv2.resize(roi_rgb, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_AREA)
        card[ry1:ry2, rx1:rx2] = resized_roi
    else:
        card[ry1:ry2, rx1:rx2] = np.array((255, 255, 255), dtype=np.uint8)

    cv2.rectangle(card, (rx1, ry1), (rx2, ry2), (20, 90, 160), 3)
    cv2.putText(
        card,
        "POSHANSCAN CALIBRATION CARD - ALIGN ROI INSIDE BOX",
        (228, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        card,
        "MATTE PRINT ONLY - AVOID GLARE",
        (320, 540),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    return card


def export_card_spec_json(output_path: Path) -> Path:
    """Write calibration_card_spec.json for shared use by ml-pipeline and mobile-app."""
    spec = {
        "schema_version": "1.0.0",
        "aruco_dictionary": ARUCO_DICT_NAME,
        "canonical_width": CANONICAL_WIDTH,
        "canonical_height": CANONICAL_HEIGHT,
        "marker_boxes": {str(k): list(v) for k, v in MARKER_BOXES.items()},
        "roi_box": list(ROI_BOX),
        "color_patches": [asdict(p) for p in COLOR_PATCHES],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return output_path


def generate_calibration_card_assets(
    assets_dir: Path,
    pdf_output_path: Path | None = None,
) -> dict[str, Path]:
    """Generate calibration_card.png, calibration_card_spec.json, and printable A4 PDF."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / "calibration_card.png"
    spec_path = assets_dir / "calibration_card_spec.json"
    pdf_path = pdf_output_path or (assets_dir / "poshanscan_calibration_card.pdf")

    card_rgb = render_canonical_card_rgb()
    card_bgr = cv2.cvtColor(card_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(png_path), card_bgr)
    export_card_spec_json(spec_path)

    # Create print-ready A4 PDF with 2 A6-sized cards (148mm x 103.6mm)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    page_w, page_h = A4

    c.setFont("Helvetica-Bold", 13)
    c.drawString(20 * mm, page_h - 18 * mm, "PoshanScan - Printable ArUco + Color Calibration Card")
    c.setFont("Helvetica", 9.5)
    c.drawString(
        20 * mm,
        page_h - 24 * mm,
        "Print at 100% scale on matte heavy paper (no glossy lamination). Cut along outer border and cut out central ROI box.",
    )

    card_w = 150 * mm
    card_h = 105 * mm
    x_offset = (page_w - card_w) / 2.0

    img_reader = ImageReader(str(png_path))
    c.drawImage(img_reader, x_offset, page_h - 140 * mm, width=card_w, height=card_h)
    c.drawImage(img_reader, x_offset, page_h - 260 * mm, width=card_w, height=card_h)
    c.showPage()
    c.save()

    return {"png": png_path, "spec": spec_path, "pdf": pdf_path}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    outputs = generate_calibration_card_assets(
        assets_dir=root / "ml-pipeline" / "assets",
        pdf_output_path=root / "docs" / "poshanscan_calibration_card.pdf",
    )
    for k, path in outputs.items():
        print(f"Generated {k}: {path}")
