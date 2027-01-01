"""Build all Phase 1 ML artifacts, locales, WHO LMS tables, and calibration cards."""

from __future__ import annotations

import shutil
from pathlib import Path

from calibration_card import generate_calibration_card_assets
from nutrition_rules import export_locale_bundles
from pallor_model import train_and_export_pallor_tflite
from who_zscore import export_who_lms_json


def build_all(repo_root: Path | None = None) -> None:
    root = repo_root or Path(__file__).resolve().parents[2]
    ml_dir = root / "ml-pipeline"
    mobile_assets = root / "mobile-app" / "assets"

    print("1. Generating ArUco + Color Calibration Card assets...")
    card_paths = generate_calibration_card_assets(
        assets_dir=ml_dir / "assets",
        pdf_output_path=root / "docs" / "poshanscan_calibration_card.pdf",
    )

    print("2. Exporting WHO 2006 LMS Z-score tables...")
    who_path = export_who_lms_json(ml_dir / "assets" / "who_lms.json")

    print("3. Training pallor classifier and exporting quantized TFLite...")
    report = train_and_export_pallor_tflite(models_dir=ml_dir / "models")
    print(
        f"   TFLite saved: {report.tflite_path} ({report.tflite_size_bytes} bytes), "
        f"acc={report.tflite_accuracy}, max_diff={report.max_keras_tflite_prob_diff}"
    )

    print("4. Exporting trilingual locale bundles (en, hi, or)...")
    locale_paths = export_locale_bundles(ml_dir / "locales")

    # Sync canonical assets to mobile-app/assets/
    (mobile_assets / "models").mkdir(parents=True, exist_ok=True)
    (mobile_assets / "locales").mkdir(parents=True, exist_ok=True)
    (mobile_assets / "who_lms").mkdir(parents=True, exist_ok=True)

    shutil.copy2(report.tflite_path, mobile_assets / "models" / report.tflite_path.name)
    shutil.copy2(report.meta_path, mobile_assets / "models" / report.meta_path.name)
    shutil.copy2(card_paths["spec"], mobile_assets / "models" / card_paths["spec"].name)
    shutil.copy2(who_path, mobile_assets / "who_lms" / who_path.name)
    for lp in locale_paths:
        shutil.copy2(lp, mobile_assets / "locales" / lp.name)

    print("5. Synced canonical TFLite, calibration spec, WHO LMS, and locales to mobile-app/assets/.")


if __name__ == "__main__":
    build_all()
