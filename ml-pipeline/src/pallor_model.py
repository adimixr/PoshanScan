"""Anemia pallor classifier training and TFLite export for PoshanScan.

Trains a compact 12-feature CIELAB pallor classifier mapped strictly to the
frozen HbTier enum (NORMAL | MILD | MODERATE | SEVERE), exports a quantized
.tflite model + standardization metadata JSON, and verifies Keras-vs-TFLite
numerical parity.

NOTE: The training data is synthetic. The colour ranges per tier are assumptions,
not measurements, so accuracy here says nothing about real children. Real use needs
training and validation on ethics-approved photos with lab-measured hemoglobin.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cielab_calibrator import FEATURE_NAMES, extract_roi_features
from contracts import HbTier

HB_TIER_LABELS: tuple[str, ...] = (
    HbTier.NORMAL.value,
    HbTier.MILD.value,
    HbTier.MODERATE.value,
    HbTier.SEVERE.value,
)


# Range of pixel-level texture (standard deviation per CIELAB channel) in the training data.
# Texture depends on the camera, focus and resizing, not on hemoglobin. It is varied widely,
# and independently of the tier, so the model learns to ignore l_std, a_std and b_std.
TEXTURE_STD_RANGE = (0.2, 8.0)


@dataclass(frozen=True)
class PallorTrainingReport:
    """Training and TFLite export verification metrics."""

    sklearn_accuracy: float
    keras_accuracy: float
    tflite_accuracy: float
    max_keras_tflite_prob_diff: float
    tflite_size_bytes: int
    tflite_path: Path
    meta_path: Path


def generate_synthetic_pallor_dataset(
    samples_per_class: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic CIELAB conjunctival ROI features across 4 Hb tiers.

    Physiological trend in calibrated CIELAB space:
      - NORMAL (Hb >= 11.0 g/dL): rich erythema (a* ~ 26..36), moderate L* (~55..65)
      - MILD (10.0-10.9 g/dL): slightly reduced erythema (a* ~ 19..25), L* (~62..70)
      - MODERATE (7.0-9.9 g/dL): clear pallor (a* ~ 11..18), higher L* (~68..77)
      - SEVERE (< 7.0 g/dL): marked pallor (a* ~ 3..10), high L* (~75..85)
    """
    rng = np.random.default_rng(seed)
    class_specs = [
        # (tier_idx, l_mean, a_mean, b_mean, l_std, a_std)
        (0, 58.0, 31.0, 14.0, 3.2, 2.8),  # NORMAL
        (1, 65.5, 22.0, 15.0, 3.4, 2.4),  # MILD
        (2, 72.5, 14.5, 16.0, 3.5, 2.2),  # MODERATE
        (3, 80.0, 6.5, 16.5, 3.5, 2.0),   # SEVERE
    ]

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for tier_idx, l_mu, a_mu, b_mu, l_sig, a_sig in class_specs:
        for _ in range(samples_per_class):
            l_center = rng.normal(l_mu, l_sig)
            a_center = rng.normal(a_mu, a_sig)
            b_center = rng.normal(b_mu, 2.2)

            l_tex, a_tex, b_tex = np.exp(rng.uniform(*np.log(TEXTURE_STD_RANGE), size=3))

            # Synthesize a small 32x32 calibrated CIELAB ROI patch to compute exact features
            roi_lab = np.empty((32, 32, 3), dtype=np.float32)
            roi_lab[:, :, 0] = np.clip(rng.normal(l_center, l_tex, size=(32, 32)), 10.0, 96.0)
            roi_lab[:, :, 1] = np.clip(rng.normal(a_center, a_tex, size=(32, 32)), -10.0, 65.0)
            roi_lab[:, :, 2] = np.clip(rng.normal(b_center, b_tex, size=(32, 32)), -10.0, 45.0)

            features_list.append(extract_roi_features(roi_lab))
            labels_list.append(tier_idx)

    X = np.vstack(features_list).astype(np.float32)
    y = np.array(labels_list, dtype=np.int32)
    return X, y


def train_and_export_pallor_tflite(
    models_dir: Path,
    samples_per_class: int = 400,
    epochs: int = 35,
    seed: int = 42,
) -> PallorTrainingReport:
    """Train baseline & Keras MLP, export quantized TFLite, and validate parity."""
    tf.keras.utils.set_random_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y = generate_synthetic_pallor_dataset(samples_per_class=samples_per_class, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # 1. Interpretable scikit-learn baseline
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(X_train_scaled, y_train)
    sklearn_acc = float(accuracy_score(y_test, clf.predict(X_test_scaled)))

    # 2. Compact TFLite-friendly Keras MLP (pure Dense + ReLU + Softmax)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(len(FEATURE_NAMES),), name="cielab_features"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(len(HB_TIER_LABELS), activation="softmax", name="hb_tier_probs"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=32,
        verbose=0,
    )

    keras_probs = model.predict(X_test_scaled, verbose=0)
    keras_preds = np.argmax(keras_probs, axis=1)
    keras_acc = float(accuracy_score(y_test, keras_preds))

    # 3. Export dynamic-range quantized TFLite (float32 I/O for clean mobile FFI)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()

    tflite_path = models_dir / "pallor_classifier.tflite"
    tflite_path.write_bytes(tflite_bytes)

    meta_path = models_dir / "pallor_model_meta.json"
    meta_payload = {
        "schema_version": "1.1.0",
        "labels": list(HB_TIER_LABELS),
        "feature_names": list(FEATURE_NAMES),
        "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
        "clinical_disclaimer_required": True,
        "training_note": "Trained on synthetic data only; not clinically validated.",
        "sklearn_test_accuracy": round(sklearn_acc, 4),
        "keras_test_accuracy": round(keras_acc, 4),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # 4. Verify TFLite interpreter parity against Keras
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    tflite_probs = []
    for row in X_test_scaled:
        interpreter.set_tensor(in_idx, row.reshape(1, -1))
        interpreter.invoke()
        tflite_probs.append(interpreter.get_tensor(out_idx)[0].copy())
    tflite_probs_arr = np.vstack(tflite_probs)
    tflite_preds = np.argmax(tflite_probs_arr, axis=1)
    tflite_acc = float(accuracy_score(y_test, tflite_preds))
    max_diff = float(np.max(np.abs(keras_probs - tflite_probs_arr)))

    print("Classification Report (TFLite):\n", classification_report(y_test, tflite_preds, target_names=HB_TIER_LABELS))

    return PallorTrainingReport(
        sklearn_accuracy=round(sklearn_acc, 4),
        keras_accuracy=round(keras_acc, 4),
        tflite_accuracy=round(tflite_acc, 4),
        max_keras_tflite_prob_diff=round(max_diff, 6),
        tflite_size_bytes=len(tflite_bytes),
        tflite_path=tflite_path,
        meta_path=meta_path,
    )


def predict_hb_tier_tflite(
    features: np.ndarray,
    tflite_path: Path,
    meta_path: Path,
) -> tuple[HbTier, dict[str, float]]:
    """Run offline TFLite inference on a single 12-dim CIELAB feature vector."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mean = np.array(meta["scaler_mean"], dtype=np.float32)
    scale = np.array(meta["scaler_scale"], dtype=np.float32)
    x_scaled = ((features.astype(np.float32) - mean) / scale).reshape(1, -1)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(in_idx, x_scaled)
    interpreter.invoke()
    probs = interpreter.get_tensor(out_idx)[0]

    labels = meta["labels"]
    best_idx = int(np.argmax(probs))
    prob_map = {labels[i]: round(float(probs[i]), 4) for i in range(len(labels))}
    return HbTier(labels[best_idx]), prob_map


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    report = train_and_export_pallor_tflite(models_dir=root / "ml-pipeline" / "models")
    print(f"Exported TFLite ({report.tflite_size_bytes} bytes): {report.tflite_path}")
    print(f"Accuracy -> sklearn: {report.sklearn_accuracy}, keras: {report.keras_accuracy}, tflite: {report.tflite_accuracy}")
    print(f"Max Keras-vs-TFLite prob diff: {report.max_keras_tflite_prob_diff}")
