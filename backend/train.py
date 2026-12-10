"""Train, evaluate and export the float and full-integer TinyML models."""
import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

from backend.audio import MEL_BANK, log_mel, read_audio, strongest_window
from backend.baseline import envelope, rules, tune
from backend.classifier import LiteModel, pick_label
from backend.config import ANDROID_ASSETS, ARTIFACTS, DATA, INPUT_SHAPE, LABELS, SAMPLE_RATE, WINDOW_SAMPLES

SEED = 23


@dataclass(frozen=True)
class Recording:
    path: Path
    label: int
    split: str
    local: bool


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_recordings(data, local_manifest):
    public_rows = load_rows(data / "manifest.csv")
    recordings = []
    groups = {}
    recorded_paths = set()
    for row in public_rows:
        fold = int(row["fold"])
        if not 1 <= fold <= 5:
            raise ValueError(f"Invalid ESC-50 fold {fold}")
        split = {4: "validation", 5: "test"}.get(fold, "train")
        if groups.setdefault(row["source_id"], split) != split:
            raise ValueError("An ESC-50 source crosses data splits.")
        recordings.append(Recording(data / row["path"], LABELS.index(row["label"]), split, False))
        recorded_paths.add((data / row["path"]).resolve())
    if local_manifest is not None:
        sessions = {}
        for row in load_rows(local_manifest):
            session, split = row["session"].strip(), row["split"].strip()
            if not session or split not in {"train", "validation", "test"}:
                raise ValueError("Local rows need a session and a train, validation or test split.")
            if sessions.setdefault(session, split) != split:
                raise ValueError(f"Local session {session} crosses data splits.")
            path = (local_manifest.parent / row["path"]).resolve()
            if path in recorded_paths:
                raise ValueError(f"Duplicate recording path: {path}")
            recorded_paths.add(path)
            recordings.append(Recording(path, LABELS.index(row["label"]), split, True))
    return recordings


def get_windows(recordings):
    windows = []
    for row in recordings:
        windows.append(strongest_window(read_audio(row.path)))
    return np.asarray(windows, dtype=np.float32), np.asarray([row.label for row in recordings])


def augment(windows, labels):
    rng = np.random.default_rng(SEED)
    background = windows[labels == 0]
    augmented = []
    for window, label in zip(windows, labels):
        augmented.append(window)
        # Move the event within the live window while keeping its loudest region audible.
        margin = SAMPLE_RATE // 10
        max_shift = SAMPLE_RATE // 2
        if label != 0:
            energy = np.square(window).reshape(-1, margin).mean(axis=1)
            peak = int(np.argmax(energy)) * margin
            low = max(-max_shift, -peak)
            high = min(max_shift, WINDOW_SAMPLES - margin - peak)
        else:
            low, high = -max_shift, max_shift
        for _ in range(2):
            shift = rng.integers(low, high + 1)
            shifted = np.roll(window, shift)
            if shift > 0:
                shifted[:shift] = 0
            elif shift < 0:
                shifted[shift:] = 0
            mixed = shifted * rng.uniform(0.40, 1.15)
            if label != 0:
                mixed += background[rng.integers(len(background))] * rng.uniform(0.025, 0.2)
            mixed += rng.normal(0, rng.uniform(0.0003, 0.003), WINDOW_SAMPLES)
            augmented.append(np.clip(mixed, -1, 1))
    return np.asarray(augmented, dtype=np.float32), np.repeat(labels, 3)


def metrics(labels, predictions):
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    rows = matrix.sum(axis=1)
    columns = matrix.sum(axis=0)
    denominator = rows + columns
    f1 = np.divide(2 * matrix.diagonal(), denominator, where=denominator > 0,
                   out=np.zeros(len(LABELS), dtype=float))
    return {
        "clips": int(matrix.sum()),
        "macro_f1": round(float(f1[rows > 0].mean()), 4),
        "accuracy": round(float(matrix.trace() / matrix.sum()), 4),
        "knock_recall": round(float(matrix[1, 1] / rows[1]), 4) if rows[1] else None,
        "false_knock_clips": int(matrix[0, 1] + matrix[2, 1]),
        "confusion_matrix": matrix.tolist(),
    }


def build_model(tf):
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Conv2D(12, 5, strides=(2, 1), padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(20, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(24, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(12, activation="relu"),
        layers.Dense(len(LABELS), activation="softmax"),
    ])


def convert(tf, model, features, output):
    float_path = output / "entrance_float.tflite"
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_path.write_bytes(converter.convert())

    return float_path, convert_int8(tf, model, features, output / "entrance_int8.tflite")


def convert_int8(tf, model, features, int_path):
    def representative():
        for feature in features:
            yield [feature[None].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int_path.write_bytes(converter.convert())
    return int_path


def export_header(model_path, output):
    model = model_path.read_bytes()
    rows = []
    for start in range(0, len(model), 12):
        rows.append("    " + ", ".join(f"0x{byte:02x}" for byte in model[start:start + 12]) + ",")
    body = "\n".join(rows)
    (output / "entrance_model.h").write_text(
        "#ifndef ENTRANCE_MODEL_H\n#define ENTRANCE_MODEL_H\n\n"
        "#ifdef __cplusplus\nalignas(16)\n#else\n_Alignas(16)\n#endif\n"
        f"static const unsigned char entrance_model[] = {{\n{body}\n}};\n"
        "static const unsigned int entrance_model_len = sizeof(entrance_model);\n\n#endif\n",
        encoding="utf-8",
    )


def evaluate_clips(rows, baseline, models, thresholds):
    windows, labels = get_windows(rows)
    features = [log_mel(window) for window in windows]
    results = {"rules": metrics(labels, [rules(envelope(window), *baseline) for window in windows])}
    for name, model in models.items():
        results[name] = metrics(labels, [pick_label(model.run(feature), thresholds) for feature in features])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    parser.add_argument("--android-assets", type=Path, default=ANDROID_ASSETS)
    parser.add_argument("--local-manifest", type=Path)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--qat-epochs", type=int, default=8)
    parser.add_argument("--knock-threshold", type=float, default=0.50)
    parser.add_argument("--footstep-threshold", type=float, default=0.65)
    args = parser.parse_args()
    if min(args.epochs, args.qat_epochs) < 1:
        parser.error("Epoch counts must be positive")
    thresholds = {"door_knock": args.knock_threshold, "footsteps": args.footstep_threshold}
    if not all(0 <= value <= 1 for value in thresholds.values()):
        parser.error("Confidence thresholds must be between 0 and 1.")
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    recordings = read_recordings(args.data_dir, args.local_manifest)
    train_rows = [row for row in recordings if row.split == "train"]
    validation_rows = [row for row in recordings if row.split == "validation"]
    public_test = [row for row in recordings if row.split == "test" and not row.local]
    local_test = [row for row in recordings if row.split == "test" and row.local]
    train_windows, train_y = get_windows(train_rows)
    train_windows, train_y = augment(train_windows, train_y)
    val_windows, val_y = get_windows(validation_rows)
    train_x = np.asarray([log_mel(window) for window in train_windows])
    val_x = np.asarray([log_mel(window) for window in val_windows])
    train_counts = np.bincount(train_y, minlength=len(LABELS))
    class_weight = {index: len(train_y) / (len(LABELS) * count) for index, count in enumerate(train_counts)}
    model = build_model(tf)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_x, train_y, validation_data=(val_x, val_y), batch_size=32, epochs=args.epochs,
              class_weight=class_weight, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)])

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    calibration = np.concatenate([rng.choice(np.flatnonzero(train_y == index), 50, replace=False)
                                  for index in range(len(LABELS))])
    float_path, int_path = convert(tf, model, train_x[calibration], args.output)
    qat = tfmot.quantization.keras.quantize_model(model)
    qat.compile(optimizer=tf.keras.optimizers.Adam(0.0002), loss="sparse_categorical_crossentropy")
    qat.fit(train_x, train_y, validation_data=(val_x, val_y), batch_size=32, epochs=args.qat_epochs,
            class_weight=class_weight, verbose=2,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                        restore_best_weights=True)])
    qat_path = convert_int8(tf, qat, train_x[calibration], args.output / "entrance_qat_int8.tflite")
    float_model = LiteModel(float_path)
    int_model = LiteModel(int_path)
    qat_model = LiteModel(qat_path)
    for quantized in (int_model, qat_model):
        if quantized.input["dtype"] != np.int8 or quantized.output["dtype"] != np.int8:
            raise RuntimeError("Integer export did not produce INT8 input and output.")
    baseline = tune(val_windows, val_y, lambda y, pred: metrics(y, pred)["macro_f1"])
    models = {"float32": float_model, "int8": int_model, "qat_int8": qat_model}

    report = {
        "labels": LABELS,
        "protocol": "ESC-50 folds 1–3 train, fold 4 validation, fold 5 test. One strongest 2 s window per evaluation clip.",
        "train_source_clips": len(train_rows),
        "validation_clips": len(validation_rows),
        "parameters": model.count_params(),
        "float_model_bytes": float_path.stat().st_size,
        "int8_model_bytes": int_path.stat().st_size,
        "qat_int8_model_bytes": qat_path.stat().st_size,
        "rules_parameters": dict(zip(("loudness", "relative_peak", "knock_limit"), baseline)),
        "confidence_thresholds": thresholds,
        "esc50_test": evaluate_clips(public_test, baseline, models, thresholds),
    }
    if local_test:
        report["local_test"] = evaluate_clips(local_test, baseline, models, thresholds)
    settings = {"labels": LABELS, "confidence_thresholds": thresholds, "sample_rate": SAMPLE_RATE,
                "input_shape": INPUT_SHAPE, "window_samples": WINDOW_SAMPLES}
    settings_json = json.dumps(settings, indent=2) + "\n"
    (args.output / "model.json").write_text(settings_json, encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    export_header(int_path, args.output)
    args.android_assets.mkdir(parents=True, exist_ok=True)
    for model_path in (int_path, qat_path):
        (args.android_assets / model_path.name).write_bytes(model_path.read_bytes())
    (args.android_assets / "model.json").write_text(settings_json, encoding="utf-8")
    (args.android_assets / "mel_bank.bin").write_bytes(MEL_BANK.astype("<f4").tobytes())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
