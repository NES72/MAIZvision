from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from inference import MaizeClassifier  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_output_dir(root: Path, prefix: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{prefix}_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{prefix}_{timestamp}_{suffix:02d}"
        suffix += 1
    return candidate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Valida el modulo de inferencia contra Fase 10.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--checkpoint",
        default="models/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/best.pt",
    )
    parser.add_argument(
        "--predictions",
        default="results/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/test_predictions.csv",
    )
    parser.add_argument("--output-root", default="results/inference")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(args.repo_root).resolve()
    checkpoint_path = repo_root / args.checkpoint
    predictions_path = repo_root / args.predictions
    output_root = repo_root / args.output_root

    expected_rows = read_csv(predictions_path)
    if not expected_rows:
        raise ValueError("El archivo de predicciones original esta vacio")
    paths = [row["image_path"] for row in expected_rows]

    if args.output_dir:
        output_dir = repo_root / args.output_dir
        if output_dir.exists():
            raise FileExistsError(f"El directorio de salida ya existe: {output_dir}")
    else:
        output_dir = unique_output_dir(output_root, "fase13_validation")
    output_dir.mkdir(parents=True, exist_ok=False)

    load_start = time.perf_counter()
    classifier = MaizeClassifier.from_checkpoint(
        checkpoint_path,
        threads=args.threads,
    )
    load_seconds = time.perf_counter() - load_start

    inference_start = time.perf_counter()
    predictions = classifier.predict_batch(
        [repo_root / path for path in paths],
        batch_size=args.batch_size,
    )
    inference_seconds = time.perf_counter() - inference_start

    if len(predictions) != len(expected_rows):
        raise RuntimeError("El numero de predicciones no coincide con el archivo original")

    comparison_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []
    probability_differences: list[float] = []
    confidence_differences: list[float] = []
    matches = 0

    for expected, actual in zip(expected_rows, predictions):
        expected_probabilities = [
            float(expected[f"prob_{class_name}"]) for class_name in classifier.class_names
        ]
        probability_differences.extend(
            abs(expected_value - actual_value)
            for expected_value, actual_value in zip(expected_probabilities, actual.probabilities)
        )

        expected_pred_id = int(expected["pred_id"])
        expected_confidence = float(expected["confidence"])
        confidence_difference = abs(expected_confidence - actual.confidence)
        confidence_differences.append(confidence_difference)

        same_prediction = expected_pred_id == actual.class_id
        same_class_name = expected["pred_class"] == actual.class_name
        if same_prediction and same_class_name:
            matches += 1

        row = {
            "image_path": expected["image_path"],
            "expected_pred_id": expected_pred_id,
            "actual_pred_id": actual.class_id,
            "expected_class": expected["pred_class"],
            "actual_class": actual.class_name,
            "match": int(same_prediction and same_class_name),
            "expected_confidence": expected_confidence,
            "actual_confidence": actual.confidence,
            "confidence_difference": confidence_difference,
            "max_probability_difference": max(
                abs(expected_value - actual_value)
                for expected_value, actual_value in zip(expected_probabilities, actual.probabilities)
            ),
        }
        comparison_rows.append(row)
        if not row["match"]:
            mismatch_rows.append(row)

    total = len(expected_rows)
    differences = total - matches
    max_probability_difference = max(probability_differences) if probability_differences else 0.0
    max_confidence_difference = max(confidence_differences) if confidence_differences else 0.0
    mean_abs_probability_difference = (
        float(np.mean(probability_differences)) if probability_differences else 0.0
    )

    actual_accuracy = sum(
        1
        for expected, actual in zip(expected_rows, predictions)
        if int(expected["true_id"]) == actual.class_id
    ) / total
    expected_accuracy = sum(int(row["correct"]) for row in expected_rows) / total

    report = {
        "fase": 13,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path.relative_to(repo_root).as_posix()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_predictions": str(predictions_path.relative_to(repo_root).as_posix()),
        "class_names": list(classifier.class_names),
        "image_size": classifier.image_size,
        "device": str(classifier.device),
        "batch_size": args.batch_size,
        "threads": args.threads,
        "total_images": total,
        "matching_predictions": matches,
        "different_predictions": differences,
        "matching_fraction": matches / total,
        "max_probability_difference": max_probability_difference,
        "mean_abs_probability_difference": mean_abs_probability_difference,
        "max_confidence_difference": max_confidence_difference,
        "expected_accuracy": expected_accuracy,
        "actual_accuracy": actual_accuracy,
        "load_seconds": round(load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "total_seconds": round(load_seconds + inference_seconds, 3),
        "ms_per_image": round(1000 * inference_seconds / total, 3),
        "images_per_second": round(total / inference_seconds, 3) if inference_seconds else 0.0,
    }

    prediction_rows = []
    for path, prediction in zip(paths, predictions):
        row = {
            "image_path": path,
            "class_id": prediction.class_id,
            "class_name": prediction.class_name,
            "confidence": prediction.confidence,
        }
        for class_id, class_name in enumerate(classifier.class_names):
            row[f"prob_{class_name}"] = prediction.probabilities[class_id]
        prediction_rows.append(row)

    comparison_fields = [
        "image_path",
        "expected_pred_id",
        "actual_pred_id",
        "expected_class",
        "actual_class",
        "match",
        "expected_confidence",
        "actual_confidence",
        "confidence_difference",
        "max_probability_difference",
    ]
    prediction_fields = ["image_path", "class_id", "class_name", "confidence"] + [
        f"prob_{class_name}" for class_name in classifier.class_names
    ]

    write_json(output_dir / "validation_report.json", report)
    write_csv(output_dir / "comparison.csv", comparison_fields, comparison_rows)
    write_csv(output_dir / "mismatches.csv", comparison_fields, mismatch_rows)
    write_csv(output_dir / "predictions_fase13.csv", prediction_fields, prediction_rows)

    summary = (
        "# Validacion Fase 13\n\n"
        f"- Imagenes comparadas: {total}\n"
        f"- Predicciones coincidentes: {matches}\n"
        f"- Predicciones diferentes: {differences}\n"
        f"- Diferencia maxima de probabilidad: {max_probability_difference:.3e}\n"
        f"- Diferencia media absoluta de probabilidad: {mean_abs_probability_difference:.3e}\n"
        f"- Diferencia maxima de confianza: {max_confidence_difference:.3e}\n"
        f"- Accuracy original: {expected_accuracy:.6f}\n"
        f"- Accuracy recalculada: {actual_accuracy:.6f}\n"
        f"- Tiempo de carga: {load_seconds:.3f} s\n"
        f"- Tiempo de inferencia: {inference_seconds:.3f} s\n"
        f"- ms/imagen: {report['ms_per_image']:.3f}\n"
        f"- Imagenes/s: {report['images_per_second']:.3f}\n"
    )
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")

    print(f"Salida: {output_dir}")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
