from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from inference import MaizeClassifier  # noqa: E402
from maizevision import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform  # noqa: E402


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


def unique_output_dir(root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    candidate = root / f"fase14_onnx_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"fase14_onnx_{timestamp}_{suffix:02d}"
        suffix += 1
    return candidate


def metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[int(true), int(pred)] += 1

    precisions = []
    recalls = []
    f1s = []
    per_class = {}
    for class_id, class_name in enumerate(class_names):
        tp = int(matrix[class_id, class_id])
        fp = int(matrix[:, class_id].sum() - tp)
        fn = int(matrix[class_id, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(matrix[class_id, :].sum()),
        }

    return {
        "accuracy": float(np.trace(matrix) / max(1, matrix.sum())),
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def load_tensor(path: Path, transform) -> torch.Tensor:
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exporta y valida MobileNetV3-Small en ONNX.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--checkpoint",
        default="models/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/best.pt",
    )
    parser.add_argument(
        "--predictions",
        default="results/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/test_predictions.csv",
    )
    parser.add_argument(
        "--reference-metrics",
        default="results/classification/mobilenetv3s_224_bs8_seed42_20261110_035002/test_metrics.json",
    )
    parser.add_argument("--output-root", default="results/inference")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--opset", type=int, default=17)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(args.repo_root).resolve()
    checkpoint_path = repo_root / args.checkpoint
    predictions_path = repo_root / args.predictions
    reference_metrics_path = repo_root / args.reference_metrics
    output_root = repo_root / args.output_root

    source_rows = read_csv(predictions_path)
    if not source_rows:
        raise ValueError("El archivo de predicciones de referencia esta vacio")
    source_metrics = json.loads(reference_metrics_path.read_text(encoding="utf-8"))

    output_dir = unique_output_dir(output_root)
    output_dir.mkdir(parents=True, exist_ok=False)
    onnx_path = output_dir / "model.onnx"

    load_start = time.perf_counter()
    classifier = MaizeClassifier.from_checkpoint(checkpoint_path, threads=args.threads)
    load_seconds = time.perf_counter() - load_start
    model = classifier.model
    image_size = classifier.image_size
    transform = build_eval_transform(image_size)

    dummy_input = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
    export_start = time.perf_counter()
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamic_shapes=None,
        external_data=False,
        dynamo=False,
        training=torch.onnx.TrainingMode.EVAL,
    )
    export_seconds = time.perf_counter() - export_start

    checker_start = time.perf_counter()
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    checker_seconds = time.perf_counter() - checker_start
    onnx_opset = max(opset.version for opset in onnx_model.opset_import)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_start = time.perf_counter()
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    session_seconds = time.perf_counter() - session_start

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    dynamic_batch_checks = []
    for batch_size in (1, 3, args.batch_size):
        zero_batch = np.zeros((batch_size, 3, image_size, image_size), dtype=np.float32)
        output = session.run(["logits"], {"input": zero_batch})[0]
        dynamic_batch_checks.append(
            {
                "batch_size": batch_size,
                "output_shape": list(output.shape),
                "expected_shape": [batch_size, len(classifier.class_names)],
                "ok": list(output.shape) == [batch_size, len(classifier.class_names)],
            }
        )

    with torch.inference_mode():
        model(torch.zeros(1, 3, image_size, image_size, dtype=torch.float32))
    session.run(["logits"], {"input": np.zeros((1, 3, image_size, image_size), dtype=np.float32)})

    paths = [repo_root / row["image_path"] for row in source_rows]
    true_ids = np.asarray([int(row["true_id"]) for row in source_rows], dtype=np.int64)

    torch_pred_ids: list[int] = []
    onnx_pred_ids: list[int] = []
    torch_confidences: list[float] = []
    onnx_confidences: list[float] = []
    torch_probabilities: list[list[float]] = []
    onnx_probabilities: list[list[float]] = []
    max_logit_differences: list[float] = []

    preprocess_seconds = 0.0
    torch_seconds = 0.0
    onnx_seconds = 0.0

    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            batch_paths = paths[start : start + args.batch_size]
            preprocess_start = time.perf_counter()
            batch_inputs = torch.stack([load_tensor(path, transform) for path in batch_paths])
            preprocess_seconds += time.perf_counter() - preprocess_start

            torch_start = time.perf_counter()
            torch_logits = model(batch_inputs)
            torch_seconds += time.perf_counter() - torch_start
            torch_probs = torch.softmax(torch_logits, dim=1)

            onnx_start = time.perf_counter()
            onnx_logits = session.run(["logits"], {"input": batch_inputs.numpy()})[0]
            onnx_seconds += time.perf_counter() - onnx_start
            onnx_probs = torch.softmax(torch.from_numpy(onnx_logits), dim=1)

            torch_pred = torch_probs.argmax(dim=1)
            onnx_pred = onnx_probs.argmax(dim=1)
            torch_pred_ids.extend(torch_pred.tolist())
            onnx_pred_ids.extend(onnx_pred.tolist())
            torch_confidences.extend(torch_probs.gather(1, torch_pred[:, None]).squeeze(1).tolist())
            onnx_confidences.extend(onnx_probs.gather(1, onnx_pred[:, None]).squeeze(1).tolist())
            torch_probabilities.extend(torch_probs.tolist())
            onnx_probabilities.extend(onnx_probs.tolist())
            max_logit_differences.extend(
                np.abs(torch_logits.numpy() - onnx_logits).max(axis=1).tolist()
            )

    torch_pred_array = np.asarray(torch_pred_ids, dtype=np.int64)
    onnx_pred_array = np.asarray(onnx_pred_ids, dtype=np.int64)
    torch_probability_array = np.asarray(torch_probabilities, dtype=np.float64)
    onnx_probability_array = np.asarray(onnx_probabilities, dtype=np.float64)

    probability_differences = np.abs(torch_probability_array - onnx_probability_array)
    max_probability_differences = probability_differences.max(axis=1)
    class_matches = torch_pred_array == onnx_pred_array
    max_logit_difference = max(max_logit_differences) if max_logit_differences else 0.0
    mean_abs_logit_difference = (
        float(np.mean(max_logit_differences)) if max_logit_differences else 0.0
    )
    max_probability_difference = float(max_probability_differences.max()) if len(max_probability_differences) else 0.0
    mean_abs_probability_difference = float(probability_differences.mean()) if probability_differences.size else 0.0
    max_confidence_difference = max(
        abs(torch_value - onnx_value)
        for torch_value, onnx_value in zip(torch_confidences, onnx_confidences)
    ) if torch_confidences else 0.0

    torch_metrics = metrics_from_predictions(true_ids, torch_pred_array, classifier.class_names)
    onnx_metrics = metrics_from_predictions(true_ids, onnx_pred_array, classifier.class_names)
    source_pred_ids = np.asarray([int(row["pred_id"]) for row in source_rows], dtype=np.int64)
    source_metrics_recomputed = metrics_from_predictions(true_ids, source_pred_ids, classifier.class_names)

    comparison_rows = []
    torch_correct = 0
    onnx_correct = 0
    for index, (path, source_row) in enumerate(zip(paths, source_rows)):
        torch_pred_id = torch_pred_ids[index]
        onnx_pred_id = onnx_pred_ids[index]
        true_id = int(source_row["true_id"])
        torch_correct += int(torch_pred_id == true_id)
        onnx_correct += int(onnx_pred_id == true_id)
        comparison_rows.append(
            {
                "image_path": source_row["image_path"],
                "true_id": true_id,
                "true_class": source_row["true_class"],
                "fase10_pred_id": int(source_row["pred_id"]),
                "fase10_pred_class": source_row["pred_class"],
                "torch_pred_id": torch_pred_id,
                "torch_pred_class": classifier.class_names[torch_pred_id],
                "onnx_pred_id": onnx_pred_id,
                "onnx_pred_class": classifier.class_names[onnx_pred_id],
                "torch_onnx_match": int(torch_pred_id == onnx_pred_id),
                "fase10_onnx_match": int(int(source_row["pred_id"]) == onnx_pred_id),
                "torch_correct": int(torch_pred_id == true_id),
                "onnx_correct": int(onnx_pred_id == true_id),
                "torch_confidence": torch_confidences[index],
                "onnx_confidence": onnx_confidences[index],
                "confidence_difference": abs(torch_confidences[index] - onnx_confidences[index]),
                "max_logit_difference": max_logit_differences[index],
                "max_probability_difference": float(max_probability_differences[index]),
            }
        )

    predictions_onnx_rows = []
    predictions_torch_rows = []
    for index, path in enumerate(paths):
        onnx_row = {
            "image_path": source_rows[index]["image_path"],
            "class_id": onnx_pred_ids[index],
            "class_name": classifier.class_names[onnx_pred_ids[index]],
            "confidence": onnx_confidences[index],
        }
        torch_row = {
            "image_path": source_rows[index]["image_path"],
            "class_id": torch_pred_ids[index],
            "class_name": classifier.class_names[torch_pred_ids[index]],
            "confidence": torch_confidences[index],
        }
        for class_id, class_name in enumerate(classifier.class_names):
            onnx_row[f"prob_{class_name}"] = onnx_probabilities[index][class_id]
            torch_row[f"prob_{class_name}"] = torch_probabilities[index][class_id]
        predictions_onnx_rows.append(onnx_row)
        predictions_torch_rows.append(torch_row)

    probability_fields = [f"prob_{class_name}" for class_name in classifier.class_names]
    comparison_fields = [
        "image_path",
        "true_id",
        "true_class",
        "fase10_pred_id",
        "fase10_pred_class",
        "torch_pred_id",
        "torch_pred_class",
        "onnx_pred_id",
        "onnx_pred_class",
        "torch_onnx_match",
        "fase10_onnx_match",
        "torch_correct",
        "onnx_correct",
        "torch_confidence",
        "onnx_confidence",
        "confidence_difference",
        "max_logit_difference",
        "max_probability_difference",
    ]
    prediction_fields = ["image_path", "class_id", "class_name", "confidence"] + probability_fields

    metadata = {
        "fase": 14,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "mobilenet_v3_small",
        "source_checkpoint": str(checkpoint_path.relative_to(repo_root).as_posix()),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "onnx_model": str(onnx_path.relative_to(repo_root).as_posix()),
        "onnx_model_sha256": sha256_file(onnx_path),
        "onnx_model_bytes": onnx_path.stat().st_size,
        "class_names": list(classifier.class_names),
        "input": {
            "name": input_meta.name,
            "shape": input_meta.shape,
            "type": input_meta.type,
            "dimensions": [3, image_size, image_size],
            "layout": "NCHW",
            "color_format": "RGB",
            "dynamic_batch": True,
        },
        "output": {
            "name": output_meta.name,
            "shape": output_meta.shape,
            "type": output_meta.type,
        },
        "preprocessing": {
            "resize": 256,
            "center_crop": image_size,
            "to_tensor": True,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "export": {
            "opset_requested": args.opset,
            "opset_model": int(onnx_opset),
            "exporter": "torch.onnx legacy TorchScript-based",
            "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
            "do_constant_folding": True,
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "pillow": __import__("PIL").__version__,
        },
        "onnxruntime": {
            "providers": session.get_providers(),
            "intra_op_num_threads": args.threads,
            "inter_op_num_threads": 1,
        },
    }

    report = {
        "fase": 14,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": metadata["source_checkpoint"],
        "onnx_model": metadata["onnx_model"],
        "onnx_checker": "ok",
        "onnx_model_sha256": metadata["onnx_model_sha256"],
        "test_images": len(source_rows),
        "batch_size": args.batch_size,
        "threads": args.threads,
        "opset": int(onnx_opset),
        "dynamic_batch_checks": dynamic_batch_checks,
        "torch_class_matches_onnx": int(class_matches.sum()),
        "torch_class_differences": int(len(class_matches) - class_matches.sum()),
        "fase10_class_matches_onnx": int(sum(row["fase10_onnx_match"] for row in comparison_rows)),
        "fase10_class_differences_onnx": int(len(comparison_rows) - sum(row["fase10_onnx_match"] for row in comparison_rows)),
        "torch_correct": torch_correct,
        "onnx_correct": onnx_correct,
        "torch_metrics": torch_metrics,
        "onnx_metrics": onnx_metrics,
        "fase10_recomputed_metrics": source_metrics_recomputed,
        "fase10_reported_metrics": {
            "accuracy": source_metrics.get("accuracy"),
            "f1_macro": source_metrics.get("f1_macro"),
            "precision_macro": source_metrics.get("precision_macro"),
            "recall_macro": source_metrics.get("recall_macro"),
        },
        "max_abs_logit_difference": max_logit_difference,
        "mean_per_image_max_abs_logit_difference": mean_abs_logit_difference,
        "max_abs_probability_difference": max_probability_difference,
        "mean_abs_probability_difference": mean_abs_probability_difference,
        "max_abs_confidence_difference": max_confidence_difference,
        "timings_seconds": {
            "checkpoint_load": round(load_seconds, 3),
            "onnx_export": round(export_seconds, 3),
            "onnx_checker": round(checker_seconds, 3),
            "onnx_session_load": round(session_seconds, 3),
            "preprocessing": round(preprocess_seconds, 3),
            "torch_inference": round(torch_seconds, 3),
            "onnx_inference": round(onnx_seconds, 3),
        },
        "throughput": {
            "torch_ms_per_image": round(1000 * torch_seconds / len(source_rows), 3),
            "onnx_ms_per_image": round(1000 * onnx_seconds / len(source_rows), 3),
            "torch_images_per_second": round(len(source_rows) / torch_seconds, 3) if torch_seconds else 0.0,
            "onnx_images_per_second": round(len(source_rows) / onnx_seconds, 3) if onnx_seconds else 0.0,
        },
        "acceptance": {
            "onnx_loads": True,
            "onnx_checker_passes": True,
            "all_test_images_evaluated": len(source_rows) == len(onnx_pred_ids),
            "classes_match_pytorch": bool(class_matches.all()),
            "classes_match_fase10": int(sum(row["fase10_onnx_match"] for row in comparison_rows)) == len(comparison_rows),
            "differences_documented": True,
        },
    }

    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "validation_report.json", report)
    write_csv(output_dir / "comparison.csv", comparison_fields, comparison_rows)
    write_csv(output_dir / "predictions_onnx.csv", prediction_fields, predictions_onnx_rows)
    write_csv(output_dir / "predictions_torch.csv", prediction_fields, predictions_torch_rows)

    summary = (
        "# Fase 14 - Exportacion y validacion ONNX\n\n"
        f"- Checkpoint: `{metadata['source_checkpoint']}`\n"
        f"- ONNX: `{metadata['onnx_model']}` ({metadata['onnx_model_bytes']} bytes)\n"
        f"- Opset: {report['opset']}\n"
        f"- ONNX Checker: {report['onnx_checker']}\n"
        f"- Imagenes evaluadas: {report['test_images']}\n"
        f"- Coincidencias de clase PyTorch/ONNX: {report['torch_class_matches_onnx']}/{report['test_images']}\n"
        f"- Diferencias de clase PyTorch/ONNX: {report['torch_class_differences']}\n"
        f"- Coincidencias de clase Fase 10/ONNX: {report['fase10_class_matches_onnx']}/{report['test_images']}\n"
        f"- Accuracy PyTorch: {torch_metrics['accuracy']:.6f}\n"
        f"- Accuracy ONNX: {onnx_metrics['accuracy']:.6f}\n"
        f"- Macro-F1 PyTorch: {torch_metrics['f1_macro']:.6f}\n"
        f"- Macro-F1 ONNX: {onnx_metrics['f1_macro']:.6f}\n"
        f"- Maxima diferencia absoluta de logits: {max_logit_difference:.6e}\n"
        f"- Maxima diferencia absoluta de probabilidad: {max_probability_difference:.6e}\n"
        f"- Media absoluta de diferencia de probabilidad: {mean_abs_probability_difference:.6e}\n"
        f"- Maxima diferencia de confianza: {max_confidence_difference:.6e}\n"
        f"- PyTorch: {report['throughput']['torch_ms_per_image']:.3f} ms/imagen\n"
        f"- ONNX: {report['throughput']['onnx_ms_per_image']:.3f} ms/imagen\n"
        f"- Exportacion ONNX: {report['timings_seconds']['onnx_export']:.3f} s\n"
    )
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")

    print(f"Salida: {output_dir}")
    print(summary)
    return 0 if all(report["acceptance"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
