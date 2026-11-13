from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from maizevision import CLASS_NAMES, build_model, build_transforms


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], repo_root: Path, transform: transforms.Compose):
        self.rows = rows
        self.repo_root = repo_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.repo_root / row["image_path"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_id"]), row["image_path"]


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


def load_manifest(
    manifest_path: Path,
    duplicates_path: Path,
    repo_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_csv(manifest_path)
    for row in rows:
        row["class_id"] = int(row["class_id"])
        row["n_boxes"] = int(row["n_boxes"])
    class_names = {}
    for row in rows:
        class_names[row["class_id"]] = row["class_name"]
    expected = dict(enumerate(CLASS_NAMES))
    if class_names != expected:
        raise ValueError(f"Mapeo de clases inesperado: {class_names}")

    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["class_status"] != "ok" or row["usable_for_training"] != "1":
            raise ValueError(f"Fila no usable en el manifiesto: {row['image_path']}")
        if not (repo_root / row["image_path"]).exists():
            raise FileNotFoundError(repo_root / row["image_path"])
        splits[row["split"]].append(row)

    duplicate_rows = read_csv(duplicates_path)
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in duplicate_rows:
        by_group[row["group_id"]].append(row)

    exclusions: list[dict[str, Any]] = []
    excluded_paths: set[str] = set()
    for group_id in sorted(by_group):
        group = sorted(by_group[group_id], key=lambda item: item["paths"])
        train_paths = []
        for item in group:
            for image_path in item["paths"].split(";"):
                if image_path.startswith("dataset/processed/train/"):
                    train_paths.append(image_path)
        if len(train_paths) < 2:
            continue
        keep = sorted(train_paths)[0]
        for image_path in sorted(train_paths)[1:]:
            excluded_paths.add(image_path)
            exclusions.append(
                {
                    "group_id": group_id,
                    "class_name": group[0]["class_sets"],
                    "kept_path": keep,
                    "excluded_path": image_path,
                }
            )
    splits["train"] = [row for row in splits["train"] if row["image_path"] not in excluded_paths]
    return splits, exclusions, duplicate_rows


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    num_classes = len(CLASS_NAMES)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[int(true), int(pred)] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    precisions = []
    recalls = []
    f1s = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        tp = int(matrix[class_id, class_id])
        fp = int(matrix[:, class_id].sum() - tp)
        fn = int(matrix[class_id, :].sum() - tp)
        support = int(matrix[class_id, :].sum())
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
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return {
        "accuracy": float(np.trace(matrix) / max(1, matrix.sum())),
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "count": int(matrix.sum()),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    all_true = []
    all_pred = []
    all_prob = []
    all_paths = []
    with torch.inference_mode():
        for inputs, labels, paths in loader:
            logits = model(inputs)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            losses.append(float(loss.item()))
            all_true.extend(labels.tolist())
            all_pred.extend(preds.tolist())
            all_prob.extend(probs.tolist())
            all_paths.extend(paths)
    y_true = np.asarray(all_true, dtype=np.int64)
    y_pred = np.asarray(all_pred, dtype=np.int64)
    probs = np.asarray(all_prob, dtype=np.float64)
    metrics = metrics_from_predictions(y_true, y_pred)
    metrics["loss"] = float(np.mean(losses)) if losses else math.nan
    records = []
    for path, true, pred, prob in zip(all_paths, y_true, y_pred, probs):
        record = {
            "image_path": path,
            "true_id": int(true),
            "true_class": CLASS_NAMES[int(true)],
            "pred_id": int(pred),
            "pred_class": CLASS_NAMES[int(pred)],
            "confidence": float(prob[pred]),
            "correct": int(true == pred),
        }
        for class_id, class_name in enumerate(CLASS_NAMES):
            record[f"prob_{class_name}"] = float(prob[class_id])
        records.append(record)
    return metrics, records, y_true, y_pred, probs


def plot_history(history: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["valid_loss"] for row in history], label="valid")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["valid_accuracy"] for row in history], label="valid")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[2].plot(epochs, [row["valid_f1_macro"] for row in history], label="valid macro-F1")
    axes[2].set_title("Validation macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(metrics: dict[str, Any], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True",
        xlabel="Predicted",
        title="Test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            color = "white" if value > matrix.max() / 2 else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_examples(
    records: list[dict[str, Any]],
    repo_root: Path,
    output_dir: Path,
    limit: int = 3,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    selected = []
    for correct in (1, 0):
        group = sorted(
            [row for row in records if row["correct"] == correct],
            key=lambda row: row["confidence"],
            reverse=True,
        )
        selected.extend(group[:limit])
    index_rows = []
    for index, row in enumerate(selected, start=1):
        image = Image.open(repo_root / row["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        label = f"T: {row['true_class']} | P: {row['pred_class']} ({row['confidence']:.3f})"
        box = draw.textbbox((0, 0), label, font=font)
        height = box[3] - box[1] + 10
        draw.rectangle([0, 0, image.width, height + 6], fill=(0, 0, 0))
        draw.text((6, 4), label, fill=(255, 255, 255), font=font)
        suffix = "correct" if row["correct"] else "incorrect"
        output_path = output_dir / f"{index:02d}_{suffix}.jpg"
        image.save(output_path, quality=92)
        index_rows.append(
            {
                "file": output_path.name,
                "correct": row["correct"],
                "true_class": row["true_class"],
                "pred_class": row["pred_class"],
                "confidence": row["confidence"],
                "source_image": row["image_path"],
            }
        )
    write_csv(
        output_dir / "index.csv",
        ["file", "correct", "true_class", "pred_class", "confidence", "source_image"],
        index_rows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena MobileNetV3-Small para clasificación.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default="dataset/manifests/classification_manifest.csv")
    parser.add_argument("--duplicates", default="dataset/manifests/classification_duplicates.csv")
    parser.add_argument("--results-dir", default="results/classification")
    parser.add_argument("--models-dir", default="models/classification")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-id", default="")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    manifest_path = repo_root / args.manifest
    duplicates_path = repo_root / args.duplicates
    results_root = repo_root / args.results_dir
    models_root = repo_root / args.models_dir
    run_id = args.run_id or f"mobilenetv3s_224_bs{args.batch_size}_seed{args.seed}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    results_dir = results_root / run_id
    model_dir = models_root / run_id
    if results_dir.exists() or model_dir.exists():
        raise FileExistsError(f"El run ya existe: {run_id}")
    results_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)

    class_names = dict(enumerate(CLASS_NAMES))
    splits, exclusions, duplicate_rows = load_manifest(manifest_path, duplicates_path, repo_root)
    train_rows = splits["train"]
    valid_rows = splits["valid"]
    test_rows = splits["test"]
    if not train_rows or not valid_rows or not test_rows:
        raise ValueError("Una partición está vacía")
    if any(row["class_id"] not in class_names for row in train_rows + valid_rows + test_rows):
        raise ValueError("Clase fuera del mapeo fijo")

    train_counts = Counter(row["class_name"] for row in train_rows)
    valid_counts = Counter(row["class_name"] for row in valid_rows)
    test_counts = Counter(row["class_name"] for row in test_rows)
    if set(train_counts) != set(CLASS_NAMES) or set(valid_counts) != set(CLASS_NAMES) or set(test_counts) != set(CLASS_NAMES):
        raise ValueError("Falta alguna clase en una partición")

    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = ManifestDataset(train_rows, repo_root, train_transform)
    valid_dataset = ManifestDataset(valid_rows, repo_root, eval_transform)
    test_dataset = ManifestDataset(test_rows, repo_root, eval_transform)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    process = psutil.Process()
    available_mb = psutil.virtual_memory().available / (1024 * 1024)
    config = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "mobilenet_v3_small",
        "pretrained": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "class_names": CLASS_NAMES,
        "class_to_idx": {name: index for index, name in enumerate(CLASS_NAMES)},
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_max": args.epochs,
        "early_stopping_patience": args.patience,
        "optimizer": "AdamW",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "workers": 0,
        "device": "cpu",
        "threads": args.threads,
        "train_transform": "RandomResizedCrop(0.80-1.0)+HorizontalFlip+ColorJitter+Normalize(ImageNet)",
        "eval_transform": "Resize(256)+CenterCrop(224)+Normalize(ImageNet)",
        "manifest": args.manifest,
        "duplicates": args.duplicates,
        "duplicate_policy": "Conservar la ruta lexicográficamente menor de cada grupo de train; excluir las demás copias de train. Valid y test intactos.",
        "counts": {
            "train": len(train_rows),
            "valid": len(valid_rows),
            "test": len(test_rows),
        },
        "class_counts": {
            "train": dict(sorted(train_counts.items())),
            "valid": dict(sorted(valid_counts.items())),
            "test": dict(sorted(test_counts.items())),
        },
        "duplicate_groups": len(duplicate_rows),
        "train_exclusions": len(exclusions),
        "available_ram_mb_at_start": round(available_mb, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "numpy": np.__version__,
        "pillow": __import__("PIL").__version__,
        "psutil": psutil.__version__,
        "platform": platform.platform(),
    }
    write_json(results_dir / "run_config.json", config)
    write_csv(
        results_dir / "train_duplicate_exclusions.csv",
        ["group_id", "class_name", "kept_path", "excluded_path"],
        exclusions,
    )

    print(
        f"Train {len(train_rows)} | Valid {len(valid_rows)} | Test {len(test_rows)} | "
        f"excluidas {len(exclusions)} copias de train | batch {args.batch_size} | RAM libre {available_mb:.0f} MB"
    )
    print(f"Run: {run_id}")

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_losses = []
        train_correct = 0
        train_total = 0
        for batch_index, (inputs, labels, _) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_total += int(labels.numel())
            if batch_index % 100 == 0:
                print(
                    f"  epoch {epoch} batch {batch_index}/{len(train_loader)} "
                    f"loss {np.mean(train_losses[-100:]):.4f}",
                    flush=True,
                )
        valid_metrics, _, _, _, _ = evaluate(model, valid_loader, criterion)
        train_loss = float(np.mean(train_losses))
        train_accuracy = train_correct / max(1, train_total)
        epoch_seconds = time.perf_counter() - epoch_start
        rss_mb = process.memory_info().rss / (1024 * 1024)
        available_now_mb = psutil.virtual_memory().available / (1024 * 1024)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_precision_macro": valid_metrics["precision_macro"],
            "valid_recall_macro": valid_metrics["recall_macro"],
            "valid_f1_macro": valid_metrics["f1_macro"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": round(epoch_seconds, 3),
            "process_rss_mb": round(rss_mb, 1),
            "available_ram_mb": round(available_now_mb, 1),
        }
        history.append(record)
        print(
            f"epoch {epoch}/{args.epochs} train_loss {train_loss:.4f} train_acc {train_accuracy:.4f} "
            f"valid_loss {valid_metrics['loss']:.4f} valid_acc {valid_metrics['accuracy']:.4f} "
            f"valid_f1 {valid_metrics['f1_macro']:.4f} time {epoch_seconds:.1f}s",
            flush=True,
        )

        if valid_metrics["f1_macro"] > best_f1:
            best_f1 = valid_metrics["f1_macro"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": best_state,
                    "class_names": CLASS_NAMES,
                    "image_size": args.image_size,
                    "run_id": run_id,
                    "best_epoch": best_epoch,
                    "best_valid_metrics": valid_metrics,
                    "config": config,
                },
                model_dir / "best.pt",
            )
            write_json(results_dir / "valid_best_metrics.json", valid_metrics)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping en época {epoch}; mejor época {best_epoch}.")
                break

    if best_state is None:
        raise RuntimeError("No se guardó ningún modelo")
    total_train_seconds = time.perf_counter() - start_time
    write_csv(
        results_dir / "history.csv",
        list(history[0].keys()),
        history,
    )
    write_json(results_dir / "history.json", history)
    plot_history(history, results_dir / "training_curves.png")

    checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    test_start = time.perf_counter()
    test_metrics, test_records, _, _, _ = evaluate(model, test_loader, criterion)
    test_seconds = time.perf_counter() - test_start
    test_metrics["seconds"] = round(test_seconds, 3)
    test_metrics["ms_per_image"] = round(1000 * test_seconds / max(1, len(test_rows)), 3)
    test_metrics["images_per_second"] = round(len(test_rows) / test_seconds, 3)
    write_json(results_dir / "test_metrics.json", test_metrics)
    write_csv(
        results_dir / "test_predictions.csv",
        list(test_records[0].keys()) if test_records else ["image_path"],
        test_records,
    )
    per_class_rows = []
    for class_name, values in test_metrics["per_class"].items():
        per_class_rows.append({"class_name": class_name, **values})
    write_csv(
        results_dir / "test_per_class_metrics.csv",
        ["class_name", "precision", "recall", "f1", "support", "tp", "fp", "fn"],
        per_class_rows,
    )
    write_csv(
        results_dir / "test_confusion_matrix.csv",
        ["true_class"] + CLASS_NAMES,
        [
            {"true_class": class_name, **{pred: int(test_metrics["confusion_matrix"][index][j]) for j, pred in enumerate(CLASS_NAMES)}}
            for index, class_name in enumerate(CLASS_NAMES)
        ],
    )
    plot_confusion_matrix(test_metrics, results_dir / "test_confusion_matrix.png")
    save_examples(test_records, repo_root, results_dir / "inference_examples")

    metadata = {
        **config,
        "best_epoch": best_epoch,
        "best_valid_metrics": checkpoint["best_valid_metrics"],
        "total_train_seconds": round(total_train_seconds, 3),
        "total_train_minutes": round(total_train_seconds / 60, 3),
        "epochs_completed": len(history),
        "test_metrics": test_metrics,
        "best_model": str((model_dir / "best.pt").relative_to(repo_root).as_posix()),
        "results_dir": str(results_dir.relative_to(repo_root).as_posix()),
    }
    write_json(model_dir / "metadata.json", metadata)
    write_json(results_dir / "run_metadata.json", metadata)

    print(f"Mejor época: {best_epoch} | valid_f1 {best_f1:.4f}")
    print(
        f"Test accuracy {test_metrics['accuracy']:.4f} | precision {test_metrics['precision_macro']:.4f} | "
        f"recall {test_metrics['recall_macro']:.4f} | f1 {test_metrics['f1_macro']:.4f}"
    )
    print(f"Tiempo total entrenamiento: {total_train_seconds / 60:.1f} min")
    print(f"Modelo: {model_dir / 'best.pt'}")
    print(f"Resultados: {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
