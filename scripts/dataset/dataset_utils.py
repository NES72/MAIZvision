from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}
CLASS_NAMES = (
    "Common rust",
    "Gray leaf spot",
    "Healthy",
    "Leaf blight",
    "Maize streak virus",
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EPSILON = 1e-9


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_path_for(dataset_root: Path, split: str, image_path: Path) -> Path:
    return dataset_root / split / "labels" / f"{image_path.stem}.txt"


def relative_path(dataset_root: Path, path: Path) -> str:
    return path.relative_to(dataset_root).as_posix()


def iter_split_images(dataset_root: Path, split: str) -> list[Path]:
    images_dir = dataset_root / split / "images"
    if not images_dir.is_dir():
        return []
    return sorted(
        (p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name,
    )


def _parse_class(token: str) -> int | None:
    try:
        value = int(token)
    except ValueError:
        return None
    if value < 0 or value >= len(CLASS_NAMES):
        return None
    return value


def _parse_coord(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    if value < -EPSILON or value > 1.0 + EPSILON:
        return None
    return min(1.0, max(0.0, value))


def parse_label(label_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": label_path.exists(),
        "lines": 0,
        "bbox_lines": 0,
        "polygon_lines": 0,
        "invalid_lines": 0,
        "boxes": [],
        "invalid_details": [],
    }
    if not result["exists"]:
        return result

    text = label_path.read_text(encoding="utf-8-sig", errors="replace")
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        result["lines"] += 1
        tokens = line.split()
        class_id = _parse_class(tokens[0])
        if class_id is None:
            result["invalid_lines"] += 1
            result["invalid_details"].append((line_number, "invalid_class", line[:200]))
            continue

        if len(tokens) == 5:
            coords = [_parse_coord(token) for token in tokens[1:]]
            if any(value is None for value in coords):
                result["invalid_lines"] += 1
                result["invalid_details"].append((line_number, "invalid_coordinate", line[:200]))
                continue
            x_center, y_center, width, height = coords
            if width <= 0 or height <= 0:
                result["invalid_lines"] += 1
                result["invalid_details"].append((line_number, "non_positive_size", line[:200]))
                continue
            result["bbox_lines"] += 1
            result["boxes"].append((class_id, x_center, y_center, width, height))
            continue

        if len(tokens) >= 7 and (len(tokens) - 1) % 2 == 0:
            coords = [_parse_coord(token) for token in tokens[1:]]
            if any(value is None for value in coords):
                result["invalid_lines"] += 1
                result["invalid_details"].append((line_number, "invalid_polygon_coordinate", line[:200]))
                continue
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            width = x_max - x_min
            height = y_max - y_min
            if width <= 0 or height <= 0:
                result["invalid_lines"] += 1
                result["invalid_details"].append((line_number, "degenerate_polygon", line[:200]))
                continue
            result["polygon_lines"] += 1
            result["boxes"].append(
                (class_id, (x_min + x_max) / 2.0, (y_min + y_max) / 2.0, width, height)
            )
            continue

        result["invalid_lines"] += 1
        result["invalid_details"].append((line_number, "invalid_token_count", line[:200]))

    return result


def boxes_signature(boxes: list[tuple[int, float, float, float, float]]) -> tuple:
    return tuple(
        (
            int(class_id),
            round(float(x_center), 6),
            round(float(y_center), 6),
            round(float(width), 6),
            round(float(height), 6),
        )
        for class_id, x_center, y_center, width, height in boxes
    )


def format_box_line(box: tuple[int, float, float, float, float]) -> str:
    class_id, x_center, y_center, width, height = box
    return (
        f"{int(class_id)} {float(x_center):.6f} {float(y_center):.6f} "
        f"{float(width):.6f} {float(height):.6f}"
    )


def class_ids_to_text(class_ids: set[int]) -> str:
    return ";".join(str(value) for value in sorted(class_ids))


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_stats(dataset_root: Path) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "splits": {},
        "totals": {
            "images": 0,
            "labels": 0,
            "label_lines": 0,
            "bbox_lines": 0,
            "polygon_lines": 0,
            "invalid_lines": 0,
            "boxes_after_conversion": 0,
            "missing_labels": 0,
            "images_without_boxes": 0,
            "classes": {class_id: {"images": 0, "boxes": 0} for class_id in range(len(CLASS_NAMES))},
        },
    }
    for split in SPLITS:
        split_info: dict[str, Any] = {
            "images": 0,
            "labels": 0,
            "label_lines": 0,
            "bbox_lines": 0,
            "polygon_lines": 0,
            "invalid_lines": 0,
            "boxes_after_conversion": 0,
            "missing_labels": 0,
            "images_without_boxes": 0,
            "classes": {class_id: {"images": 0, "boxes": 0} for class_id in range(len(CLASS_NAMES))},
        }
        for image in iter_split_images(dataset_root, split):
            split_info["images"] += 1
            label_path = label_path_for(dataset_root, split, image)
            parsed = parse_label(label_path)
            if parsed["exists"]:
                split_info["labels"] += 1
            else:
                split_info["missing_labels"] += 1
            split_info["label_lines"] += parsed["lines"]
            split_info["bbox_lines"] += parsed["bbox_lines"]
            split_info["polygon_lines"] += parsed["polygon_lines"]
            split_info["invalid_lines"] += parsed["invalid_lines"]
            split_info["boxes_after_conversion"] += len(parsed["boxes"])
            if not parsed["boxes"]:
                split_info["images_without_boxes"] += 1
            for class_id, _x, _y, _w, _h in parsed["boxes"]:
                split_info["classes"][class_id]["boxes"] += 1
            for class_id in {box[0] for box in parsed["boxes"]}:
                split_info["classes"][class_id]["images"] += 1

        stats["splits"][split] = split_info
        for key, value in split_info.items():
            if key == "classes":
                for class_id, class_values in value.items():
                    stats["totals"]["classes"][class_id]["images"] += class_values["images"]
                    stats["totals"]["classes"][class_id]["boxes"] += class_values["boxes"]
            else:
                stats["totals"][key] += value
    return stats
