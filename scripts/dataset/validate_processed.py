from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from dataset_utils import (
    CLASS_NAMES,
    SPLITS,
    build_stats,
    compute_sha256,
    directory_size,
    iter_split_images,
    label_path_for,
    parse_label,
    relative_path,
    write_csv,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Valida dataset/processed y compara con el original.")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--processed-root", default="dataset/processed")
    parser.add_argument("--manifests-dir", default="dataset/manifests")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    processed_root = Path(args.processed_root).resolve()
    manifests_dir = Path(args.manifests_dir).resolve()
    manifests_dir.mkdir(parents=True, exist_ok=True)

    violations: list[dict[str, Any]] = []
    correspondence_ok = True
    all_have_boxes = True
    classes_ok = True
    coordinates_ok = True
    polygon_lines_total = 0
    invalid_lines_total = 0
    within_split_groups = 0
    within_split_files = 0
    cross_split_groups = 0
    cross_split_files = 0

    for split in SPLITS:
        images = iter_split_images(processed_root, split)
        labels_dir = processed_root / split / "labels"
        label_paths = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []
        image_stems = {image.stem for image in images}
        label_stems = {label.stem for label in label_paths}
        for missing in sorted(image_stems - label_stems):
            correspondence_ok = False
            violations.append(
                {"split": split, "type": "missing_label", "path": f"{split}/images/{missing}"}
            )
        for orphan in sorted(label_stems - image_stems):
            correspondence_ok = False
            violations.append(
                {"split": split, "type": "orphan_label", "path": f"{split}/labels/{orphan}.txt"}
            )
        for image in images:
            parsed = parse_label(label_path_for(processed_root, split, image))
            polygon_lines_total += parsed["polygon_lines"]
            invalid_lines_total += parsed["invalid_lines"]
            if not parsed["boxes"]:
                all_have_boxes = False
                violations.append(
                    {
                        "split": split,
                        "type": "image_without_boxes",
                        "path": relative_path(processed_root, image),
                    }
                )
            for box in parsed["boxes"]:
                if box[0] < 0 or box[0] >= len(CLASS_NAMES):
                    classes_ok = False
                    violations.append(
                        {
                            "split": split,
                            "type": "invalid_class",
                            "path": relative_path(processed_root, image),
                            "detail": str(box[0]),
                        }
                    )
            if parsed["invalid_lines"]:
                coordinates_ok = False
                for line_number, reason, preview in parsed["invalid_details"]:
                    violations.append(
                        {
                            "split": split,
                            "type": "invalid_label_line",
                            "path": relative_path(processed_root, label_path_for(processed_root, split, image)),
                            "detail": f"line {line_number}: {reason}",
                            "preview": preview,
                        }
                    )

    hashes: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for split in SPLITS:
        for image in iter_split_images(processed_root, split):
            hashes[compute_sha256(image)].append((split, image))
    for sha, items in hashes.items():
        if len(items) < 2:
            continue
        split_names = {split for split, _image in items}
        if len(split_names) > 1:
            cross_split_groups += 1
            cross_split_files += len(items)
            violations.append(
                {
                    "type": "cross_split_duplicate",
                    "sha256": sha,
                    "files": [relative_path(processed_root, image) for _split, image in items],
                }
            )
        else:
            within_split_groups += 1
            within_split_files += len(items)

    data_yaml_path = processed_root / "data.yaml"
    data_yaml_exists = data_yaml_path.exists()
    data_yaml_paths_exist = False
    if data_yaml_exists:
        data_yaml = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        data_yaml_paths_exist = all(
            (processed_root / data_yaml[key]).exists() for key in ("train", "val", "test")
        )
        if not data_yaml_paths_exist:
            violations.append({"type": "data_yaml_missing_path", "path": str(data_yaml_path)})

    original_stats = build_stats(dataset_root)
    processed_stats = build_stats(processed_root)

    comparison_rows: list[dict[str, Any]] = []
    metrics = [
        "images",
        "labels",
        "label_lines",
        "bbox_lines",
        "polygon_lines",
        "invalid_lines",
        "boxes_after_conversion",
        "missing_labels",
        "images_without_boxes",
    ]
    for split in (*SPLITS, "totals"):
        original = original_stats["totals"] if split == "totals" else original_stats["splits"][split]
        processed = processed_stats["totals"] if split == "totals" else processed_stats["splits"][split]
        for metric in metrics:
            comparison_rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "original": original[metric],
                    "processed": processed[metric],
                    "difference": processed[metric] - original[metric],
                }
            )
    write_csv(
        manifests_dir / "stats_comparison.csv",
        ["split", "metric", "original", "processed", "difference"],
        comparison_rows,
    )

    class_rows: list[dict[str, Any]] = []
    for split in (*SPLITS, "totals"):
        original = original_stats["totals"] if split == "totals" else original_stats["splits"][split]
        processed = processed_stats["totals"] if split == "totals" else processed_stats["splits"][split]
        for class_id, class_name in enumerate(CLASS_NAMES):
            original_class = original["classes"][class_id]
            processed_class = processed["classes"][class_id]
            class_rows.append(
                {
                    "split": split,
                    "class_id": class_id,
                    "class_name": class_name,
                    "original_boxes": original_class["boxes"],
                    "processed_boxes": processed_class["boxes"],
                    "box_difference": processed_class["boxes"] - original_class["boxes"],
                    "original_images": original_class["images"],
                    "processed_images": processed_class["images"],
                    "image_difference": processed_class["images"] - original_class["images"],
                }
            )
    write_csv(
        manifests_dir / "class_comparison.csv",
        [
            "split",
            "class_id",
            "class_name",
            "original_boxes",
            "processed_boxes",
            "box_difference",
            "original_images",
            "processed_images",
            "image_difference",
        ],
        class_rows,
    )

    checks = {
        "image_label_correspondence": correspondence_ok,
        "all_processed_images_have_boxes": all_have_boxes,
        "zero_polygon_lines": polygon_lines_total == 0,
        "coordinates_valid": coordinates_ok and invalid_lines_total == 0,
        "classes_between_0_and_4": classes_ok,
        "no_cross_split_duplicates": cross_split_groups == 0,
        "data_yaml_exists": data_yaml_exists,
        "data_yaml_paths_exist": data_yaml_paths_exist,
    }
    report = {
        "dataset_root": Path(args.dataset_root).as_posix(),
        "processed_root": Path(args.processed_root).as_posix(),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "violations": violations,
        "cross_split_duplicate_groups": cross_split_groups,
        "cross_split_duplicate_files": cross_split_files,
        "within_split_duplicate_groups": within_split_groups,
        "within_split_duplicate_files": within_split_files,
        "polygon_lines_remaining": polygon_lines_total,
        "invalid_lines_remaining": invalid_lines_total,
        "processed_size_bytes": directory_size(processed_root),
        "original_stats": original_stats,
        "processed_stats": processed_stats,
    }
    write_json(manifests_dir / "validation_report.json", report)

    print("Validacion de dataset/processed")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"Duplicados entre splits: {cross_split_groups} grupos / {cross_split_files} archivos")
    print(f"Duplicados dentro del mismo split: {within_split_groups} grupos / {within_split_files} archivos")
    print(f"Imagenes procesadas: {processed_stats['totals']['images']}")
    print(f"Cajas procesadas: {processed_stats['totals']['boxes_after_conversion']}")
    print(f"Tamano procesado: {directory_size(processed_root) / (1024 * 1024):.2f} MiB")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
