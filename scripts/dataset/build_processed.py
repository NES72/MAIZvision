from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_utils import (
    CLASS_NAMES,
    SPLITS,
    class_ids_to_text,
    directory_size,
    format_box_line,
    iter_split_images,
    label_path_for,
    parse_label,
    relative_path,
    write_csv,
    write_json,
)


def load_actions(duplicates_csv: Path) -> dict[str, str]:
    actions: dict[str, str] = {}
    if not duplicates_csv.exists():
        return actions
    with duplicates_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            actions[row["relative_path"]] = row["proposed_action"]
    return actions


def build_data_yaml() -> str:
    lines = [
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "nc: 5",
        "names:",
    ]
    lines.extend(f"  - {name}" for name in CLASS_NAMES)
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye dataset/processed a partir del dataset original.")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--processed-root", default="dataset/processed")
    parser.add_argument("--manifests-dir", default="dataset/manifests")
    parser.add_argument("--duplicates-csv", default="dataset/manifests/duplicates.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    processed_root = Path(args.processed_root).resolve()
    manifests_dir = Path(args.manifests_dir).resolve()
    duplicates_csv = Path(args.duplicates_csv).resolve()

    if processed_root.exists():
        if not args.force:
            raise SystemExit(
                f"{processed_root} ya existe. Usa --force para regenerarlo (solo se borra esa copia procesada)."
            )
        shutil.rmtree(processed_root)

    manifests_dir.mkdir(parents=True, exist_ok=True)
    actions = load_actions(duplicates_csv)

    processed_manifest: list[dict[str, Any]] = []
    excluded_no_boxes: list[dict[str, Any]] = []
    invalid_lines: list[dict[str, Any]] = []
    stats: dict[str, dict[str, dict[str, int]]] = {
        split: {class_id: {"images": 0, "boxes": 0} for class_id in range(len(CLASS_NAMES))}
        for split in SPLITS
    }
    dedup_excluded = 0
    missing_labels = 0

    for split in SPLITS:
        (processed_root / split / "images").mkdir(parents=True, exist_ok=True)
        (processed_root / split / "labels").mkdir(parents=True, exist_ok=True)

        for image in iter_split_images(dataset_root, split):
            rel_image = relative_path(dataset_root, image)
            action = actions.get(rel_image, "keep")
            if action == "exclude":
                dedup_excluded += 1
                continue

            label_path = label_path_for(dataset_root, split, image)
            parsed = parse_label(label_path)

            if not parsed["exists"]:
                missing_labels += 1
                excluded_no_boxes.append(
                    {
                        "split": split,
                        "relative_path": rel_image,
                        "label_relative_path": relative_path(dataset_root, label_path),
                        "reason": "missing_label",
                        "n_bbox_lines": 0,
                        "n_polygon_lines": 0,
                        "n_invalid_lines": 0,
                    }
                )
                continue

            for line_number, reason, preview in parsed["invalid_details"]:
                invalid_lines.append(
                    {
                        "split": split,
                        "label_relative_path": relative_path(dataset_root, label_path),
                        "line_number": line_number,
                        "reason": reason,
                        "line_preview": preview,
                    }
                )

            if not parsed["boxes"]:
                excluded_no_boxes.append(
                    {
                        "split": split,
                        "relative_path": rel_image,
                        "label_relative_path": relative_path(dataset_root, label_path),
                        "reason": "no_valid_boxes_after_conversion",
                        "n_bbox_lines": parsed["bbox_lines"],
                        "n_polygon_lines": parsed["polygon_lines"],
                        "n_invalid_lines": parsed["invalid_lines"],
                    }
                )
                continue

            destination_image = processed_root / split / "images" / image.name
            destination_label = processed_root / split / "labels" / f"{image.stem}.txt"
            shutil.copy2(image, destination_image)

            label_text = "\n".join(format_box_line(box) for box in parsed["boxes"]) + "\n"
            with destination_label.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(label_text)

            classes = sorted({box[0] for box in parsed["boxes"]})
            for class_id in classes:
                stats[split][class_id]["images"] += 1
            for box in parsed["boxes"]:
                stats[split][box[0]]["boxes"] += 1

            processed_manifest.append(
                {
                    "split": split,
                    "source_relative_path": rel_image,
                    "processed_image": relative_path(processed_root, destination_image),
                    "processed_label": relative_path(processed_root, destination_label),
                    "n_boxes": len(parsed["boxes"]),
                    "classes": class_ids_to_text(set(classes)),
                    "dedup_action": action,
                    "notes": "polygons_converted" if parsed["polygon_lines"] else "",
                }
            )

    data_yaml_path = processed_root / "data.yaml"
    data_yaml_path.write_text(build_data_yaml(), encoding="utf-8", newline="\n")

    write_csv(
        manifests_dir / "processed_manifest.csv",
        [
            "split",
            "source_relative_path",
            "processed_image",
            "processed_label",
            "n_boxes",
            "classes",
            "dedup_action",
            "notes",
        ],
        processed_manifest,
    )
    write_csv(
        manifests_dir / "excluded_no_boxes.csv",
        [
            "split",
            "relative_path",
            "label_relative_path",
            "reason",
            "n_bbox_lines",
            "n_polygon_lines",
            "n_invalid_lines",
        ],
        excluded_no_boxes,
    )
    write_csv(
        manifests_dir / "invalid_lines.csv",
        [
            "split",
            "label_relative_path",
            "line_number",
            "reason",
            "line_preview",
        ],
        invalid_lines,
    )

    stats_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        for class_id, values in stats[split].items():
            stats_rows.append(
                {
                    "split": split,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "images_with_class": values["images"],
                    "boxes": values["boxes"],
                }
            )
    totals = {
        "images_with_class": {class_id: 0 for class_id in range(len(CLASS_NAMES))},
        "boxes": {class_id: 0 for class_id in range(len(CLASS_NAMES))},
    }
    for split in SPLITS:
        for class_id in range(len(CLASS_NAMES)):
            totals["images_with_class"][class_id] += stats[split][class_id]["images"]
            totals["boxes"][class_id] += stats[split][class_id]["boxes"]
    for class_id in range(len(CLASS_NAMES)):
        stats_rows.append(
            {
                "split": "total",
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "images_with_class": totals["images_with_class"][class_id],
                "boxes": totals["boxes"][class_id],
            }
        )
    write_csv(
        manifests_dir / "processed_stats.csv",
        ["split", "class_id", "class_name", "images_with_class", "boxes"],
        stats_rows,
    )

    original_size_bytes = sum(directory_size(dataset_root / split) for split in SPLITS)
    processed_size_bytes = directory_size(processed_root)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": Path(args.dataset_root).as_posix(),
        "processed_root": Path(args.processed_root).as_posix(),
        "duplicates_csv": Path(args.duplicates_csv).as_posix(),
        "processed_images": len(processed_manifest),
        "processed_labels": len(processed_manifest),
        "processed_boxes": sum(row["n_boxes"] for row in processed_manifest),
        "dedup_excluded": dedup_excluded,
        "no_box_excluded": len(excluded_no_boxes),
        "missing_labels": missing_labels,
        "invalid_lines": len(invalid_lines),
        "polygon_files_converted": sum(1 for row in processed_manifest if row["notes"]),
        "splits": {
            split: {
                "images": sum(1 for row in processed_manifest if row["split"] == split),
                "boxes": sum(row["n_boxes"] for row in processed_manifest if row["split"] == split),
            }
            for split in SPLITS
        },
        "classes": {
            CLASS_NAMES[class_id]: {
                "images_with_class": totals["images_with_class"][class_id],
                "boxes": totals["boxes"][class_id],
            }
            for class_id in range(len(CLASS_NAMES))
        },
        "original_size_bytes": original_size_bytes,
        "processed_size_bytes": processed_size_bytes,
        "data_yaml": f"{Path(args.processed_root).as_posix()}/data.yaml",
    }
    write_json(manifests_dir / "processing_report.json", report)

    print(f"Imagenes procesadas: {report['processed_images']}")
    print(f"Cajas procesadas: {report['processed_boxes']}")
    print(f"Excluidas por duplicado entre splits: {dedup_excluded}")
    print(f"Excluidas por falta de cajas: {len(excluded_no_boxes)}")
    print(f"Lineas invalidas: {len(invalid_lines)}")
    print(f"Splits: {report['splits']}")
    print(f"Tamano original: {original_size_bytes / (1024 * 1024):.2f} MiB")
    print(f"Tamano procesado: {processed_size_bytes / (1024 * 1024):.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
