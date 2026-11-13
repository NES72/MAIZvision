from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_utils import (
    CLASS_NAMES,
    SPLITS,
    compute_sha256,
    iter_split_images,
    label_path_for,
    parse_label,
    write_csv,
    write_json,
)

MANIFEST_FIELDS = [
    "split",
    "image_path",
    "label_path",
    "class_id",
    "class_name",
    "class_status",
    "label_classes",
    "n_boxes",
    "source_family",
    "sha256",
    "duplicate_group_id",
    "duplicate_scope",
    "class_conflict",
    "usable_for_training",
]

DUPLICATE_FIELDS = [
    "group_id",
    "sha256",
    "group_size",
    "splits",
    "cross_split",
    "class_conflict",
    "class_sets",
    "severity",
    "paths",
]


def source_family(source_name: str) -> str:
    name = Path(source_name).name.lower()
    if name.startswith("augmented_"):
        return "augmented"
    if "rs_glsp" in name or "gray_spot" in name or "gray-leaf-spot" in name or "gray_leaf_spot" in name:
        return "named_gray_leaf_spot"
    if "rs_rust" in name or "common_rust" in name or "common-rust" in name:
        return "named_common_rust"
    if "leaf_blight" in name or "leaf-blight" in name:
        return "named_leaf_blight"
    if "msv" in name or "maize_streak" in name or "maize-streak" in name:
        return "named_maize_streak"
    if "healthy" in name:
        return "named_healthy"
    if name.startswith("img_"):
        return "camera_img"
    if re.match(r"^[0-9a-f]{8}-", name) or re.match(r"^\d", name):
        return "numeric_or_uuid_capture"
    return "unknown"


def load_sources(manifest_path: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    if not manifest_path.exists():
        return sources
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = f"{row['split']}/images/{Path(row['processed_image']).name}"
            sources[key] = row["source_relative_path"]
    return sources


def relative_to_repo(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def build_manifest(
    repo_root: Path,
    processed_root: Path,
    sources: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        for image in iter_split_images(processed_root, split):
            key = f"{split}/images/{image.name}"
            source = sources.get(key, image.name)
            label_path = label_path_for(processed_root, split, image)
            parsed = parse_label(label_path)
            classes = sorted({int(box[0]) for box in parsed["boxes"]})
            label_classes = ";".join(str(value) for value in classes)
            if not image.exists():
                class_status = "missing_image"
            elif not label_path.exists():
                class_status = "missing_label"
            elif not classes:
                class_status = "no_class"
            elif len(classes) > 1:
                class_status = "multi_class"
            else:
                class_status = "ok"

            class_id = str(classes[0]) if class_status == "ok" else ""
            class_name = CLASS_NAMES[classes[0]] if class_status == "ok" else ""
            rows.append(
                {
                    "split": split,
                    "image_path": relative_to_repo(image, repo_root),
                    "label_path": relative_to_repo(label_path, repo_root),
                    "class_id": class_id,
                    "class_name": class_name,
                    "class_status": class_status,
                    "label_classes": label_classes,
                    "n_boxes": len(parsed["boxes"]),
                    "source_family": source_family(source),
                    "sha256": compute_sha256(image),
                    "duplicate_group_id": "",
                    "duplicate_scope": "none",
                    "class_conflict": "0",
                    "usable_for_training": "1" if class_status == "ok" else "0",
                }
            )
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["class_id"], row["image_path"]))
    return rows


def mark_duplicates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row)

    groups: list[dict[str, Any]] = []
    duplicate_groups = [(digest, items) for digest, items in by_hash.items() if len(items) > 1]
    duplicate_groups.sort(key=lambda item: item[1][0]["image_path"])

    for index, (digest, items) in enumerate(duplicate_groups, start=1):
        group_id = f"dup_{index:04d}"
        split_set = sorted({row["split"] for row in items}, key=SPLITS.index)
        class_ids: set[int] = set()
        for row in items:
            for value in row["label_classes"].split(";"):
                if value:
                    class_ids.add(int(value))
        class_names = [CLASS_NAMES[value] for value in sorted(class_ids)]
        has_multi_class = any(row["class_status"] == "multi_class" for row in items)
        class_conflict = len(class_ids) > 1 or has_multi_class
        cross_split = len(split_set) > 1
        scope = "cross_split" if cross_split else "within_split"
        severity = "critical" if cross_split or class_conflict else "warning"

        for row in items:
            row["duplicate_group_id"] = group_id
            row["duplicate_scope"] = scope
            if class_conflict:
                row["class_conflict"] = "1"
                row["class_status"] = "duplicate_class_conflict"
                row["class_id"] = ""
                row["class_name"] = ""
                row["usable_for_training"] = "0"

        groups.append(
            {
                "group_id": group_id,
                "sha256": digest,
                "group_size": len(items),
                "splits": ";".join(split_set),
                "cross_split": cross_split,
                "class_conflict": class_conflict,
                "class_sets": ";".join(class_names),
                "severity": severity,
                "paths": ";".join(row["image_path"] for row in items),
            }
        )
    return groups


def distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        classes: dict[str, dict[str, int]] = {}
        for class_id, class_name in enumerate(CLASS_NAMES):
            class_rows = [row for row in split_rows if row["class_id"] == str(class_id)]
            classes[class_name] = {
                "images": len(class_rows),
                "boxes": sum(int(row["n_boxes"]) for row in class_rows),
            }
        result[split] = {
            "images": len(split_rows),
            "boxes": sum(int(row["n_boxes"]) for row in split_rows),
            "classes": classes,
        }
    return result


def source_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in SPLITS:
        by_class: dict[str, dict[str, int]] = {}
        for class_id, class_name in enumerate(CLASS_NAMES):
            counts = Counter(
                row["source_family"]
                for row in rows
                if row["split"] == split and row["class_id"] == str(class_id)
            )
            by_class[class_name] = dict(sorted(counts.items()))
        result[split] = by_class
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construye el manifiesto de clasificación y verifica integridad y duplicados."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--processed-root", default="dataset/processed")
    parser.add_argument("--manifests-dir", default="dataset/manifests")
    parser.add_argument("--processed-manifest", default="dataset/manifests/processed_manifest.csv")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    processed_root = (repo_root / args.processed_root).resolve()
    manifests_dir = (repo_root / args.manifests_dir).resolve()
    processed_manifest = (repo_root / args.processed_manifest).resolve()
    manifests_dir.mkdir(parents=True, exist_ok=True)

    sources = load_sources(processed_manifest)
    rows = build_manifest(repo_root, processed_root, sources)
    duplicate_groups = mark_duplicates(rows)
    stats = distribution(rows)
    source_stats = source_distribution(rows)

    status_counts = Counter(row["class_status"] for row in rows)
    usable_images = sum(1 for row in rows if row["usable_for_training"] == "1")
    duplicate_files = sum(group["group_size"] for group in duplicate_groups)
    within_split_groups = [group for group in duplicate_groups if not group["cross_split"]]
    cross_split_groups = [group for group in duplicate_groups if group["cross_split"]]
    class_conflict_groups = [group for group in duplicate_groups if group["class_conflict"]]

    class_totals = {
        class_name: {
            "images": sum(stats[split]["classes"][class_name]["images"] for split in SPLITS),
            "boxes": sum(stats[split]["classes"][class_name]["boxes"] for split in SPLITS),
        }
        for class_name in CLASS_NAMES
    }

    all_classes_in_all_splits = all(
        stats[split]["classes"][class_name]["images"] > 0
        for split in SPLITS
        for class_name in CLASS_NAMES
    )
    checks = {
        "all_images_present": all(
            Path(repo_root / row["image_path"]).exists() for row in rows
        ),
        "all_labels_present": all(
            Path(repo_root / row["label_path"]).exists() for row in rows
        ),
        "all_images_have_exactly_one_class": status_counts["ok"] == len(rows),
        "all_classes_in_all_splits": all_classes_in_all_splits,
        "no_cross_split_duplicates": not cross_split_groups,
        "no_duplicate_class_conflicts": not class_conflict_groups,
    }
    critical_ok = all(checks.values())

    write_csv(
        manifests_dir / "classification_manifest.csv",
        MANIFEST_FIELDS,
        rows,
    )
    write_csv(
        manifests_dir / "classification_duplicates.csv",
        DUPLICATE_FIELDS,
        duplicate_groups,
    )
    distribution_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        for class_id, class_name in enumerate(CLASS_NAMES):
            values = stats[split]["classes"][class_name]
            distribution_rows.append(
                {
                    "split": split,
                    "class_id": class_id,
                    "class_name": class_name,
                    "images": values["images"],
                    "boxes": values["boxes"],
                }
            )
        distribution_rows.append(
            {
                "split": split,
                "class_id": "",
                "class_name": "TOTAL",
                "images": stats[split]["images"],
                "boxes": stats[split]["boxes"],
            }
        )
    for class_id, class_name in enumerate(CLASS_NAMES):
        values = class_totals[class_name]
        distribution_rows.append(
            {
                "split": "total",
                "class_id": class_id,
                "class_name": class_name,
                "images": values["images"],
                "boxes": values["boxes"],
            }
        )
    write_csv(
        manifests_dir / "classification_class_distribution.csv",
        ["split", "class_id", "class_name", "images", "boxes"],
        distribution_rows,
    )

    problematic_groups = [
        {
            **group,
            "paths": group["paths"].split(";"),
        }
        for group in duplicate_groups
        if group["severity"] == "critical"
    ]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": repo_root.as_posix(),
        "processed_root": processed_root.as_posix(),
        "classification_manifest": "dataset/manifests/classification_manifest.csv",
        "duplicates_csv": "dataset/manifests/classification_duplicates.csv",
        "distribution_csv": "dataset/manifests/classification_class_distribution.csv",
        "source_family_method": (
            "Derivada del nombre del archivo fuente (RS_GLSp, Corn_Common_Rust, etc.). "
            "No demuestra la fuente real; numeric_or_uuid_capture agrupa capturas sin etiqueta de origen."
        ),
        "summary": {
            "images": len(rows),
            "boxes": sum(int(row["n_boxes"]) for row in rows),
            "usable_images": usable_images,
            "class_status": dict(sorted(status_counts.items())),
            "splits": stats,
            "class_totals": class_totals,
            "source_families": source_stats,
        },
        "checks": checks,
        "critical_checks_passed": critical_ok,
        "duplicates": {
            "total_groups": len(duplicate_groups),
            "total_files": duplicate_files,
            "within_split_groups": len(within_split_groups),
            "within_split_files": sum(group["group_size"] for group in within_split_groups),
            "cross_split_groups": len(cross_split_groups),
            "cross_split_files": sum(group["group_size"] for group in cross_split_groups),
            "class_conflict_groups": len(class_conflict_groups),
            "class_conflict_files": sum(group["group_size"] for group in class_conflict_groups),
            "problematic_groups": problematic_groups,
        },
    }
    write_json(manifests_dir / "classification_report.json", report)

    print(f"Imágenes: {len(rows)}")
    print(f"Cajas: {sum(int(row['n_boxes']) for row in rows)}")
    print(f"Usables para entrenamiento: {usable_images}")
    print(f"Estados de clase: {dict(sorted(status_counts.items()))}")
    print(f"Duplicados: {len(duplicate_groups)} grupos / {duplicate_files} archivos")
    print(f"  dentro del mismo split: {len(within_split_groups)} grupos")
    print(f"  entre splits: {len(cross_split_groups)} grupos")
    print(f"  conflicto de clase: {len(class_conflict_groups)} grupos")
    print(f"Checks críticos: {'OK' if critical_ok else 'FALLARON'} {checks}")
    print(f"Manifiesto: {manifests_dir / 'classification_manifest.csv'}")
    print(f"Informe: {manifests_dir / 'classification_report.json'}")
    return 0 if critical_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
