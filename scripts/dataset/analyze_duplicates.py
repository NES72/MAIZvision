from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_utils import (
    CLASS_NAMES,
    SPLITS,
    SPLIT_PRIORITY,
    boxes_signature,
    class_ids_to_text,
    compute_sha256,
    iter_split_images,
    label_path_for,
    parse_label,
    relative_path,
    write_csv,
    write_json,
)


def collect_records(dataset_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split in SPLITS:
        for image in iter_split_images(dataset_root, split):
            label_path = label_path_for(dataset_root, split, image)
            parsed = parse_label(label_path)
            records.append(
                {
                    "split": split,
                    "image_path": image,
                    "relative_path": relative_path(dataset_root, image),
                    "label_relative_path": relative_path(dataset_root, label_path),
                    "sha256": compute_sha256(image),
                    "n_lines": parsed["lines"],
                    "n_bbox_lines": parsed["bbox_lines"],
                    "n_polygon_lines": parsed["polygon_lines"],
                    "n_invalid_lines": parsed["invalid_lines"],
                    "n_boxes": len(parsed["boxes"]),
                    "classes": class_ids_to_text({box[0] for box in parsed["boxes"]}),
                    "signature": boxes_signature(parsed["boxes"]),
                    "missing_label": not parsed["exists"],
                }
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Detecta imagenes duplicadas por SHA-256 y propone exclusiones.")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--manifests-dir", default="dataset/manifests")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    manifests_dir = Path(args.manifests_dir).resolve()
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(dataset_root)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["sha256"]].append(record)

    duplicate_groups = {sha: files for sha, files in groups.items() if len(files) > 1}
    ordered_hashes = sorted(duplicate_groups)
    group_ids = {sha: f"dup_{index:04d}" for index, sha in enumerate(ordered_hashes, start=1)}

    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    label_conflict_groups = 0
    all_no_box_groups = 0
    cross_split_groups = 0
    cross_split_files = 0
    within_split_groups = 0
    within_split_files = 0
    target_split_counts = {split: 0 for split in SPLITS}
    exclusion_split_counts = {split: 0 for split in SPLITS}

    for sha in ordered_hashes:
        files = sorted(
            duplicate_groups[sha],
            key=lambda item: (SPLIT_PRIORITY[item["split"]], item["relative_path"]),
        )
        group_id = group_ids[sha]
        split_names = sorted({item["split"] for item in files}, key=lambda value: SPLIT_PRIORITY[value])
        is_cross_split = len(split_names) > 1
        max_boxes = max(item["n_boxes"] for item in files)
        candidate_splits = {item["split"] for item in files if item["n_boxes"] == max_boxes}
        target_split = min(candidate_splits, key=lambda value: SPLIT_PRIORITY[value])
        if not is_cross_split:
            target_split = split_names[0]

        keep_paths = {item["relative_path"] for item in files if item["split"] == target_split}
        exclude_files = [
            item for item in files if is_cross_split and item["relative_path"] not in keep_paths
        ]
        signatures = {item["signature"] for item in files}
        label_conflict = len(signatures) > 1
        if label_conflict:
            label_conflict_groups += 1
        if max_boxes == 0:
            all_no_box_groups += 1

        if is_cross_split:
            cross_split_groups += 1
            cross_split_files += len(files)
            reason = (
                f"duplicado entre splits; destino={target_split} por maximo de cajas convertidas "
                f"({max_boxes}) y prioridad test>valid>train"
            )
        else:
            within_split_groups += 1
            within_split_files += len(files)
            reason = "duplicado dentro del mismo split; se conserva para no borrar sin aprobacion"
        if label_conflict:
            reason += "; las copias tienen etiquetas distintas"
        if max_boxes == 0:
            reason += "; todas las copias tienen 0 cajas validas y se excluiran por la regla de cajas"

        target_split_counts[target_split] += 1
        for item in files:
            action = "keep" if item["relative_path"] in keep_paths else "exclude"
            rows.append(
                {
                    "group_id": group_id,
                    "sha256": sha,
                    "split": item["split"],
                    "relative_path": item["relative_path"],
                    "label_relative_path": item["label_relative_path"],
                    "n_label_lines": item["n_lines"],
                    "n_bbox_lines": item["n_bbox_lines"],
                    "n_polygon_lines": item["n_polygon_lines"],
                    "n_invalid_lines": item["n_invalid_lines"],
                    "n_boxes_after_conversion": item["n_boxes"],
                    "classes": item["classes"],
                    "missing_label": item["missing_label"],
                    "cross_split": is_cross_split,
                    "group_size": len(files),
                    "target_split": target_split,
                    "proposed_action": action,
                    "label_conflict": label_conflict,
                    "reason": reason,
                }
            )
            if action == "exclude":
                exclusion_split_counts[item["split"]] += 1
                exclusion_rows.append(
                    {
                        "group_id": group_id,
                        "sha256": sha,
                        "split": item["split"],
                        "relative_path": item["relative_path"],
                        "label_relative_path": item["label_relative_path"],
                        "target_split": target_split,
                        "reason": reason,
                    }
                )

        summary_rows.append(
            {
                "group_id": group_id,
                "sha256": sha,
                "group_size": len(files),
                "splits": ";".join(split_names),
                "files": " | ".join(f"{item['split']}:{item['relative_path']}" for item in files),
                "target_split": target_split,
                "keep_files": " | ".join(
                    f"{item['split']}:{item['relative_path']}"
                    for item in files
                    if item["split"] == target_split
                ),
                "exclude_files": " | ".join(
                    f"{item['split']}:{item['relative_path']}" for item in exclude_files
                ),
                "cross_split": is_cross_split,
                "label_variants": len(signatures),
                "label_conflict": label_conflict,
                "max_boxes_after_conversion": max_boxes,
                "reason": reason,
            }
        )

    write_csv(
        manifests_dir / "duplicates.csv",
        [
            "group_id",
            "sha256",
            "split",
            "relative_path",
            "label_relative_path",
            "n_label_lines",
            "n_bbox_lines",
            "n_polygon_lines",
            "n_invalid_lines",
            "n_boxes_after_conversion",
            "classes",
            "missing_label",
            "cross_split",
            "group_size",
            "target_split",
            "proposed_action",
            "label_conflict",
            "reason",
        ],
        rows,
    )
    write_csv(
        manifests_dir / "duplicates_summary.csv",
        [
            "group_id",
            "sha256",
            "group_size",
            "splits",
            "files",
            "target_split",
            "keep_files",
            "exclude_files",
            "cross_split",
            "label_variants",
            "label_conflict",
            "max_boxes_after_conversion",
            "reason",
        ],
        summary_rows,
    )
    write_csv(
        manifests_dir / "exclusion_proposal.csv",
        [
            "group_id",
            "sha256",
            "split",
            "relative_path",
            "label_relative_path",
            "target_split",
            "reason",
        ],
        exclusion_rows,
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": Path(args.dataset_root).as_posix(),
        "total_images": len(records),
        "unique_hashes": len(groups),
        "duplicate_groups": len(duplicate_groups),
        "duplicate_files": sum(len(files) for files in duplicate_groups.values()),
        "cross_split_groups": cross_split_groups,
        "cross_split_files": cross_split_files,
        "within_split_groups": within_split_groups,
        "within_split_files": within_split_files,
        "proposed_exclusions": len(exclusion_rows),
        "label_conflict_groups": label_conflict_groups,
        "all_no_box_groups": all_no_box_groups,
        "missing_labels": sum(1 for record in records if record["missing_label"]),
        "target_split_counts": target_split_counts,
        "exclusion_split_counts": exclusion_split_counts,
        "policy": (
            "Para cada grupo duplicado se elige el split con mayor numero de cajas tras convertir "
            "poligonos; en empate se prefiere test, luego valid, luego train. Se conservan todas "
            "las copias del split destino y se proponen exclusiones solo para copias de otros splits."
        ),
        "notes": (
            "Los duplicados dentro de un mismo split no se excluyen. Las imagenes sin cajas "
            "despues de la conversion se excluiran en la fase de procesamiento."
        ),
        "class_names": list(CLASS_NAMES),
    }
    write_json(manifests_dir / "duplicates_report.json", report)

    print(f"Imagenes analizadas: {len(records)}")
    print(f"Grupos duplicados: {len(duplicate_groups)} ({report['duplicate_files']} archivos)")
    print(f"Grupos entre splits: {cross_split_groups} ({cross_split_files} archivos)")
    print(f"Exclusiones propuestas: {len(exclusion_rows)}")
    print(f"Grupos con etiquetas distintas: {label_conflict_groups}")
    print(f"Grupos sin cajas validas: {all_no_box_groups}")
    print(f"Destinos: {target_split_counts}")
    print(f"Exclusiones por split: {exclusion_split_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
