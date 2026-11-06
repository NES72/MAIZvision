from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from dataset_utils import (
    boxes_signature,
    parse_label,
    write_csv,
    write_json,
)


def sorted_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = parse_label(label_path)["boxes"]
    return sorted(
        ((int(c), float(x), float(y), float(w), float(h)) for c, x, y, w, h in boxes),
        key=lambda item: (item[0], item[1], item[2], item[3], item[4]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Resume diferencias de etiquetas dentro de grupos duplicados.")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--duplicates-csv", default="dataset/manifests/duplicates.csv")
    parser.add_argument("--output-dir", default="dataset/manifests")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    duplicates_csv = Path(args.duplicates_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with duplicates_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["group_id"]].append(row)

    rows: list[dict[str, Any]] = []
    count_mismatch_groups = 0
    class_mismatch_groups = 0
    large_diff_groups = 0
    no_comparable_groups = 0
    conflict_groups = 0

    for group_id in sorted(groups):
        files = groups[group_id]
        labels = [(row, sorted_boxes(dataset_root / row["label_relative_path"])) for row in files]
        signatures = {boxes_signature(boxes) for _row, boxes in labels}
        if len(signatures) > 1:
            conflict_groups += 1

        box_counts = sorted({len(boxes) for _row, boxes in labels})
        class_sets = sorted({tuple(sorted({box[0] for box in boxes})) for _row, boxes in labels})
        has_count_mismatch = len(box_counts) > 1
        has_class_mismatch = len(class_sets) > 1
        if has_count_mismatch:
            count_mismatch_groups += 1
        if has_class_mismatch:
            class_mismatch_groups += 1

        pair_max_diffs: list[float] = []
        pair_mean_diffs: list[float] = []
        comparable_pairs = 0
        count_mismatch_pairs = 0
        class_mismatch_pairs = 0
        for (row_a, boxes_a), (row_b, boxes_b) in combinations(labels, 2):
            if len(boxes_a) != len(boxes_b):
                count_mismatch_pairs += 1
                continue
            classes_a = tuple(sorted({box[0] for box in boxes_a}))
            classes_b = tuple(sorted({box[0] for box in boxes_b}))
            if classes_a != classes_b:
                class_mismatch_pairs += 1
                continue
            comparable_pairs += 1
            diffs = [
                abs(value_a - value_b)
                for box_a, box_b in zip(boxes_a, boxes_b)
                for value_a, value_b in zip(box_a[1:], box_b[1:])
            ]
            if diffs:
                pair_max_diffs.append(max(diffs))
                pair_mean_diffs.append(sum(diffs) / len(diffs))

        max_diff = max(pair_max_diffs) if pair_max_diffs else None
        mean_diff = sum(pair_mean_diffs) / len(pair_mean_diffs) if pair_mean_diffs else None
        large_diff = max_diff is not None and max_diff > 0.05
        if large_diff:
            large_diff_groups += 1
        if max_diff is None:
            no_comparable_groups += 1

        rows.append(
            {
                "group_id": group_id,
                "sha256": files[0]["sha256"],
                "group_size": len(files),
                "splits": ";".join(sorted({row["split"] for row in files})),
                "target_split": files[0]["target_split"],
                "cross_split": files[0]["cross_split"],
                "label_variants": len(signatures),
                "box_counts": ";".join(str(value) for value in box_counts),
                "class_sets": " | ".join(
                    ";".join(str(value) for value in classes) for classes in class_sets
                ),
                "comparable_pairs": comparable_pairs,
                "count_mismatch_pairs": count_mismatch_pairs,
                "class_mismatch_pairs": class_mismatch_pairs,
                "max_coordinate_difference": "" if max_diff is None else f"{max_diff:.6f}",
                "mean_coordinate_difference": "" if mean_diff is None else f"{mean_diff:.6f}",
                "large_difference_gt_0_05": large_diff,
                "files": " | ".join(
                    f"{row['split']}:{row['relative_path']}" for row in files
                ),
            }
        )

    write_csv(
        output_dir / "label_conflicts.csv",
        [
            "group_id",
            "sha256",
            "group_size",
            "splits",
            "target_split",
            "cross_split",
            "label_variants",
            "box_counts",
            "class_sets",
            "comparable_pairs",
            "count_mismatch_pairs",
            "class_mismatch_pairs",
            "max_coordinate_difference",
            "mean_coordinate_difference",
            "large_difference_gt_0_05",
            "files",
        ],
        rows,
    )

    report = {
        "total_duplicate_groups": len(groups),
        "groups_with_label_conflict": conflict_groups,
        "groups_with_count_mismatch": count_mismatch_groups,
        "groups_with_class_mismatch": class_mismatch_groups,
        "groups_with_large_coordinate_difference_gt_0_05": large_diff_groups,
        "groups_without_comparable_pairs": no_comparable_groups,
        "notes": (
            "Un grupo tiene conflicto si las etiquetas no son identicas tras redondear a 6 decimales. "
            "La diferencia de coordenadas solo se calcula para pares con el mismo numero de cajas y "
            "el mismo conjunto de clases."
        ),
    }
    write_json(output_dir / "label_conflicts_report.json", report)

    print(f"Grupos duplicados: {len(groups)}")
    print(f"Grupos con conflicto de etiquetas: {conflict_groups}")
    print(f"Grupos con distinto numero de cajas: {count_mismatch_groups}")
    print(f"Grupos con distinto conjunto de clases: {class_mismatch_groups}")
    print(f"Grupos con diferencia de coordenadas > 0.05: {large_diff_groups}")
    print(f"Grupos sin pares comparables: {no_comparable_groups}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
