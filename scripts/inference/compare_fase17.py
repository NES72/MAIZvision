import argparse
import csv
import json
import os

CLASS_NAMES = [
    "Common rust",
    "Gray leaf spot",
    "Healthy",
    "Leaf blight",
    "Maize streak virus",
]
NUM_CLASSES = len(CLASS_NAMES)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def macro_f1(truths, predictions):
    matrix = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    for truth, prediction in zip(truths, predictions):
        matrix[truth][prediction] += 1
    scores = []
    for label in range(NUM_CLASSES):
        true_positive = matrix[label][label]
        false_positive = sum(matrix[row][label] for row in range(NUM_CLASSES)) - true_positive
        false_negative = sum(matrix[label]) - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        scores.append(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores), matrix


def probability_difference(current, reference):
    differences = []
    for class_name in CLASS_NAMES:
        key = f"prob_{class_name}"
        if key in current and key in reference:
            differences.append(abs(float(current[key]) - float(reference[key])))
    return max(differences) if differences else 0.0


def summarize_differences(current_rows, reference_by_path, class_key):
    confidence = []
    probability = []
    matches = 0
    for row in current_rows:
        reference = reference_by_path[row["image_path"]]
        confidence.append(abs(float(row["confidence"]) - float(reference["confidence"])))
        probability.append(probability_difference(row, reference))
        matches += int(int(row["class_id"]) == int(reference[class_key]))
    return {
        "matches": matches,
        "mismatches": len(current_rows) - matches,
        "mean_confidence_difference": sum(confidence) / len(confidence),
        "max_confidence_difference": max(confidence),
        "mean_max_probability_difference": sum(probability) / len(probability),
        "max_probability_difference": max(probability),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--phase15", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    current_rows = read_csv(args.predictions)
    phase15_rows = read_csv(args.phase15)
    reference_rows = read_csv(os.path.join(args.reference_dir, "comparison.csv"))
    onnx_rows = read_csv(os.path.join(args.reference_dir, "predictions_onnx.csv"))
    torch_rows = read_csv(os.path.join(args.reference_dir, "predictions_torch.csv"))

    current_by_path = {row["image_path"]: row for row in current_rows}
    phase15_by_path = {row["image_path"]: row for row in phase15_rows}
    onnx_by_path = {row["image_path"]: row for row in onnx_rows}
    torch_by_path = {row["image_path"]: row for row in torch_rows}

    expected_order = [row["image_path"] for row in reference_rows]
    actual_order = [row["image_path"] for row in current_rows]
    duplicate_count = len(actual_order) - len(set(actual_order))
    missing_paths = [path for path in expected_order if path not in current_by_path]
    if missing_paths:
        raise SystemExit(f"Faltan {len(missing_paths)} imagenes en las predicciones")

    comparison = []
    errors = []
    truths = []
    predictions = []
    match_counts = {"phase15": 0, "onnx": 0, "torch": 0, "fase10": 0}
    confidence_phase15 = []
    probability_phase15 = []

    for reference in reference_rows:
        path = reference["image_path"]
        current = current_by_path[path]
        phase15 = phase15_by_path[path]
        onnx = onnx_by_path[path]
        torch = torch_by_path[path]
        true_id = int(reference["true_id"])
        current_id = int(current["class_id"])
        phase15_id = int(phase15["class_id"])
        onnx_id = int(onnx["class_id"])
        torch_id = int(torch["class_id"])
        fase10_id = int(reference["fase10_pred_id"])
        confidence_difference = abs(float(current["confidence"]) - float(phase15["confidence"]))
        max_probability_difference = probability_difference(current, phase15)

        truths.append(true_id)
        predictions.append(current_id)
        match_counts["phase15"] += int(current_id == phase15_id)
        match_counts["onnx"] += int(current_id == onnx_id)
        match_counts["torch"] += int(current_id == torch_id)
        match_counts["fase10"] += int(current_id == fase10_id)
        confidence_phase15.append(confidence_difference)
        probability_phase15.append(max_probability_difference)

        row = {
            "image_path": path,
            "true_id": true_id,
            "true_class": CLASS_NAMES[true_id],
            f"{args.label}_class_id": current_id,
            f"{args.label}_class_name": current["class_name"],
            f"{args.label}_confidence": current["confidence"],
            "phase15_class_id": phase15_id,
            "phase15_class_name": phase15["class_name"],
            "phase15_confidence": phase15["confidence"],
            "onnx_class_id": onnx_id,
            "onnx_class_name": onnx["class_name"],
            "onnx_confidence": onnx["confidence"],
            "torch_class_id": torch_id,
            "torch_class_name": torch["class_name"],
            "torch_confidence": torch["confidence"],
            "fase10_class_id": fase10_id,
            "fase10_class_name": reference["fase10_pred_class"],
            f"{args.label}_phase15_match": int(current_id == phase15_id),
            f"{args.label}_onnx_match": int(current_id == onnx_id),
            f"{args.label}_torch_match": int(current_id == torch_id),
            f"{args.label}_fase10_match": int(current_id == fase10_id),
            f"{args.label}_correct": int(current_id == true_id),
            f"confidence_difference_{args.label}_phase15": confidence_difference,
            f"max_probability_difference_{args.label}_phase15": max_probability_difference,
        }
        comparison.append(row)
        if current_id != true_id:
            errors.append(row)

    macro_f1_value, confusion = macro_f1(truths, predictions)
    correct = sum(truths[index] == predictions[index] for index in range(len(truths)))
    accuracy = correct / len(truths)
    phase15_summary = summarize_differences(current_rows, phase15_by_path, "class_id")
    onnx_summary = summarize_differences(current_rows, onnx_by_path, "class_id")
    torch_summary = summarize_differences(current_rows, torch_by_path, "class_id")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    with open(os.path.join(args.output_dir, "errors.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(errors)

    summary = {
        "label": args.label,
        "images": len(comparison),
        "correct": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1_value,
        "class_matches_vs_phase15": match_counts["phase15"],
        "class_matches_vs_onnx": match_counts["onnx"],
        "class_matches_vs_torch": match_counts["torch"],
        "class_matches_vs_fase10": match_counts["fase10"],
        "class_mismatches_vs_phase15": len(comparison) - match_counts["phase15"],
        "class_mismatches_vs_onnx": len(comparison) - match_counts["onnx"],
        "class_mismatches_vs_torch": len(comparison) - match_counts["torch"],
        "class_mismatches_vs_fase10": len(comparison) - match_counts["fase10"],
        "order_preserved": actual_order == expected_order,
        "duplicate_count": duplicate_count,
        "missing_count": len(missing_paths),
        "mean_confidence_difference_vs_phase15": sum(confidence_phase15) / len(confidence_phase15),
        "max_confidence_difference_vs_phase15": max(confidence_phase15),
        "mean_max_probability_difference_vs_phase15": sum(probability_phase15) / len(probability_phase15),
        "max_probability_difference_vs_phase15": max(probability_phase15),
        "phase15_summary": phase15_summary,
        "onnx_summary": onnx_summary,
        "torch_summary": torch_summary,
        "confusion_matrix": confusion,
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
