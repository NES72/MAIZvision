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


def probability_difference(cpp_row, reference_row):
    differences = []
    for class_name in CLASS_NAMES:
        key = f"prob_{class_name}"
        if key in cpp_row and key in reference_row:
            differences.append(abs(float(cpp_row[key]) - float(reference_row[key])))
    return max(differences) if differences else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cpp_rows = read_csv(args.cpp)
    cpp_by_path = {row["image_path"]: row for row in cpp_rows}
    reference_rows = read_csv(os.path.join(args.reference_dir, "comparison.csv"))
    onnx_by_path = {
        row["image_path"]: row
        for row in read_csv(os.path.join(args.reference_dir, "predictions_onnx.csv"))
    }
    torch_by_path = {
        row["image_path"]: row
        for row in read_csv(os.path.join(args.reference_dir, "predictions_torch.csv"))
    }

    comparison = []
    errors = []
    truths = []
    predictions = []
    class_matches = {"onnx": 0, "torch": 0, "fase10": 0}
    confidence_differences = []
    probability_differences = []

    for reference in reference_rows:
        path = reference["image_path"]
        cpp = cpp_by_path[path]
        onnx = onnx_by_path[path]
        torch = torch_by_path[path]
        true_id = int(reference["true_id"])
        cpp_id = int(cpp["class_id"])
        onnx_id = int(onnx["class_id"])
        torch_id = int(torch["class_id"])
        fase10_id = int(reference["fase10_pred_id"])
        confidence_difference = abs(float(cpp["confidence"]) - float(onnx["confidence"]))
        max_probability_difference = probability_difference(cpp, onnx)

        truths.append(true_id)
        predictions.append(cpp_id)
        class_matches["onnx"] += int(cpp_id == onnx_id)
        class_matches["torch"] += int(cpp_id == torch_id)
        class_matches["fase10"] += int(cpp_id == fase10_id)
        confidence_differences.append(confidence_difference)
        probability_differences.append(max_probability_difference)

        row = {
            "image_path": path,
            "true_id": true_id,
            "true_class": CLASS_NAMES[true_id],
            "cpp_class_id": cpp_id,
            "cpp_class_name": cpp["class_name"],
            "cpp_confidence": cpp["confidence"],
            "onnx_class_id": onnx_id,
            "onnx_class_name": onnx["class_name"],
            "onnx_confidence": onnx["confidence"],
            "torch_class_id": torch_id,
            "torch_class_name": torch["class_name"],
            "torch_confidence": torch["confidence"],
            "fase10_class_id": fase10_id,
            "fase10_class_name": reference["fase10_pred_class"],
            "cpp_onnx_match": int(cpp_id == onnx_id),
            "cpp_torch_match": int(cpp_id == torch_id),
            "cpp_fase10_match": int(cpp_id == fase10_id),
            "cpp_correct": int(cpp_id == true_id),
            "confidence_difference_cpp_onnx": confidence_difference,
            "max_probability_difference_cpp_onnx": max_probability_difference,
        }
        comparison.append(row)
        if cpp_id != true_id:
            errors.append(row)

    macro_f1_value, confusion = macro_f1(truths, predictions)
    correct = sum(truths[index] == predictions[index] for index in range(len(truths)))
    accuracy = correct / len(truths)
    onnx_truths = [int(row["true_id"]) for row in reference_rows]
    onnx_predictions = [int(row["onnx_pred_id"]) for row in reference_rows]
    onnx_macro_f1, _ = macro_f1(onnx_truths, onnx_predictions)
    onnx_correct = sum(
        onnx_truths[index] == onnx_predictions[index] for index in range(len(onnx_truths))
    )

    os.makedirs(args.output_dir, exist_ok=True)
    comparison_path = os.path.join(args.output_dir, "comparison.csv")
    with open(comparison_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    errors_path = os.path.join(args.output_dir, "errors.csv")
    with open(errors_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(errors)

    summary = {
        "images": len(comparison),
        "correct": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1_value,
        "onnx_correct": onnx_correct,
        "onnx_accuracy": onnx_correct / len(onnx_truths),
        "onnx_macro_f1": onnx_macro_f1,
        "class_matches_vs_onnx": class_matches["onnx"],
        "class_matches_vs_torch": class_matches["torch"],
        "class_matches_vs_fase10": class_matches["fase10"],
        "class_mismatches_vs_onnx": len(comparison) - class_matches["onnx"],
        "class_mismatches_vs_torch": len(comparison) - class_matches["torch"],
        "class_mismatches_vs_fase10": len(comparison) - class_matches["fase10"],
        "mean_confidence_difference_cpp_onnx": sum(confidence_differences) / len(confidence_differences),
        "max_confidence_difference_cpp_onnx": max(confidence_differences),
        "mean_max_probability_difference_cpp_onnx": sum(probability_differences) / len(probability_differences),
        "max_probability_difference_cpp_onnx": max(probability_differences),
        "confusion_matrix": confusion,
    }
    summary_path = os.path.join(args.output_dir, "metrics.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
