import argparse
import csv
import glob
import json
import os
import re
import statistics

PATTERN = re.compile(r"bench_threads(\d+)_rep(\d+)\.txt$")
FLOAT_KEYS = [
    "model_load_ms",
    "parallel_region_ms",
    "aggregate_read_ms",
    "aggregate_preprocess_ms",
    "aggregate_inference_ms",
    "mean_image_ms",
    "images_per_second",
    "accuracy",
    "macro_f1",
]
INT_KEYS = [
    "images",
    "threads",
    "onnx_intra_threads",
    "correct",
    "max_rss_kb",
    "cgroup_memory_peak_bytes",
]


def parse_log(path):
    values = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "=" not in line:
                continue
            key, value = line.strip().split("=", 1)
            if key in FLOAT_KEYS:
                values[key] = float(value)
            elif key in INT_KEYS:
                values[key] = int(value)
    return values


def summarize(rows):
    times = [row["parallel_region_ms"] for row in rows]
    throughput = [row["images_per_second"] for row in rows]
    memory = [row["max_rss_kb"] for row in rows]
    return {
        "repetitions": len(rows),
        "threads": rows[0]["threads"],
        "mean_parallel_region_ms": statistics.mean(times),
        "std_parallel_region_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_parallel_region_ms": min(times),
        "max_parallel_region_ms": max(times),
        "mean_images_per_second": statistics.mean(throughput),
        "std_images_per_second": statistics.stdev(throughput) if len(throughput) > 1 else 0.0,
        "mean_max_rss_kb": statistics.mean(memory),
        "max_max_rss_kb": max(memory),
        "accuracy": rows[0].get("accuracy", 0.0),
        "macro_f1": rows[0].get("macro_f1", 0.0),
        "correct": rows[0].get("correct", 0),
        "images": rows[0].get("images", 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    runs = []
    for path in sorted(glob.glob(os.path.join(args.logs, "bench_threads*_rep*.txt"))):
        match = PATTERN.search(path)
        if not match:
            continue
        row = parse_log(path)
        row["threads"] = int(match.group(1))
        row["repetition"] = int(match.group(2))
        row["log_file"] = os.path.basename(path)
        runs.append(row)

    if not runs:
        raise SystemExit("No se encontraron logs de benchmark")

    runs.sort(key=lambda row: (row["threads"], row["repetition"]))
    by_threads = {}
    for row in runs:
        by_threads.setdefault(row["threads"], []).append(row)

    summaries = {str(threads): summarize(rows) for threads, rows in sorted(by_threads.items())}
    baseline = summaries[str(min(by_threads.keys()))]["mean_parallel_region_ms"]
    for threads, summary in summaries.items():
        summary["speedup"] = baseline / summary["mean_parallel_region_ms"]
        summary["efficiency"] = summary["speedup"] / int(threads)
        summary["coefficient_of_variation"] = (
            summary["std_parallel_region_ms"] / summary["mean_parallel_region_ms"]
            if summary["mean_parallel_region_ms"]
            else 0.0
        )

    os.makedirs(args.output_dir, exist_ok=True)
    fieldnames = [
        "threads",
        "repetition",
        "log_file",
        "images",
        "model_load_ms",
        "parallel_region_ms",
        "aggregate_read_ms",
        "aggregate_preprocess_ms",
        "aggregate_inference_ms",
        "mean_image_ms",
        "images_per_second",
        "accuracy",
        "macro_f1",
        "correct",
        "max_rss_kb",
        "cgroup_memory_peak_bytes",
    ]
    with open(os.path.join(args.output_dir, "benchmark_runs.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    with open(os.path.join(args.output_dir, "benchmark.json"), "w", encoding="utf-8") as handle:
        json.dump({"runs": runs, "summary": summaries}, handle, indent=2)
        handle.write("\n")

    print(json.dumps({"runs": runs, "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
