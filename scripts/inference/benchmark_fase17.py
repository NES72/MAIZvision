import argparse
import csv
import glob
import json
import os
import re
import statistics

PATTERN = re.compile(r"(mpi|hybrid)_rep(\d+)\.txt$")
FLOAT_KEYS = [
    "model_load_ms",
    "distribution_ms",
    "gather_ms",
    "distributed_ms",
    "total_program_ms",
    "aggregate_read_ms",
    "aggregate_preprocess_ms",
    "aggregate_inference_ms",
    "max_process_ms",
    "images_per_second",
    "accuracy",
    "macro_f1",
]
INT_KEYS = [
    "images",
    "ranks",
    "requested_threads",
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
            value = value.split()[0]
            if key in values:
                continue
            if key in FLOAT_KEYS:
                values[key] = float(value)
            elif key in INT_KEYS:
                values[key] = int(value)
    return values


def summarize(rows, phase15_ms, openmp_ms):
    times = [row["distributed_ms"] for row in rows]
    throughput = [row["images_per_second"] for row in rows]
    memory = [row["max_rss_kb"] for row in rows]
    mean_time = statistics.mean(times)
    speedup = phase15_ms / mean_time if mean_time else 0.0
    return {
        "repetitions": len(rows),
        "mode": rows[0]["mode"],
        "ranks": rows[0]["ranks"],
        "requested_threads": rows[0]["requested_threads"],
        "mean_distributed_ms": mean_time,
        "std_distributed_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_distributed_ms": min(times),
        "max_distributed_ms": max(times),
        "mean_distribution_ms": statistics.mean(row["distribution_ms"] for row in rows),
        "mean_gather_ms": statistics.mean(row["gather_ms"] for row in rows),
        "mean_total_program_ms": statistics.mean(row["total_program_ms"] for row in rows),
        "mean_images_per_second": statistics.mean(throughput),
        "std_images_per_second": statistics.stdev(throughput) if len(throughput) > 1 else 0.0,
        "mean_max_rss_kb": statistics.mean(memory),
        "max_max_rss_kb": max(memory),
        "accuracy": rows[0].get("accuracy", 0.0),
        "macro_f1": rows[0].get("macro_f1", 0.0),
        "correct": rows[0].get("correct", 0),
        "images": rows[0].get("images", 0),
        "speedup_vs_phase15": speedup,
        "efficiency_vs_phase15": speedup / rows[0]["ranks"],
        "speedup_vs_openmp2": openmp_ms / mean_time if mean_time else 0.0,
        "coefficient_of_variation": (
            statistics.stdev(times) / mean_time if len(times) > 1 and mean_time else 0.0
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--phase15-ms", type=float, default=7719.691)
    parser.add_argument("--openmp-ms", type=float, default=3668.997)
    args = parser.parse_args()

    runs = []
    for path in sorted(glob.glob(os.path.join(args.logs, "*_rep*.txt"))):
        match = PATTERN.search(path)
        if not match:
            continue
        row = parse_log(path)
        row["mode"] = match.group(1)
        row["repetition"] = int(match.group(2))
        row["log_file"] = os.path.basename(path)
        runs.append(row)

    if not runs:
        raise SystemExit("No se encontraron logs de benchmark")

    runs.sort(key=lambda row: (row["mode"], row["repetition"]))
    by_mode = {}
    for row in runs:
        by_mode.setdefault(row["mode"], []).append(row)

    summaries = {
        mode: summarize(rows, args.phase15_ms, args.openmp_ms)
        for mode, rows in sorted(by_mode.items())
    }

    os.makedirs(args.output_dir, exist_ok=True)
    fieldnames = [
        "mode",
        "repetition",
        "log_file",
        "ranks",
        "requested_threads",
        "images",
        "model_load_ms",
        "distribution_ms",
        "gather_ms",
        "distributed_ms",
        "total_program_ms",
        "aggregate_read_ms",
        "aggregate_preprocess_ms",
        "aggregate_inference_ms",
        "max_process_ms",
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
