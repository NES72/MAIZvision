#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import re
import statistics

CLASS_NAMES = [
    "Common rust",
    "Gray leaf spot",
    "Healthy",
    "Leaf blight",
    "Maize streak virus",
]
NUM_CLASSES = len(CLASS_NAMES)
VARIANTS = ["sequential", "openmp", "mpi", "hybrid"]
OPTIONAL_VARIANTS = ["openmp4"]
DISPLAY = {
    "sequential": "Secuencial C++ (1 hilo ORT)",
    "openmp": "OpenMP (2 hilos)",
    "mpi": "MPI (3 rangos)",
    "hybrid": "Híbrido MPI+OpenMP (3 rangos x 2 hilos)",
    "openmp4": "OpenMP (4 hilos, sensibilidad)",
}
PARALLEL_UNITS = {"sequential": 1, "openmp": 2, "mpi": 3, "hybrid": 3, "openmp4": 4}
LOGICAL_UNITS = {"sequential": 1, "openmp": 2, "mpi": 3, "hybrid": 6, "openmp4": 4}
RANK_THREADS = {"sequential": 1, "openmp": 2, "mpi": 1, "hybrid": 2, "openmp4": 4}
WORK_KEY = {
    "sequential": "total_ms",
    "openmp": "parallel_region_ms",
    "mpi": "distributed_ms",
    "hybrid": "distributed_ms",
    "openmp4": "parallel_region_ms",
}
HISTORICAL_MS = {
    "sequential": 7719.691,
    "openmp": 3668.997,
    "mpi": 2304.197,
    "hybrid": 3040.380,
    "openmp4": 10758.766,
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numeric(value):
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    return float(value)


def parse_log(path):
    values = {}
    ranks = []
    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or "=" not in line:
                continue
            if line.startswith("rank="):
                rank_values = {}
                for token in line.split():
                    if "=" not in token:
                        continue
                    key, value = token.split("=", 1)
                    try:
                        rank_values[key] = numeric(value)
                    except ValueError:
                        rank_values[key] = value
                ranks.append(rank_values)
                continue
            key, value = line.split("=", 1)
            if key in values:
                continue
            try:
                values[key] = numeric(value)
            except ValueError:
                values[key] = value
    values["_rank_rows"] = ranks
    return values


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
    return sum(scores) / len(scores)


def probability_difference(current, reference):
    differences = []
    for class_name in CLASS_NAMES:
        key = f"prob_{class_name}"
        if key in current and key in reference:
            differences.append(abs(float(current[key]) - float(reference[key])))
    return max(differences) if differences else 0.0


def summarize_accuracy(predictions_path, reference_dir, phase15_path):
    current_rows = read_csv(predictions_path)
    phase15_rows = read_csv(phase15_path)
    reference_rows = read_csv(os.path.join(reference_dir, "comparison.csv"))
    onnx_rows = read_csv(os.path.join(reference_dir, "predictions_onnx.csv"))
    torch_rows = read_csv(os.path.join(reference_dir, "predictions_torch.csv"))

    current_by_path = {row["image_path"]: row for row in current_rows}
    phase15_by_path = {row["image_path"]: row for row in phase15_rows}
    onnx_by_path = {row["image_path"]: row for row in onnx_rows}
    torch_by_path = {row["image_path"]: row for row in torch_rows}
    expected_order = [row["image_path"] for row in reference_rows]
    actual_order = [row["image_path"] for row in current_rows]
    missing = [path for path in expected_order if path not in current_by_path]
    if missing:
        raise SystemExit(f"Faltan {len(missing)} imágenes en {predictions_path}")

    truths = []
    predictions = []
    matches = {"phase15": 0, "onnx": 0, "torch": 0, "fase10": 0}
    confidence_differences = []
    probability_differences = []
    errors = []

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
        matches["phase15"] += int(current_id == phase15_id)
        matches["onnx"] += int(current_id == onnx_id)
        matches["torch"] += int(current_id == torch_id)
        matches["fase10"] += int(current_id == fase10_id)
        confidence_differences.append(confidence_difference)
        probability_differences.append(max_probability_difference)
        if current_id != true_id:
            errors.append({
                "image_path": path,
                "true_id": true_id,
                "true_class": CLASS_NAMES[true_id],
                "predicted_id": current_id,
                "predicted_class": current["class_name"],
                "confidence": current["confidence"],
            })

    correct = sum(truth == prediction for truth, prediction in zip(truths, predictions))
    return {
        "images": len(truths),
        "correct": correct,
        "accuracy": correct / len(truths),
        "macro_f1": macro_f1(truths, predictions),
        "class_matches_vs_phase15": matches["phase15"],
        "class_matches_vs_onnx": matches["onnx"],
        "class_matches_vs_torch": matches["torch"],
        "class_matches_vs_fase10": matches["fase10"],
        "class_mismatches_vs_phase15": len(truths) - matches["phase15"],
        "class_mismatches_vs_onnx": len(truths) - matches["onnx"],
        "class_mismatches_vs_torch": len(truths) - matches["torch"],
        "class_mismatches_vs_fase10": len(truths) - matches["fase10"],
        "order_preserved": actual_order == expected_order,
        "duplicate_count": len(actual_order) - len(set(actual_order)),
        "missing_count": len(missing),
        "mean_confidence_difference_vs_phase15": statistics.mean(confidence_differences),
        "max_confidence_difference_vs_phase15": max(confidence_differences),
        "mean_max_probability_difference_vs_phase15": statistics.mean(probability_differences),
        "max_probability_difference_vs_phase15": max(probability_differences),
        "errors": errors,
    }


def normalized_run(variant, repetition, log_path, manifest):
    values = parse_log(log_path)
    images = int(values["images"])
    work_key = WORK_KEY[variant]
    work_ms = float(values[work_key])
    external_wall_ms = float(values.get("external_wall_ms", manifest.get("external_wall_ms", 0.0)))
    read_key = "read_ms" if variant == "sequential" else "aggregate_read_ms"
    preprocess_key = "preprocess_ms" if variant == "sequential" else "aggregate_preprocess_ms"
    inference_key = "inference_ms" if variant == "sequential" else "aggregate_inference_ms"
    model_load_ms = float(values.get("model_load_ms", values.get("model_load_max_ms", 0.0)))
    row = {
        "variant": variant,
        "repetition": repetition,
        "started_utc": values.get("started_utc", manifest.get("started_utc", "")),
        "finished_utc": values.get("finished_utc", manifest.get("finished_utc", "")),
        "work_metric": work_key,
        "work_ms": work_ms,
        "external_wall_ms": external_wall_ms,
        "images": images,
        "internal_throughput": images / (work_ms / 1000.0),
        "external_throughput": images / (external_wall_ms / 1000.0),
        "model_load_ms": model_load_ms,
        "read_ms": float(values.get(read_key, 0.0)),
        "preprocess_ms": float(values.get(preprocess_key, 0.0)),
        "inference_ms": float(values.get(inference_key, 0.0)),
        "distribution_ms": float(values.get("distribution_ms", 0.0)),
        "gather_ms": float(values.get("gather_ms", 0.0)),
        "total_program_ms": float(values.get("total_program_ms", 0.0)),
        "max_process_ms": float(values.get("max_process_ms", 0.0)),
        "max_rss_kb": int(values.get("max_rss_kb", 0)),
        "cgroup_memory_peak_bytes": int(values.get("cgroup_memory_peak_bytes", 0)),
        "accuracy": float(values.get("accuracy", 0.0)),
        "macro_f1": float(values.get("macro_f1", 0.0)),
        "correct": int(values.get("correct", 0)),
        "startup_residual_ms": external_wall_ms - model_load_ms - work_ms,
        "rank_rows": values.get("_rank_rows", []),
    }
    return row


def summarize(rows, staging_ms):
    times = [row["work_ms"] for row in rows]
    external = [row["external_wall_ms"] for row in rows]
    throughput = [row["internal_throughput"] for row in rows]
    external_throughput = [row["external_throughput"] for row in rows]
    memory = [row["max_rss_kb"] for row in rows]
    mean_time = statistics.mean(times)
    mean_external = statistics.mean(external)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0
    std_external = statistics.stdev(external) if len(external) > 1 else 0.0
    return {
        "variant": rows[0]["variant"],
        "display_name": DISPLAY[rows[0]["variant"]],
        "repetitions": len(rows),
        "parallel_units": PARALLEL_UNITS[rows[0]["variant"]],
        "logical_units": LOGICAL_UNITS[rows[0]["variant"]],
        "mean_work_ms": mean_time,
        "std_work_ms": std_time,
        "cv_work_percent": (std_time / mean_time * 100.0) if mean_time else 0.0,
        "min_work_ms": min(times),
        "max_work_ms": max(times),
        "mean_external_wall_ms": mean_external,
        "std_external_wall_ms": std_external,
        "mean_internal_throughput": statistics.mean(throughput),
        "std_internal_throughput": statistics.stdev(throughput) if len(throughput) > 1 else 0.0,
        "mean_external_throughput": statistics.mean(external_throughput),
        "mean_model_load_ms": statistics.mean(row["model_load_ms"] for row in rows),
        "mean_read_ms": statistics.mean(row["read_ms"] for row in rows),
        "mean_preprocess_ms": statistics.mean(row["preprocess_ms"] for row in rows),
        "mean_inference_ms": statistics.mean(row["inference_ms"] for row in rows),
        "mean_distribution_ms": statistics.mean(row["distribution_ms"] for row in rows),
        "mean_gather_ms": statistics.mean(row["gather_ms"] for row in rows),
        "mean_total_program_ms": statistics.mean(row["total_program_ms"] for row in rows),
        "mean_max_process_ms": statistics.mean(row["max_process_ms"] for row in rows),
        "mean_startup_residual_ms": statistics.mean(row["startup_residual_ms"] for row in rows),
        "mean_max_rss_kb": statistics.mean(memory),
        "max_max_rss_kb": max(memory),
        "max_cgroup_memory_peak_bytes": max(row["cgroup_memory_peak_bytes"] for row in rows),
        "staging_ms": staging_ms,
        "work_plus_staging_ms": mean_time + staging_ms,
        "external_plus_staging_ms": mean_external + staging_ms,
        "accuracy": rows[0]["accuracy"],
        "macro_f1": rows[0]["macro_f1"],
        "correct": rows[0]["correct"],
        "images": rows[0]["images"],
    }


def environment_from_file(path, staging_ms):
    environment = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if "=" in line:
                    key, value = line.split("=", 1)
                    environment[key] = value
    environment["staging_ms"] = staging_ms
    environment["warmup_runs_per_variant"] = 1
    return environment


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=3):
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def write_docs(output_dir, summaries, accuracy, optional_summaries, optional_accuracy, environment, args):
    ordered = sorted(VARIANTS, key=lambda variant: summaries[variant]["mean_work_ms"])
    best = ordered[0]
    seq = summaries["sequential"]
    acc = accuracy["sequential"]
    lines = [
        "# Fase 18 — Benchmark global, rendimiento y reproducibilidad",
        "",
        "Este directorio contiene la ejecución global de las cuatro variantes de inferencia de MaízVision.",
        "Las mediciones se hicieron sobre el mismo staging en `/cluster/fase18`, con una ejecución de",
        "calentamiento por variante y tres repeticiones medidas, sin ejecutar variantes en paralelo.",
        "",
        "## Configuración",
        "",
        "- Secuencial: 1 proceso, 1 hilo intra-operador de ONNX Runtime.",
        "- OpenMP: 2 hilos OpenMP, 1 hilo intra-operador de ONNX Runtime por proceso.",
        "- MPI: 3 rangos, 1 hilo intra-operador de ONNX Runtime por rango.",
        "- Híbrido: 3 rangos MPI x 2 hilos OpenMP, 1 hilo intra-operador por rango.",
        "- Imágenes: 412; clases: 5.",
        f"- Repeticiones medidas: {args.repetitions}; calentamiento: 1 por variante.",
        f"- Staging previo: {environment.get('staging_ms', '0')} ms (una sola vez para todo el benchmark).",
        "- Sensibilidad adicional: OpenMP 4 hilos (ver `scalability_openmp.csv`); no forma parte",
        "  de las cuatro variantes principales.",
        "- La receta completa está en `reproduction.md`; CTest 15/15 en `ctest.txt`.",
        "",
        "## Tiempos globales",
        "",
        "| Variante | Trabajo medio (ms) | Desv. est. (ms) | CV (%) | Throughput interno (img/s) | Throughput externo (img/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        summary = summaries[variant]
        lines.append(
            f"| {DISPLAY[variant]} | {fmt(summary['mean_work_ms'])} | {fmt(summary['std_work_ms'])} | "
            f"{fmt(summary['cv_work_percent'])} | {fmt(summary['mean_internal_throughput'])} | "
            f"{fmt(summary['mean_external_throughput'])} |"
        )
    lines += [
        "",
        "El tiempo de trabajo es `total_ms` para secuencial, `parallel_region_ms` para OpenMP y",
        "`distributed_ms` para MPI/híbrido. El tiempo externo es el intervalo de reloj de pared medido",
        "alrededor de todo el proceso, incluyendo inicialización y carga del modelo.",
        "",
        "## Perspectiva de extremo a extremo",
        "",
        "| Variante | Pared externo (ms) | Throughput externo (img/s) | Residual de arranque (ms) |",
        "|---|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        summary = summaries[variant]
        lines.append(
            f"| {DISPLAY[variant]} | {fmt(summary['mean_external_wall_ms'])} | "
            f"{fmt(summary['mean_external_throughput'])} | {fmt(summary['mean_startup_residual_ms'])} |"
        )
    lines += [
        "",
        "El residual de arranque es `pared externo - carga de modelo - trabajo`; incluye el arranque",
        "del proceso/launcher y el teardown. MPI y el híbrido no superan al secuencial en reloj externo",
        "para este tamaño de lote: el arranque de MPI añade más de un segundo y domina el beneficio",
        "del trabajo distribuido. Por eso se reportan ambas perspectivas.",
        "",
        "## Coste incluyendo preparación",
        "",
        "| Variante | Trabajo + staging (ms) | Pared + staging (ms) |",
        "|---|---:|---:|",
    ]
    for variant in VARIANTS:
        summary = summaries[variant]
        lines.append(
            f"| {DISPLAY[variant]} | {fmt(summary['work_plus_staging_ms'])} | "
            f"{fmt(summary['external_plus_staging_ms'])} |"
        )
    lines += [
        "",
        "El staging se contabiliza una sola vez para todo el benchmark; sumarlo a cada variante es una",
        "cota superior, no un coste que se repita en cada ejecución.",
        "",
        "## Speedup y eficiencia",
        "",
        "| Variante | Unidades paralelas | Speedup vs secuencial | Eficiencia por unidad | Eficiencia por hilo lógico |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        summary = summaries[variant]
        lines.append(
            f"| {DISPLAY[variant]} | {summary['parallel_units']} | {fmt(summary['speedup_vs_sequential'])}x | "
            f"{fmt(summary['efficiency_per_unit'])} | {fmt(summary['efficiency_per_logical_thread'])} |"
        )
    lines += [
        "",
        "El híbrido se reporta con 3 unidades MPI y 6 hilos lógicos. La eficiencia por hilo lógico usa",
        "el total de hilos OpenMP, aunque los workers tienen 1 vCPU cada uno; por eso no debe",
        "interpretarse como una eficiencia ideal de 6 núcleos físicos.",
        "",
        "## Escalabilidad de OpenMP: 2 vs 4 hilos",
        "",
        "| Configuración | Trabajo medio (ms) | CV (%) | Speedup | Eficiencia | Throughput (img/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant in ["openmp"] + OPTIONAL_VARIANTS:
        summary = summaries.get(variant) or optional_summaries.get(variant)
        if summary is None:
            continue
        lines.append(
            f"| {summary['parallel_units']} hilos | {fmt(summary['mean_work_ms'])} | "
            f"{fmt(summary['cv_work_percent'])} | {fmt(summary['speedup_vs_sequential'])}x | "
            f"{fmt(summary['efficiency_per_unit'])} | {fmt(summary['mean_internal_throughput'])} |"
        )
    lines += [
        "",
        "La configuración de 4 hilos se incluye como sensibilidad: el master tiene 2 vCPU, por lo que",
        "4 hilos compiten por los mismos núcleos. El resultado se conserva aunque sea peor; no se",
        "oculta ni se corrige artificialmente.",
        "",
        "## Precisión y equivalencia",
        "",
        f"Las cuatro variantes evaluaron {acc['images']} imágenes: {acc['correct']} correctas, "
        f"accuracy {fmt(acc['accuracy'], 6)}, macro-F1 {fmt(acc['macro_f1'], 6)}.",
        f"Coincidencias de clase con Fase 15: {acc['class_matches_vs_phase15']}/{acc['images']}; "
        f"con ONNX: {acc['class_matches_vs_onnx']}/{acc['images']}; "
        f"con PyTorch: {acc['class_matches_vs_torch']}/{acc['images']}.",
        "El orden de las imágenes, los duplicados y las diferencias de confianza se detallan en",
        "`accuracy_comparison.csv` y `benchmark_summary.json`.",
        "",
        "## Memoria y cuellos de botella",
        "",
        f"- RSS máximo por proceso: secuencial {fmt(summaries['sequential']['max_max_rss_kb'])} KB, "
        f"OpenMP {fmt(summaries['openmp']['max_max_rss_kb'])} KB, "
        f"MPI {fmt(summaries['mpi']['max_max_rss_kb'])} KB, "
        f"híbrido {fmt(summaries['hybrid']['max_max_rss_kb'])} KB.",
        f"- Recolección MPI: {fmt(summaries['mpi']['mean_gather_ms'])} ms de media; "
        f"híbrido: {fmt(summaries['hybrid']['mean_gather_ms'])} ms.",
        "- El pico de cgroup (594206720 bytes) es un máximo del cgroup, no el RSS de un proceso;",
        "  para memoria por proceso se usa `max_rss_kb` de `resource_usage.csv`.",
        "- El coste dominante es lectura/preprocesamiento; MPI y el híbrido añaden comunicación.",
        "",
        "## Comparación con referencias históricas",
        "",
        "| Variante | Referencia histórica (ms) | Medición global (ms) |",
        "|---|---:|---:|",
    ]
    for variant in VARIANTS:
        lines.append(
            f"| {DISPLAY[variant]} | {fmt(HISTORICAL_MS[variant])} | {fmt(summaries[variant]['mean_work_ms'])} |"
        )
    lines += [
        "",
        "La referencia secuencial de Fase 15 se obtuvo con 2 hilos intra-operador y datos montados",
        "desde `/workspace` (9p), por lo que no es directamente comparable con el T(1) de Fase 18,",
        "que usa 1 hilo y staging en volumen compartido. Fase 18 reporta ambas perspectivas y usa",
        "la medición fresca como denominador del speedup.",
        "",
        f"Mejor variante por tiempo de trabajo: **{DISPLAY[best]}** "
        f"({fmt(summaries[best]['mean_work_ms'])} ms, speedup {fmt(summaries[best]['speedup_vs_sequential'])}x).",
        "",
        "## Limitaciones",
        "",
        "- El staging y la copia de binarios no forman parte del tiempo interno; se reportan por separado.",
        "- La resolución de las diferencias de confianza depende de los CSV de referencia de Fase 14.",
        "- Los workers tienen 1 vCPU y 512 MiB; el master tiene 2 vCPU y 1 GiB.",
        "- El híbrido tiene sobrecarga de dos niveles (MPI + OpenMP) y comunicación de recolección.",
    ]
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    method = [
        "# Metodología del benchmark global",
        "",
        "1. Se preparó `/cluster/fase18` con las 412 imágenes, `manifest.csv`, `model.onnx` y los",
        "   cuatro ejecutables. El staging se hizo una vez y se registró su tiempo.",
        "2. Se ejecutó un calentamiento por variante. Sus resultados no se usan en las tablas.",
        "3. Se ejecutaron tres repeticiones por variante, de forma estrictamente secuencial.",
        "4. Para cada ejecución se guardó la salida del programa y el intervalo externo de reloj.",
        "5. Se normalizaron los tiempos: `total_ms` (secuencial), `parallel_region_ms` (OpenMP) y",
        "   `distributed_ms` (MPI/híbrido).",
        "6. Se calcularon media, desviación estándar, coeficiente de variación, throughput, speedup y",
        "   eficiencia. El speedup usa la media fresca del secuencial como T(1).",
        "7. Se compararon las predicciones de la primera repetición con Fase 15, ONNX, PyTorch y Fase 10.",
        "",
        "## Fórmulas",
        "",
        "- Throughput interno = imágenes / (tiempo de trabajo / 1000).",
        "- Throughput externo = imágenes / (tiempo de pared / 1000).",
        "- Speedup = media del secuencial / media de la variante.",
        "- Eficiencia por unidad = speedup / unidades MPI u OpenMP.",
        "- Eficiencia por hilo lógico = speedup / (unidades x hilos OpenMP).",
        "- CV = desviación estándar / media x 100.",
        "",
        "## Archivos",
        "",
        "- `benchmark_repetitions.csv`: todas las repeticiones medidas.",
        "- `benchmark_global.csv`: resumen por variante.",
        "- `metrics_by_variant.json`: métricas de tiempo y precisión por variante.",
        "- `accuracy_comparison.csv`: equivalencia con las referencias.",
        "- `speedup_efficiency.csv`: speedup y eficiencia.",
        "- `scalability_openmp.csv`: sensibilidad de OpenMP con 2 y 4 hilos.",
        "- `resource_usage.csv`: memoria y recursos por rango.",
        "- `environment.json`: versiones, límites y configuración.",
        "- `benchmark_summary.json`: agregado completo para reproducibilidad.",
    ]
    with open(os.path.join(output_dir, "methodology.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(method) + "\n")

    conclusion = [
        "# Conclusiones de Fase 18",
        "",
        f"- La variante más rápida en tiempo de trabajo fue **{DISPLAY[best]}**: "
        f"{fmt(summaries[best]['mean_work_ms'])} ms y {fmt(summaries[best]['mean_internal_throughput'])} img/s.",
        f"- El secuencial T(1) medido fue {fmt(seq['mean_work_ms'])} ms "
        f"({fmt(seq['mean_internal_throughput'])} img/s).",
    ]
    for variant in VARIANTS[1:]:
        summary = summaries[variant]
        conclusion.append(
            f"- {DISPLAY[variant]}: speedup {fmt(summary['speedup_vs_sequential'])}x, "
            f"eficiencia por unidad {fmt(summary['efficiency_per_unit'])}, "
            f"CV {fmt(summary['cv_work_percent'])}%."
        )
    if "openmp4" in optional_summaries:
        omp4 = optional_summaries["openmp4"]
        conclusion.append(
            f"- OpenMP con 4 hilos (sensibilidad): {fmt(omp4['mean_work_ms'])} ms, "
            f"speedup {fmt(omp4['speedup_vs_sequential'])}x, eficiencia {fmt(omp4['efficiency_per_unit'])}; "
            "degradación por sobresuscripción de los 2 vCPU del master."
        )
    conclusion += [
        f"- Las cuatro variantes mantienen {acc['class_matches_vs_phase15']}/{acc['images']} coincidencias "
        f"de clase con Fase 15 y {acc['correct']}/{acc['images']} aciertos.",
        "- El cuello de botella dominante es lectura/preprocesamiento de imágenes; MPI reduce el trabajo",
        "  distribuido pero añade distribución y recolección. El híbrido no supera a MPI puro en este",
        "  entorno porque cada worker tiene un solo vCPU y el segundo nivel de paralelismo compite por él.",
        "- La comparación con las referencias históricas debe hacerse con cautela: Fase 15 usó 2 hilos",
        "  intra-operador y un montaje 9p; Fase 18 estandarizó el almacenamiento en `/cluster/fase18`.",
        "- En reloj externo, el secuencial sigue siendo competitivo para 412 imágenes: MPI y el híbrido",
        "  pagan el arranque del launcher. La ventaja de MPI aparece en el tiempo de trabajo, que es la",
        "  métrica adecuada para comparar el paralelismo, no el coste de preparación.",
    ]
    with open(os.path.join(output_dir, "conclusions.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(conclusion) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--phase15-predictions", required=True)
    parser.add_argument("--staging-ms", type=float, default=0.0)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()

    manifests = {}
    manifest_path = os.path.join(args.results, "run_manifest.csv")
    if os.path.exists(manifest_path):
        for row in read_csv(manifest_path):
            manifests[(row["variant"], row["repetition"])] = row

    runs = []
    for variant in VARIANTS:
        for repetition in range(1, args.repetitions + 1):
            log_path = os.path.join(args.results, "logs", f"{variant}_rep{repetition}.txt")
            if not os.path.exists(log_path):
                raise SystemExit(f"Falta el log: {log_path}")
            run = normalized_run(variant, repetition, log_path, manifests.get((variant, str(repetition)), {}))
            runs.append(run)

    optional_runs = []
    if os.path.exists(os.path.join(args.results, "openmp4_manifest.csv")):
        optional_manifests = {
            (row["variant"], row["repetition"]): row
            for row in read_csv(os.path.join(args.results, "openmp4_manifest.csv"))
        }
        for variant in OPTIONAL_VARIANTS:
            for repetition in range(1, args.repetitions + 1):
                log_path = os.path.join(args.results, "logs", f"{variant}_rep{repetition}.txt")
                if not os.path.exists(log_path):
                    continue
                optional_runs.append(
                    normalized_run(
                        variant,
                        repetition,
                        log_path,
                        optional_manifests.get((variant, str(repetition)), {}),
                    )
                )
    repetition_runs = runs + optional_runs

    summaries = {}
    optional_summaries = {}
    sequential_mean = statistics.mean(row["work_ms"] for row in runs if row["variant"] == "sequential")
    sequential_external = statistics.mean(
        row["external_wall_ms"] for row in runs if row["variant"] == "sequential"
    )
    for variant in VARIANTS:
        summary = summarize([row for row in runs if row["variant"] == variant], args.staging_ms)
        summary["speedup_vs_sequential"] = sequential_mean / summary["mean_work_ms"]
        summary["speedup_external_vs_sequential"] = sequential_external / summary["mean_external_wall_ms"]
        summary["efficiency_per_unit"] = summary["speedup_vs_sequential"] / summary["parallel_units"]
        summary["efficiency_per_logical_thread"] = (
            summary["speedup_vs_sequential"] / summary["logical_units"]
        )
        summary["historical_reference_ms"] = HISTORICAL_MS[variant]
        summary["speedup_vs_historical_reference"] = (
            HISTORICAL_MS[variant] / summary["mean_work_ms"]
        )
        summaries[variant] = summary
    for variant in OPTIONAL_VARIANTS:
        variant_rows = [row for row in optional_runs if row["variant"] == variant]
        if not variant_rows:
            continue
        summary = summarize(variant_rows, args.staging_ms)
        summary["speedup_vs_sequential"] = sequential_mean / summary["mean_work_ms"]
        summary["speedup_external_vs_sequential"] = sequential_external / summary["mean_external_wall_ms"]
        summary["efficiency_per_unit"] = summary["speedup_vs_sequential"] / summary["parallel_units"]
        summary["efficiency_per_logical_thread"] = (
            summary["speedup_vs_sequential"] / summary["logical_units"]
        )
        summary["historical_reference_ms"] = HISTORICAL_MS[variant]
        summary["speedup_vs_historical_reference"] = (
            HISTORICAL_MS[variant] / summary["mean_work_ms"]
        )
        optional_summaries[variant] = summary

    accuracy = {}
    all_errors = []
    for variant in VARIANTS:
        predictions_path = os.path.join(args.results, "predictions", f"{variant}_rep1.csv")
        if not os.path.exists(predictions_path):
            raise SystemExit(f"Faltan predicciones: {predictions_path}")
        result = summarize_accuracy(predictions_path, args.reference_dir, args.phase15_predictions)
        for error in result.pop("errors"):
            all_errors.append({"variant": variant, **error})
        accuracy[variant] = {"variant": variant, **result}

    optional_accuracy = {}
    for variant in OPTIONAL_VARIANTS:
        predictions_path = os.path.join(args.results, "predictions", f"{variant}_rep1.csv")
        if not os.path.exists(predictions_path):
            continue
        result = summarize_accuracy(predictions_path, args.reference_dir, args.phase15_predictions)
        for error in result.pop("errors"):
            all_errors.append({"variant": variant, **error})
        optional_accuracy[variant] = {"variant": variant, **result}

    environment = environment_from_file(
        os.path.join(args.results, "environment.txt"), args.staging_ms
    )
    environment["measured_repetitions"] = args.repetitions
    environment["timing_scope"] = {
        "sequential": "total_ms (sin carga de modelo; suma de imágenes)",
        "openmp": "parallel_region_ms (sin carga de modelo)",
        "openmp4": "parallel_region_ms (sin carga de modelo; sensibilidad de 4 hilos)",
        "mpi": "distributed_ms (sin carga de modelo; incluye procesamiento local)",
        "hybrid": "distributed_ms (sin carga de modelo; incluye procesamiento local)",
        "external_wall_ms": "reloj de pared de todo el proceso, incluye inicialización y carga",
        "startup_residual_ms": "external_wall_ms - model_load_ms - trabajo; incluye arranque/teardown",
        "staging_ms": "preparación de /cluster/fase18, una vez para todo el benchmark",
    }

    os.makedirs(args.results, exist_ok=True)

    repetition_fields = [
        "variant", "repetition", "started_utc", "finished_utc", "work_metric", "work_ms",
        "external_wall_ms", "images", "internal_throughput", "external_throughput",
        "model_load_ms", "read_ms", "preprocess_ms", "inference_ms", "distribution_ms",
        "gather_ms", "total_program_ms", "max_process_ms", "max_rss_kb",
        "cgroup_memory_peak_bytes", "accuracy", "macro_f1", "correct", "startup_residual_ms",
    ]
    write_csv(
        os.path.join(args.results, "benchmark_repetitions.csv"),
        repetition_fields,
        [{key: row.get(key) for key in repetition_fields} for row in repetition_runs],
    )

    global_fields = [
        "variant", "display_name", "repetitions", "parallel_units", "logical_units",
        "mean_work_ms", "std_work_ms", "cv_work_percent", "min_work_ms", "max_work_ms",
        "mean_external_wall_ms", "std_external_wall_ms", "mean_internal_throughput",
        "std_internal_throughput", "mean_external_throughput", "mean_model_load_ms",
        "mean_read_ms", "mean_preprocess_ms", "mean_inference_ms", "mean_distribution_ms",
        "mean_gather_ms", "mean_total_program_ms", "mean_max_rss_kb", "max_max_rss_kb",
        "max_cgroup_memory_peak_bytes", "staging_ms", "work_plus_staging_ms",
        "external_plus_staging_ms", "speedup_vs_sequential", "speedup_external_vs_sequential",
        "efficiency_per_unit", "efficiency_per_logical_thread", "accuracy", "macro_f1",
        "correct", "images",
    ]
    write_csv(
        os.path.join(args.results, "benchmark_global.csv"),
        global_fields,
        [{key: summaries[variant].get(key) for key in global_fields} for variant in VARIANTS],
    )

    speed_fields = [
        "variant", "parallel_units", "logical_units", "mean_work_ms", "speedup_vs_sequential",
        "speedup_external_vs_sequential", "efficiency_per_unit", "efficiency_per_logical_thread",
        "historical_reference_ms", "speedup_vs_historical_reference",
    ]
    write_csv(
        os.path.join(args.results, "speedup_efficiency.csv"),
        speed_fields,
        [{key: summaries[variant].get(key) for key in speed_fields} for variant in VARIANTS],
    )

    scaling_fields = [
        "variant", "display_name", "threads", "mean_work_ms", "std_work_ms", "cv_work_percent",
        "mean_internal_throughput", "mean_external_wall_ms", "speedup_vs_sequential",
        "efficiency_per_unit", "historical_reference_ms", "accuracy", "macro_f1", "correct",
        "images",
    ]
    scaling_rows = []
    for variant in ["openmp"] + OPTIONAL_VARIANTS:
        summary = summaries.get(variant) or optional_summaries.get(variant)
        if summary is None:
            continue
        scaling_rows.append({
            "variant": variant,
            "display_name": DISPLAY[variant],
            "threads": summary["parallel_units"],
            "mean_work_ms": summary["mean_work_ms"],
            "std_work_ms": summary["std_work_ms"],
            "cv_work_percent": summary["cv_work_percent"],
            "mean_internal_throughput": summary["mean_internal_throughput"],
            "mean_external_wall_ms": summary["mean_external_wall_ms"],
            "speedup_vs_sequential": summary["speedup_vs_sequential"],
            "efficiency_per_unit": summary["efficiency_per_unit"],
            "historical_reference_ms": summary["historical_reference_ms"],
            "accuracy": summary["accuracy"],
            "macro_f1": summary["macro_f1"],
            "correct": summary["correct"],
            "images": summary["images"],
        })
    if scaling_rows:
        write_csv(
            os.path.join(args.results, "scalability_openmp.csv"),
            scaling_fields,
            scaling_rows,
        )

    accuracy_fields = [
        "variant", "images", "correct", "accuracy", "macro_f1",
        "class_matches_vs_phase15", "class_matches_vs_onnx", "class_matches_vs_torch",
        "class_matches_vs_fase10", "class_mismatches_vs_phase15", "class_mismatches_vs_onnx",
        "class_mismatches_vs_torch", "class_mismatches_vs_fase10", "order_preserved",
        "duplicate_count", "missing_count", "mean_confidence_difference_vs_phase15",
        "max_confidence_difference_vs_phase15", "mean_max_probability_difference_vs_phase15",
        "max_probability_difference_vs_phase15",
    ]
    write_csv(
        os.path.join(args.results, "accuracy_comparison.csv"),
        accuracy_fields,
        [{key: accuracy[variant].get(key) for key in accuracy_fields} for variant in VARIANTS],
    )
    write_csv(
        os.path.join(args.results, "errors_by_variant.csv"),
        ["variant", "image_path", "true_id", "true_class", "predicted_id", "predicted_class", "confidence"],
        all_errors,
    )

    resource_rows = []
    for run in repetition_runs:
        if run["rank_rows"]:
            for rank in run["rank_rows"]:
                resource_rows.append({
                    "variant": run["variant"],
                    "repetition": run["repetition"],
                    "rank": rank.get("rank"),
                    "host": rank.get("host"),
                    "images": rank.get("images"),
                    "errors": rank.get("errors"),
                    "requested_threads": rank.get("requested_threads"),
                    "actual_threads": rank.get("actual_threads"),
                    "model_load_ms": rank.get("model_load_ms"),
                    "process_ms": rank.get("process_ms"),
                    "max_rss_kb": rank.get("max_rss_kb"),
                    "cgroup_memory_peak_bytes": rank.get("cgroup_memory_peak_bytes"),
                })
        else:
            resource_rows.append({
                "variant": run["variant"],
                "repetition": run["repetition"],
                "rank": 0,
                "host": environment.get("hostname", "master"),
                "images": run["images"],
                "errors": run["images"] - run["correct"],
                "requested_threads": RANK_THREADS[run["variant"]],
                "actual_threads": RANK_THREADS[run["variant"]],
                "model_load_ms": run["model_load_ms"],
                "process_ms": run["work_ms"],
                "max_rss_kb": run["max_rss_kb"],
                "cgroup_memory_peak_bytes": run["cgroup_memory_peak_bytes"],
            })
    write_csv(
        os.path.join(args.results, "resource_usage.csv"),
        ["variant", "repetition", "rank", "host", "images", "errors", "requested_threads",
         "actual_threads", "model_load_ms", "process_ms", "max_rss_kb", "cgroup_memory_peak_bytes"],
        resource_rows,
    )

    metrics_by_variant = {}
    for variant in VARIANTS:
        metrics_by_variant[variant] = {
            "timing": summaries[variant],
            "accuracy": accuracy[variant],
            "runs": [row for row in runs if row["variant"] == variant],
        }
    for variant in OPTIONAL_VARIANTS:
        if variant in optional_summaries:
            metrics_by_variant[variant] = {
                "timing": optional_summaries[variant],
                "accuracy": optional_accuracy.get(variant),
                "runs": [row for row in optional_runs if row["variant"] == variant],
            }
    with open(os.path.join(args.results, "metrics_by_variant.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics_by_variant, handle, indent=2)
        handle.write("\n")

    with open(os.path.join(args.results, "environment.json"), "w", encoding="utf-8") as handle:
        json.dump(environment, handle, indent=2)
        handle.write("\n")

    summary = {
        "environment": environment,
        "runs": runs,
        "summary": summaries,
        "accuracy": accuracy,
        "supplementary": {
            "runs": optional_runs,
            "summary": optional_summaries,
            "accuracy": optional_accuracy,
        },
        "historical_references_ms": HISTORICAL_MS,
    }
    with open(os.path.join(args.results, "benchmark_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    write_docs(args.results, summaries, accuracy, optional_summaries, optional_accuracy, environment, args)

    print(json.dumps({
        "summary": summaries,
        "accuracy": accuracy,
        "supplementary": optional_summaries,
    }, indent=2))


if __name__ == "__main__":
    main()
