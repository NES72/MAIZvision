#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:-/cluster/fase18}"
RESULTS="${2:-$STAGE/results/global_$(date -u +%Y%m%d_%H%M%S)}"
REPETITIONS="${REPETITIONS:-3}"
MPI_HOSTFILE="${MPI_HOSTFILE:-/opt/maizvision/etc/mpi_hostfile}"

SEQ_BIN="$STAGE/bin/maizvision_inference_sequential"
OMP_BIN="$STAGE/bin/maizvision_inference_openmp"
MPI_BIN="$STAGE/bin/maizvision_inference_mpi"
HYBRID_BIN="$STAGE/bin/maizvision_inference_hybrid"
MODEL="$STAGE/model.onnx"
MANIFEST="$STAGE/manifest.csv"

for required in "$SEQ_BIN" "$OMP_BIN" "$MPI_BIN" "$HYBRID_BIN" "$MODEL" "$MANIFEST"; do
    if [[ ! -f "$required" ]]; then
        echo "Falta un archivo requerido: $required" >&2
        exit 1
    fi
done

if ! command -v mpirun >/dev/null 2>&1; then
    echo "mpirun no está disponible" >&2
    exit 1
fi

image_count=$(find "$STAGE/dataset/processed/test/images" -type f | wc -l)
if [[ "$image_count" -ne 412 ]]; then
    echo "Se esperaban 412 imágenes y se encontraron $image_count" >&2
    exit 1
fi

if [[ -e "$RESULTS" && -n "$(find "$RESULTS" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "El directorio de resultados ya existe y no está vacío: $RESULTS" >&2
    exit 1
fi

mkdir -p "$RESULTS/logs" "$RESULTS/predictions"

{
    echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "hostname=$(hostname)"
    echo "uname=$(uname -srmo)"
    echo "compiler=$(g++ --version | head -1)"
    echo "cmake=$(cmake --version | head -1)"
    echo "mpirun=$(mpirun --version | head -1)"
    echo "opencv=$(pkg-config --modversion opencv4 2>/dev/null || echo unknown)"
    echo "openmp=$(g++ -fopenmp -dM -E -x c++ /dev/null | awk '/_OPENMP/{print $3}')"
    echo "onnxruntime_library=$(basename "$(ls /usr/local/lib/libonnxruntime.so* 2>/dev/null | head -1)")"
    echo "onnxruntime_version=1.31.1"
    echo "nproc=$(nproc)"
    echo "cpu_max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)"
    echo "memory_max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo unknown)"
    echo "stage=$STAGE"
    echo "images=$image_count"
    echo "repetitions=$REPETITIONS"
} > "$RESULTS/environment.txt"

printf 'variant,repetition,started_utc,finished_utc,external_wall_ms,status,log,predictions\n' > "$RESULTS/run_manifest.csv"

run_one() {
    local variant="$1"
    local repetition="$2"
    local log_name="$3"
    local prediction_name="$4"
    shift 4
    local log_path="$RESULTS/logs/$log_name"
    local prediction_path="$RESULTS/predictions/$prediction_name"
    local started_utc
    local finished_utc
    local start_ns
    local end_ns
    local status

    started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    start_ns=$(date +%s%N)
    set +e
    "$@" >"$log_path" 2>&1
    status=$?
    set -e
    end_ns=$(date +%s%N)
    finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    local external_wall_ms=$(( (end_ns - start_ns) / 1000000 ))
    printf 'external_wall_ms=%s\nstarted_utc=%s\nfinished_utc=%s\n' \
        "$external_wall_ms" "$started_utc" "$finished_utc" >>"$log_path"
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$variant" "$repetition" "$started_utc" "$finished_utc" \
        "$external_wall_ms" "$status" "$log_name" "$prediction_name" \
        >>"$RESULTS/run_manifest.csv"
    if [[ "$status" -ne 0 ]]; then
        echo "Falló $variant ($repetition), estado $status" >&2
        exit "$status"
    fi
}

for variant in sequential openmp mpi hybrid; do
    case "$variant" in
        sequential)
            command=("$SEQ_BIN" --model "$MODEL" --manifest "$MANIFEST"
                     --threads 1 --output "$RESULTS/predictions/warmup_sequential.csv")
            ;;
        openmp)
            command=("$OMP_BIN" --model "$MODEL" --manifest "$MANIFEST"
                     --threads 2 --output "$RESULTS/predictions/warmup_openmp.csv")
            ;;
        mpi)
            command=(mpirun --hostfile "$MPI_HOSTFILE" --wdir "$STAGE" -np 3
                     "$MPI_BIN" --model "$MODEL" --manifest "$MANIFEST"
                     --image-root "$STAGE" --output "$RESULTS/predictions/warmup_mpi.csv")
            ;;
        hybrid)
            command=(mpirun --hostfile "$MPI_HOSTFILE" --wdir "$STAGE" -np 3
                     "$HYBRID_BIN" --model "$MODEL" --manifest "$MANIFEST"
                     --image-root "$STAGE" --threads 2
                     --output "$RESULTS/predictions/warmup_hybrid.csv")
            ;;
    esac
    run_one "$variant" warmup "warmup_${variant}.txt" "warmup_${variant}.csv" \
        bash -c 'cd "$1" && shift && exec "$@"' _ "$STAGE" "${command[@]}"
done

for repetition in $(seq 1 "$REPETITIONS"); do
    for variant in sequential openmp mpi hybrid; do
        case "$variant" in
            sequential)
                command=("$SEQ_BIN" --model "$MODEL" --manifest "$MANIFEST"
                         --threads 1 --output "$RESULTS/predictions/sequential_rep${repetition}.csv")
                ;;
            openmp)
                command=("$OMP_BIN" --model "$MODEL" --manifest "$MANIFEST"
                         --threads 2 --output "$RESULTS/predictions/openmp_rep${repetition}.csv")
                ;;
            mpi)
                command=(mpirun --hostfile "$MPI_HOSTFILE" --wdir "$STAGE" -np 3
                         "$MPI_BIN" --model "$MODEL" --manifest "$MANIFEST"
                         --image-root "$STAGE" --output "$RESULTS/predictions/mpi_rep${repetition}.csv")
                ;;
            hybrid)
                command=(mpirun --hostfile "$MPI_HOSTFILE" --wdir "$STAGE" -np 3
                         "$HYBRID_BIN" --model "$MODEL" --manifest "$MANIFEST"
                         --image-root "$STAGE" --threads 2
                         --output "$RESULTS/predictions/hybrid_rep${repetition}.csv")
                ;;
        esac
        run_one "$variant" "$repetition" "${variant}_rep${repetition}.txt" \
            "${variant}_rep${repetition}.csv" \
            bash -c 'cd "$1" && shift && exec "$@"' _ "$STAGE" "${command[@]}"
    done
done

echo "results_dir=$RESULTS"
echo "warmups=4"
echo "measured_runs=$((REPETITIONS * 4))"
