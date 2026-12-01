#!/usr/bin/env bash
# Prepara el backend HTTP dentro del volumen compartido del cluster.
# Uso (desde el contenedor master):
#   bash /workspace/maizvision/scripts/backend/stage_backend.sh [build_dir]
set -euo pipefail

BUILD_DIR="${1:-/tmp/maizvision-build}"
STAGE="${MAIZVISION_STAGE:-/cluster/fase27}"
REPO="${MAIZVISION_REPO:-/workspace/maizvision}"

SEQ_BIN="$BUILD_DIR/maizvision_inference_sequential"
OMP_BIN="$BUILD_DIR/maizvision_inference_openmp"
MPI_BIN="$BUILD_DIR/maizvision_inference_mpi"
HYB_BIN="$BUILD_DIR/maizvision_inference_hybrid"
BACKEND_BIN="$BUILD_DIR/maizvision_backend"

for required in "$SEQ_BIN" "$OMP_BIN" "$MPI_BIN" "$HYB_BIN" "$BACKEND_BIN"; do
    if [[ ! -f "$required" ]]; then
        echo "Falta el ejecutable $required. Compila primero con cmake --build $BUILD_DIR." >&2
        exit 1
    fi
done

mkdir -p "$STAGE/bin" "$STAGE/uploads"

# El ejecutable del backend no se puede sobrescribir mientras esta en ejecucion.
# pkill devuelve 1 cuando no encuentra el proceso: no debe abortar el script.
pkill -f "[m]aizvision_backend" 2> /dev/null || true
sleep 1

if [[ ! -f "$STAGE/model.onnx" ]]; then
    # Origen por defecto: el modelo exportado dentro del repositorio.
    # MAIZVISION_MODEL_SOURCE permite apuntar a otra copia (por ejemplo /cluster/fase25/model.onnx).
    MODEL_SOURCE="${MAIZVISION_MODEL_SOURCE:-$REPO/results/inference/fase14_onnx_20261110_103324/model.onnx}"
    if [[ ! -f "$MODEL_SOURCE" ]]; then
        echo "No se encontro el modelo ONNX en $MODEL_SOURCE" >&2
        exit 1
    fi
    cp "$MODEL_SOURCE" "$STAGE/model.onnx"
fi

cp "$SEQ_BIN" "$OMP_BIN" "$MPI_BIN" "$HYB_BIN" "$BACKEND_BIN" "$STAGE/bin/"
if [[ ! -s "$STAGE/leaf_gate/leaf_gate.onnx" && -s "$REPO/results/leaf_verification/onnx_export_v2/leaf_gate.onnx" ]]; then
    mkdir -p "$STAGE/leaf_gate"
    cp "$REPO/results/leaf_verification/onnx_export_v2/leaf_gate.onnx" "$STAGE/leaf_gate/leaf_gate.onnx"
fi
chown -R mpiuser:mpiuser "$STAGE"
chmod 755 "$STAGE/bin"/*

echo "stage=$STAGE"
sha256sum "$STAGE/model.onnx" "$STAGE/bin"/*
