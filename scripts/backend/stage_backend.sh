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
pkill -f "[m]aizvision_backend" 2> /dev/null && sleep 1

if [[ ! -f "$STAGE/model.onnx" ]]; then
    MODEL_SOURCE="${MAIZVISION_MODEL_SOURCE:-/cluster/fase25/model.onnx}"
    if [[ ! -f "$MODEL_SOURCE" ]]; then
        echo "No se encontro el modelo ONNX en $MODEL_SOURCE" >&2
        exit 1
    fi
    cp "$MODEL_SOURCE" "$STAGE/model.onnx"
fi

cp "$SEQ_BIN" "$OMP_BIN" "$MPI_BIN" "$HYB_BIN" "$BACKEND_BIN" "$STAGE/bin/"
chown -R mpiuser:mpiuser "$STAGE"
chmod 755 "$STAGE/bin"/*

echo "stage=$STAGE"
sha256sum "$STAGE/model.onnx" "$STAGE/bin"/*
