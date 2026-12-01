#!/usr/bin/env bash
# Arranque reproducible del backend HTTP dentro del contenedor master.
#
# Pasos: espera el material SSH compartido -> compila si el codigo cambio ->
# prepara el volumen /cluster -> ejecuta el backend en primer plano.
#
# Uso (desde el contenedor master, como root):
#   bash /workspace/maizvision/scripts/backend/run_backend.sh
set -euo pipefail

REPO="${MAIZVISION_REPO:-/workspace/maizvision}"
BUILD_DIR="${MAIZVISION_BUILD_DIR:-/tmp/maizvision-build}"
STAGE="${MAIZVISION_STAGE:-/cluster/fase27}"
MODEL_SOURCE="${MAIZVISION_MODEL_SOURCE:-$REPO/results/inference/fase14_onnx_20261110_103324/model.onnx}"
JOBS="${MAIZVISION_BUILD_JOBS:-2}"

log() { echo "[backend] $*"; }

# --- 1. Material SSH compartido (lo publica el servicio ssh-init) --------------
log "esperando material SSH compartido"
for attempt in $(seq 1 180); do
    if [[ -s /keys/id_ed25519 && -s /keys/id_ed25519.pub && -s /keys/known_hosts && -s /keys/ready ]]; then
        break
    fi
    if [[ "$attempt" -eq 180 ]]; then
        log "ERROR: el material SSH compartido no esta disponible"
        exit 1
    fi
    sleep 1
done
log "material SSH disponible"

# --- 2. Compilacion solo si el codigo es mas nuevo que los binarios preparados -
STAGED_BACKEND="$STAGE/bin/maizvision_backend"
needs_build=1
if [[ -x "$STAGED_BACKEND" && -x "$BUILD_DIR/maizvision_backend" ]]; then
    if find "$REPO/src" "$REPO/CMakeLists.txt" "$REPO/tests" -newer "$STAGED_BACKEND" -print -quit 2>/dev/null | grep -q .; then
        needs_build=1
        log "el codigo cambio respecto a lo preparado: recompilando"
    else
        needs_build=0
        log "los binarios preparados estan al dia: no hace falta recompilar"
    fi
fi

if [[ "$needs_build" -eq 1 ]]; then
    log "compilando en $BUILD_DIR (-j$JOBS)"
    su -s /bin/bash mpiuser -c "
        cmake -S '$REPO' -B '$BUILD_DIR' -DCMAKE_BUILD_TYPE=Release &&
        cmake --build '$BUILD_DIR' -j$JOBS
    "
else
    log "reutilizando los binarios de $BUILD_DIR"
    if [[ ! -x "$BUILD_DIR/maizvision_backend" ]]; then
        log "ERROR: $BUILD_DIR no contiene los ejecutables y no hay nada preparado"
        exit 1
    fi
fi

# --- 3. Volumen compartido: modelo, ejecutables y directorio de subidas ------
MAIZVISION_MODEL_SOURCE="$MODEL_SOURCE" bash "$REPO/scripts/backend/stage_backend.sh" "$BUILD_DIR"

# --- 4. Backend en primer plano ----------------------------------------------
log "iniciando backend en $STAGE"
export MAIZVISION_MODEL="${MAIZVISION_MODEL:-$STAGE/model.onnx}"
export MAIZVISION_BIN_DIR="${MAIZVISION_BIN_DIR:-$STAGE/bin}"
export MAIZVISION_UPLOAD_DIR="${MAIZVISION_UPLOAD_DIR:-$STAGE/uploads}"
export MAIZVISION_MPI_HOSTFILE="${MAIZVISION_MPI_HOSTFILE:-/opt/maizvision/etc/mpi_hostfile}"
export MAIZVISION_MPI_RANKS="${MAIZVISION_MPI_RANKS:-3}"
export MAIZVISION_TIMEOUT_SECONDS="${MAIZVISION_TIMEOUT_SECONDS:-120}"
export MAIZVISION_BACKEND_PORT="${MAIZVISION_BACKEND_PORT:-8000}"
export MAIZVISION_BACKEND_HOST="${MAIZVISION_BACKEND_HOST:-0.0.0.0}"

exec su -s /bin/bash mpiuser -c "cd '$STAGE' && exec '$STAGE/bin/maizvision_backend'"
