#!/usr/bin/env bash
# Run as mpiuser inside master after stage/build and SSH initialization.
set -euo pipefail
stage=${MAIZVISION_STAGE:-/cluster/fase27}
export MAIZVISION_BACKEND_PORT=${MAIZVISION_CAMERA_PORT:-8011}
export MAIZVISION_DETECTOR=${MAIZVISION_DETECTOR:-$stage/leaf_detector.onnx}
export MAIZVISION_LEAF_GATE=${MAIZVISION_LEAF_GATE:-$stage/leaf_gate/leaf_gate.onnx}
classifier=${MAIZVISION_CAMERA_CLASSIFIER:-$stage/model.onnx}
if [[ ! -r "$MAIZVISION_DETECTOR" ]]; then
    echo "Detector ausente: modo estricto, sin diagnóstico" >&2
fi
export MAIZVISION_FULL_FRAME_BENCHMARK=0
export MAIZVISION_CONTEXT_CHECK=${MAIZVISION_CONTEXT_CHECK:-0}
for model in "$MAIZVISION_LEAF_GATE" "$classifier"; do
    [[ -r "$model" ]] || { echo "Falta modelo: $model" >&2; exit 1; }
done
binary="$stage/bin/maizvision_camera_$(sha256sum /tmp/maizvision-build/maizvision_pipeline_bin | cut -c1-16)"
if [[ ! -x "$binary" ]]; then install -m 755 /tmp/maizvision-build/maizvision_pipeline_bin "$binary"; fi
exec mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 --mca mpi_yield_when_idle 1 \
    -x MAIZVISION_BACKEND_PORT -x MAIZVISION_DETECTOR -x MAIZVISION_LEAF_GATE -x MAIZVISION_FULL_FRAME_BENCHMARK \
    -x MAIZVISION_CONTEXT_CHECK "$binary" --model "$classifier"
