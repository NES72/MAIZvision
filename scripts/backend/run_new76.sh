#!/usr/bin/env bash
# Run inside master as mpiuser; the original model files remain available for rollback.
set -euo pipefail
repo=${MAIZVISION_REPO:-/workspace/maizvision}
stage=${MAIZVISION_STAGE:-/cluster/fase27}
export MAIZVISION_CAMERA_CLASSIFIER="$stage/new76_disease.onnx"
export MAIZVISION_DETECTOR="$stage/new76_detector.onnx"
export MAIZVISION_CONTEXT_CHECK=1
for pair in "classification/new76_v1/candidate.onnx:new76_disease.onnx" "leaf_detector/new76_v2/weights/best.onnx:new76_detector.onnx"; do
    source="$repo/results/${pair%:*}"; target="$stage/${pair#*:}"
    if [[ ! -f "$target" ]]; then install -m644 "$source" "$target"; fi
    cmp -s "$source" "$target" || { echo "El modelo versionado no coincide: $target" >&2; exit 1; }
done
exec bash "$repo/scripts/backend/run_camera_pipeline.sh"
