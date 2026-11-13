#!/usr/bin/env bash
set -euo pipefail

MANIFEST="${1:?Uso: stage_fase17.sh MANIFEST MODEL [WORKSPACE] [STAGE]}"
MODEL="${2:?Uso: stage_fase17.sh MANIFEST MODEL [WORKSPACE] [STAGE]}"
WORKSPACE="${3:-/workspace/maizvision}"
STAGE="${4:-/cluster/fase17}"

mkdir -p "$STAGE" "$STAGE/bin" "$STAGE/results"
cp "$MODEL" "$STAGE/model.onnx"
cp "$MANIFEST" "$STAGE/manifest.csv"

count=0
while IFS= read -r relative_path; do
    if [[ -z "$relative_path" ]]; then
        continue
    fi
    source_path="$WORKSPACE/$relative_path"
    target_path="$STAGE/$relative_path"
    if [[ ! -f "$source_path" ]]; then
        echo "Falta la imagen: $source_path" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$target_path")"
    cp "$source_path" "$target_path"
    count=$((count + 1))
done < <(tail -n +2 "$MANIFEST" | cut -d, -f1)

chmod -R a+rX "$STAGE"
echo "staged_images=$count"
echo "stage_dir=$STAGE"
