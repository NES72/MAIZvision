#!/usr/bin/env bash
# Run inside master. Each response contains monotonic intervals on this shared Linux kernel.
set -eu
base=${1:-http://localhost:8012}; n=${2:-12}; parallel=${3:-2}
img=/workspace/maizvision/results/backend/fase27_20261111/pruebas_api/muestra.jpg
export base img
seq "$n" | xargs -P "$parallel" -I{} bash -c 'r=$(curl -sS --max-time 30 -F mode=sequential -F "image=@$img;filename=probe-{}.jpg" "$base/analyze"); printf "%s\n" "$r"'
