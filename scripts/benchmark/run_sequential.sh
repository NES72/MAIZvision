#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

docker compose exec -T master bash -c '
  set -euo pipefail
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure
  /tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
'
