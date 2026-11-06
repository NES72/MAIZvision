#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

docker compose exec -T master bash -c '
  set -euo pipefail
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure
  for test_size in 4000 20000 100000 250000; do
    echo "=== test_samples=$test_size ==="
    /tmp/maizvision-build/maizvision_benchmark --train 20000 --test $test_size --seed 42 --features 32 --reps 11
  done
'
