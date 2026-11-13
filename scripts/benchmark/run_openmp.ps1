$ErrorActionPreference = "Stop"

# Situa la consola en la raiz del repositorio: docker compose necesita el
# compose.yaml correcto independientemente de desde donde se invoque el script.
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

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

exit $LASTEXITCODE
