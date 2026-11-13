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
  /tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
'

exit $LASTEXITCODE
