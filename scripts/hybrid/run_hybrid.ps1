$ErrorActionPreference = "Stop"

# Situa la consola en la raiz del repositorio: docker compose necesita el
# compose.yaml correcto independientemente de desde donde se invoque el script.
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

docker compose exec -T master bash -c 'rm -rf /tmp/maizvision-build /tmp/maizvision_mpi /tmp/maizvision_hybrid'

docker compose exec -T -u mpiuser master bash -c '
  set -euo pipefail

  echo "=== Build en master como mpiuser ==="
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure

  echo "=== Copia de binarios y verificación de hashes ==="
  cp /tmp/maizvision-build/maizvision_mpi /tmp/maizvision_mpi
  cp /tmp/maizvision-build/maizvision_hybrid /tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker1:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker2:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker1:/tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker2:/tmp/maizvision_hybrid
  sha256sum /tmp/maizvision_mpi /tmp/maizvision_hybrid
  ssh mpiuser@worker1 sha256sum /tmp/maizvision_mpi /tmp/maizvision_hybrid
  ssh mpiuser@worker2 sha256sum /tmp/maizvision_mpi /tmp/maizvision_hybrid

  echo "=== Ejecución híbrida distribuida ==="
  mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_hybrid --train 20000 --test 4000 --seed 42 --features 32 --threads 2
'

exit $LASTEXITCODE
