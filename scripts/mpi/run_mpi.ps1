$ErrorActionPreference = "Stop"

# Situa la consola en la raiz del repositorio: docker compose necesita el
# compose.yaml correcto independientemente de desde donde se invoque el script.
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

docker compose exec -T master bash -c 'rm -rf /tmp/maizvision-build /tmp/maizvision_mpi'

docker compose exec -T -u mpiuser master bash -c '
  set -euo pipefail

  echo "=== Build en master como mpiuser ==="
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure

  echo "=== Copia del binario y verificación de hashes ==="
  cp /tmp/maizvision-build/maizvision_mpi /tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker1:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker2:/tmp/maizvision_mpi
  sha256sum /tmp/maizvision_mpi
  ssh mpiuser@worker1 sha256sum /tmp/maizvision_mpi
  ssh mpiuser@worker2 sha256sum /tmp/maizvision_mpi

  echo "=== Ejecución MPI distribuida ==="
  mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_mpi --train 20000 --test 4000 --seed 42 --features 32
'

exit $LASTEXITCODE
