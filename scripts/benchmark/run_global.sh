#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

mkdir -p results
rm -f results/benchmark_global.csv results/benchmark_global.md

docker compose exec -T master bash -c 'rm -rf /tmp/maizvision-build /tmp/maizvision_mpi /tmp/maizvision_hybrid'

docker compose exec -T -u mpiuser master bash -c '
  set -euo pipefail
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure

  cp /tmp/maizvision-build/maizvision_mpi /tmp/maizvision_mpi
  cp /tmp/maizvision-build/maizvision_hybrid /tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker1:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker2:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker1:/tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker2:/tmp/maizvision_hybrid

  for test_size in 4000 20000 100000 250000; do
    echo "### test_samples=$test_size"
    /tmp/maizvision-build/maizvision_benchmark --train 20000 --test $test_size --seed 42 --features 32 --reps 11
    mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_mpi --train 20000 --test $test_size --seed 42 --features 32
    mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_hybrid --train 20000 --test $test_size --seed 42 --features 32 --threads 2
  done
'
