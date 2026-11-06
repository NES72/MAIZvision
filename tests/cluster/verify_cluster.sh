#!/usr/bin/env bash
set -uo pipefail

ROOT="/opt/maizvision"
WORK="/cluster"
PASS=0
FAIL=0

pass() { printf 'PASS: %s\n' "$*"; PASS=$((PASS + 1)); }
fail() { printf 'FAIL: %s\n' "$*" >&2; FAIL=$((FAIL + 1)); }

echo "=== MaízVision H2-1 cluster verification ==="
echo "node: $(hostname)"
echo "user: $(id -un) (uid=$(id -u))"
echo

if [[ "$(id -u)" -ne 1000 ]]; then
    echo "ERROR: run this script as mpiuser (uid 1000)." >&2
    exit 2
fi

echo "--- DNS ---"
for host in master worker1 worker2; do
    if getent hosts "$host" >/dev/null; then
        pass "DNS $host"
    else
        fail "DNS $host"
    fi
done

echo "--- ICMP ---"
for host in master worker1 worker2; do
    if ping -c 1 -W 2 "$host" >/dev/null 2>&1; then
        pass "ping $host"
    else
        fail "ping $host"
    fi
done

echo "--- SSH all pairs ---"
for src in master worker1 worker2; do
    if ssh -o BatchMode=yes "$src" 'for dst in master worker1 worker2; do ssh -o BatchMode=yes "$dst" hostname >/dev/null || exit 1; done'; then
        pass "SSH $src -> master/worker1/worker2"
    else
        fail "SSH $src -> master/worker1/worker2"
    fi
done

echo "--- GCC/G++ ---"
if gcc --version >/dev/null 2>&1; then
    pass "gcc disponible"
else
    fail "gcc disponible"
fi
if g++ --version >/dev/null 2>&1; then
    pass "g++ disponible"
else
    fail "g++ disponible"
fi
if g++ -O2 -o "$WORK/hello_cpp" "$ROOT/tests/cluster/hello_cpp.cpp"; then
    if "$WORK/hello_cpp"; then
        pass "g++ compila y ejecuta"
    else
        fail "g++ compila y ejecuta"
    fi
else
    fail "g++ compila y ejecuta"
fi

echo "--- OpenMP ---"
if gcc -fopenmp -O2 -o "$WORK/hello_openmp" "$ROOT/tests/cluster/hello_openmp.c"; then
    if OMP_NUM_THREADS=2 "$WORK/hello_openmp"; then
        pass "OpenMP compila y ejecuta"
    else
        fail "OpenMP compila y ejecuta"
    fi
else
    fail "OpenMP compila y ejecuta"
fi

echo "--- MPI ---"
if mpicc -O2 -o "$WORK/hello_mpi" "$ROOT/tests/cluster/hello_mpi.c"; then
    if timeout 60s mpirun --hostfile "$ROOT/etc/mpi_hostfile" --map-by node -np 3 "$WORK/hello_mpi" | tee /tmp/maizvision_mpi.out; then
        if grep -q 'rank 0/3' /tmp/maizvision_mpi.out && \
           grep -q 'rank 1/3' /tmp/maizvision_mpi.out && \
           grep -q 'rank 2/3' /tmp/maizvision_mpi.out; then
            pass "MPI 3 ranks en 3 nodos"
        else
            fail "MPI 3 ranks en 3 nodos (salida incompleta)"
        fi
    else
        fail "MPI 3 ranks en 3 nodos"
    fi
else
    fail "MPI 3 ranks en 3 nodos"
fi

echo
echo "=== SUMMARY: PASS=$PASS FAIL=$FAIL ==="
[[ "$FAIL" -eq 0 ]]
