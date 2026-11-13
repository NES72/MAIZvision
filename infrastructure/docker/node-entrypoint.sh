#!/usr/bin/env bash
set -euo pipefail

HOST_KEY_DIR="${HOST_KEY_DIR:-/etc/ssh/host_keys}"
REPO="${MAIZVISION_REPO:-/workspace/maizvision}"
STAGE="${MAIZVISION_STAGE:-/cluster/fase27}"
BACKEND_LOG="${MAIZVISION_BACKEND_LOG:-$STAGE/backend.log}"

BACKEND_PID=""
SHUTDOWN=0

mkdir -p /run/sshd "$HOST_KEY_DIR" /cluster
chmod 700 "$HOST_KEY_DIR"
install -d -m 775 -o mpiuser -g mpiuser /cluster

if [[ ! -s "$HOST_KEY_DIR/ssh_host_ed25519_key" ]]; then
    rm -f "$HOST_KEY_DIR/ssh_host_ed25519_key" "$HOST_KEY_DIR/ssh_host_ed25519_key.pub"
    ssh-keygen -q -t ed25519 -N "" -C "maizvision-$(hostname)" -f "$HOST_KEY_DIR/ssh_host_ed25519_key"
    echo "[node] generated ed25519 host key for $(hostname)"
else
    echo "[node] reusing ed25519 host key for $(hostname)"
fi

install -m 600 "$HOST_KEY_DIR/ssh_host_ed25519_key" /etc/ssh/ssh_host_ed25519_key
install -m 644 "$HOST_KEY_DIR/ssh_host_ed25519_key.pub" /etc/ssh/ssh_host_ed25519_key.pub

/usr/sbin/sshd -t
/usr/sbin/sshd -D -e &
SSHD_PID=$!
echo "[node] sshd started on $(hostname) (pid $SSHD_PID)"

cleanup() {
    SHUTDOWN=1
    kill "$SSHD_PID" 2>/dev/null || true
    if [[ -n "$BACKEND_PID" ]]; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
}
trap cleanup TERM INT

echo "[node] waiting for shared SSH material"
for attempt in $(seq 1 120); do
    if [[ -s /keys/id_ed25519 && -s /keys/id_ed25519.pub && -s /keys/known_hosts && -s /keys/ready ]]; then
        break
    fi
    if [[ "$attempt" -eq 120 ]]; then
        echo "[node] ERROR: shared SSH material not ready" >&2
        exit 1
    fi
    sleep 1
done

install -d -m 700 -o mpiuser -g mpiuser /home/mpiuser/.ssh
install -m 600 -o mpiuser -g mpiuser /keys/id_ed25519 /home/mpiuser/.ssh/id_ed25519
install -m 644 -o mpiuser -g mpiuser /keys/id_ed25519.pub /home/mpiuser/.ssh/id_ed25519.pub
install -m 600 -o mpiuser -g mpiuser /keys/id_ed25519.pub /home/mpiuser/.ssh/authorized_keys
install -m 644 -o mpiuser -g mpiuser /keys/known_hosts /home/mpiuser/.ssh/known_hosts

cat > /home/mpiuser/.ssh/config <<'EOF'
Host *
    User mpiuser
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    StrictHostKeyChecking yes
    UserKnownHostsFile ~/.ssh/known_hosts
    BatchMode yes
    ConnectTimeout 10
EOF
chown mpiuser:mpiuser /home/mpiuser/.ssh/config
chmod 600 /home/mpiuser/.ssh/config

echo "[node] SSH material installed for mpiuser"

# --- Backend HTTP (solo en el nodo master, con MAIZVISION_START_BACKEND=1) -----
if [[ "${MAIZVISION_START_BACKEND:-0}" == "1" ]]; then
    RUN_BACKEND="$REPO/scripts/backend/run_backend.sh"
    if [[ ! -f "$RUN_BACKEND" ]]; then
        echo "[node] ERROR: no se encuentra $RUN_BACKEND" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$BACKEND_LOG")"
    echo "[node] starting MaizVision backend (log: $BACKEND_LOG)"
    setsid bash "$RUN_BACKEND" >> "$BACKEND_LOG" 2>&1 < /dev/null &
    BACKEND_PID=$!
    echo "[node] backend launcher pid=$BACKEND_PID"
fi

# El contenedor permanece vivo mientras vivan sshd y el backend.
# Si el backend cae, el contenedor termina y Docker lo reinicia (restart: unless-stopped).
while true; do
    if ! kill -0 "$SSHD_PID" 2>/dev/null; then
        echo "[node] sshd exited" >&2
        SHUTDOWN=1
        break
    fi
    if [[ -n "$BACKEND_PID" ]] && ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "[node] backend exited unexpectedly" >&2
        break
    fi
    if [[ "$SHUTDOWN" -eq 1 ]]; then
        break
    fi
    sleep 5
done

wait "$SSHD_PID" 2>/dev/null || true
exit 0
