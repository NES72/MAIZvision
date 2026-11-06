#!/usr/bin/env bash
set -euo pipefail

HOST_KEY_DIR="${HOST_KEY_DIR:-/etc/ssh/host_keys}"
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
    kill "$SSHD_PID" 2>/dev/null || true
    wait "$SSHD_PID" 2>/dev/null || true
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
wait "$SSHD_PID"
