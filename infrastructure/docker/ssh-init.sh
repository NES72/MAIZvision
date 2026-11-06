#!/usr/bin/env bash
set -euo pipefail

KEY_DIR="${KEY_DIR:-/keys}"
mkdir -p "$KEY_DIR"
chmod 755 "$KEY_DIR"

if [[ ! -s "$KEY_DIR/id_ed25519" ]]; then
    rm -f "$KEY_DIR/id_ed25519" "$KEY_DIR/id_ed25519.pub"
    ssh-keygen -q -t ed25519 -N "" -C "maizvision-cluster" -f "$KEY_DIR/id_ed25519"
    echo "[ssh-init] generated ed25519 user key"
else
    echo "[ssh-init] reusing ed25519 user key"
fi

chmod 600 "$KEY_DIR/id_ed25519"
chmod 644 "$KEY_DIR/id_ed25519.pub"

rm -f "$KEY_DIR/known_hosts" "$KEY_DIR/ready"
: > "$KEY_DIR/known_hosts"

for host in master worker1 worker2; do
    echo "[ssh-init] scanning $host"
    scanned=""
    for attempt in $(seq 1 60); do
        tmp="$(mktemp)"
        if ssh-keyscan -T 5 -H "$host" >"$tmp" 2>/dev/null && [[ -s "$tmp" ]]; then
            scanned="$tmp"
            break
        fi
        rm -f "$tmp"
        if [[ "$attempt" -eq 60 ]]; then
            echo "[ssh-init] ERROR: could not scan $host" >&2
            exit 1
        fi
        sleep 2
    done
    cat "$scanned" >>"$KEY_DIR/known_hosts"
    rm -f "$scanned"
done

grep -v '^[[:space:]]*$' "$KEY_DIR/known_hosts" | sort -u >"$KEY_DIR/known_hosts.tmp" || true
mv "$KEY_DIR/known_hosts.tmp" "$KEY_DIR/known_hosts"
chmod 644 "$KEY_DIR/known_hosts"

date -u +"%Y-%m-%dT%H:%M:%SZ" >"$KEY_DIR/ready"
chmod 644 "$KEY_DIR/ready"
echo "[ssh-init] ready"
