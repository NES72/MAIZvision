#!/usr/bin/env bash
# Inicia o detiene el backend HTTP del contenedor master.
# Uso (desde el contenedor master):
#   bash /workspace/maizvision/scripts/backend/start_backend.sh [start|stop|status]
set -uo pipefail

ACTION="${1:-start}"
STAGE="${MAIZVISION_STAGE:-/cluster/fase27}"
BINARY="$STAGE/bin/maizvision_backend"
LOG="$STAGE/backend.log"

status() {
    if pgrep -f "[m]aizvision_backend" > /dev/null; then
        echo "backend: en ejecucion"
        pgrep -a -f "[m]aizvision_backend"
    else
        echo "backend: detenido"
    fi
}

stop_backend() {
    pkill -f "[m]aizvision_backend" 2> /dev/null
    sleep 1
    echo "backend detenido"
}

start_backend() {
    if pgrep -f "[m]aizvision_backend" > /dev/null; then
        echo "El backend ya esta en ejecucion"
        return 0
    fi
    if [[ ! -x "$BINARY" ]]; then
        echo "No existe $BINARY. Ejecuta primero scripts/backend/stage_backend.sh" >&2
        exit 1
    fi
    su -s /bin/bash mpiuser -c "
        cd $STAGE
        setsid nohup $BINARY > $LOG 2>&1 < /dev/null &
        disown
    "
    sleep 2
    status
}

case "$ACTION" in
    start) start_backend ;;
    stop) stop_backend ;;
    status) status ;;
    restart)
        stop_backend
        start_backend
        ;;
    *)
        echo "Uso: $0 [start|stop|restart|status]" >&2
        exit 1
        ;;
esac
