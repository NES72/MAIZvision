$ErrorActionPreference = "Stop"

docker compose ps
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

docker compose exec -T -u mpiuser master bash /opt/maizvision/tests/cluster/verify_cluster.sh
exit $LASTEXITCODE
