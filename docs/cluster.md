# Clúster Docker — H2-1

Clúster local de tres nodos para ejecutar y comparar cargas OpenMP y OpenMPI en MaízVision. Está pensado para una HP con 8 GB de RAM y Docker Desktop con unos 3,74 GiB de memoria asignada.

## 1. Topología

```text
                    red bridge maizvision_net (172.28.0.0/24)
                    ┌──────────────────────────────────────┐
                    │                                      │
              ┌─────┴─────┐          ┌──────────────┐      │
              │  master   │          │   worker1    │      │
              │ 1 GB/2CPU │          │ 512 MB/1CPU  │      │
              └─────┬─────┘          └──────┬───────┘      │
                    │                       │              │
                    │        ┌──────────────┴───────┐      │
                    │        │       worker2        │      │
                    │        │     512 MB/1CPU      │      │
                    │        └──────────────────────┘      │
                    │                                      │
              ┌─────┴──────────────────────────────────────┴─────┐
              │ ssh-init (one-shot): genera clave ed25519,      │
              │ publica known_hosts y termina                   │
              └─────────────────────────────────────────────────┘
```

El puerto **8000 del backend HTTP** sí se publica en el host (`8000:8000` en `compose.yaml`):
la interfaz web del navegador lo consume en `http://localhost:8000/api`. El puerto **22 (SSH) no se
publica**: el acceso a los nodos se hace con `docker compose exec`.

## 2. Archivos

| Archivo | Función |
|---------|---------|
| `compose.yaml` | Servicios, red, volúmenes, límites, variables de entorno y healthchecks. |
| `infrastructure/docker/Dockerfile` | Imagen Ubuntu 24.04 con GCC/G++ 13.3, CMake 3.28.3, OpenMP, OpenMPI 4.1.6, OpenCV 4.6.0, ONNX Runtime 1.31.1 y SSH. |
| `infrastructure/docker/sshd_config` | SSH sin contraseña, solo `mpiuser`, solo clave pública. |
| `infrastructure/docker/ssh-init.sh` | Genera la clave ed25519 compartida y `known_hosts`. |
| `infrastructure/docker/node-entrypoint.sh` | Arranca `sshd`, genera la host key del nodo, instala el material SSH y, en el nodo `master`, lanza el backend HTTP. |
| `scripts/backend/run_backend.sh` | Arranque reproducible del backend: espera el material SSH, compila si el código cambió, prepara el volumen `/cluster` y ejecuta el backend. |
| `scripts/backend/stage_backend.sh` | Copia el modelo ONNX y los ejecutables al volumen compartido `/cluster/fase27`. |
| `scripts/backend/start_backend.sh` | Control manual del backend (`start`, `stop`, `status`, `restart`) para depuración. |
| `infrastructure/docker/mpi_hostfile` | Tres slots, uno por nodo. |
| `tests/cluster/hello_cpp.cpp` | Comprueba que G++ compila y ejecuta. |
| `tests/cluster/hello_openmp.c` | Comprueba que GCC/OpenMP compila y ejecuta. |
| `tests/cluster/hello_mpi.c` | Comprueba que OpenMPI ejecuta un rank por nodo. |
| `tests/cluster/verify_cluster.sh` | Verificación integral: DNS, ICMP, SSH, GCC/G++, OpenMP y MPI. |
| `scripts/cluster/verify.ps1` | Lanzador de la verificación desde PowerShell. |

### Volúmenes

| Volumen | Uso |
|---------|-----|
| `maizvision_ssh_keys` | Clave privada/pública ed25519 y `known_hosts` compartido. |
| `maizvision_cluster_shared` | Binarios de prueba compartidos en `/cluster`. |
| `maizvision_master_ssh_host` | Host key persistente de `master`. |
| `maizvision_worker1_ssh_host` | Host key persistente de `worker1`. |
| `maizvision_worker2_ssh_host` | Host key persistente de `worker2`. |

Además, solo `master` monta el repositorio en modo solo lectura:

| Bind mount | Uso |
|-----------|-----|
| `.:/workspace/maizvision` | Código fuente visible en `/workspace/maizvision` solo dentro de `master`. La compilación se hace en `/tmp/maizvision-build` para no escribir en el repositorio montado. |

Las claves privadas viven en volúmenes Docker, no en el repositorio ni en el host. Los workers no montan el repositorio.

## 3. Requisitos

- Docker Desktop con Docker Compose v2.
- Al menos 2 GB libres dentro de la VM de Docker para los tres contenedores.
- Espacio en disco para la imagen y la caché de construcción.
- No se necesita instalar SSH, GCC/G++, CMake, OpenMPI ni OpenMP en Windows.

Antes de construir se recomienda comprobar recursos:

```powershell
docker info --format '{{.MemTotal}} {{.NCPU}}'
docker system df
```

No ejecutar `docker system prune` ni eliminar imágenes, contenedores o volúmenes ajenos al proyecto.

## 4. Inicio

Primera vez, o después de cambiar el Dockerfile:

```powershell
docker compose up -d --build
```

Inicio normal, con la imagen ya construida:

```powershell
docker compose up -d
```

Comprobar estado:

```powershell
docker compose ps
```

`ssh-init` debe terminar con código 0. Los tres nodos deben quedar `healthy`. Si `ssh-init` falla, revisar:

```powershell
docker compose logs ssh-init
docker compose logs master
```

Entrar a `master` y compilar el proyecto desde el repositorio montado:

```powershell
docker compose exec -T master bash
```

Dentro del contenedor:

```bash
cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/maizvision-build -j2
ctest --test-dir /tmp/maizvision-build --output-on-failure
/tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
```

## 5. Verificación

Desde PowerShell:

```powershell
.\scripts\cluster\verify.ps1
```

Equivalente manual:

```powershell
docker compose exec -T -u mpiuser master bash /opt/maizvision/tests/cluster/verify_cluster.sh
```

La verificación comprueba realmente:

- Resolución DNS de `master`, `worker1` y `worker2`.
- Conectividad ICMP entre los tres nodos.
- SSH sin contraseña en las nueve combinaciones origen/destino.
- Presencia y compilación real con GCC y G++.
- Compilación y ejecución de un programa OpenMP con dos hilos.
- Compilación y ejecución de un programa MPI con tres ranks, uno por nodo.

La salida termina con una línea similar a:

```text
=== SUMMARY: PASS=... FAIL=0 ===
```

Si `FAIL` es distinto de cero, el script devuelve código de salida distinto de cero.

## 6. Detención

```powershell
docker compose down
```

Los volúmenes se conservan y las claves se reutilizan en el siguiente `up`.

Para borrar también las claves y el estado compartido:

```powershell
docker compose down -v
```

> `down -v` elimina los volúmenes del proyecto. En el siguiente arranque se generan claves nuevas y `known_hosts` nuevo. No afecta a volúmenes de otros proyectos.

## 7. Recursos y memoria

Límites iniciales:

| Servicio | CPU | Memoria | Swap |
|----------|-----|---------|------|
| `master` | 2.0 | 1 GB | 1 GB |
| `worker1` | 1.0 | 512 MB | 512 MB |
| `worker2` | 1.0 | 512 MB | 512 MB |
| `ssh-init` | 1.0 | 256 MB | 256 MB |

El total de los tres nodos es 2 GB, dentro de los 3,74 GiB de la VM. Aun así, el host tiene 8 GB y poca memoria libre; no ejecutar cargas pesadas en paralelo.

Comprobar consumo:

```powershell
docker stats --no-stream
```

Si la memoria disponible es insuficiente, detenerse y reducir la carga; no cambiar la configuración global de Docker Desktop/WSL2 sin autorización.

## 8. SSH y seguridad

- `ssh-init` genera una clave **ed25519** sin frase de paso para el usuario `mpiuser`.
- Cada nodo genera su propia host key ed25519 y la conserva en un volumen.
- `sshd` acepta solo autenticación por clave pública; contraseña y login de root están deshabilitados.
- El cliente SSH de `mpiuser` usa `StrictHostKeyChecking yes` y un `known_hosts` compartido.
- La red es interna; no hay puertos SSH publicados al host.
- Este diseño es para un clúster de laboratorio. Para producción se deben usar claves por nodo, un gestor de secretos y host keys verificadas fuera de banda.

## 9. Solución de problemas

| Síntoma | Causa probable | Acción |
|---------|----------------|--------|
| `ssh-init` no termina | Un nodo no abrió el puerto 22 | `docker compose ps`; revisar `docker compose logs master worker1 worker2` |
| Nodo en `unhealthy` | `sshd` no arrancó | `docker compose logs <nodo>`; comprobar `/etc/ssh/ssh_host_ed25519_key` |
| SSH pide contraseña | Falta `authorized_keys` o el volumen de claves | `docker compose down` y `up -d`; revisar logs de `ssh-init` |
| `Host key verification failed` | Cambió una host key y `known_hosts` quedó viejo | `docker compose down` y `up -d`; si persiste, `down -v` |
| MPI no arranca | SSH o binario no compartido | Ejecutar la verificación como `mpiuser`; comprobar `/cluster/hello_mpi` |
| `mpirun` como root | OpenMPI bloquea root por defecto | Ejecutar con `-u mpiuser` |
| Memoria insuficiente | Límites o host saturado | `docker stats`; detenerse y ajustar con autorización |
| El backend no responde | La primera compilación en el arranque tardó más que el `start_period` | `docker compose logs master`; ver `/cluster/fase27/backend.log` |
| `mpirun` falla al clasificar | El backend no encuentra `mpirun` o el hostfile | `GET /health` y revisar el bloque `mpi` de la respuesta |

## 10. Limitaciones actuales

- El clúster es local, sobre una sola máquina; no sustituye un clúster físico.
- La clave de usuario es compartida por los tres nodos para simplificar el laboratorio.
- Los binarios de prueba se compilan en `/cluster`, un volumen compartido.
- El repositorio se monta en solo lectura solo en `master`; los workers no reciben el código fuente.
- La compilación C++ debe hacerse en `/tmp/maizvision-build` porque el repositorio montado es de solo lectura.
- El backend HTTP vive **dentro** del contenedor `master`; por eso el healthcheck de `master` comprueba
  a la vez que SSH escucha y que `http://127.0.0.1:8000/health` responde.
- La comunicación entre contenedores sigue siendo **SSH + OpenMPI + volumen compartido**:
  todavía no existe un protocolo de aplicación propio entre etapas (`src/communication/` está vacío).
- Las pruebas de H2-1 no incluyen el algoritmo de MaízVision; el baseline secuencial está en H2-2 y la paralelización continúa en H2-3/H2-4.
