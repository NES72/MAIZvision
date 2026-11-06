# Demo de 10 minutos — Hito 2

## Minuto 0–1: problema y objetivo

Se mostrará un clasificador Nearest Centroid con datos sintéticos. El objetivo es comparar secuencial, OpenMP, MPI e híbrido con las mismas predicciones y métricas.

## Minuto 1–2: arquitectura y hardware

- Clúster Docker con `master`, `worker1` y `worker2`.
- Imagen `maizvision/cluster:24.04`.
- Límites: master 1 GiB/2 CPU; workers 512 MiB/1 CPU.
- El repo se monta en solo lectura en `/workspace/maizvision` solo en `master`.

## Minuto 2–3: iniciar los tres nodos

```powershell
docker compose up -d
docker compose ps
```

Salida esperada: tres nodos `healthy` y `ssh-init` en `Exited (0)`.

## Minuto 3–4: verificar conectividad y MPI

```powershell
.\scripts\cluster\verify.ps1
```

Salida esperada: `PASS=14 FAIL=0`.

## Minuto 4–5: ejecutar la versión secuencial

```powershell
docker compose exec -T master bash -c '
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  /tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
'
```

Salida esperada: accuracy `0.999`, matriz con 3996 correctas y 4 incorrectas.

## Minuto 5–6: ejecutar OpenMP

```powershell
docker compose exec -T master bash -c '/tmp/maizvision-build/maizvision_openmp --train 20000 --test 4000 --seed 42 --features 32 --threads 2'
```

Salida esperada: mismas predicciones que la versión secuencial.

## Minuto 6–7: ejecutar MPI

```powershell
docker compose exec -T -u mpiuser master bash -c '
  cp /tmp/maizvision-build/maizvision_mpi /tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker1:/tmp/maizvision_mpi
  scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker2:/tmp/maizvision_mpi
  mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_mpi --train 20000 --test 4000 --seed 42 --features 32
'
```

Salida esperada: Rank 0→master, Rank 1→worker1, Rank 2→worker2 y la misma accuracy.

## Minuto 7–8: ejecutar la versión híbrida

```powershell
docker compose exec -T -u mpiuser master bash -c '
  cp /tmp/maizvision-build/maizvision_hybrid /tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker1:/tmp/maizvision_hybrid
  scp /tmp/maizvision-build/maizvision_hybrid mpiuser@worker2:/tmp/maizvision_hybrid
  mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_hybrid --train 20000 --test 4000 --seed 42 --features 32 --threads 2
'
```

Salida esperada: mismos resultados, con clasificación local paralela por OpenMP.

## Minuto 8–9: comparar resultados y recursos

Mostrar `results/benchmark_global.csv` y explicar:

- OpenMP fue el más rápido en varias configuraciones.
- MPI e híbrido quedaron por debajo de la versión secuencial en tiempo distribuido.
- El overhead de comunicación superó el beneficio para este problema pequeño y este hardware virtual.

## Minuto 9–10: conclusiones y limitaciones

- Las cuatro versiones producen las mismas predicciones.
- Los datos son sintéticos; no prueban detección real de enfermedades.
- El Hito 2 deja un baseline reproducible para futuras mejoras.
