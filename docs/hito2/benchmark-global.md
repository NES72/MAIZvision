# Hito 2 — Benchmark global (H2-5)

## Configuración

- Entrenamiento: 20.000 muestras.
- Semilla: 42.
- Características: 32.
- Clases: 5.
- Repeticiones: 11 por configuración en `maizvision_benchmark`.
- MPI e híbrido: 1 ejecución por tamaño con tiempos distribuidos medidos con `MPI_Wtime` y barreras.
- OpenMP: 2 y 4 hilos.
- Híbrido: 3 ranks MPI con 2 hilos OpenMP por rank.

## Tiempos medianos

| Test | Secuencial | OpenMP 2 | OpenMP 4 | MPI | Híbrido |
|---:|---:|---:|---:|---:|---:|
| 4.000 | 0.424757 ms | 0.243532 ms | 0.188025 ms | 0.770501 ms | 1.29047 ms |
| 20.000 | 2.36721 ms | 1.27697 ms | 0.924522 ms | 5.84067 ms | 6.55946 ms |
| 100.000 | 12.2293 ms | 6.75009 ms | 4.85444 ms | 18.9297 ms | 16.615 ms |
| 250.000 | 29.8286 ms | 16.9024 ms | 34.0625 ms | 32.9966 ms | 40.4674 ms |

## Speedup

Speedup = tiempo secuencial / tiempo paralelo. Para MPI e híbrido, el tiempo paralelo es `distributed_ms`, no el tiempo total del programa.

| Test | OpenMP 2 | OpenMP 4 | MPI | Híbrido |
|---:|---:|---:|---:|---:|
| 4.000 | 1.744 | 2.259 | 0.551 | 0.329 |
| 20.000 | 1.854 | 2.560 | 0.405 | 0.361 |
| 100.000 | 1.812 | 2.519 | 0.646 | 0.736 |
| 250.000 | 1.765 | 0.876 | 0.904 | 0.737 |

## Eficiencia

- OpenMP: `Speedup / hilos`.
- MPI: `Speedup / ranks`.
- Híbrido: `Speedup / (ranks × threads_per_rank)`. En las mediciones, `ranks × threads_per_rank = 3 × 2 = 6`. Este denominador cuenta procesos e hilos solicitados, no CPU físicas disponibles; por eso debe interpretarse con cautela porque los límites Docker son master 2 CPU y workers 1 CPU cada uno.

## Comunicación

La comunicación es `distribution_ms + gather_ms`. Crece con el tamaño de prueba porque `MPI_Scatterv` envía 32 doubles por muestra. Por eso MPI e híbrido quedaron por debajo de la versión secuencial en tiempo distribuido.

## Archivos

- `results/benchmark_global.csv`
- `results/benchmark_global.md`

Ambos contienen la misma tabla resumida para que los resultados sean reproducibles sin ejecutar el benchmark.

## Limitaciones

- Los tres nodos comparten el mismo equipo físico; no son máquinas independientes.
- El contenedor `master` tiene 2 CPU; pedir 4 hilos OpenMP puede sobrecargar.
- Los trabajadores tienen 1 CPU cada uno; pedir 2 hilos por rank en la versión híbrida también puede sobrecargar.
- La clasificación es pequeña y el overhead de MPI es alto.
- Los datos son sintéticos; la accuracy no prueba detección real de enfermedades.
