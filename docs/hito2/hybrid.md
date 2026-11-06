# Hito 2 — H2-5: versión híbrida MPI + OpenMP

## 1. Arquitectura

La versión híbrida combina MPI entre nodos y OpenMP dentro de cada proceso:

- Rank 0 en `master`, rank 1 en `worker1`, rank 2 en `worker2`.
- Solo `master` genera datos y entrena centroides.
- Los centroides se difunden con `MPI_Bcast`.
- Las muestras de prueba se distribuyen con `MPI_Scatterv`.
- Cada rank clasifica su bloque con `#pragma omp parallel for`.
- El maestro reúne las predicciones con `MPI_Gatherv` y calcula las métricas globales.

Las versiones secuencial, OpenMP y MPI no fueron modificadas en comportamiento.

## 2. Distribución y comunicación

Se reutiliza la distribución equilibrada de H2-4: para 4.000 muestras quedan 1.334, 1.333 y 1.333 muestras. Se conservan `counts` y `displs`, el orden original y el manejo de bloques vacíos.

La distribución usa vectores planos `double` para las 32 características. La recolección usa un `int` por muestra.

## 3. Medición corregida de H2-4

Se encontraron estas inconsistencias en H2-4:

- Algunas tablas sumaban tiempos de ejecuciones distintas.
- No había barreras antes de medir distribución, clasificación y recolección.
- `MPI_Wtime` no está sincronizado entre nodos, por lo que comparar duraciones locales sin barreras era engañoso.

Corrección aplicada:

- Se añadió `MPI_Barrier` antes de la distribución.
- Se añadió `MPI_Barrier` después de la distribución y antes de la clasificación.
- Se añadió `MPI_Barrier` antes de la recolección.
- Se reporta `max_classification_ms` con `MPI_Reduce(MPI_MAX)`.
- Se reporta `distributed_ms`, que es el tiempo de pared desde el inicio de `MPI_Scatterv` hasta el final de `MPI_Gatherv` en el rank 0, con sincronización.

Definiciones usadas en H2-5:

1. Generación de datos.
2. Entrenamiento de centroides.
3. Distribución de muestras.
4. Clasificación.
5. Recolección de predicciones.
6. Tiempo distribuido de extremo a extremo (`distributed_ms`).
7. Tiempo total del programa.

Para speedup se comparan operaciones equivalentes:

- Secuencial: tiempo de clasificación.
- OpenMP: tiempo de clasificación.
- MPI: `distributed_ms`.
- Híbrido: `distributed_ms`.

No se mezcla el tiempo total del programa con el tiempo de clasificación.

## 4. Hilos OpenMP en la versión híbrida

Se configuraron 2 hilos OpenMP por rank en la validación. El programa registra:

- `requested_threads=2`
- `actual_threads=2`
- Ranks y nodos.

Los límites Docker no se modificaron: master 2 CPU, workers 1 CPU cada uno. Pedir 2 hilos por rank puede sobrecargar los workers, por lo que se documenta y no se afirma que la configuración híbrida sea siempre la mejor.

## 5. Resultados reales

Configuración: 20.000 de entrenamiento, 4.000 de prueba, 32 características, semilla 42.

- Rank 0 → master
- Rank 1 → worker1
- Rank 2 → worker2
- Correctas: `3996`
- Incorrectas: `4`
- Accuracy: `0.999`

Tiempos en la ejecución híbrida de referencia:

- Generación: `23.3526 ms`
- Distribución: `0.844211 ms`
- Clasificación máxima: `0.286738 ms`
- Recolección: `0.007201 ms`
- Distribuido de extremo a extremo: `1.29047 ms`
- Total del programa: `42.6151 ms`

El total del programa incluye generación y entrenamiento; por eso es mayor que el tiempo distribuido de clasificación.

## 6. Comparación global

Los resultados completos están en `results/benchmark_global.csv` y `results/benchmark_global.md`. Resumen de medianas:

| Test | Secuencial | OpenMP 2 | OpenMP 4 | MPI | Híbrido |
|---:|---:|---:|---:|---:|---:|
| 4.000 | 0.424757 ms | 0.243532 ms | 0.188025 ms | 0.770501 ms | 1.29047 ms |
| 20.000 | 2.36721 ms | 1.27697 ms | 0.924522 ms | 5.84067 ms | 6.55946 ms |
| 100.000 | 12.2293 ms | 6.75009 ms | 4.85444 ms | 18.9297 ms | 16.615 ms |
| 250.000 | 29.8286 ms | 16.9024 ms | 34.0625 ms | 32.9966 ms | 40.4674 ms |

Todas las versiones produjeron las mismas predicciones y accuracy para cada tamaño.

## 7. Conclusiones

- OpenMP fue la opción más rápida en esta máquina cuando el trabajo era suficientemente grande y no dominaba el overhead.
- MPI y la versión híbrida no superaron a la clasificación secuencial en tiempo distribuido porque la comunicación es cara para este problema y los tres nodos comparten el mismo hardware físico.
- La versión híbrida es correcta y reproducible, pero no fue la más rápida.

Pendiente: demostración final con las cuatro versiones y documentación global.
