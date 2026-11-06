# Hito 2 — H2-4: distribución con MPI

## 1. Objetivo de MPI

Distribuir la clasificación del Nearest Centroid entre los tres nodos del clúster: `master`, `worker1` y `worker2`. El maestro genera y entrena, distribuye las muestras de prueba, los workers clasifican sus bloques y el maestro reconstruye las predicciones para calcular las métricas globales.

## 2. Arquitectura master-worker

- Rank 0 = `master`: genera datos, entrena centroides, distribuye muestras, reúne predicciones y calcula métricas.
- Rank 1 = `worker1`: recibe centroides y su bloque de muestras, clasifica y devuelve predicciones.
- Rank 2 = `worker2`: igual que el rank 1.

La versión secuencial y la versión OpenMP permanecen intactas. Esta etapa no implementa la versión híbrida.

## 3. Función de cada rank

El maestro también clasifica su propio bloque. Ningún worker calcula métricas globales por separado; solo el maestro evalúa el conjunto completo.

## 4. Distribución de muestras

Se usa una distribución equilibrada por bloques. Para 4.000 muestras y tres procesos:

- Rank 0: 1.334 muestras.
- Rank 1: 1.333 muestras.
- Rank 2: 1.333 muestras.

La función `computeBlockDistribution` calcula `counts` y `displacements` y funciona también con resto y con menos muestras que procesos.

## 5. Comunicación entre procesos

Se utilizan:

- `MPI_Init`, `MPI_Finalize`.
- `MPI_Comm_rank`, `MPI_Comm_size`.
- `MPI_Bcast` para dimensiones y centroides.
- `MPI_Scatterv` para distribuir características.
- `MPI_Gatherv` para reunir predicciones.
- `MPI_Reduce` con `MPI_MAX` para el tiempo máximo de clasificación.
- `MPI_Wtime` para medir distribución, clasificación y recolección.
- `MPI_Abort` ante argumentos inválidos.

## 6. Uso de `MPI_Scatterv` y `MPI_Gatherv`

Se distribuyen vectores planos `double` con las 32 características de cada muestra. `MPI_Scatterv` envía a cada proceso su bloque. Cada proceso clasifica su bloque y `MPI_Gatherv` coloca las predicciones en las posiciones originales, conservando el orden de las muestras.

## 7. Transferencia de centroides

El maestro entrena los cinco centroides y los transmite con `MPI_Bcast` como vector plano de `5 × 32` doubles. Todos los procesos reconstruyen los mismos centroides.

## 8. Compilación

Dentro de `master`, desde el repositorio montado en solo lectura:

```bash
cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/maizvision-build -j2
ctest --test-dir /tmp/maizvision-build --output-on-failure
```

CMake usa `find_package(MPI REQUIRED COMPONENTS CXX)` y enlaza `MPI::MPI_CXX`.

## 9. Ejecución

El ejecutable se compila en `master`, se copia a los workers con `scp` y se verifican los hashes SHA-256.

```bash
cp /tmp/maizvision-build/maizvision_mpi /tmp/maizvision_mpi
scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker1:/tmp/maizvision_mpi
scp /tmp/maizvision-build/maizvision_mpi mpiuser@worker2:/tmp/maizvision_mpi
sha256sum /tmp/maizvision_mpi
ssh mpiuser@worker1 sha256sum /tmp/maizvision_mpi
ssh mpiuser@worker2 sha256sum /tmp/maizvision_mpi
mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_mpi --train 20000 --test 4000 --seed 42 --features 32
```

Hash SHA-256 verificado en los tres nodos:

`b2b140d719b58a8909e5590c513aa88d92b2474c2f0b177c967ee4768acb16b1`

La salida confirma:

```text
Rank 0 -> master
Rank 1 -> worker1
Rank 2 -> worker2
```

Los procesos se ejecutan como `mpiuser`; no se usa `--allow-run-as-root`.

## 10. Pruebas

CTest: **8/8 PASS**.

Las pruebas nuevas comprueban:

- Distribución para 4.000 muestras en 3 procesos.
- Distribución con resto.
- Distribución con menos muestras que procesos.
- Reconstrucción del orden original.
- Equivalencia con el clasificador secuencial usando bloques.
- Matriz de confusión y accuracy reales.
- Bloque vacío.
- Rechazo de cero procesos.

La ejecución distribuida real se validó además con el script `scripts/mpi/run_mpi.sh`.

## 11. Resultados reales

Configuración de referencia: 20.000 de entrenamiento, 4.000 de prueba, 32 características, semilla 42.

- Correctas: `3996`
- Incorrectas: `4`
- Accuracy: `0.999`

Matriz de confusión real:

```text
799	1	0	0	0
0	800	0	0	0
0	0	798	2	0
0	0	0	799	1
0	0	0	0	800
```

Tiempos MPI en esa ejecución:

- Generación: `26.8699 ms`
- Distribución: `0.581894 ms`
- Clasificación local del rank 0: `0.163027 ms`
- Clasificación máxima entre ranks: `0.163027 ms`
- Recolección: `0.006301 ms`
- Total del programa: `41.7867 ms`

El total del programa incluye generación y entrenamiento en el maestro, por lo que no debe compararse directamente con el tiempo de clasificación secuencial.

La medición corregida en H2-5 añade barreras MPI y reporta `distributed_ms` como tiempo de pared de extremo a extremo desde el inicio de `MPI_Scatterv` hasta el final de `MPI_Gatherv` en el rank 0. Los tiempos por componente son duraciones locales y no tienen por qué sumar exactamente a `distributed_ms` por la sincronización.

## 12. Comparación con secuencial y OpenMP

En el benchmark de 4.000 muestras:

- Secuencial mediana: `0.434887 ms`
- OpenMP 2 hilos mediana: `0.251151 ms`
- OpenMP 4 hilos mediana: `0.176636 ms`
- MPI máximo de clasificación: `0.239347 ms`
- MPI distribución + clasificación máxima + recolección: `2.336165 ms`

Por tanto, el tiempo distribuido total de MPI fue mayor que la clasificación secuencial por el overhead de distribución y recolección. No se afirma que MPI sea más rápido.

En 20.000 muestras:

- Secuencial mediana: `2.52991 ms`
- OpenMP 2 hilos mediana: `1.31836 ms`
- OpenMP 4 hilos mediana: `0.931486 ms`
- MPI distribución + clasificación máxima + recolección: `6.978196 ms`

En 100.000 muestras:

- Secuencial mediana: `11.8563 ms`
- OpenMP 2 hilos mediana: `6.89698 ms`
- OpenMP 4 hilos mediana: `5.30146 ms`
- MPI distribución + clasificación máxima + recolección: `21.7645 ms`

En 250.000 muestras:

- Secuencial mediana: `31.1212 ms`
- OpenMP 2 hilos mediana: `16.9826 ms`
- OpenMP 4 hilos mediana: `24.2212 ms`
- MPI distribución + clasificación máxima + recolección: `43.8584 ms`

El overhead de comunicación superó el beneficio de repartir la clasificación entre tres procesos en este entorno local.

## 13. Speedup y eficiencia

Si se usa como referencia el tiempo de clasificación secuencial y como tiempo MPI la suma distribución + clasificación máxima + recolección, el speedup MPI fue menor que 1 en todos los tamaños medidos. Por ejemplo, para 100.000 muestras: `11.8563 / 21.7645 = 0.545`, con eficiencia `0.545 / 3 = 0.182`.

Esto no significa que la distribución sea incorrecta; significa que, para este problema y este hardware virtual, la comunicación cuesta más que la clasificación ahorrada.

## 14. Overhead de comunicación

La distribución crece con el tamaño del conjunto de prueba porque hay que enviar las 32 características de cada muestra. La recolección es pequeña porque solo devuelve una etiqueta por muestra. El cuello de botella es `MPI_Scatterv`.

## 15. Limitaciones del entorno local

Los tres contenedores comparten el mismo equipo físico; son nodos virtuales, no tres máquinas independientes. Los workers tienen 512 MiB y 1 CPU cada uno; `master` tiene 1 GiB y 2 CPU. Los límites no se modificaron.

La versión híbrida MPI + OpenMP queda para una etapa posterior.
