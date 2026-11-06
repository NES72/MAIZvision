# Hito 2 — H2-3: paralelización con OpenMP

## 1. Objetivo de OpenMP

Paralelizar la clasificación del baseline Nearest Centroid con hilos dentro del contenedor `master`, manteniendo exactamente las mismas predicciones que la versión secuencial.

## 2. Diferencia entre versión secuencial y paralela

La versión secuencial está en `maizvision_sequential`. La versión OpenMP está en `maizvision_openmp`. Ambas usan los mismos datos sintéticos, el mismo entrenamiento, los mismos centroides, la misma distancia euclidiana y el mismo criterio de desempate. La única diferencia es la distribución de la clasificación entre hilos.

La versión secuencial se mantiene intacta como baseline.

## 3. Qué bucle se paralelizó

Solo se paralelizó el bucle de clasificación. No se modificó la generación de datos ni el entrenamiento.

La función `predictBatchOpenMP` en `src/openmp/centroid_classifier_omp.cpp` usa:

```cpp
#pragma omp parallel for schedule(static) num_threads(requestedThreads)
```

Cada iteración clasifica una muestra de prueba de forma independiente.

## 4. Cómo se distribuyen las muestras entre hilos

OpenMP reparte el rango de índices de la muestra de prueba entre los hilos. Cada hilo procesa un bloque contiguo de posiciones. No hay dependencias entre iteraciones porque cada muestra se clasifica sin leer ni escribir resultados de otras muestras.

## 5. Cómo se evita la condición de carrera

- Los centroides se comparten en solo lectura.
- Cada hilo escribe únicamente en `predictions[i]` para el índice `i` que está procesando.
- No hay acumulaciones globales ni escrituras simultáneas en la misma posición.
- La distancia euclidiana y el desempate por índice menor se reutilizan sin cambios.

Por eso las predicciones OpenMP coinciden exactamente con las secuenciales.

## 6. Cómo se configuran los hilos

El ejecutable acepta `--threads`. Se validaron `--threads 1`, `--threads 2` y `--threads 4`.

La salida registra:

- `requested_threads`: hilos solicitados.
- `actual_threads`: hilos realmente utilizados.
- `openmp_version`: versión OpenMP detectada en el programa.

En la validación se obtuvo `actual_threads` igual al valor solicitado y OpenMP `201511` (versión 4.5).

## 7. Cómo se compila

Desde PowerShell se puede usar el script `scripts/benchmark/run_openmp.ps1`. Desde el contenedor `master`:

```bash
cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/maizvision-build -j2
```

CMake detecta OpenMP con `find_package(OpenMP REQUIRED)` y enlaza `OpenMP::OpenMP_CXX`.

## 8. Cómo se ejecutan las pruebas

```bash
ctest --test-dir /tmp/maizvision-build --output-on-failure
```

Resultado real: **7/7 CTest PASS**.

Las pruebas de equivalencia comparan:

- OpenMP con 1, 2 y 4 hilos contra la versión secuencial.
- Matriz de confusión.
- Accuracy.
- Muestras con cantidades no divisibles por el número de hilos.
- Cero muestras.
- Repetibilidad.

## 9. Resultados reales del benchmark

El benchmark `maizvision_benchmark` genera una vez los datos y entrena una vez. Después mide solo la clasificación repetida veces, con una ejecución de calentamiento implícita en la primera medición útil y 11 repeticiones registradas.

Configuración: 20.000 muestras de entrenamiento, 32 características, semilla 42.

### 4.000 muestras de prueba

| Config | Mediana (ms) | Speedup | Eficiencia |
|---|---:|---:|---:|
| Secuencial | 0.449274 | 1.000 | 1.000 |
| OpenMP 1 | 0.479279 | 0.937 | 0.937 |
| OpenMP 2 | 0.250041 | 1.797 | 0.898 |
| OpenMP 4 | 0.122820 | 3.658 | 0.914 |

Accuracy: 0.999. Equivalencia: sí.

### 20.000 muestras de prueba

| Config | Mediana (ms) | Speedup | Eficiencia |
|---|---:|---:|---:|
| Secuencial | 2.4359 | 1.000 | 1.000 |
| OpenMP 1 | 2.46541 | 0.988 | 0.988 |
| OpenMP 2 | 1.2128 | 2.008 | 1.004 |
| OpenMP 4 | 0.720319 | 3.382 | 0.845 |

Accuracy: 0.99905. Equivalencia: sí.

### 100.000 muestras de prueba

| Config | Mediana (ms) | Speedup | Eficiencia |
|---|---:|---:|---:|
| Secuencial | 11.1113 | 1.000 | 1.000 |
| OpenMP 1 | 13.4575 | 0.826 | 0.826 |
| OpenMP 2 | 8.70413 | 1.277 | 0.638 |
| OpenMP 4 | 5.21316 | 2.131 | 0.533 |

Accuracy: 0.99923. Equivalencia: sí.

### 250.000 muestras de prueba

| Config | Mediana (ms) | Speedup | Eficiencia |
|---|---:|---:|---:|
| Secuencial | 27.722 | 1.000 | 1.000 |
| OpenMP 1 | 30.046 | 0.923 | 0.923 |
| OpenMP 2 | 16.8249 | 1.648 | 0.824 |
| OpenMP 4 | 30.3799 | 0.913 | 0.228 |

Accuracy: 0.999156. Equivalencia: sí.

La configuración de 250.000 muestras con 4 hilos mostró alta variabilidad (máximo 101.226 ms); por eso su speedup mediano quedó por debajo de 1. No se afirma que 4 hilos sean siempre mejores.

## 10. Tabla de tiempos y speedup

El speedup se calculó como `T_secuencial / T_OpenMP(p)` usando medianas, y la eficiencia como `Speedup / p`.

## 11. Eficiencia por número de hilos

- Con 4.000 y 20.000 muestras, 2 y 4 hilos redujeron el tiempo de clasificación.
- Con 100.000 muestras, 4 hilos aún mejoraron, pero con menor eficiencia.
- Con 250.000 muestras, 4 hilos no mejoraron la mediana; 2 hilos sí.
- OpenMP con 1 hilo fue ligeramente más lento que la versión secuencial por el overhead de apertura del equipo de hilos.

## 12. Limitaciones del hardware y de Docker

El contenedor `master` está limitado a 2 CPU y 1 GiB, aunque dentro del contenedor `nproc` puede mostrar más CPUs del host. Pedir 4 hilos puede ayudar en este problema, pero también puede sufrir sobresuscripción y variabilidad. Los límites no se modificaron.

La clasificación con 4.000 muestras tarda menos de 1 ms, por lo que el overhead de OpenMP es relevante. Los tamaños mayores dieron mediciones más estables, salvo la variabilidad observada con 250.000 muestras y 4 hilos.

## 13. Conclusiones

H2-3 quedó implementado y validado:

- La versión OpenMP produce exactamente las mismas predicciones que la secuencial.
- La matriz de confusión de referencia se mantuvo: 3996 correctas, 4 incorrectas, accuracy 0.999.
- CTest pasó 7/7.
- El benchmark separó la clasificación de la generación y el entrenamiento.
- OpenMP mejoró el tiempo en varias configuraciones, pero el speedup no fue uniforme; se reportaron los valores reales sin asumir mejora automática.

Pendiente para H2-4: implementar MPI con el mismo baseline y comparar la distribución entre nodos contra esta referencia OpenMP.
