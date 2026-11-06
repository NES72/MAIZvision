# Benchmark global — H2-5

Configuración: 20.000 muestras de entrenamiento, 32 características, semilla 42.

| Test | Secuencial (ms) | OpenMP 2 (ms) | OpenMP 4 (ms) | MPI (ms) | Híbrido (ms) |
|---:|---:|---:|---:|---:|---:|
| 4.000 | 0.424757 | 0.243532 | 0.188025 | 0.770501 | 1.29047 |
| 20.000 | 2.36721 | 1.27697 | 0.924522 | 5.84067 | 6.55946 |
| 100.000 | 12.2293 | 6.75009 | 4.85444 | 18.9297 | 16.615 |
| 250.000 | 29.8286 | 16.9024 | 34.0625 | 32.9966 | 40.4674 |

Speedup respecto a secuencial:

| Test | OpenMP 2 | OpenMP 4 | MPI | Híbrido |
|---:|---:|---:|---:|---:|
| 4.000 | 1.744 | 2.259 | 0.551 | 0.329 |
| 20.000 | 1.854 | 2.560 | 0.405 | 0.361 |
| 100.000 | 1.812 | 2.519 | 0.646 | 0.736 |
| 250.000 | 1.765 | 0.876 | 0.904 | 0.737 |

Todas las versiones produjeron las mismas predicciones para cada tamaño.
