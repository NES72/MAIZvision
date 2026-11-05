# Plan de desarrollo — MaízVision

Plan por etapas. Cada etapa tiene entregables y un criterio de aceptación verificable. **No se avanza sin aprobación de la etapa anterior.**

---

## Etapa 1 — Estructura y documentación (completada — aprobada)

**Objetivo:** dejar la base del repositorio limpia y documentada.

Entregables:
- Árbol de carpetas completo.
- `README.md`, `docs/architecture.md`, `docs/database.md`, `docs/development-plan.md`.
- `dataset/README.md`, `models/README.md`.
- `.gitignore`, `requirements.txt`, `CMakeLists.txt`, `.env.example`.

Criterio de aceptación:
- La estructura existe y es coherente con el plan.
- No se instaló nada ni se entrenó ningún modelo.
- El usuario revisa y aprueba.

---

## Etapa 2 — Preparar entorno Python y C++

**Objetivo:** tener toolchains funcionales y reproducibles.

Tareas:
- Elegir versión de Python (evaluar 3.11/3.12 por compatibilidad con PyTorch).
- Crear `.venv` e instalar `requirements.txt`.
- Instalar CMake y un compilador C++ (MSVC Build Tools o MinGW-w64).
- Instalar OpenCV (C++) y ONNX Runtime (C++).
- Verificar compilación de un `hola mundo` con CMake.

Entregables:
- Entorno reproducible documentado.
- Compilación de prueba exitosa.

Criterio de aceptación:
- `python -c "import ultralytics"` funciona.
- `cmake --version` y el compilador responden.
- Un ejecutable de prueba compila y corre.

### Estado real del entorno (diagnóstico 2026-11-05)

Diagnóstico ejecutado en Windows 10 Pro 22H2 (build 19045, x64), Intel Core i5-10210U (4 núcleos / 8 hilos), 7.83 GB de RAM, GPU AMD Radeon 530 (2 GB) + Intel UHD (sin CUDA).

| Herramienta | Versión detectada | Estado | Acción |
|-------------|-------------------|--------|--------|
| Windows | 10 Pro 22H2 (19045) | OK | Ninguna |
| Python | 3.14.0 y 3.12.10 | 3.12 instalada; 3.14 intacta | Usar `py -3.12` / `.venv` |
| pip | 26.2.2 (3.14) / 25.0.1 (`.venv`) | OK | Usar el pip del `.venv` |
| `.venv` | Python 3.12.10, pip 25.0.1 | Creado | Activar con `.venv\Scripts\Activate.ps1` |
| Git | 2.50.1 | OK | Ninguna |
| CMake | 4.4.4 (ZIP portable) | Instalado, fuera del PATH persistente | Añadir al PATH o usar ruta completa |
| Compilador C++ (MSVC) | No instalado (no hay VS ni Build Tools) | Faltante | Instalar VS Build Tools 2022 + Windows SDK |
| MinGW-w64 | No instalado | Alternativa | No recomendado: OpenCV/ORT prebuilt son MSVC |
| OpenCV (C++) | No instalado | Faltante | Usar binarios prebuilt de Windows |
| ONNX Runtime (C++) | No instalado | Faltante | Usar release prebuilt x64 |
| OpenMP | No (viene con MSVC) | Pendiente | Activar `/openmp` al compilar |
| OpenMPI | No instalado | Sin soporte nativo en Windows | Usar WSL2/Ubuntu o contenedor Linux |
| Docker | 29.4.3 (daemon detenido) | Instalado | Arrancar Docker Desktop cuando se use |
| WSL 2 | 3.0.1.0, kernel 6.18 | OK, solo distro `docker-desktop` | Instalar Ubuntu 22.04/24.04 |
| vcpkg | No instalado | Opcional | No recomendado (compilación larga en i5) |
| GPU | Radeon 530 2 GB / Intel UHD | Sin CUDA | Entrenar en CPU limitado o Google Colab |
| Disco | C: 50.6 GB libre · D: 291.3 GB libre | OK | Instalar herramientas pesadas en D: |

Decisiones derivadas:

- Python: 3.12 (compatible con PyTorch, Ultralytics y ONNX Runtime).
- C++: MSVC Build Tools 2022 (única vía cómoda con OpenCV y ONNX Runtime prebuilt en Windows).
- MPI: se desarrollará y medirá en Ubuntu sobre WSL2; la cámara se mantiene en Windows nativo.
- Entrenamiento: YOLO11n en CPU local o Google Colab por la RAM y la ausencia de CUDA.

Actualización (Etapa 2.1): Python 3.12.10, el `.venv` y CMake 4.4.4 portable ya fueron instalados y verificados. El resto de la tabla sigue siendo el estado detectado, sin instalar. El instalador de CMake por winget se colgó; se usó el ZIP portable oficial.

---

## Etapa 3 — Verificar y preparar el dataset

**Objetivo:** validar el dataset local antes de entrenar.

Tareas:
- Confirmar ruta de `data.yaml` y estructura `train/ valid/ test/`.
- Verificar conteos por split y por clase.
- Revisar formato de etiquetas YOLO (`class cx cy w h`).
- Documentar la interpretación real de las anotaciones.
- **No modificar** las etiquetas originales.

Entregables:
- Reporte de validación del dataset (sin inventar cifras).
- Script de verificación en `python/dataset/`.

Criterio de aceptación:
- El reporte coincide con los archivos reales.
- No hay etiquetas corruptas sin documentar.

---

## Etapa 4 — Entrenar YOLO11n y evaluar

**Objetivo:** obtener un modelo base funcional con recursos limitados.

Tareas:
- Configurar entrenamiento con YOLO11n e `INPUT_SIZE=640`.
- Usar Google Colab si el equipo local no alcanza.
- Registrar hiperparámetros y semillas.
- Evaluar en `valid` y `test` con métricas reales.

Entregables:
- Pesos entrenados (`best.pt`) y reporte de métricas reales.
- Configuración de entrenamiento versionada (sin pesos en Git).

Criterio de aceptación:
- Métricas reproducibles y documentadas.
- No se publican métricas inventadas.

---

## Etapa 5 — Exportar a ONNX y probar inferencia

**Objetivo:** congelar el modelo para C++.

Tareas:
- Exportar `best.pt` a ONNX (opset estable, entrada 640×640).
- Validar paridad de predicciones Python vs. ONNX Runtime.
- Documentar nombres y formas de entradas/salidas.
- Colocar el modelo en `models/` (no versionado).

Entregables:
- `models/maizvision_yolo11n.onnx` + `models/classes.txt`.
- Script de verificación en `python/export/`.

Criterio de aceptación:
- La inferencia ONNX produce resultados equivalentes a Ultralytics.
- Tiempos medidos en el equipo objetivo.

---

## Etapa 6 — Cámara en tiempo real

**Objetivo:** pipeline secuencial funcional en C++.

Tareas:
- Implementar captura y preproceso (`src/vision`).
- Implementar inferencia ONNX (`src/inference`).
- Implementar pipeline secuencial (`src/sequential`).
- Overlay de clase, confianza, estado, ms y FPS.

Entregables:
- Ejecutable con modo `sequential` operativo.

Criterio de aceptación:
- La aplicación muestra video y clasificación en vivo.
- FPS y latencia medidos y registrados.

---

## Etapa 7 — OpenMP

**Objetivo:** paralelizar en memoria compartida.

Tareas:
- Identificar bucles paralelizables (preproceso por regiones o lotes de frames).
- Implementar `src/parallel/openmp`.
- Evitar condiciones de carrera y falsa compartición.
- Comparar contra la línea base secuencial.

Entregables:
- Modo `openmp` con `OPENMP_THREADS` configurable.

Criterio de aceptación:
- Resultados equivalentes al modo secuencial.
- Speedup medido y reproducible.

---

## Etapa 8 — MPI

**Objetivo:** distribuir el procesamiento entre procesos/nodos.

Tareas:
- Definir protocolo Master/Worker (`src/communication`).
- Implementar `src/parallel/mpi`.
- Manejar arranque, reparto, consolidación y cierre.
- Preparar Docker para el clúster.

Entregables:
- Modo `mpi` ejecutable con `mpiexec`.

Criterio de aceptación:
- El Master presenta resultados consolidados.
- Resultados equivalentes al modo secuencial.

---

## Etapa 9 — Híbrido MPI + OpenMP

**Objetivo:** combinar nodos e hilos.

Tareas:
- Componer MPI (entre nodos) y OpenMP (dentro de cada nodo).
- Ajustar granularidad y balance de carga.
- Documentar configuración recomendada.

Entregables:
- Modo `hybrid` con parámetros `MPI_WORKERS` y `OPENMP_THREADS`.

Criterio de aceptación:
- Resultados equivalentes.
- Speedup documentado frente a modos previos.

---

## Etapa 10 — Benchmarks e informe

**Objetivo:** medir y comunicar resultados reales.

Tareas:
- Ejecutar barridos de configuración (1/2/4/8 hilos; 1/2/4 workers).
- Registrar mediana, percentil 95, FPS, speedup y eficiencia.
- Guardar resultados en `benchmarks/` y `results/`.
- Redactar el informe final con tablas y gráficas.

Entregables:
- Dataset de benchmarks reproducible.
- Informe final.

Criterio de aceptación:
- Todas las cifras provienen de ejecuciones reales.
- Metodología y hardware documentados.

---

## Reglas transversales

- No inventar resultados ni métricas.
- No versionar dataset, pesos ni `.env`.
- Mantener el código modular y documentado.
- Registrar cada decisión relevante en `docs/`.
- Aprobar cada etapa antes de continuar.
