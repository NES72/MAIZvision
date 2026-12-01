# MaízVision

**Cámara actual:** [arranque del piloto entrenado con las nuevas hojas y resultados comparativos](docs/pipeline/nuevas-hojas-76.md).

**Demostración de cámara con tres modelos:** [arranque en Windows, pesos y resultados experimentales](docs/pipeline/piloto-yolo.md). El modo Vite `pilot` conecta la cámara al pipeline MPI en `127.0.0.1:8011`.

**Preparación del detector:** [cola de revisión visual y entrenamiento](dataset/leaf_detector/README.md). La cámara exige confirmación de una ROI de hoja verificada para mostrar enfermedad. El launcher MPI estricto permite comprobar el rechazo incluso sin pesos YOLO.

**Cámara y pipeline MPI:** [arquitectura probada, mediciones y limitaciones](docs/pipeline/auditoria-vivo.md). El backend académico escucha en 8000. Cuando haya un detector de hoja validado, iniciar el clúster con `docker compose up -d`, compilar el pipeline y ejecutar `docker compose exec -u mpiuser master bash /workspace/maizvision/scripts/backend/run_camera_pipeline.sh`. Para conectar la cámara al pipeline, definir `VITE_CAMERA_API_URL=http://localhost:8011` antes de iniciar Vite. Sin esa configuración, la cámara conserva el backend existente. [Preparación de datos YOLO](dataset/leaf_detector/README.md).

Sistema de visión artificial en tiempo real para la detección de posibles enfermedades en hojas de maíz mediante procesamiento paralelo y distribuido.

**Asignatura:** Sistemas Paralelos y Distribuidos
**Versión del documento:** Hito 2 — Híbrido MPI + OpenMP y cierre (H2-5)

---

## 1. Objetivo

Desarrollar un sistema capaz de capturar imágenes de hojas de maíz mediante una cámara, identificar posibles enfermedades con inteligencia artificial y procesar las imágenes con técnicas de paralelismo y distribución.

La aplicación debe mostrar en pantalla:

- Imagen capturada por la cámara.
- Enfermedad identificada.
- Porcentaje de confianza.
- Estado de la detección.
- Tiempo de procesamiento.
- FPS de procesamiento.

Las cajas de detección son opcionales: la interfaz prioriza el resultado de la clasificación sobre el dibujo de recuadros.

## 2. Alcance de la Etapa 1

Esta etapa **solo** crea la estructura del repositorio y su documentación inicial.

No incluye:

- Entrenamiento del modelo.
- Descarga del dataset.
- Instalación de dependencias pesadas.
- Implementación de los módulos de cómputo.

## 3. Tecnologías previstas

| Área | Tecnología |
|------|------------|
| Visión y entrenamiento | Python, YOLO11, Ultralytics |
| Formato de modelo | ONNX |
| Procesamiento en C++ | OpenCV, ONNX Runtime |
| Paralelismo de memoria compartida | OpenMP |
| Procesamiento distribuido | OpenMPI |
| Compilación | CMake |
| Entorno distribuido | Docker, Docker Compose |
| Control de versiones | Git |

## 4. Dataset

- **Nombre:** Maize Leaf Disease Dataset.
- **Origen:** Roboflow (versión 5).
- **Formato:** YOLOv11.
- **Licencia:** CC BY 4.0.
- **Imágenes aproximadas:** 7.427.
- **Clases:**

| ID | Clase |
|----|-------|
| 0 | roya común |
| 1 | mancha gris |
| 2 | hoja saludable |
| 3 | tizón foliar |
| 4 | virus del rayado del maíz |

El dataset **no se versiona** en Git. Se enlaza mediante la ruta configurada en `.env`. Ver [`dataset/README.md`](dataset/README.md).

> Las anotaciones disponibles delimitan aparentemente hojas completas o secciones de hojas, no necesariamente lesiones individuales. Su interpretación definitiva debe verificarse antes de extraer conclusiones.

## 5. Estructura del repositorio

```
vision_artificial_proyect/
├── README.md
├── .gitignore
├── .dockerignore
├── .gitattributes
├── compose.yaml           Clúster Docker de tres nodos + backend HTTP en master
├── CMakeLists.txt
├── requirements.txt
├── requirements-torch.txt
├── .env.example
│
├── docs/                  Documentación y arquitectura
├── dataset/               Imágenes y etiquetas (no versionado)
├── models/                Modelos ONNX entrenados (no versionado)
├── python/                Preparación, entrenamiento y exportación
│   ├── maizevision/       Modelo y transformaciones compartidas
│   ├── training/          Entrenamiento MobileNetV3-Small y YOLO11n
│   ├── export/            Exportación a ONNX con verificación de equivalencia
│   └── inference/         Inferencia en Python (PyTorch)
├── src/                   Código principal en C++
│   ├── core/              Dataset sintético, clasificador de centroides, métricas
│   ├── sequential/ openmp/ mpi/ hybrid/   Modalidades paralelas (Hito 2)
│   ├── vision/            Preprocesado de imagen (OpenCV)
│   ├── inference/         ONNX Runtime y ejecución distribuida por MPI
│   ├── backend/           Servidor HTTP para la interfaz web
│   └── benchmark/         Banco de pruebas de rendimiento
├── web/                   Interfaz React + TypeScript + Vite
├── tests/                 Pruebas unitarias, integración y clúster
├── infrastructure/        Docker y configuración del clúster
├── scripts/               Scripts de dataset, clúster, inferencia, backend y ejecución
├── benchmarks/            Definiciones y utilidades de medición
└── results/               Resultados experimentales
```

La descripción detallada de cada módulo está en [`docs/architecture.md`](docs/architecture.md).

## 6. Etapas de desarrollo

| Etapa | Trabajo | Estado |
|-------|---------|--------|
| 1 | Crear estructura y documentación | Completada |
| 2 | Preparar entorno Python y C++ | Completada |
| 3 | Verificar y preparar el dataset | Completada |
| 4 | Entrenar YOLO11n y evaluar resultados | **Descartada** (mAP50 = 0,049 tras 1 época; el modelo en producción es MobileNetV3-Small) |
| 5 | Exportar a ONNX y probar inferencia | Completada (MobileNetV3-Small, opset 17, accuracy 0,9806) |
| 6 | Implementar cámara en tiempo real | Completada (`web/src/pages/CamaraPage.tsx`, captura automática) |
| 7 | Implementar OpenMP | Completada |
| 8 | Implementar MPI | Completada |
| 9 | Integrar procesamiento híbrido | Completada |
| 10 | Realizar benchmarks y elaborar informe | Completada |

> Hito 2 completado: clúster Docker (H2-1), baseline secuencial (H2-2), OpenMP (H2-3), MPI (H2-4) y versión híbrida MPI + OpenMP (H2-5), con benchmarks globales y documentación de cierre.
>
> Producto en marcha: backend HTTP con inferencia ONNX real, interfaz web con cámara, historial y comparación de modalidades, y las cuatro modalidades distribuidas operativas sobre los tres contenedores.

El detalle, entregables y criterios de aceptación están en [`docs/development-plan.md`](docs/development-plan.md).

## 7. Requisitos del equipo

El desarrollo se orienta a un equipo con:

- Intel Core i5-10210U (4 núcleos físicos / 8 hilos lógicos).
- 8 GB de RAM.
- Windows como entorno de desarrollo local.

Por esto se adopta **YOLO11n** (variante pequeña) y se recomienda Google Colab para el entrenamiento si los recursos locales resultan insuficientes.

## 8. Puesta en marcha (Etapa 1)

Solo se requiere Git y Python para validar la estructura.

```bash
# Verificar la estructura
tree /F

# Verificar Python
python --version

# (Opcional) Crear entorno virtual — no instala nada aún
python -m venv .venv
```

> No ejecutar todavía `pip install -r requirements.txt`: las dependencias se instalan formalmente en la Etapa 2.

## 9. Estado de herramientas del equipo

Verificado durante la Etapa 1:

| Herramienta | Estado |
|-------------|--------|
| Python 3.14.0 | Instalado |
| pip 26.2.2 | Instalado |
| Git 2.50.1 | Instalado |
| CMake | No instalado |
| Compilador C++ (g++/MSVC) | No instalado |
| OpenMPI (mpiexec) | No instalado |

> Nota: Python 3.14 es muy reciente y puede no tener paquetes precompilados para todas las dependencias (PyTorch/Ultralytics). En la Etapa 2 se evaluará usar Python 3.11 o 3.12 para mayor compatibilidad.

## 10. Clúster Docker (H2-1)

El clúster local tiene tres nodos (`master`, `worker1`, `worker2`) sobre una única imagen Ubuntu 24.04 con GCC/G++, CMake 3.28.3, OpenMP y OpenMPI. `master` monta el repositorio en solo lectura en `/workspace/maizvision`; la compilación se hace en `/tmp/maizvision-build`. La red es interna, sin puertos SSH publicados al host.

```powershell
# Primera vez o tras cambiar el Dockerfile
docker compose up -d --build

# Inicio normal
docker compose up -d

# Verificación real: DNS, SSH, GCC/G++, OpenMP y MPI
.\scripts\cluster\verify.ps1

# Detención
docker compose down
```

La guía completa, límites de memoria, volúmenes y solución de problemas está en [`docs/cluster.md`](docs/cluster.md).

## 11. Algoritmo secuencial (H2-2)

H2-2 implementa un clasificador Nearest Centroid con datos sintéticos reproducibles. No usa imágenes reales ni detecta enfermedades; sirve como baseline determinista para comparar OpenMP, MPI y la versión híbrida.

```powershell
docker compose exec -T master bash -c '
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure
  /tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
'
```

La validación real en Docker obtuvo **CTest 5/5** y **accuracy global 0.999** (3996 correctas, 4 incorrectas) con 20.000 muestras de entrenamiento y 4.000 de prueba. El detalle está en [`docs/hito2/algoritmo-secuencial.md`](docs/hito2/algoritmo-secuencial.md).

## 12. OpenMP (H2-3)

H2-3 paraleliza solo la clasificación con OpenMP dentro de `master`. Los centroides se comparten en solo lectura y cada hilo escribe una posición independiente del vector de predicciones, por lo que no hay condición de carrera. La versión secuencial permanece intacta como baseline.

```powershell
docker compose exec -T master bash -c '
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure
  /tmp/maizvision-build/maizvision_openmp --train 20000 --test 4000 --seed 42 --features 32 --threads 2
'
```

La validación real obtuvo **CTest 7/7**, equivalencia exacta de predicciones con la versión secuencial y la misma matriz de referencia (accuracy 0.999). El benchmark separado midió 4.000, 20.000, 100.000 y 250.000 muestras de prueba; OpenMP mejoró en varias configuraciones, pero no de forma uniforme. El detalle está en [`docs/hito2/openmp.md`](docs/hito2/openmp.md).

## 13. MPI (H2-4)

H2-4 distribuye la clasificación entre `master`, `worker1` y `worker2` con OpenMPI. El maestro entrena y distribuye; los workers clasifican sus bloques; el maestro reúne las predicciones y calcula las métricas globales. Se usa `MPI_Bcast`, `MPI_Scatterv` y `MPI_Gatherv`.

```powershell
.\scripts\mpi\run_mpi.ps1
```

La ejecución distribuida real confirmó los tres ranks, la misma matriz de referencia y CTest **8/8**. MPI fue más lento que la clasificación secuencial por el overhead de comunicación en este entorno local. El detalle está en [`docs/hito2/mpi.md`](docs/hito2/mpi.md).

## 14. Híbrido MPI + OpenMP (H2-5)

H2-5 corrige la medición de H2-4 con barreras MPI y clasifica cada bloque con OpenMP dentro de cada rank. Las cuatro versiones conservan las mismas predicciones.

```powershell
.\scripts\hybrid\run_hybrid.ps1
```

La validación obtuvo **CTest 9/9**, ejecución real en `master`, `worker1` y `worker2`, y la misma accuracy **0.999**.

## 15. Benchmark global y demo

El benchmark global compara secuencial, OpenMP, MPI e híbrido con 4.000, 20.000, 100.000 y 250.000 muestras de prueba. Los resultados reproducibles están en [`results/benchmark_global.csv`](results/benchmark_global.csv) y [`results/benchmark_global.md`](results/benchmark_global.md). El detalle está en [`docs/hito2/benchmark-global.md`](docs/hito2/benchmark-global.md) y el guion de demostración de 10 minutos en [`docs/hito2/demo.md`](docs/hito2/demo.md).

## 16. Producto en marcha: backend HTTP + interfaz web

Los conteos de CTest citados en las secciones 11-14 (`5/5`, `7/7`, `8/8`, `9/9`) son los de cada
hito del Hito 2 en su momento. **El estado actual es `CTest 15/15`**, que incluye las pruebas de
preprocesado, de softmax ONNX y cuatro pruebas de inferencia (`sequential`, `openmp`, `mpi`,
`hybrid`).

### 16.1 Requisitos

- Docker Desktop en ejecución.
- El modelo ONNX exportado en `results/inference/fase14_onnx_20261110_103324/model.onnx`
  (no se versiona: `.gitignore` excluye `*.onnx`).
- Node.js 18+ para la interfaz web.

### 16.2 Levantar el sistema completo

```powershell
# Clúster + backend HTTP (el backend arranca solo dentro del contenedor master)
docker compose up -d --build

# Estado
docker compose ps
Invoke-WebRequest -Uri http://localhost:8000/health -UseBasicParsing | Select-Object -ExpandProperty Content
```

El contenedor `master` aloja el backend HTTP. En el primer arranque compila el proyecto, copia el
modelo y los ejecutables al volumen compartido `/cluster/fase27` y sirve en `http://localhost:8000`.
En los arranques siguientes solo recompila si el código cambió.

### 16.3 Analizar una imagen por HTTP

```powershell
curl.exe -s -X POST -F "image=@ruta\a\la\imagen.jpg" -F "mode=sequential" http://localhost:8000/analyze
```

`mode` admite `sequential`, `openmp`, `mpi` y `hybrid`. La respuesta incluye `class_id`,
`class_name`, `confidence`, las cinco `probabilities`, `work_ms`, `wall_ms`, `model_load_ms` y `ranks`.

### 16.4 Interfaz web

```powershell
cd web
npm install
npm run dev      # http://localhost:5173
```

La cámara se activa desde la pestaña **Cámara**. El backend espera el origen `http://localhost:5173`
(está en `MAIZVISION_CORS_ORIGINS`); si se abre desde otra IP hay que añadir ese origen a la variable
de entorno del servicio `master` en `compose.yaml`.

### 16.5 Verificación del clúster

```powershell
.\scripts\cluster\verify.ps1     # DNS, ping, SSH 3x3, GCC/G++, OpenMP y MPI con 3 ranks
```

El script funciona desde cualquier directorio: se reposiciona en la raíz del repositorio.

## 17. Pipeline distribuido en tiempo real (F4-F6)

El pipeline MPI de tres etapas (`maizvision_pipeline_bin`) distribuye el procesamiento entre los tres contenedores:

- **Master (rank 0):** servidor HTTP + coordinación MPI.
- **Worker1 (rank 1):** gate de calidad (OpenCV) + preprocesado.
- **Worker2 (rank 2):** inferencia ONNX (MobileNetV3-Small, modelo cargado una vez).

### 17.1 Lanzar el pipeline

```powershell
# Compilar (si no se ha hecho)
docker compose exec -T -u mpiuser master bash -c '
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
'

# Distribuir el binario a los workers
docker compose exec -T -u mpiuser master bash -c '
  cp /tmp/maizvision-build/maizvision_pipeline_bin /tmp/maizvision_pipeline_bin
  scp /tmp/maizvision_pipeline_bin mpiuser@worker1:/tmp/maizvision_pipeline_bin
  scp /tmp/maizvision_pipeline_bin mpiuser@worker2:/tmp/maizvision_pipeline_bin
'

# Lanzar (3 ranks)
docker compose exec -d -u mpiuser master bash -c '
  mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_pipeline_bin --model /cluster/fase27/model.onnx > /tmp/pipeline.log 2>&1
'

# Verificar
curl.exe -s http://localhost:8000/health
curl.exe -s http://localhost:8000/metrics
```

### 17.2 Rendimiento medido

| Modo | wall_ms | ranks |
|------|---------|-------|
| sequential (persistente) | 12,6 | 0 |
| openmp (persistente) | 9,8 | 0 |
| mpi (legacy, fork) | 1811,3 | 3 |
| hybrid (legacy, fork) | 1034,0 | 3 |
| **pipeline (MPI ring)** | **3,8-7,3** | **3** |

### 17.3 Documentación detallada

- [`docs/pipeline/arquitectura.md`](docs/pipeline/arquitectura.md) — anillo MPI, contrato de mensajes, métricas.
- [`docs/pipeline/metricas.md`](docs/pipeline/metricas.md) — métricas por fotograma y por contenedor.
- [`docs/pipeline/modelo-worker1.md`](docs/pipeline/modelo-worker1.md) — gate heurístico y modelo binario pendiente.

### 17.4 Nota sobre YOLO11n

El track de detección con YOLO11n (Etapa 4 del plan original) fue **descartado**: el modelo se entrenó
1 época sobre un subconjunto con mAP50 = 0,0487. El modelo en producción es MobileNetV3-Small
(clasificador de 5 enfermedades, accuracy 0,9806). El track YOLO se conserva como experimento
documentado en `results/yolo11n_reduced_test-2/`.
