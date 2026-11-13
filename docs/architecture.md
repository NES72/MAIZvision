# Arquitectura — MaízVision

Documento de arquitectura. Las secciones 1 a 9 describen el **diseño previsto**; la sección 0
describe **lo que existe hoy en el repositorio** y las diferencias entre ambos.

---

## 0. Estado real de la implementación (verificado en F0)

El sistema que existe en el repositorio **no es un detector YOLO con cajas**: es un
**clasificador de enfermedades** MobileNetV3-Small de cinco clases.

| Elemento | Estado real | Ubicación |
|----------|-------------|-----------|
| Modelo | MobileNetV3-Small, 5 clases, entrada 224×224, opset 17 | `results/inference/fase14_onnx_20261110_103324/model.onnx` |
| Preprocesado | resize 256 (PIL-compatible) → center-crop 224 → normalización ImageNet → CHW | `src/vision/image_preprocessor.cpp` |
| Inferencia | ONNX Runtime con softmax calculado en C++ | `src/inference/onnx_classifier.cpp` |
| Backend HTTP | servidor POSIX propio, rutas `GET /health` y `POST /analyze` | `src/backend/` |
| Cámara | `getUserMedia` en el navegador; el backend no abre dispositivos de video | `web/src/pages/CamaraPage.tsx` |
| Interfaz | React 19 + Vite, 8 páginas, historial en IndexedDB | `web/` |
| Paralelismo | 4 modalidades sobre datos sintéticos (Nearest Centroid): secuencial, OpenMP, MPI, híbrido | `src/{sequential,openmp,mpi,hybrid}/` |
| Inferencia distribuida | ejecutables `maizvision_inference_{sequential,openmp,mpi,hybrid}` | `src/inference/` |
| Clúster | 3 contenedores + `ssh-init`, comunicación por SSH + OpenMPI + volumen `/cluster` | `compose.yaml` |

Directorios **placeholder sin implementación**: `src/application/`, `src/communication/`,
`src/monitoring/`, `src/parallel/`. El protocolo de mensajes entre etapas descrito en 2.6
**aún no existe**; la tubería MPI de tres etapas es el objetivo de la fase F4.

El historial **no usa SQLite**: la interfaz lo guarda en IndexedDB (`web/src/services/history.ts`)
y los resultados experimentales se guardan como CSV/Markdown en `results/`.

La configuración **no se lee de `.env`**: el backend usa variables `MAIZVISION_*` inyectadas
por Docker Compose (ver `compose.yaml`); `.env.example` está desactualizado.

---

## 1. Visión general

El sistema se divide en dos mundos que se comunican a través de un artefacto portable: el modelo ONNX.

```
┌──────────────────────────────┐        ┌──────────────────────────────┐
│  Python (offline)            │        │  C++ (tiempo real)           │
│                              │        │                              │
│  Dataset → Entrenamiento     │        │  Navegador → captura frame    │
│  MobileNetV3-Small → Eval.  │──────▶ │  → Preproceso 256/224        │
│  → Exportación ONNX          │  .onnx │  → Inferencia ONNX Runtime    │
└──────────────────────────────┘        │  → softmax + clase           │
                                        │  → Visualización / registro  │
                                        └──────────────────────────────┘
                                                        │
                                        ┌───────────────┴───────────────┐
                                        │  Estrategia de cómputo        │
                                        │  secuencial | OpenMP | MPI    │
                                        │  | híbrido MPI+OpenMP         │
                                        └───────────────────────────────┘
```


## 2. Capas del sistema en C++

### 2.1 `src/application`
*Placeholder, sin implementación.* Punto de entrada y orquestación previstos: lectura de
configuración, construcción del pipeline y bucle principal.

### 2.2 `src/vision`
Implementado: `image_preprocessor.cpp` (decode, BGR→RGB, resize 256, center-crop 224,
normalización ImageNet, layout CHW). **No** abre dispositivos de video: la captura ocurre en el
navegador y la imagen llega al contenedor por HTTP.

### 2.3 `src/inference`
Implementado: `onnx_classifier.cpp` (env + sesión ONNX Runtime persistentes, `intra_op`/`inter_op`
configurables, softmax en C++, argmax) y `distributed_common.cpp` / `distributed_runner.cpp`
(reparto de tareas por MPI y metricas).

El modelo es un **clasificador de 5 clases**: la salida son cinco logits y **no hay decodificación
de cajas, NMS ni postproceso de detección**. La estructura expuesta es
`{class_id, class_name, confidence, probabilities[5]}`.

### 2.4 `src/sequential`
Implementado: pipeline de referencia sobre datos sintéticos (Nearest Centroid). Es la línea base
para medir *speedup*.

### 2.5 `src/parallel`
- `openmp/`: paralelismo de datos con hilos (muestras o imágenes).
- `mpi/`: reparto de trabajo entre procesos Master/Worker.
- `hybrid/`: MPI entre nodos + OpenMP dentro de cada nodo.

### 2.6 `src/communication`
*Placeholder, sin implementación.* Protocolos y serialización de mensajes entre Master y Workers
(etiquetas de mensaje, envío de frames, recepción de resultados, cierre ordenado) se implementarán
en la fase F4.

### 2.7 `src/monitoring`
*Placeholder, sin implementación.* Medición de tiempos por etapa, cálculo de FPS, latencia,
*speedup*, eficiencia y escritura de resultados. Hoy las métricas se imprimen por stdout en los
ejecutables de inferencia y se recogen en `results/`.

## 3. Flujo de datos (tiempo real)

```
[1] Captura            Navegador: canvas 640×480 → JPEG q0.75 → POST /analyze
         │
[2] Preproceso         resize 256 → center-crop 224 → norm ImageNet → CHW
         │
[3] Inferencia         ONNX Runtime → 5 logits
         │
[4] Postproceso        softmax numérico + argmax (en C++, no en el modelo)
         │
[5] Resultado          clase, confianza, 5 probabilidades, tiempos
         │
[6] Presentación       barra de probabilidades + métricas (FPS, ms) en React
         │
[7] Registro           historial en IndexedDB y resultados en results/
```


## 4. Modos de cómputo y comparación

| Modo | Fuente de paralelismo | Métrica esperada |
|------|----------------------|------------------|
| Secuencial | Ninguna | Línea base (1.00x) |
| OpenMP | Hilos en un nodo | Speedup vs. secuencial |
| MPI | Procesos en varios nodos | Speedup distribuido |
| Híbrido | MPI + OpenMP | Speedup y eficiencia |

Reglas de comparación:

- Mismo modelo ONNX, mismos frames y mismos umbrales.
- Medir tiempo de preproceso, inferencia y postproceso por separado.
- Reportar mediana y percentil 95, no solo promedio.
- No publicar métricas hasta ejecutar los benchmarks reales.

## 5. Master / Worker (MPI)

```
Master (rank 0)                     Workers (rank 1..N)
  ├─ captura frame                     ├─ recibe frame
  ├─ preproceso                        ├─ preproceso
  ├─ envía frame ───────────────────▶  ├─ inferencia ONNX
  ├─ recibe resultado ◀─────────────   └─ devuelve resultado
  ├─ consolida
  └─ presenta + registra
```

Consideraciones:

- El Master concentra la interfaz para evitar abrir cámara/ventana en cada worker.
- Los Workers cargan su propia sesión ONNX (aislamiento de memoria).
- Se debe definir tamaño máximo de frame y etiquetas de mensaje estables.

## 6. Persistencia

El historial de la interfaz se guarda en **IndexedDB** (`web/src/services/history.ts`, base
`maizvision-history`, almacén `analyses`). Los resultados experimentales y de benchmark se guardan
como CSV/Markdown en `results/`. **No hay base de datos SQLite**: el esquema descrito en
[`database.md`](database.md) es un plan no implementado.

## 7. Configuración

El backend C++ se configura con variables de entorno `MAIZVISION_*`, inyectadas por Docker Compose
(ver el bloque `environment:` de `compose.yaml`):

| Variable | Por defecto | Significado |
|----------|-------------|-------------|
| `MAIZVISION_MODEL` | `/cluster/fase27/model.onnx` | Modelo ONNX de enfermedades |
| `MAIZVISION_BIN_DIR` | `/cluster/fase27/bin` | Ejecutables de inferencia |
| `MAIZVISION_UPLOAD_DIR` | `/cluster/fase27/uploads` | Temporal de imágenes subidas |
| `MAIZVISION_MPI_HOSTFILE` | `/opt/maizvision/etc/mpi_hostfile` | Hostfile de OpenMPI |
| `MAIZVISION_MPI_RANKS` | `3` | Ranks para los modos MPI e híbrido |
| `MAIZVISION_TIMEOUT_SECONDS` | `120` | Tiempo máximo de inferencia |
| `MAIZVISION_BACKEND_PORT` / `_HOST` | `8000` / `0.0.0.0` | Escucha del backend HTTP |
| `MAIZVISION_CORS_ORIGINS` | `localhost:5173,localhost:4173` | Orígenes permitidos |

`.env.example` está **desactualizado**: describe variables de un detector YOLO que no existen en el
código actual. El endpoint que usa la interfaz (`http://localhost:8000/api`) se ajusta en la
página de Configuración y se guarda en `localStorage`.

## 8. Restricciones de diseño

- Equipo objetivo: i5 de 4 núcleos y 8 GB de RAM.
- Modelo pequeño (MobileNetV3-Small, 224×224) para poder inferir en CPU.
- Evitar copias innecesarias de frames entre etapas.
- OpenMP, MPI y ONNX Runtime deben poder deshabilitarse en compilación para aislar fallos
  (`MAIZVISION_USE_OPENCV`, `MAIZVISION_USE_ONNXRUNTIME`, `MAIZVISION_USE_OPENMP`, `MAIZVISION_USE_MPI`).

## 9. Decisiones pendientes

- Verificar la semántica real de las anotaciones del dataset (hoja vs. lesión).
- Definir si la clasificación final es por frame completo o por región agregada.
- Elegir la versión de Python definitiva (3.11/3.12) según compatibilidad de PyTorch.
- **Track YOLO11n (Etapa 4):** descartado. El detector YOLO11n fue entrenado 1 época sobre un subconjunto con mAP50 = 0,0487 (`results/yolo11n_reduced_test-2/`). El modelo en producción es MobileNetV3-Small (clasificador de 5 enfermedades, accuracy 0,9806). El track YOLO se conserva como experimento documentado pero no se usa en el pipeline.
- **Modelo binario de Worker1 (F5):** pendiente de recolección de 1 500-3 000 imágenes negativas. El gate heurístico (F3) cubre el 80 % del problema sin datos externos.
