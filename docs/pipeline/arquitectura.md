# Arquitectura del pipeline en tiempo real — MaízVision

**Nota de versión:** las secciones siguientes describen el prototipo F4 histórico. La arquitectura vigente (cámara continua, propietario único de MPI, dos fotogramas en vuelo, ROI y abstención) está en [auditoría de ejecución](auditoria-vivo.md). La cámara no detiene el stream al recibir un diagnóstico.

## 1. Visión general

El pipeline distribuido (fase F4) convierte MaízVision en un sistema de procesamiento continuo de fotogramas de cámara. Tres contenedores participan, cada uno con una responsabilidad distinta, comunicándose por MPI (OpenMPI 4.1.6) sobre la red interna `maizvision_net`.

```
NAVEGADOR  getUserMedia → <video> (vista previa independiente) → captureFrame 2 FPS
           canvas 640×480 → JPEG q=0.75 → POST /analyze → setTimeout auto-planificado
           al recibir {"valid":true,…} → stopTracks() + mostrar diagnóstico
   ▼ HTTP (1 en vuelo, puerto 8000)
MASTER (master, rank 0)  maizvision_pipeline_bin: hilo HTTP (encola y responde) + operaciones MPI
                        cola acotada cap 2-4, política drop-oldest / último-llega
   ▼ MPI_Send (FrameHeader + JPEG, TAG_FRAME=10)
WORKER1 (worker1, rank 1) ETAPA DE VISIÓN:
   ├─ decodifica JPEG → RGB
   ├─ gate heurístico OpenCV (nitidez, iluminación, tamaño, verde HSV, forma)
   ├─ si inválido → envía ResultHeader a Master (TAG_RESULT=30) con valid=false + reason
   └─ si válido → preproceso resize 256 → crop 224 → normaliza → CHW
   ▼ MPI_Send (TensorHeader + float[3×224×224], TAG_TENSOR=20)
WORKER2 (worker2, rank 2) ETAPA DE IA:
   ├─ Ort::Session persistente (carga UNA vez al arrancar)
   ├─ intra_op=1 / inter_op=1 / ORT_ENABLE_ALL
   └─ softmax + argmax → class_id + 5 probabilidades
   ▼ MPI_Send (ResultHeader, TAG_RESULT=30) → Master
MASTER (rank 0) → cola de resultados → hilo HTTP → JSON al navegador
```

## 2. Roles y responsabilidades

### Rank 0 — Master (contenedor `master`)

- Ejecuta el servidor HTTP (BSD sockets, IPv4, TCP) en `0.0.0.0:8000`.
- Recibe fotogramas del navegador (`POST /analyze`, multipart/form-data).
- Serializa las operaciones MPI con un mutex (`g_mpiMutex`) para evitar deadlocks entre hilos HTTP.
- Envía el fotograma a Worker1 (TAG_FRAME).
- Recibe el resultado de Worker1 (rechazo) o Worker2 (clasificación) con `MPI_ANY_SOURCE` (TAG_RESULT).
- Devuelve la respuesta JSON al navegador.
- Expone `/health` y `/metrics`.

### Rank 1 — Worker1 (contenedor `worker1`)

- Recibe el fotograma de Master.
- Decodifica JPEG → RGB (cv::imdecode).
- Ejecuta el gate heurístico (`evaluateQuality`): nitidez, iluminación, tamaño, verde HSV, forma.
- Si inválido: envía `ResultHeader` a Master con `valid=false` y `reason`.
- Si válido: preprocesa (resize 256 → crop 224 → normalización ImageNet → CHW) y envía el tensor a Worker2.

### Rank 2 — Worker2 (contenedor `worker2`)

- Carga el modelo ONNX (`/cluster/fase27/model.onnx`) **una sola vez** al arrancar.
- Recibe el tensor de Worker1.
- Ejecuta MobileNetV3-Small (ONNX Runtime, CPU, `intra_op=1`).
- Calcula softmax y argmax en C++.
- Envía `ResultHeader` a Master con `valid=true`, `class_id`, `class_name`, `probabilities[5]`.

## 3. Contrato de mensajes

### FrameHeader (Master → Worker1)

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `frameId` | int32 | Identificador único del fotograma |
| `width` | int32 | Ancho (0 si no se conoce) |
| `height` | int32 | Alto (0 si no se conoce) |
| `jpegSize` | int32 | Tamaño del payload JPEG en bytes |
| `timestamp` | double | Marca temporal (segundos desde epoch) |

Seguido de `jpegSize` bytes de datos JPEG.

### TensorHeader (Worker1 → Worker2)

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `frameId` | int32 | Identificador del fotograma |
| `channels` | int32 | 3 (RGB) |
| `height` | int32 | 224 |
| `width` | int32 | 224 |

Seguido de `channels × height × width` floats (layout CHW).

### ResultHeader (Worker2 → Master, o Worker1 → Master en caso de rechazo)

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `frameId` | int32 | Identificador del fotograma |
| `valid` | int32 | 1 = diagnóstico válido, 0 = rechazado |
| `reason` | char[64] | Motivo de rechazo o "ok" |
| `className` | char[64] | Nombre de la clase (solo si valid=1) |
| `classId` | int32 | ID de la clase (solo si valid=1) |
| `probabilities` | float[5] | Probabilidades de las 5 clases |
| `stageMs[0]` | double | Tiempo de Worker1 (ms) |
| `stageMs[1]` | double | Tiempo de Worker2 (ms) |
| `stageMs[2]` | double | Tiempo total (ms) |

## 4. Comunicación

- **Transporte:** MPI punto a punto (`MPI_Send`/`MPI_Recv`) con tags por etapa.
- **Serialización:** estructuras C++ planas enviadas como `MPI_BYTE` (mismo compilador en todos los ranks).
- **Timeout:** Master espera el resultado con polling (`MPI_Iprobe`) cada 5 ms, hasta `MAIZVISION_TIMEOUT_SECONDS` (120 s por defecto).
- **Apagado:** Master envía `FrameHeader` con `frameId=-1` (TAG_FRAME) a Worker1 y Worker2 al detenerse.

## 5. Cola acotada

- Capacidad: 2 a 4 fotogramas (configurable).
- Política: priorizar fotogramas recientes, descartar los antiguos cuando sea necesario.
- Los descartes se registran en el contador `frames_dropped` (expuesto en `/metrics`).
- Los resultados finales ya calculados no se descartan.

## 6. Métricas

El endpoint `GET /metrics` expone:

| Campo | Descripción |
|-------|-------------|
| `uptime_s` | Tiempo desde el arranque del pipeline |
| `frames_total` | Fotogramas procesados |
| `frames_accepted` | Fotogramas con diagnóstico válido |
| `frames_rejected` | Fotogramas rechazados por el gate |
| `frames_dropped` | Fotogramas descartados por la cola |
| `fps` | Fotogramas por segundo (frames_total / uptime) |
| `latency_ms.avg` | Latencia media de Worker2 (ms) |
| `latency_ms.min` | Latencia mínima (ms) |
| `latency_ms.max` | Latencia máxima (ms) |
| `ranks` | Número de ranks MPI |

## 7. Rendimiento medido

| Modo | wall_ms | ranks | Notas |
|------|---------|-------|-------|
| sequential (persistente) | 12,6 | 0 | Modelo cargado una vez |
| openmp (persistente) | 9,8 | 0 | Igual que sequential (1 imagen) |
| mpi (legacy, fork) | 1811,3 | 3 | 3 cargas del modelo + mpirun + SSH |
| hybrid (legacy, fork) | 1034,0 | 3 | 3 cargas del modelo + OpenMP |
| **pipeline (MPI ring)** | **3,8-7,3** | **3** | **Persistente, sin recarga, ring real** |

## 8. Archivos

| Archivo | Descripción |
|---------|-------------|
| `src/pipeline/ring.hpp` | Tipos de mensaje y declaraciones MPI |
| `src/pipeline/ring.cpp` | Implementación de envío/recepción MPI |
| `src/pipeline/pipeline_main.cpp` | Binario `maizvision_pipeline_bin` (MPI-aware, 3 ranks) |
| `src/pipeline/quality_gate.hpp/.cpp` | Gate heurístico de Worker1 (F3) |
| `CMakeLists.txt` | Targets `maizvision_pipeline` y `maizvision_pipeline_bin` |
