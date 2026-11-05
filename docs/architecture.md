# Arquitectura — MaízVision

Documento de arquitectura prevista. **No describe código implementado**, sino la organización que se construirá por etapas.

---

## 1. Visión general

El sistema se divide en dos mundos que se comunican a través de un artefacto portable: el modelo ONNX.

```
┌──────────────────────────────┐        ┌──────────────────────────────┐
│  Python (offline)            │        │  C++ (tiempo real)           │
│                              │        │                              │
│  Dataset → Entrenamiento     │        │  Cámara → Preproceso         │
│  YOLO11 → Evaluación         │──────▶ │  → Inferencia ONNX Runtime   │
│  → Exportación ONNX          │  .onnx │  → Clase + Confianza         │
└──────────────────────────────┘        │  → Visualización / registro  │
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
Punto de entrada y orquestación: lectura de configuración (`PROCESSING_MODE`, rutas, umbrales), construcción del pipeline y bucle principal.

### 2.2 `src/vision`
Captura de cámara (OpenCV `VideoCapture`), preprocesamiento (resize, normalización, conversión de color) y utilidades de imagen.

Responsabilidades:
- Abrir/cerrar el dispositivo de video.
- Entregar frames en formato listo para inferencia.
- Sin lógica de clasificación.

### 2.3 `src/inference`
Envoltorio de ONNX Runtime: carga de sesión, definición de entradas/salidas, postproceso de las salidas YOLO (decodificación, NMS, agregación a nivel de imagen).

Responsabilidades:
- Aislar ONNX Runtime del resto del sistema.
- Exponer una estructura simple: `{clase, confianza, scores_por_clase}`.
- Permitir ocultar las cajas de detección en la interfaz.

### 2.4 `src/sequential`
Pipeline de referencia sin paralelismo. Es la línea base para medir *speedup*.

### 2.5 `src/parallel`
- `openmp/`: paralelismo de datos con hilos (frames o regiones).
- `mpi/`: reparto de trabajo entre procesos Master/Worker; el Master recibe frames, distribuye y consolida resultados.
- `hybrid/`: MPI entre nodos + OpenMP dentro de cada nodo.

### 2.6 `src/communication`
Protocolos y serialización de mensajes entre Master y Workers (etiquetas de mensaje, envío de frames, recepción de resultados, cierre ordenado).

### 2.7 `src/monitoring`
Medición de tiempos por etapa, cálculo de FPS, latencia, *speedup*, eficiencia y escritura de resultados.

## 3. Flujo de datos (tiempo real)

```
[1] Captura            VideoCapture → frame BGR
        │
[2] Preproceso         resize 640x640, normalización, layout
        │
[3] Inferencia         ONNX Runtime → salidas crudas YOLO
        │
[4] Postproceso        decodificación + NMS + agregación
        │
[5] Resultado          clase, confianza, estado, tiempos
        │
[6] Presentación       overlay en frame + métricas (FPS, ms)
        │
[7] Registro           historial y resultados experimentales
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

El historial de detecciones y los resultados de benchmarks se almacenan en SQLite. El esquema está descrito en [`database.md`](database.md).

## 7. Configuración

Toda ruta y parámetro ajustable proviene de `.env` (ver `.env.example`), centralizado en `python/config` y consumido por `src/application`.

Parámetros clave:

- `DATASET_DIR`, `DATASET_YAML`
- `MODEL_PATH`
- `CAMERA_INDEX`, `FRAME_WIDTH`, `FRAME_HEIGHT`
- `CONFIDENCE_THRESHOLD`, `IOU_THRESHOLD`
- `PROCESSING_MODE`, `OPENMP_THREADS`, `MPI_WORKERS`

## 8. Restricciones de diseño

- Equipo objetivo: i5 de 4 núcleos y 8 GB de RAM.
- Modelo pequeño (YOLO11n) y entrada 640×640.
- Evitar copias innecesarias de frames entre etapas.
- OpenMP, MPI y ONNX Runtime deben poder deshabilitarse en compilación para aislar fallos.

## 9. Decisiones pendientes

- Verificar la semántica real de las anotaciones del dataset (hoja vs. lesión).
- Definir si la clasificación final es por frame completo o por región agregada.
- Elegir la versión de Python definitiva (3.11/3.12) según compatibilidad de PyTorch.
