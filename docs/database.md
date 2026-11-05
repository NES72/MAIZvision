# Persistencia — MaízVision

Diseño previsto para el historial de detecciones y los resultados de benchmarks. **Aún no implementado.** Se propone SQLite por su simplicidad, portabilidad y bajo consumo de recursos (adecuado para 8 GB de RAM).

---

## 1. Motivación

El sistema debe poder:

- Registrar cada detección con su clase, confianza y tiempos.
- Reconstruir una sesión de captura.
- Almacenar resultados de benchmarks para comparar modos de cómputo.
- Exportar datos para el informe final.

## 2. Archivo

- Ruta por defecto: `./results/maizvision.db` (configurable con `DB_PATH`).
- No se versiona en Git (los resultados están excluidos).

## 3. Esquema propuesto

### 3.1 `sessions`

Representa una ejecución de la aplicación.

| Columna | Tipo | Descripción |
|---------|------|-------------|
| `id` | INTEGER PK | Identificador |
| `started_at` | TEXT | ISO-8601 de inicio |
| `ended_at` | TEXT | ISO-8601 de fin (NULL si abierta) |
| `processing_mode` | TEXT | `sequential` / `openmp` / `mpi` / `hybrid` |
| `openmp_threads` | INTEGER | Hilos usados |
| `mpi_workers` | INTEGER | Workers usados |
| `model_path` | TEXT | Modelo ONNX cargado |
| `device` | TEXT | `cpu` u otro |
| `notes` | TEXT | Observaciones |

### 3.2 `detections`

Una fila por frame procesado con resultado.

| Columna | Tipo | Descripción |
|---------|------|-------------|
| `id` | INTEGER PK | Identificador |
| `session_id` | INTEGER FK → sessions.id | Sesión |
| `frame_index` | INTEGER | Índice de frame |
| `timestamp_ms` | INTEGER | Marca de tiempo dentro de la sesión |
| `predicted_class` | TEXT | Clase predicha |
| `confidence` | REAL | Confianza [0, 1] |
| `status` | TEXT | `ok` / `low_confidence` / `no_detection` |
| `preprocess_ms` | REAL | Tiempo de preproceso |
| `inference_ms` | REAL | Tiempo de inferencia |
| `postprocess_ms` | REAL | Tiempo de postproceso |
| `total_ms` | REAL | Tiempo total del frame |
| `detections_json` | TEXT | Cajas y scores opcionales en JSON |

### 3.3 `benchmarks`

Resultados agregados por configuración.

| Columna | Tipo | Descripción |
|---------|------|-------------|
| `id` | INTEGER PK | Identificador |
| `created_at` | TEXT | ISO-8601 |
| `processing_mode` | TEXT | Modo evaluado |
| `openmp_threads` | INTEGER | Hilos |
| `mpi_workers` | INTEGER | Workers |
| `frames` | INTEGER | Frames procesados |
| `mean_ms` | REAL | Tiempo medio por frame |
| `median_ms` | REAL | Mediana |
| `p95_ms` | REAL | Percentil 95 |
| `fps` | REAL | FPS medio |
| `speedup` | REAL | Respecto a secuencial |
| `efficiency` | REAL | Speedup / recursos |
| `dataset_ref` | TEXT | Conjunto de frames usado |
| `notes` | TEXT | Observaciones |

### 3.4 `classes` (catálogo)

| Columna | Tipo | Descripción |
|---------|------|-------------|
| `id` | INTEGER PK | ID de clase YOLO |
| `name` | TEXT | Nombre de la clase |
| `display_name` | TEXT | Nombre para la interfaz |

Catálogo inicial (según `data.yaml` del dataset):

| id | name |
|----|------|
| 0 | Common rust |
| 1 | Gray leaf spot |
| 2 | Healthy |
| 3 | Leaf blight |
| 4 | Maize streak virus |

## 4. Relaciones

```
sessions 1 ──── N detections
classes  1 ──── N detections   (por nombre/ID de clase)
benchmarks (independiente, referencia sessions opcionalmente)
```

## 5. Índices sugeridos

- `detections(session_id, frame_index)`
- `detections(predicted_class)`
- `benchmarks(processing_mode, openmp_threads, mpi_workers)`

## 6. Retención

- Las detecciones por frame pueden crecer rápido; se recomienda permitir un modo `--no-persist` o purga por sesión.
- No almacenar imágenes en la base de datos: solo rutas o metadatos.

## 7. Estado

Nada de esto se crea todavía. La implementación corresponde a una etapa posterior, tras validar la inferencia (Etapa 5) y antes de los benchmarks (Etapa 10).
