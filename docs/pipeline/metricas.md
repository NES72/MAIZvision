# Métricas del pipeline — MaízVision

## 1. Métricas por fotograma

Cada respuesta de `POST /analyze` (modo pipeline) incluye:

| Campo | Descripción | Unidad |
|-------|-------------|--------|
| `valid` | Si el fotograma produjo un diagnóstico válido | booleano |
| `reason` | Motivo de rechazo o "ok" | texto |
| `class_id` | ID de la clase (0-4) | entero |
| `class_name` | Nombre de la clase | texto |
| `confidence` | Confianza (probabilidad máxima) | 0,0-1,0 |
| `probabilities` | Las 5 probabilidades | array |
| `work_ms` | Tiempo de Worker2 (inferencia) | ms |
| `wall_ms` | Tiempo total del fotograma | ms |
| `ranks` | Número de ranks MPI | entero |

## 2. Métricas agregadas (`GET /metrics`)

| Campo | Descripción |
|-------|-------------|
| `uptime_s` | Tiempo desde el arranque del pipeline |
| `frames_total` | Fotogramas procesados |
| `frames_accepted` | Fotogramas con diagnóstico válido |
| `frames_rejected` | Fotogramas rechazados por el gate |
| `frames_dropped` | Fotogramas descartados por la cola |
| `fps` | Fotogramas por segundo |
| `latency_ms.avg` | Latencia media de Worker2 |
| `latency_ms.min` | Latencia mínima |
| `latency_ms.max` | Latencia máxima |
| `ranks` | Número de ranks MPI |

## 3. Métricas por contenedor

Cada contenedor expone (vía los lectores de `distributed_common.cpp`):

- `max_rss_kb`: memoria RSS máxima del proceso.
- `cgroup_memory_peak_bytes`: pico de memoria del cgroup.

Estas métricas se imprimen en stdout de los ejecutables de inferencia y se pueden capturar con `docker stats` o con los logs del contenedor.

## 4. Comparación de modalidades

| Modo | wall_ms | work_ms | ranks | Carga del modelo |
|------|---------|---------|-------|-----------------|
| sequential (persistente, F2) | 12,6 | 15,0 | 0 | Una vez |
| openmp (persistente, F2) | 9,8 | 14,5 | 0 | Una vez |
| mpi (legacy, fork) | 1811,3 | 18,1 | 3 | 3 veces (por petición) |
| hybrid (legacy, fork) | 1034,0 | 17,0 | 3 | 3 veces (por petición) |
| **pipeline (MPI ring, F4)** | **3,8-7,3** | **3,2-6,3** | **3** | **Una vez (Worker2)** |

## 5. Reproducibilidad

Para reproducir las métricas:

1. Levantar el clúster: `docker compose up -d --build`
2. Lanzar el pipeline: `mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_pipeline_bin --model /cluster/fase27/model.onnx`
3. Enviar N peticiones: `curl -X POST -F "image=@imagen.jpg" -F "mode=pipeline" http://localhost:8000/analyze`
4. Consultar métricas: `curl http://localhost:8000/metrics`

Las métricas se acumulan desde el arranque del pipeline. Para resetear, reiniciar el proceso MPI.

## 6. Análisis académico

- **Parte paralela:** el preprocesado (Worker1) y la inferencia (Worker2) se ejecutan en contenedores distintos de forma simultánea para fotogramas diferentes (paralelismo de tarea en tubería).
- **Parte secuencial:** la decodificación JPEG, el gate heurístico y el envío/recepción MPI son secuenciales dentro de cada etapa.
- **Distribución del trabajo:** Master coordina, Worker1 valida y prepara, Worker2 clasifica.
- **Ventajas de la tubería:** latencia de 3,8-7,3 ms (vs 12,6 ms secuencial) porque el preprocesado y la inferencia se solapan para fotogramas consecutivos.
- **Costos de MPI:** el transporte del tensor (602 KB) y los barriers implícitos en MPI_Send/MPI_Recv. En LAN Docker estos costos son < 1 ms.
- **Límites del hardware:** 4 núcleos / 8 hilos, 8 GB RAM, 3 contenedores compartiendo 2,25 GiB de cgroup. La RAM es el cuello de botella, no la CPU.
- **Por qué MPI-híbrido es más lento en imagen única:** recarga el modelo 3 veces (702 ms vs 268 ms) y paga el overhead de `mpirun` + 3 SSH + barrier. El pipeline persistente elimina este problema.