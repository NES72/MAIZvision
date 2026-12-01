# Demostración experimental de los tres modelos — 30/11/2026

**Actualización de verificación:** para ejecutar el candidato de doble vista añadir `-e MAIZVISION_CONTEXT_CHECK=1` al `docker compose exec` que inicia el pipeline. Se consulta primero la ROI; solo si pasa, se contrasta con el fotograma completo. El desacuerdo causa abstención, nunca sustituye la ROI por el fotograma para diagnosticar. El piloto clásico se conserva con valor `0`. El lanzador debe ejecutarse una sola vez por puerto. En la corrida comparativa de 94 casos se evitó el diagnóstico erróneo de fresa sin perder diagnósticos de maíz. La suite no es validación independiente.

Desde la raíz, `.\.venv\Scripts\python.exe scripts/benchmark/stage_regression.py` reproduce los casos y escribe `results/leaf_detector/stage_regression/context.csv`. Requiere los archivos del piloto, la muestra local `grace_hopper.jpg` de Matplotlib y `results/leaf_detector/opencv-fruits-4.10.jpg` ([origen](https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/fruits.jpg), SHA-256 `9c031d80a1c52da5eca790db896baffec6a7e52bf786cdb7bbfca5c7f880e6a1`). Cada fila contiene decisión anterior, etapa alcanzada, caja, scores y tiempos; `-1` indica score no calculado. El score YOLO es el máximo crudo, no una probabilidad calibrada.

Desde la raíz del proyecto en PowerShell, con Docker Desktop activo, los artefactos locales en `results/` y las dependencias web instaladas:

```powershell
docker compose up -d
docker compose exec -T master cmake --build /tmp/maizvision-build --target maizvision_pipeline_bin -j1
docker compose exec -T -u mpiuser master cp -n /workspace/maizvision/results/leaf_detector/pilot_v1/weights/best.onnx /cluster/fase27/pilot_v1.onnx
# Solo si http://127.0.0.1:8011/health no responde: iniciar el servicio experimental.
docker compose exec -d -u mpiuser -e MAIZVISION_DETECTOR=/cluster/fase27/pilot_v1.onnx master bash /workspace/maizvision/scripts/backend/run_camera_pipeline.sh
curl.exe -fsS http://127.0.0.1:8011/health
npm --prefix web run dev -- --mode pilot
```

Abrir `http://localhost:5173/#camara`, activar la cámara, enfocar una hoja por vez y usar Pausar/Reanudar/Detener. `8000` conserva los modos académicos; `8011` es el pipeline, publicado solo en localhost. El candidato queda separado de los modelos anteriores. Si se reinstalan dependencias web: `npm --prefix web ci`. Para verificar la demostración sin webcam, desde la raíz:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark/pilot_video_fixture.py
npm --prefix web run build -- --mode pilot
$env:CAMERA_Y4M=(Resolve-Path 'results/leaf_detector/pilot_v1/virtual_camera.y4m').Path
node web/test-camera.mjs
```

La grabación Y4M repite una foto de maíz previamente aceptada; es una prueba de integración, no de campo. Edge usa getUserMedia, sube JPEG reales, recibe caja y diagnóstico y libera el track. Última prueba: cinco envíos, 1,67 FPS entre los tres primeros. Un primer smoke del frontend clásico no completó tres envíos durante compilación/entrenamiento concurrentes; pasó al repetirlo sin esa carga.

## Datos y pesos

`review.json` conserva 179 aprobadas, 8 rechazadas. SHA real `f151ee2d5af8dc2106df87e9dd85890f591aede574250af5d0e2d9183fa775fd`; el SHA citado en la misión era previo a la última revisión manual. El derivado `dataset/leaf_detector/pilot_v1/manifest.json` registra los 187 originales, procedencia, licencia, selección/exclusión. Se usaron cuatro fotografías PlantDoc para siete vistas de entrenamiento y una fotografía/una caja diferente para validación exploratoria. No hay maíz ni negativos en esas siete vistas. Se conservaron las anotaciones originales y los splits formales; las muestras Roboflow de lámina parcial no sirvieron para elegir el modelo. Fuentes públicas y derechos en [documentación de datos](../../dataset/leaf_detector/README.md).

Transferencia YOLO11n → una clase `hoja`, 493/499 parámetros de estado transferidos, 320 px, CPU, batch 2, workers 0, semilla 42, AdamW, 25 épocas (97,95 s incluyendo inicialización y validación). Configuración y gráficos en `results/leaf_detector/pilot_v1/`, pesos `weights/best.pt`, `last.pt`, checkpoints cada cinco épocas. En un directorio de trabajo limpio con los mismos originales y el entorno existente (Ultralytics 8.4.202, Torch 2.14.1 CPU):

```powershell
.\.venv\Scripts\python.exe scripts/dataset/pilot_whole_leaf.py prepare
.\.venv\Scripts\python.exe scripts/dataset/pilot_whole_leaf.py train
.\.venv\Scripts\yolo.exe export model=results/leaf_detector/pilot_v1/weights/best.pt format=onnx opset=17 imgsz=320 simplify=False dynamic=False nms=False
.\.venv\Scripts\python.exe scripts/inference/check_pilot_onnx.py
.\.venv\Scripts\python.exe scripts/benchmark/pilot_mpi_cases.py
```

## Evidencia y límites

| Funcionalidad | Estado | Evidencia |
|---|---|---|
| Entrenamiento / exportación | Completada para el piloto | P 0,957; R 1; mAP50 0,995; mAP50–95 0,697 **sobre una sola instancia de validación**. No son métricas de prueba independiente. |
| Equivalencia | Comprobada en 9 fotos | ONNX `[1,3,320,320] → [1,5,2100]`, sin NMS embebido; Worker 1 elige una caja. Letterbox, RGB /255. Máximo error absoluto de coordenadas crudas 0,0111 px y de score 0,00000318. `parity.json`. |
| Circuito MPI con los tres modelos | Completado | `mpi_cases.json`: 94 IDs distintos, 20 diagnósticos, 66 `no_leaf`, 4 `too_small`, 2 `blur`, 1 `overexposed`, 1 `uncertain`. Mediana cola→respuesta 62,98 ms. Worker 2/F64 y Worker 1/F65 se solaparon 6,06 ms. No se midió speedup de tres modelos. |
| Calidad de reconocimiento | Parcial | Las cinco fotos de maíz de la suite no pasaron el detector a 0,25. Entre 48 fotos PlantVillage de mancha gris hubo 18 aceptadas y 15 con clase correcta. De 25 PlantDoc no-maíz, una de fresa recibió diagnóstico incorrecto; de 12 PlantDoc de maíz una de roya fue aceptada pero clasificada como mancha gris. La suite incluyó un patrón sin hoja, rechazado. No se ajustaron umbrales con estos resultados. |
| Clasificadores aislados | Probados | Gates 96/96 y clasificador 390/398 en las particiones filtradas del ensayo anterior, reproducidas. La precisión sobre imagen completa no garantiza precisión en ROI. |
| Infraestructura y cámara | Probadas con límites | CTest 16/16, verificación clúster 14/14, build TS/Vite, recreación de Master con volúmenes existentes, HTTP 8000 y 8011. Cámara virtual, overlay, pausa/reanudación/liberación verificados. |
| Campo / generalización | Pendiente | Faltan hojas completas de maíz con cajas verificadas, fondos negativos reales y validación por origen independiente. Hardware de cámara no probado. |

No se recomienda este candidato como diagnóstico agronómico. Permite demostrar comunicación, detección real, recorte, verificación, clasificación y actualización de la interfaz. Antes de promoverlo, repetir evaluación con plantas y fondos no utilizados en el desarrollo.
