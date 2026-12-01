# Piloto de cámara con las 76 fotografías nuevas · 01/12/2026

Desde la raíz en PowerShell, abrir Docker Desktop y ejecutar `docker compose up -d`. Esperar `master`, `worker1` y `worker2` healthy. Comprobar `curl.exe -fsS http://127.0.0.1:8011/health`; si no está iniciado, ejecutar:

```powershell
docker compose exec -d -u mpiuser master bash /workspace/maizvision/scripts/backend/run_new76.sh
```

Iniciar `npm --prefix web run dev -- --mode pilot` y abrir `http://localhost:5173/#camara`. Para la demostración, mostrar `data/nuevas_hojas/virus_del_rayado/images.JPG` sin zoom. Se reservó para prueba y la cámara virtual mostró diagnóstico y caja. El resultado con una pantalla física depende de iluminación, enfoque y encuadre.

## Ensayo y decisión

Se conservaron los originales. De 76 archivos decodificables sin duplicados exactos, se destinaron 40 a ajuste del clasificador, 10 a selección de época y 15 a prueba; 11 quedaron fuera por etiquetas dudosas, material compuesto o series excluidas (incluidas fotografías identificadas como roya sureña). Se agruparon variantes por huella perceptual y similitud visual. La carpeta es la etiqueta aportada, no una verificación agronómica. No se conoce la planta ni la licencia individual de todas las tomas: resultados locales, sin afirmar independencia de origen demostrada.

MobileNetV3-Small: se ajustó la última capa sobre características congeladas, con 200 imágenes históricas de entrenamiento; época seleccionada por pérdida de validación: 53. YOLO: piloto anterior más dos recortes de maíz delimitados visualmente de fotos de train; nueve vistas de entrenamiento y solo una instancia de validación histórica. Las fotos de lesiones no se convirtieron en cajas ficticias. El verificador binario y los umbrales se conservaron.

| Mismo conjunto y métrica | Anterior | Actual |
|---|---:|---:|
| Clasificador sobre foto entera, nuevas reservadas | 10/15 | 13/15 |
| Clasificador sobre foto entera, histórico filtrado | 390/398 | 393/398 |
| Pipeline completo, nuevas reservadas: correctas / incorrectas / abstenciones | 4 / 1 / 10 | 5 / 2 / 8 |
| Pipeline completo, 76 nuevas (incluye train): correctas / incorrectas / abstenciones | 10 / 3 / 63 | 23 / 4 / 49 |
| 48 históricas PlantVillage de mancha gris: diagnósticos correctos | 15 | 23 |
| Falsos diagnósticos en 25 PlantDoc de otras especies | 0 | 0 |

Se activó la combinación como **piloto**, no como modelo de campo. Mejoró la cobertura, aunque en las reservadas también hubo una equivocación adicional. Los dos controles reales sin hoja/objeto verde siguieron rechazados y las cinco fotos de la suite de primeros planos de maíz continuaron sin diagnóstico. En el navegador Edge se comprobó un vídeo virtual construido con la foto reservada de rayado, cinco solicitudes, caja, diagnóstico, pausa, reanudación y liberación; primer intento sin puerto de depuración y repetición aprobada. No se probó cámara física en esta ejecución.

## Corrección del detector (v2, 01/12/2026)

El motivo del mensaje «no detecto una hoja con suficiente confianza» era el detector: la versión anterior se entrenó con solo nueve recortes y dio puntuaciones de 0,03–0,16 (< 0,25) sobre las propias fotos del usuario, así que el pipeline las rechazaba antes de clasificar. Se añadieron 13 fotos de train cuyo verde toca los cuatro bordes y cubre ≥70 % del encuadre, etiquetadas como caja de hoja a imagen completa. Se reservaron 4 de ellas para validación; las 15 de prueba no se tocaron.

- Entrenamiento: warm start de `pilot_v1`, 60 épocas máximas, parada temprana, mejor época 28; 22 imágenes de train y 5 de validación; validación P 0,792 / R 1,0 / mAP50 0,962 sobre 5 hojas completas (no es estimación poblacional).
- Detección en las 15 reservadas: **15/15 con score ≥ 0,25** (mediana 0,85); antes 11/15 no tenían hoja.
- Pipeline completo en las 15 reservadas: **10 correctas / 2 incorrectas / 3 abstenciones** (`not_maize` 2, `blur` 1); antes 5/4/6.
- Pipeline completo en las 76: 43 correctas / 4 incorrectas / 29 abstenciones; ya no hay `detector_no_leaf`.
- Control histórico: **46/48** mancha gris diagnosticadas correctamente (antes 15); **0/25** falsos diagnósticos de maíz en otras especies; controles sin hoja/objeto verde siguen rechazados.
- Latencia mediana de la regresión por etapas: 60,3 ms. El modelo ONNX activo es el que procesa la cámara; la paridad de cajas PyTorch↔ONNX con muchos candidatos no fue exacta, por lo que las métricas operativas se tomaron del ONNX.

Sigue siendo **piloto**: el detector usa fotos de lesión a encuadre completo, no hojas completas en escenas de campo, y no hubo cámara física ni validación agronómica.

## Archivos

- `scripts/dataset/adapt_new_leaves.py` (`prepare`, `train`, `probe`) y `scripts/dataset/adapt_new_detector.py`: preparación y entrenamiento local. Las etapas de creación requieren destinos nuevos.
- `results/classification/new76_v1/{manifest,evaluation,historical,baseline,candidate_mpi,camera_source}.json`, `candidate.pt`, `candidate.onnx`: particiones, pesos y respuestas por foto.
- `dataset/leaf_detector/new76_v2/{additional.json,data.yaml}`: 13 hojas completas añadidas (16 a train, 4 a validación); `results/leaf_detector/new76_v2/weights/{best.pt,best.onnx}`: detector vigente del piloto.
- `results/classification/new76_v1/v2_mpi.json` y `results/leaf_detector/new76_v2/{scores,evaluation}.json`: respuestas por foto y resumen.
- `results/leaf_detector/stage_regression/{new76,v2_controls}.csv`: verificación por etapa y controles. El servicio académico 8000 conserva su modelo original. Para revertir el piloto, detener su job MPI y arrancar de nuevo con el detector `pilot_v1.onnx` y el clasificador original según la guía previa.
