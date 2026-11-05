# Modelos — MaízVision

> **Esta carpeta no se versiona en Git** (excepto este README).
> Los pesos y modelos exportados son artefactos generados, no código fuente.

## 1. Contenido esperado

| Archivo | Origen | Etapa |
|---------|--------|-------|
| `best.pt` | Entrenamiento YOLO11n | 4 |
| `maizvision_yolo11n.onnx` | Exportación desde `best.pt` | 5 |
| `classes.txt` | Nombres de clase en orden de ID | 5 |

## 2. Flujo

```
best.pt  ──▶ export ──▶ maizvision_yolo11n.onnx
                              │
                              ▼
                    ONNX Runtime (C++)
```

## 3. Convención de nombres

```
models/
├── maizvision_yolo11n.onnx
├── maizvision_yolo11n_meta.json   (opcional: opset, input shape, clases)
├── classes.txt
└── best.pt                        (opcional, no recomendado versionar)
```

`classes.txt` contiene un nombre por línea, en el orden del ID de clase:

```
Common rust
Gray leaf spot
Healthy
Leaf blight
Maize streak virus
```

## 4. Configuración

La ruta del modelo se define en `.env`:

```env
MODEL_PATH=./models/maizvision_yolo11n.onnx
MODEL_CLASSES_PATH=./models/classes.txt
```

## 5. Verificación esperada (Etapa 5)

- Entrada: `1x3x640x640` (float32, normalizada).
- Salida: forma documentada tras la exportación.
- Paridad de predicciones entre Ultralytics y ONNX Runtime.

> No colocar todavía modelos aquí. Esta carpeta solo documenta dónde irán.
