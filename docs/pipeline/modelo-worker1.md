# Modelo binario de Worker1 (gate de hoja) — MaízVision

## 1. Estado actual

El gate de Worker1 (fase F3) es **heurístico**: usa OpenCV para evaluar nitidez, iluminación, tamaño, color verde y forma. No requiere modelo ni datos negativos.

El modelo binario `HOJA_MAIZ` / `NO_HOJA_MAIZ` (fase F5) **aún no existe**. Requiere recolectar 1 500-3 000 imágenes negativas.

## 2. Estrategia de dos capas

### Capa 1 — Gate heurístico (implementado, F3)

- Nitidez: varianza del Laplaciano (umbral inicial 30).
- Iluminación: media de luminancia (corte 20-245).
- Tamaño: componente conexo mayor > 5 % del área.
- Color: máscara verde HSV (H 25-95, S 45-255, V 40-255).
- Forma: relación de aspecto y solidez.

Coste: < 5 ms por fotograma. Acepta ≥ 99 % de las 7 387 imágenes positivas.

### Capa 2 — Modelo binario MobileNetV3-Small (pendiente, F5)

- Arquitectura: `mobilenet_v3_small(IMAGENET1K_V1)` → `classifier[3] = Linear(in, 2)`.
- Preprocesado idéntico al de Worker2 (resize 256, crop 224, normalización ImageNet).
- Umbral asimétrico: ≥ 0,80 de probabilidad de hoja para aceptar.
- Combinación con la Capa 1: si la heurística dice `no_leaf`, el modelo solo puede rechazar.

## 3. Taxonomía de negativos necesarios

| Categoría | Cantidad | Descripción |
|-----------|----------|-------------|
| N1 Fondo de cultivo | 250-400 | Suelo, sustrato, plástico de mulch |
| N2 Partes de maíz (no hoja) | 200-300 | Tallo, ráquis, espiga, husca, mazorca (negativos duros) |
| N3 Hojas de otros cultivos | 250-400 | Trigo, arroz, soya, pasto, maleza |
| N4 Objetos de la escena | 150-250 | Mano, dedos, herramientas, etiquetas |
| N5 Hojas no clasificables | 150-250 | Secas, rotas, caídas |
| N6 Cielo, contraluz, paredes | 150-250 | Fallo típico del teléfono mal apuntado |
| N7 Fondo desenfocado | 100-200 | Caso "todo borroso" |
| N8 Negativos sintéticos | 100-200 | Degradados, ruido, patches |

**Fuentes permitidas:** captura propia con el teléfono, frames rechazados por el gate (aprendizaje activo), crops propios. **No** ImageNet ni datasets externos sin autorización.

## 4. Plan de implementación (F5)

1. Recolectar negativos (2-3 días de captura humana).
2. `build_leaf_gate_manifest.py` (reutiliza `dataset_utils.py`).
3. `train_leaf_gate.py` (reutiliza `modeling.py:build_model(num_classes=2)`).
4. `export_leaf_gate.py` (misma receta que `export_fase14.py`: opset 17, `input`/`logits`, batch dinámico).
5. Refactor de `onnx_classifier` a nº de clases dinámico.
6. Integrar el binario encima del heurístico.

## 5. Decisión recomendada

Si no hay tiempo para recolectar negativos, quedarse con la **Capa 1 como gate único**. Resuelve el 80 % del problema (fondos, blur) con 0 riesgo de datos y 0 entrenamiento.

El modelo de 5 enfermedades (`model.onnx`) **no se toca** en ninguna fase. El binario será un segundo modelo independiente.