# Dataset — MaízVision

> El dataset original está en `dataset/`, pero **las imágenes y etiquetas no se versionan en Git**.
> Se versionan este README, `data.local.yaml`, `data.yaml`, la procedencia y los manifiestos CSV/JSON.
> `dataset/processed/` es una copia regenerable y está excluida de Git.

## 1. Procedencia

- **Nombre:** Maize Leaf Disease Dataset.
- **Plataforma:** Roboflow Universe.
- **Workspace:** `detection-of-corn-crop-diseases-using-yolov8`.
- **Proyecto:** `maize-leaf-disease-dataset-zs2kf`.
- **Versión:** 5.
- **Exportado:** 2026-07-02.
- **Licencia:** CC BY 4.0.
- **Formato:** YOLOv11.
- **Imágenes totales:** 7.427 (conteo real verificado).
- **URL:** https://universe.roboflow.com/detection-of-corn-crop-diseases-using-yolov8/maize-leaf-disease-dataset-zs2kf/dataset/5

Preprocesamiento aplicado por Roboflow:
- Auto-orientación y eliminación de EXIF.
- Redimensionado a 640×640 (stretch).

Aumentación aplicada:
- 50 % de probabilidad de volteo horizontal.
- Brillo aleatorio entre −5 % y +5 %.
- Rotación de cajas entre −5° y +5°.

## 2. Ubicación y estructura

`dataset/raw/` **no existe**. El dataset original está directamente en `dataset/`:

```
dataset/
├── data.yaml                 (original Roboflow, intacto)
├── data.local.yaml           (rutas relativas correctas, versionado)
├── README.md
├── README.dataset.txt
├── README.roboflow.txt
├── manifests/                (CSV/JSON versionables)
├── train/
│   ├── images/               (6602 imágenes)
│   └── labels/               (6602 .txt)
├── valid/
│   ├── images/               (413 imágenes)
│   └── labels/               (413 .txt)
├── test/
│   ├── images/               (412 imágenes)
│   └── labels/               (412 .txt)
└── processed/                (generado, no versionado)
    ├── data.yaml
    ├── train/{images,labels}
    ├── valid/{images,labels}
    └── test/{images,labels}
```

No se duplicó la descarga original dentro de `dataset/raw/` para no gastar ~600 MB.
La copia procesada se regenera con los scripts de la sección 7.

## 3. Clases

`data.yaml` declara `nc: 5` y los nombres coinciden con lo esperado:

| ID | Clase |
|----|-------|
| 0 | Common rust |
| 1 | Gray leaf spot |
| 2 | Healthy |
| 3 | Leaf blight |
| 4 | Maize streak virus |

Cajas originales (incluyendo polígonos convertidos) y procesadas:

| ID | Clase | Orig. train | Orig. valid | Orig. test | Orig. total | Proc. train | Proc. valid | Proc. test | Proc. total |
|----|-------|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Common rust | 1374 | 78 | 92 | 1544 | 1365 | 78 | 92 | 1535 |
| 1 | Gray leaf spot | 1344 | 80 | 89 | 1513 | 1340 | 80 | 89 | 1509 |
| 2 | Healthy | 1442 | 83 | 82 | 1607 | 1442 | 83 | 82 | 1607 |
| 3 | Leaf blight | 1502 | 104 | 79 | 1685 | 1502 | 104 | 79 | 1685 |
| 4 | Maize streak virus | 1282 | 83 | 87 | 1452 | 1258 | 79 | 87 | 1424 |

Las cajas originales por split incluyen los 17 polígonos convertidos: train 6944,
valid 428, test 429 (total 7801). Tras la deduplicación quedan train 6907, valid 424,
test 429 (total 7760).

## 4. Integridad verificada (auditoría original)

| Comprobación | Resultado |
|---|---|
| Imágenes train / valid / test | 6602 / 413 / 412 = 7427 |
| Etiquetas train / valid / test | 6602 / 413 / 412 = 7427 |
| Imágenes sin etiqueta | 0 |
| Etiquetas sin imagen | 0 |
| Etiquetas completamente vacías | 0 |
| Imágenes dañadas | 0 |
| Tamaños de imagen | 100 % 640×640 |
| Coordenadas fuera de [0, 1] | 0 |
| Cajas con ancho/alto ≤ 0 | 0 |
| IDs de clase fuera de 0–4 | 0 |
| Imágenes sin caja tras convertir polígonos | 0 |

## 5. Anotaciones: hallazgos

### 5.1 Cajas grandes (hoja completa o sección)

La geometría real de las cajas indica que **no delimitan lesiones individuales**:

| Métrica (normalizada) | Media | p10 | Mediana | p90 | Máx |
|---|---|---|---|---|---|
| Ancho | 0.7291 | 0.4211 | 0.7625 | 0.9945 | 1.0000 |
| Alto | 0.7011 | 0.3430 | 0.7422 | 0.9961 | 1.0000 |
| Área | 0.5187 | 0.2003 | 0.5040 | 0.8902 | 1.0000 |

En píxeles (640×640) la caja mediana mide ~488 × 475 px. El 50 % de las cajas ocupa
≥ 50 % de la imagen. Solo 8 cajas tienen área < 1 %.

**Conclusión:** las anotaciones representan hojas completas o secciones de hoja, no
manchas individuales. La clasificación final debe interpretarse a nivel de hoja/imagen.

### 5.2 Cajas por imagen

| Cajas por imagen (original) | Imágenes |
|---|---:|
| 0 | 9 |
| 1 | 7093 |
| 2 | 290 |
| 3 | 29 |
| 4 | 6 |

325 imágenes tienen más de una caja, y todas las cajas de una misma imagen pertenecen
a la misma clase (no hay imágenes multi-clase). Las 9 imágenes con 0 cajas eran las que
solo tenían polígonos; tras la conversión todas tienen 1 caja válida.

### 5.3 Líneas en formato polígono

El original contiene **17 líneas** con más de 5 tokens (16 en `train`, 1 en `test`).
Son 17 archivos; 9 de ellos contenían **solo** polígonos.

En la copia procesada se convirtieron las 17 líneas a su caja envolvente usando mínimos
y máximos de las coordenadas normalizadas. Resultado:
- 17 archivos con polígonos convertidos.
- 9 imágenes que solo tenían polígonos conservadas con 1 caja válida.
- 0 líneas poligonales restantes.
- 0 líneas inválidas.
- 0 imágenes excluidas por falta de cajas.

### 5.4 Duplicados por contenido

Auditoría original:
- 119 grupos de imágenes idénticas: 238 archivos.
- 40 grupos cruzan splits (80 archivos):
  - train ↔ valid: 16 grupos (32 archivos)
  - train ↔ test: 21 grupos (42 archivos)
  - valid ↔ test: 3 grupos (6 archivos)
- 79 grupos son duplicados dentro de un mismo split (158 archivos).

Resultado de la Etapa 3.1:
- 40 exclusiones propuestas y aplicadas en `processed/`:
  - 36 archivos de `train`
  - 4 archivos de `valid`
  - 0 archivos de `test`
- 0 duplicados entre los splits procesados.
- 79 grupos de duplicados dentro del mismo split permanecen en `processed/`
  (158 archivos). No son fuga entre splits; se conservaron para no borrar
  imágenes ni elegir etiquetas sin aprobación.

**Política aplicada:** para cada grupo duplicado se elige el split con mayor número de
cajas tras convertir polígonos; en empate se prefiere `test`, luego `valid`, luego
`train`. Se conservan todas las copias del split destino y se excluyen las copias de
los otros splits. La política es determinista y está registrada en los manifiestos.

**Ambigüedad importante:** los 119 grupos tienen etiquetas distintas entre sus copias.
- 20 grupos difieren en el número de cajas (no hay pares comparables).
- 0 grupos difieren en el conjunto de clases.
- De los 99 grupos con el mismo número de cajas, 52 tienen una diferencia máxima de
  coordenadas > 0.05 (~32 px en 640) y 47 tienen diferencias ≤ 0.05, pero no nulas.

Por eso, aunque la deduplicación elimina la fuga entre splits, la elección de qué copia
conservar **afecta las anotaciones**. La copia procesada es una propuesta revisable;
conviene revisar `dataset/manifests/label_conflicts.csv` antes de entrenar.

## 6. Rutas y YAML

El `data.yaml` original usa `../train/images`, `../valid/images` y `../test/images`.
La ruta `dataset/../train/images` no existe, pero Ultralytics 8.4.202 aplica un
*fallback* y prueba `dataset/train/images` (`ultralytics/data/utils.py`, líneas 782–792).
Por eso el original funciona con Ultralytics, aunque no con scripts que resuelvan rutas
de forma ingenua.

Archivos de configuración:
- `dataset/data.local.yaml`: creado con `train: train/images`, `val: valid/images`,
  `test: test/images`, `nc: 5` y los nombres. Las tres rutas existen.
- `dataset/processed/data.yaml`: generado para la copia procesada. No incluye la clave
  `path`; Ultralytics usa el directorio del YAML como raíz. Las tres rutas existen.

## 7. Procedimiento reproducible (Etapa 3.1)

### 7.1 Scripts

```
scripts/dataset/dataset_utils.py          utilidades de parseo, hash y estadísticas
scripts/dataset/analyze_duplicates.py     detecta duplicados SHA-256 y propone exclusiones
scripts/dataset/report_label_conflicts.py compara etiquetas dentro de grupos duplicados
scripts/dataset/build_processed.py        construye dataset/processed/
scripts/dataset/validate_processed.py     valida processed y compara con el original
```

### 7.2 Comandos

```powershell
.\.venv\Scripts\python.exe scripts\dataset\analyze_duplicates.py --dataset-root dataset --manifests-dir dataset\manifests
.\.venv\Scripts\python.exe scripts\dataset\report_label_conflicts.py --dataset-root dataset --duplicates-csv dataset\manifests\duplicates.csv --output-dir dataset\manifests
.\.venv\Scripts\python.exe scripts\dataset\build_processed.py --dataset-root dataset --processed-root dataset\processed --manifests-dir dataset\manifests --duplicates-csv dataset\manifests\duplicates.csv --force
.\.venv\Scripts\python.exe scripts\dataset\validate_processed.py --dataset-root dataset --processed-root dataset\processed --manifests-dir dataset\manifests
```

`build_processed.py` solo borra `dataset/processed/` cuando se pasa `--force`; nunca
toca `dataset/train`, `dataset/valid`, `dataset/test` ni los YAML originales.

### 7.3 Manifiestos generados

| Archivo | Contenido |
|---|---|
| `duplicates.csv` | Una fila por archivo duplicado, con hash, split, cajas y acción propuesta |
| `duplicates_summary.csv` | Una fila por grupo duplicado, con archivos y destino |
| `exclusion_proposal.csv` | 40 archivos propuestos para exclusión entre splits |
| `label_conflicts.csv` | Diferencias de etiquetas dentro de cada grupo duplicado |
| `label_conflicts_report.json` | Resumen de conflictos de etiquetas |
| `processed_manifest.csv` | 7387 archivos procesados, cajas y origen |
| `excluded_no_boxes.csv` | Vacío (0 imágenes sin cajas tras la conversión) |
| `invalid_lines.csv` | Vacío (0 líneas inválidas) |
| `processed_stats.csv` | Imágenes y cajas por split y clase |
| `stats_comparison.csv` | Comparación original vs procesado |
| `class_comparison.csv` | Comparación por clase |
| `duplicates_report.json` | Resumen de duplicados |
| `processing_report.json` | Resumen del procesamiento |
| `validation_report.json` | Resultado de todas las validaciones |

### 7.4 Resultado de validación

Todas las comprobaciones pasan:

| Comprobación | Resultado |
|---|---|
| Correspondencia imagen ↔ etiqueta | PASS |
| Todas las imágenes procesadas tienen cajas | PASS |
| Cero líneas poligonales sin convertir | PASS |
| Coordenadas válidas en [0, 1] | PASS |
| Clases entre 0 y 4 | PASS |
| Cero duplicados entre splits procesados | PASS |
| `data.yaml` existe | PASS |
| Rutas de `data.yaml` existen | PASS |

Conteos finales:

| Split | Imágenes originales | Imágenes procesadas | Cajas originales | Cajas procesadas |
|---|---:|---:|---:|---:|
| train | 6602 | 6566 | 6944 | 6907 |
| valid | 413 | 409 | 428 | 424 |
| test | 412 | 412 | 429 | 429 |
| **Total** | **7427** | **7387** | **7801** | **7760** |

### 7.5 Espacio ocupado

| Elemento | Bytes | MiB |
|---|---:|---:|
| Dataset original (train + valid + test) | 699.367.084 | 666,97 |
| Dataset procesado | 696.432.769 | 664,17 |
| Manifiestos CSV/JSON | 2.052.229 | 1,96 |
| Carpeta `dataset/` completa (original + processed + manifests) | 1.397.861.302 | 1.333,10 |

Espacio libre en `D:` al finalizar: ~288,72 GiB.

## 8. Cómo obtener el dataset

1. Ir a la URL de Roboflow indicada en la sección 1.
2. Descargar la versión 5 en formato YOLOv11.
3. Descomprimir y conservar `train/`, `valid/`, `test/` y `data.yaml`.
4. Copiar el contenido a `dataset/` (no a Git).

## 9. Reglas

- No subir imágenes ni etiquetas a Git.
- No modificar los originales.
- Cualquier limpieza se hace en `dataset/processed/` y se documenta en los manifiestos.
- La copia procesada es una propuesta: revisar los conflictos de etiquetas antes de entrenar.
- No publicar métricas de entrenamiento sin ejecutar el entrenamiento real.
