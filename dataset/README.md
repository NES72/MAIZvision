# Dataset — MaízVision

> **Esta carpeta no contiene el dataset y no se versiona en Git.**
> Aquí solo vive esta documentación y la estructura de referencia.

## 1. Dataset esperado

- **Nombre:** Maize Leaf Disease Dataset.
- **Origen:** Roboflow, versión 5.
- **Formato:** YOLOv11.
- **Licencia:** CC BY 4.0.
- **Imágenes aproximadas:** 7.427.

## 2. Dónde colocar los archivos

El dataset puede permanecer **fuera** del repositorio. Se recomienda una ruta local, por ejemplo:

```
D:/datasets/maize-leaf-disease-v5/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Luego se indica la ruta en `.env`:

```env
DATASET_DIR=D:/datasets/maize-leaf-disease-v5
DATASET_YAML=D:/datasets/maize-leaf-disease-v5/data.yaml
```

## 3. Estructura local de referencia

Si prefieres tenerlo dentro del proyecto, usa estas carpetas (ya creadas):

```
dataset/
├── train/
├── valid/
└── test/
```

En cualquier caso, `dataset/` está excluido por `.gitignore` (salvo este README).

## 4. Clases del dataset

| ID | Clase |
|----|-------|
| 0 | Common rust |
| 1 | Gray leaf spot |
| 2 | Healthy |
| 3 | Leaf blight |
| 4 | Maize streak virus |

El orden y los nombres deben tomarse **del `data.yaml` real**, no de este documento.

## 5. Formato de etiquetas

Cada imagen tiene un archivo `.txt` con una línea por objeto:

```
<class_id> <x_center> <y_center> <width> <height>
```

Coordenadas normalizadas en `[0, 1]`. No se deben modificar las etiquetas originales.

## 6. Advertencia sobre las anotaciones

Las anotaciones disponibles delimitan aparentemente **hojas completas o secciones de hojas**, no necesariamente cada lesión individual. La interpretación definitiva debe verificarse en la Etapa 3 antes de sacar conclusiones sobre el modelo.

## 7. Reglas

- No subir imágenes ni etiquetas a Git.
- No descargar el dataset automáticamente.
- No modificar etiquetas sin documentar el cambio.
- Verificar conteos por split y por clase en la Etapa 3.
