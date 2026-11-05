# MaízVision

Sistema de visión artificial en tiempo real para la detección de posibles enfermedades en hojas de maíz mediante procesamiento paralelo y distribuido.

**Asignatura:** Sistemas Paralelos y Distribuidos
**Versión del documento:** Etapa 1 — Estructura y documentación

---

## 1. Objetivo

Desarrollar un sistema capaz de capturar imágenes de hojas de maíz mediante una cámara, identificar posibles enfermedades con inteligencia artificial y procesar las imágenes con técnicas de paralelismo y distribución.

La aplicación debe mostrar en pantalla:

- Imagen capturada por la cámara.
- Enfermedad identificada.
- Porcentaje de confianza.
- Estado de la detección.
- Tiempo de procesamiento.
- FPS de procesamiento.

Las cajas de detección son opcionales: la interfaz prioriza el resultado de la clasificación sobre el dibujo de recuadros.

## 2. Alcance de la Etapa 1

Esta etapa **solo** crea la estructura del repositorio y su documentación inicial.

No incluye:

- Entrenamiento del modelo.
- Descarga del dataset.
- Instalación de dependencias pesadas.
- Implementación de los módulos de cómputo.

## 3. Tecnologías previstas

| Área | Tecnología |
|------|------------|
| Visión y entrenamiento | Python, YOLO11, Ultralytics |
| Formato de modelo | ONNX |
| Procesamiento en C++ | OpenCV, ONNX Runtime |
| Paralelismo de memoria compartida | OpenMP |
| Procesamiento distribuido | OpenMPI |
| Compilación | CMake |
| Entorno distribuido | Docker, Docker Compose |
| Control de versiones | Git |

## 4. Dataset

- **Nombre:** Maize Leaf Disease Dataset.
- **Origen:** Roboflow (versión 5).
- **Formato:** YOLOv11.
- **Licencia:** CC BY 4.0.
- **Imágenes aproximadas:** 7.427.
- **Clases:**

| ID | Clase |
|----|-------|
| 0 | Common rust |
| 1 | Gray leaf spot |
| 2 | Healthy |
| 3 | Leaf blight |
| 4 | Maize streak virus |

El dataset **no se versiona** en Git. Se enlaza mediante la ruta configurada en `.env`. Ver [`dataset/README.md`](dataset/README.md).

> Las anotaciones disponibles delimitan aparentemente hojas completas o secciones de hojas, no necesariamente lesiones individuales. Su interpretación definitiva debe verificarse antes de extraer conclusiones.

## 5. Estructura del repositorio

```
vision_artificial_proyect/
├── README.md
├── .gitignore
├── CMakeLists.txt
├── requirements.txt
├── .env.example
│
├── docs/                  Documentación y arquitectura
├── dataset/               Imágenes y etiquetas (no versionado)
├── models/                Modelos ONNX entrenados (no versionado)
├── python/                Preparación, entrenamiento y exportación
├── src/                   Código principal en C++
├── tests/                 Pruebas unitarias e integración
├── infrastructure/        Docker y configuración del clúster
├── scripts/               Scripts de ejecución
├── benchmarks/            Definiciones y utilidades de medición
└── results/               Resultados experimentales
```

La descripción detallada de cada módulo está en [`docs/architecture.md`](docs/architecture.md).

## 6. Etapas de desarrollo

| Etapa | Trabajo | Estado |
|-------|---------|--------|
| 1 | Crear estructura y documentación | En curso |
| 2 | Preparar entorno Python y C++ | Pendiente |
| 3 | Verificar y preparar el dataset | Pendiente |
| 4 | Entrenar YOLO11n y evaluar resultados | Pendiente |
| 5 | Exportar a ONNX y probar inferencia | Pendiente |
| 6 | Implementar cámara en tiempo real | Pendiente |
| 7 | Implementar OpenMP | Pendiente |
| 8 | Implementar MPI | Pendiente |
| 9 | Integrar procesamiento híbrido | Pendiente |
| 10 | Realizar benchmarks y elaborar informe | Pendiente |

El detalle, entregables y criterios de aceptación están en [`docs/development-plan.md`](docs/development-plan.md).

## 7. Requisitos del equipo

El desarrollo se orienta a un equipo con:

- Intel Core i5-10210U (4 núcleos físicos / 8 hilos lógicos).
- 8 GB de RAM.
- Windows como entorno de desarrollo local.

Por esto se adopta **YOLO11n** (variante pequeña) y se recomienda Google Colab para el entrenamiento si los recursos locales resultan insuficientes.

## 8. Puesta en marcha (Etapa 1)

Solo se requiere Git y Python para validar la estructura.

```bash
# Verificar la estructura
tree /F

# Verificar Python
python --version

# (Opcional) Crear entorno virtual — no instala nada aún
python -m venv .venv
```

> No ejecutar todavía `pip install -r requirements.txt`: las dependencias se instalan formalmente en la Etapa 2.

## 9. Estado de herramientas del equipo

Verificado durante la Etapa 1:

| Herramienta | Estado |
|-------------|--------|
| Python 3.14.0 | Instalado |
| pip 26.2.2 | Instalado |
| Git 2.50.1 | Instalado |
| CMake | No instalado |
| Compilador C++ (g++/MSVC) | No instalado |
| OpenMPI (mpiexec) | No instalado |

> Nota: Python 3.14 es muy reciente y puede no tener paquetes precompilados para todas las dependencias (PyTorch/Ultralytics). En la Etapa 2 se evaluará usar Python 3.11 o 3.12 para mayor compatibilidad.
