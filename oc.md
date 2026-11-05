Perfecto. Continuamos con MaízVision, y desde esta etapa incorporamos dos reglas de trabajo:

- Git: antes de modificar archivos revisaremos el estado del repositorio; después registraremos los cambios con un commit claro. No trabajaremos directamente sobre cambios ajenos ni sobrescribiremos trabajo sin revisarlo.
- Docker: mantendremos el proyecto preparado para ejecutarse en contenedores. No vamos a instalar dependencias dentro de la imagen Docker todavía: primero validaremos el entorno Python local y luego prepararemos la configuración Docker de forma ordenada.

La instalación seguirá siendo exclusivamente dentro de `.venv`, sin tocar Python 3.14 ni descargar modelos o entrenar.

Una corrección importante antes de ejecutar: la documentación oficial de PyTorch indica que la pareja correcta es `torch==2.14.1` con `torchvision==0.29.1`, no `0.29.2`. El comando oficial para CPU utiliza el índice de PyTorch.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pytorch.org\&sz=32)

PyTorch+1



### Instrucciones para OpenCode

Copia este prompt y ejecútalo en el proyecto:

Continuamos con la ETAPA 2.2 de MaízVision. El usuario aprobó la instalación de las dependencias esenciales.

REGLAS OBLIGATORIAS:

- Trabajar dentro del repositorio Git existente, sin crear otro proyecto.
- Antes de modificar nada, ejecutar `git status` y revisar la rama actual.
- No descartar, sobrescribir ni revertir cambios existentes.
- Mantener el proyecto preparado para Docker; no instalar paquetes globalmente ni dentro de Docker todavía.
- Todo Python debe instalarse en `.venv`.
- No tocar Python 3.14.
- No descargar modelos ni datasets.
- No entrenar.

TAREAS:

1. Revisar `requirements.txt`, `.gitignore`, `README.md` y la estructura actual.
2. Crear `requirements-torch.txt` con:\
   `--index-url https://download.pytorch.org/whl/cpu`\
   `torch==2.14.1`\
   `torchvision==0.29.1`

   IMPORTANTE: usar torchvision 0.29.1, no 0.29.2. La documentación oficial de PyTorch confirma esta pareja para CPU.
3. Actualizar `requirements.txt` con las dependencias esenciales y versiones fijadas. Incluir:
   - ultralytics==8.4.202
   - opencv-python==4.14.0.94
   - onnx==1.23.2
   - onnxruntime==1.31.1
   - numpy==2.5.4
   - PyYAML==6.0.3
   - tqdm==4.70.1
   - python-dotenv==1.2.4
   - Pillow==13.0.0
   - pytest==9.2.0
   No incluir torch ni torchvision en este archivo.\
   Dejar pandas, matplotlib, scikit-learn y seaborn para una etapa posterior.
4. Instalar primero PyTorch CPU y TorchVision desde `requirements-torch.txt`, después el resto desde `requirements.txt`. Usar explícitamente `.venv\Scripts\python.exe -m pip`.
5. Verificar:
   - versiones instaladas;
   - `pip check`;
   - importaciones de torch, torchvision, ultralytics, cv2, onnx, onnxruntime y numpy;
   - `torch.cuda.is_available()` debe devolver False;
   - confirmar que Python ejecutado pertenece a `.venv`.
6. Si hay incompatibilidades:
   - detenerse;
   - no improvisar cambios de versiones;
   - mostrar el error y proponer una corrección.
7. Git:
   - revisar `git diff`;
   - revisar que no se hayan agregado `.venv`, datasets, modelos, archivos temporales ni secretos;
   - mostrar los archivos modificados;
   - crear un commit con mensaje:\
     `chore: configure Python dependencies for MaizVision`
   - no hacer push sin autorización.
8. Docker:
   - no construir imágenes ni descargar imágenes todavía;
   - verificar si Docker está disponible con `docker version`;
   - informar si el daemon está detenido;
   - no cambiar la configuración de Docker.

Al terminar, entregar un informe con instalaciones, versiones, espacio utilizado si puede medirse, verificaciones, commit creado y cualquier problema pendiente. No declarar una tarea exitosa si no se comprobó.

Importante: si Docker sigue con el daemon detenido, no es un impedimento para esta instalación. Primero dejamos Python funcionando; después abordaremos Docker y la ejecución paralela.

Cuando OpenCode termine, pégame su informe completo. Revisaremos el resultado antes de avanzar a la siguiente etapa.