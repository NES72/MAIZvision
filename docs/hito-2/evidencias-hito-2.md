# Evidencias del Hito 2 — MaízVision

## Requisitos del docente y estado

### Infraestructura contenerizada

| # | Requisito | Estado | Evidencia |
|---|-----------|--------|-----------|
| 1 | Despliegue funcional de al menos 3 nodos (Master + 2 Workers) | TERMINADO | `docker compose ps`: master, worker1, worker2 (todos healthy) |
| 2 | Docker Compose | TERMINADO | `compose.yaml` (4 servicios: master, worker1, worker2, ssh-init) |
| 3 | Red bridge interna | TERMINADO | `maizvision_net`, driver bridge, subnet 172.28.0.0/24 |
| 4 | Resolución de nombres entre contenedores | TERMINADO | `verify.ps1`: PASS DNS master/worker1/worker2 |
| 5 | Acceso SSH sin contraseña | TERMINADO | `verify.ps1`: PASS SSH 3×3 (todas las combinaciones) |

### Compiladores y bibliotecas

| # | Requisito | Estado | Evidencia |
|---|-----------|--------|-----------|
| 6 | GCC/G++ instalado y funcional | TERMINADO | `verify.ps1`: PASS gcc, g++ disponible, g++ compila y ejecuta. Versión 13.3.0 |
| 7 | OpenMP instalado y probado | TERMINADO | `verify.ps1`: PASS OpenMP compila y ejecuta (2 hilos). `_OPENMP` verificado |
| 8 | OpenMPI instalado y probado | TERMINADO | `verify.ps1`: PASS MPI 3 ranks en 3 nodos. OpenMPI 4.1.6 |
| 9 | Smoke tests verificables | TERMINADO | CTest 16/16 passed (incluye inferencia ONNX y preprocesado) |

### Código base

| # | Requisito | Estado | Evidencia |
|---|-----------|--------|-----------|
| 10 | Versión secuencial T1 finalizada | TERMINADO | `maizvision_sequential` ejecutable, accuracy 0.999, 3996/4000 correctas |
| 11 | Ejecución con datos sintéticos o reales | TERMINADO | Datos sintéticos (Nearest Centroid, 32 features). También inferencia real con MobileNetV3 |
| 12 | Verificación de correctitud matemática | TERMINADO | `test_centroid_classifier` PASS, `test_mpi_distribution` PASS, `test_hybrid_distribution` PASS |
| 13 | Huella de memoria inicial de T1 | PARCIAL | No hay medición histórica inicial. Se registra como línea base reconstruida: RSS ~108 MB (sequential), ~206 MB (backend) |
| 14 | Primera versión paralela OpenMP o MPI funcionando | TERMINADO | `maizvision_openmp` (CTest 7/7), `maizvision_mpi` (CTest 8/8), `maizvision_hybrid` (CTest 9/9) |

### Repositorio

| # | Requisito | Estado | Evidencia |
|---|-----------|--------|-----------|
| 15 | Repositorio GitHub activo | TERMINADO | https://github.com/NES72/MAIZvision |
| 16 | Carpeta `src/` | TERMINADO | `src/{core,sequential,openmp,mpi,hybrid,benchmark,vision,inference,backend}/` |
| 17 | Carpeta `infrastructure/` | TERMINADO | `infrastructure/docker/{Dockerfile,node-entrypoint.sh,ssh-init.sh,sshd_config,mpi_hostfile}` |
| 18 | Carpeta `data/` | TERMINADO | `data/raw/leaf_verification/` (datasets descargados), `dataset/` (Roboflow v5) |
| 19 | Carpeta `scripts/` | TERMINADO | `scripts/{backend,cluster,dataset,mpi,hybrid,benchmark,inference}/` |
| 20 | Carpeta `docs/` | TERMINADO | `docs/{architecture.md,cluster.md,hito2/*,pipeline/*,demo/*}` |
| 21 | README.md con instrucciones de clonación | TERMINADO | Sección 8 (puesta en marcha) |
| 22 | README.md con instrucciones Docker Compose | TERMINADO | Sección 10 (clúster) + sección 16 (producto) |

## Comandos utilizados

### Levantar el sistema
```powershell
docker compose up -d --build
docker compose ps
curl.exe -s http://localhost:8000/health
```

### Verificar el clúster
```powershell
.\scripts\cluster\verify.ps1
```

### Compilar y probar
```powershell
docker compose exec -T -u mpiuser master bash -c '
  cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/maizvision-build -j2
  ctest --test-dir /tmp/maizvision-build --output-on-failure
'
```

### Ejecutar modalidades
```powershell
docker compose exec -T -u mpiuser master bash -c "/tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32"
docker compose exec -T -u mpiuser master bash -c "/tmp/maizvision-build/maizvision_openmp --train 20000 --test 4000 --seed 42 --features 32 --threads 2"
.\scripts\mpi\run_mpi.ps1
.\scripts\hybrid\run_hybrid.ps1
```

### Analizar imagen por HTTP
```powershell
$img = "results\backend\fase27_20261111\pruebas_api\muestra.jpg"
curl.exe -s -X POST -F "image=@$img" -F "mode=sequential" http://localhost:8000/analyze
```

### Interfaz web
```powershell
cd web
npm install
npm run dev    # http://localhost:5173
```

## Resultados de pruebas

### CTest
```
16/16 tests passed (0 failed)
Total Test time = 9.65 sec
```

### verify.ps1
```
PASS=14 FAIL=0
DNS ×3, ping ×3, SSH 3×3, gcc, g++, OpenMP, MPI 3 ranks en 3 nodos
```

### Rendimiento (wall_ms por petición, misma imagen)

| Modo | wall_ms | ranks |
|------|---------|-------|
| sequential (persistente) | 12,6 | 0 |
| openmp (persistente) | 9,8 | 0 |
| mpi (legacy, fork) | 1811,3 | 3 |
| hybrid (legacy, fork) | 1034,0 | 3 |
| pipeline (MPI ring) | 3,8-7,3 | 3 |

### Gate binario

| Imagen | Heurístico | Binario | Resultado |
|--------|-----------|---------|-----------|
| Hoja de maíz real | ok | HOJA_MAIZ | valid=true |
| Imagen azul sólida | blur | (no alcanza) | valid=false, reason=blur |
| Textura verde | ok | HOJA_MAIZ | valid=true, reason=ok |
| Imagen pequeña (64×64) | too_small | (no alcanza) | valid=false, reason=too_small |

### Modelo binario

- Val accuracy: 0,9985 (epoch 5)
- Test accuracy: 0,9955 (669/672)
- ONNX max logit diff: 2,93e-05
- Tamaño: 6,09 MB

## Limitaciones conocidas

1. **Sin paralelismo real entre etapas del pipeline:** El mutex serializa las operaciones MPI. No hay fotogramas en distintas etapas simultáneamente.
2. **Sin cola acotada real:** No existe estructura de cola con drop-oldest. El mutex actúa como serializador.
3. **Sin prueba de cámara física:** No hay cámara disponible en esta máquina. La implementación existe pero no se probó con hardware real.
4. **Sin prueba de rendimiento de 3 minutos:** Se propuso el procedimiento pero no se ejecutó (requiere autorización).
5. **Modelo binario incompleto (F5):** Entrenado solo con maíz vs otras hojas. Falta recolectar imágenes sin hojas de maíz.
6. **PlantDoc parcial:** Solo ~1.024 de ~2.202 imágenes descargadas.
7. **FPS no instantáneo:** El frontend calcula FPS sobre los últimos 6 análisis, no sobre frames capturados.
8. **rejectedCount no cuenta rechazos del gate:** Solo se incrementa en errores de red.
9. **`.env.example` desactualizado:** Describe variables de un detector YOLO que no existen.

## Pendientes reales

1. Recolectar 1 500-3 000 imágenes negativas sin hojas de maíz.
2. Reentrenar el gate binario con los 3 tipos de negativos.
3. Implementar cola acotada real con drop-oldest y múltiples fotogramas en vuelo.
4. Añadir timeout a MPI_Recv en los workers.
5. Corregir `reason` en Worker2 (sobrescribe className).
6. Actualizar contadores del frontend (rejectedCount, FPS).
7. Probar con cámara física real.
8. Ejecutar prueba de rendimiento de 3 minutos.
9. Actualizar documentación con resultados de F5.

## Notas

- El modelo de cinco enfermedades (MobileNetV3-Small) **no se modificó** en ninguna fase.
- Las modalidades secuencial, OpenMP, MPI e híbrido **se conservan intactas**.
- El gate heurístico (F3) + gate binario (F5) funcionan juntos.
- El sistema funciona de extremo a extremo: navegador → backend → Master → Worker1 → Worker2 → Master → navegador.
- La cámara se detiene automáticamente al obtener un diagnóstico válido.