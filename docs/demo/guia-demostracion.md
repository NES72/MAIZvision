# Guía de demostración — MaízVision (Hito 2)

## Preparación (antes de la demo)

### 1. Iniciar Docker Desktop
Abrir Docker Desktop desde el menú Inicio. Esperar a que el ícono deje de animarse (1-2 minutos).

### 2. Levantar el clúster
```powershell
cd "D:\DOC word\2do semestre 2026\sistemas paralelos\vision_artificial_proyect"
docker compose up -d
```
Esperar ~30 segundos. Verificar:
```powershell
docker compose ps
```
Los 3 contenedores (master, worker1, worker2) deben estar "healthy".

### 3. Verificar el backend
```powershell
curl.exe -s http://localhost:8000/health
```
Esperado: `status: "ok"`, `mpi.ranks: 3`, `hosts: ["master","worker1","worker2"]`.

### 4. Verificar el clúster
```powershell
.\scripts\cluster\verify.ps1
```
Esperado: `PASS=14 FAIL=0`.

### 5. Iniciar el frontend
```powershell
cd web
npm run dev
```
Abrir `http://localhost:5173` en el navegador.

### 6. Imágenes de prueba
Ubicación: `results/backend/fase27_20261111/pruebas_api/muestra.jpg` (hoja de maíz con mancha gris).

## Demostración de 10 minutos

### Paso 1: Infraestructura (2 min)
1. Mostrar `docker compose ps` → 3 contenedores healthy.
2. Mostrar `.\scripts\cluster\verify.ps1` → PASS=14 FAIL=0.
3. Explicar: Master (rank 0), Worker1 (rank 1), Worker2 (rank 2), red bridge, SSH sin contraseña.

### Paso 2: Compilación y pruebas (1 min)
```powershell
docker compose exec -T -u mpiuser master bash -c "ctest --test-dir /tmp/maizvision-build --output-on-failure 2>&1 | tail -3"
```
Mostrar: 16/16 tests passed.

### Paso 3: Algoritmo secuencial T1 (1 min)
```powershell
docker compose exec -T -u mpiuser master bash -c "/tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32"
```
Mostrar: accuracy 0.999, 3996 correctas, matriz de confusión.

### Paso 4: Modalidades paralelas (1 min)
```powershell
docker compose exec -T -u mpiuser master bash -c "/tmp/maizvision-build/maizvision_openmp --train 20000 --test 4000 --seed 42 --features 32 --threads 2"
.\scripts\mpi\run_mpi.ps1
.\scripts\hybrid\run_hybrid.ps1
```
Mostrar: las 4 modalidades producen los mismos resultados (0.999 accuracy).

### Paso 5: Backend HTTP (1 min)
```powershell
curl.exe -s http://localhost:8000/health
```
Mostrar: modelo disponible, binarios disponibles, MPI 3 ranks.

Analizar una imagen:
```powershell
$img = "results\backend\fase27_20261111\pruebas_api\muestra.jpg"
curl.exe -s -X POST -F "image=@$img" -F "mode=sequential" http://localhost:8000/analyze
```
Mostrar: diagnóstico "Gray leaf spot" (Mancha gris), confianza 98,95%, 5 probabilidades, tiempos.

### Paso 6: Interfaz web (2 min)
1. Abrir `http://localhost:5173`.
2. Mostrar Panel principal (estado del backend, modelo, MPI).
3. Ir a "Análisis de imágenes" → subir `muestra.jpg` → seleccionar modalidad → analizar.
4. Mostrar Resultados: diagnóstico, confianza, probabilidades, descripción de la enfermedad, síntomas, prevención, tratamiento.
5. Mostrar Historial y Estadísticas.

### Paso 7: Cámara en vivo (2 min)
1. Ir a "Cámara" → activar cámara (o usar imagen del celular).
2. Mostrar captura automática (2 FPS).
3. Mostrar diagnóstico automático y parada de cámara.
4. Mostrar las 5 probabilidades y el diagnóstico explicativo.

### Paso 8: Pipeline MPI (1 min)
```powershell
docker compose exec -d -u mpiuser master bash -c "mpirun --hostfile /opt/maizvision/etc/mpi_hostfile -np 3 /tmp/maizvision_pipeline_bin --model /cluster/fase27/model.onnx > /tmp/pipeline.log 2>&1"
Start-Sleep 8
curl.exe -s http://localhost:8000/health
curl.exe -s -X POST -F "image=@$img" -F "mode=pipeline" http://localhost:8000/analyze
```
Mostrar: `ranks=3`, latencia ~4-7 ms, gate de Worker1 + inferencia de Worker2.

## Qué hacer si algo falla

| Problema | Solución |
|----------|----------|
| Docker no arranca | Reiniciar Docker Desktop, esperar 2 min |
| Contenedor unhealthy | `docker compose logs master` |
| Backend no responde | `docker compose exec -T master bash -c "cat /cluster/fase27/backend.log"` |
| Puerto 8000 ocupado | Matar proceso: `docker compose exec -T master bash -c "pkill -f maizvision_backend"` |
| Frontend no compila | `cd web; npm install; npm run build` |
| MPI no arranca | `.\scripts\cluster\verify.ps1` para diagnosticar |
| Cámara no funciona | Verificar permisos en Windows; usar imagen manual como alternativa |

## Notas para la presentación

- El modelo de 5 enfermedades (MobileNetV3-Small) tiene accuracy 98,06% sobre 412 imágenes de test.
- El gate binario (HOJA_MAIZ/NO_HOJA_MAIZ) tiene accuracy 99,55% (669/672).
- El pipeline MPI procesa a 3,8-7,3 ms por fotograma con 3 ranks reales.
- El gate heurístico rechaza imágenes borrosas, oscuras, pequeñas y sin hojas.
- Las recomendaciones de tratamiento son orientativas y deben confirmarse con un técnico agrícola.
- El sistema no inventa dosis ni productos comerciales.