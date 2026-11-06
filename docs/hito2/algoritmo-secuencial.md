# Hito 2 — H2-2: algoritmo secuencial Nearest Centroid

## 1. Objetivo

Implementar una primera versión secuencial y verificable del clasificador de MaízVision. Esta etapa usa datos sintéticos numéricos, sin fotografías reales ni diagnóstico agrícola. Su finalidad es dejar una línea base determinista para comparar luego OpenMP, MPI y la versión híbrida.

El programa principal es `maizvision_sequential`. La lógica está separada en una biblioteca `maizvision_core` para poder reutilizarla en las versiones paralelas.

## 2. Por qué Nearest Centroid

Nearest Centroid es adecuado como baseline porque es simple, determinista y fácil de razonar:

- El entrenamiento calcula un vector medio por clase.
- La clasificación compara cada muestra con los cinco centroides.
- No hay estado global ni dependencias entre muestras de prueba.
- La misma entrada produce siempre la misma salida.

Eso lo hace idéntico como referencia funcional para las siguientes etapas, donde solo cambiará la estrategia de cómputo.

## 3. Datos sintéticos

El generador está en `src/core/dataset.hpp` y `src/core/dataset.cpp`.

Configuración por defecto:

- 5 clases:
  - 0 = Common rust
  - 1 = Gray leaf spot
  - 2 = Healthy
  - 3 = Leaf blight
  - 4 = Maize streak virus
- 32 características por muestra.
- 20.000 muestras de entrenamiento.
- 4.000 muestras de prueba.
- Semilla por defecto `42`; puede cambiarse con `--seed`.

Cada clase tiene un prototipo determinista. Una muestra se genera sumando a ese prototipo ruido gaussiano con desviación típica `0.75`. Las etiquetas se asignan de forma equilibrada por rotación, por lo que cada clase aparece 4.000 veces en entrenamiento y 800 veces en prueba.

La generación es reproducible con la misma semilla y los mismos parámetros. El conjunto de prueba usa una semilla derivada distinta para no repetir las primeras muestras de entrenamiento.

Estos datos son sintéticos y solo sirven para validar el algoritmo. No detectan enfermedades reales en fotografías de hojas de maíz.

## 4. Entrenamiento de centroides

`CentroidClassifier::train` recorre las muestras de entrenamiento, acumula la suma de las 32 características por clase y divide por el número de muestras de esa clase. El resultado es un centroide por clase.

Las clases sin muestras quedan con centroide cero; en la configuración por defecto esto no ocurre porque las clases están equilibradas.

## 5. Clasificación

Para cada muestra de prueba se calcula la distancia euclidiana hacia los cinco centroides. El código compara distancias al cuadrado para evitar la raíz cuadrada; el orden no cambia. Se elige la clase con menor distancia. En caso de empate se conserva el índice menor, por lo que la salida es determinista.

Durante la clasificación los centroides son de solo lectura y cada muestra se clasifica de forma independiente. Esta propiedad facilita la paralelización posterior: el trabajo se puede repartir por índices o bloques sin compartir resultados intermedios.

## 6. Métricas

El programa calcula:

- Total de muestras de prueba.
- Correctas e incorrectas.
- Accuracy global.
- Matriz de confusión 5x5.
- Precision, recall y F1-score por clase.

Si una clase no tiene soporte para una métrica, el valor es cero. No se producen divisiones por cero ni valores `NaN`.

## 7. Medición de tiempos

Se usa `std::chrono::steady_clock`. Se miden por separado:

- Generación de datos.
- Entrenamiento.
- Clasificación.
- Tiempo total.

Los tiempos se imprimen en milisegundos. Pueden variar entre ejecuciones; las predicciones y la matriz de confusión no varían con la misma semilla.

## 8. Resultados reales

El repositorio se monta en modo solo lectura en `/workspace/maizvision` dentro de `master`. La imagen incluye CMake 3.28.3 y CTest. La compilación se hace en `/tmp/maizvision-build` para no escribir en el repositorio montado.

Comandos ejecutados dentro de `master`:

```bash
cmake -S /workspace/maizvision -B /tmp/maizvision-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/maizvision-build -j2
ctest --test-dir /tmp/maizvision-build --output-on-failure
/tmp/maizvision-build/maizvision_sequential --train 20000 --test 4000 --seed 42 --features 32
```

Resultado de CTest: **5/5 pruebas pasadas**.

Salida real del ejecutable:

```text
seed=42 train=20000 test=4000 features=32 classes=5
generation_ms=21.9866
training_ms=0.544493
classification_ms=0.538893
total_ms=23.0791
correct=3996 incorrect=4 accuracy=0.999
```

Matriz de confusión real:

```text
799	1	0	0	0
0	800	0	0	0
0	0	798	2	0
0	0	0	799	1
0	0	0	0	800
```

Métricas por clase:

```text
Common rust        precision=1          recall=0.99875  f1=0.999375
Gray leaf spot     precision=0.998752   recall=1        f1=0.999375
Healthy            precision=1          recall=0.9975   f1=0.998748
Leaf blight        precision=0.997503   recall=0.99875  f1=0.998126
Maize streak virus precision=0.998752   recall=1        f1=0.999375
```

Se ejecutó el programa dos veces con los mismos parámetros y se compararon las líneas de clasificación tras eliminar los tiempos: `diff` no mostró diferencias. Por tanto, las predicciones son deterministas; solo cambian los tiempos medidos.

## 9. Limitaciones

- Los datos son sintéticos y no prueban detección real de enfermedades.
- El modelo no usa imágenes, convoluciones ni redes neuronales.
- Los centros sintéticos son artificiales; la accuracy alta refleja separación controlada del generador, no rendimiento agrícola.
- El repositorio se monta en solo lectura en `master`; la compilación se realiza en `/tmp/maizvision-build` dentro del contenedor.
- La imagen H2-1 ya incluye CMake 3.28.3 y CTest; no se requiere copiar archivos manualmente.

## 10. Uso como baseline para OpenMP y MPI

La versión secuencial deja el trabajo preparado para H2-3 y H2-4:

- Entrenamiento y clasificación están separados.
- No hay estado global mutable.
- Cada muestra de prueba es independiente.
- Los centroides se pueden tratar como constantes durante la clasificación.
- La salida es determinista, por lo que las versiones paralelas deben producir las mismas predicciones y métricas.

El siguiente paso natural es paralelizar la clasificación con OpenMP dentro de un nodo, manteniendo exactamente los mismos datos y métricas para comparar el speedup contra esta referencia.
