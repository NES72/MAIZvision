# Datos sintéticos de H2-2

La etapa H2-2 no usa fotografías reales ni el dataset Maize Leaf Disease. El algoritmo de referencia se valida con datos numéricos sintéticos generados por `SyntheticDataGenerator` en el código C++.

Configuración por defecto:

- 5 clases: Common rust, Gray leaf spot, Healthy, Leaf blight y Maize streak virus.
- 32 características por muestra.
- 20.000 muestras de entrenamiento y 4.000 de prueba.
- Semilla por defecto `42`; la semilla es configurable desde la línea de comandos.

Estos datos son únicamente para validar el clasificador y servir como baseline para OpenMP y MPI. No representan diagnósticos agrícolas reales.
