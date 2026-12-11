# Informe técnico — Inferencia paralela por mosaicos para detectar plantas en imágenes aéreas

## 1. Objetivo

Reducir la latencia de detección de plantas de banano y plátano en fotografías aéreas mediante un pool de hilos en CPU. Se comparó la ejecución secuencial, el procesamiento original por lotes y el pool con 2, 4 y 8 trabajadores, usando los mismos pesos del modelo DETR y la misma división de cada imagen.

## 2. Fundamentación de Sistemas Operativos

La inferencia se descompone en tareas independientes. Cada mosaico se redimensiona, se normaliza y se procesa con DETR. Después, sus detecciones se convierten a las coordenadas de la fotografía original. En la versión paralela, el hilo principal genera los recortes y los encola. Un grupo fijo de trabajadores toma tareas a medida que termina las anteriores. Los hilos comparten el espacio de direcciones del proceso y leen una sola instancia del modelo en modo de evaluación. Al final, el hilo principal recoge los resultados en el orden de la cuadrícula y los consolida. [Implementación de la inferencia](codigo/reconocer.py#L76)

El sistema operativo puede planificar los trabajadores en distintas CPU lógicas. En CPython, el bloqueo global del intérprete (GIL) limita la ejecución simultánea de código Python, mientras que las operaciones nativas de PyTorch pueden ejecutarse en paralelo. Se fijó en uno el número de hilos internos de PyTorch por operación y entre operaciones para controlar el paralelismo anidado y reducir el riesgo de sobresuscripción. [Documentación de Python sobre hilos](https://docs.python.org/3.11/library/threading.html) · [Documentación de PyTorch sobre hilos internos](https://docs.pytorch.org/docs/stable/torch.html#parallelism)

## 3. Metodología

El experimento se ejecutó en Linux con un Intel Core i5-12500H, 16 CPU lógicas disponibles, Python 3.11.17 y PyTorch 2.5.1 para CPU. Se usaron dos fotografías aéreas, de **8064 × 6048** y **2440 × 1830** píxeles. Cada imagen se dividió en **16 mosaicos** y se aplicó un umbral de confianza de **0,90**. La línea base secuencial procesó un mosaico por llamada al modelo. La implementación original procesó lotes de hasta cuatro mosaicos por llamada. [Foto de Bangladés](https://commons.wikimedia.org/wiki/File:Aerial_view_of_a_banana_plantation_in_Bangladesh.jpg) · [Foto de Santa Lucía](https://www.pexels.com/photo/aerial-view-of-banana-plantation-and-road-29440273/)

Se realizó un calentamiento por modo y foto, seguido de cinco repeticiones medidas. El orden de los modos rotó entre repeticiones. El cronómetro abarcó desde la preparación de la cuadrícula hasta la consolidación de detecciones, incluido el costo de crear y cerrar el pool. La lectura de la foto, la carga del modelo, el dibujo y la verificación de las salidas quedaron fuera del intervalo medido. [Script del benchmark](codigo/benchmark_mosaicos.py#L89) · [CSV con las 50 mediciones](resultados/benchmark_fotos_aereas.csv)

## 4. Resultados y análisis de la aceleración

La aceleración $S_p$ se calculó dividiendo la latencia mediana secuencial entre la latencia mediana de cada configuración para la misma foto.

| Configuración | Bangladés, mediana | Aceleración | Santa Lucía, mediana | Aceleración |
|---|---:|---:|---:|---:|
| Secuencial | 13,79 s | 1,00× | 13,39 s | 1,00× |
| Lotes originales | 16,46 s | 0,84× | 14,54 s | 0,92× |
| Pool de 2 hilos | 7,78 s | 1,77× | 7,66 s | 1,75× |
| Pool de 4 hilos | 4,84 s | 2,85× | 4,71 s | 2,84× |
| Pool de 8 hilos | **3,88 s** | **3,55×** | **3,91 s** | **3,43×** |

![Latencia mediana y rango de los cinco modos para Bangladés y Santa Lucía](resultados/latencia_por_modo.png)

*Figura 1. Cada punto representa la mediana de cinco repeticiones y cada segmento abarca del mínimo al máximo observado. Los tres tamaños de pool redujeron la latencia frente al modo secuencial y al modo por lotes en ambas fotos.*

![Aceleración medida con 2, 4 y 8 hilos y referencia de escalado ideal](resultados/aceleracion_por_hilos.png)

*Figura 2. La línea discontinua indica el escalado ideal, donde duplicar los hilos duplicaría la aceleración. Las curvas medidas se aplanan entre 4 y 8 hilos, lo que muestra una ganancia menor en ese tramo.*

Ocho hilos lograron la menor latencia en ambas fotos, con una aceleración de **3,72× a 4,24×** frente a los lotes originales. Pasar de 2 a 4 hilos produjo una reducción de latencia de aproximadamente **38 %**. Al pasar de 4 a 8, la reducción fue de **17 % a 20 %**. La eficiencia paralela, calculada como $S_p/p$, fue de **87–89 %** con dos hilos y de **43–44 %** con ocho. Este comportamiento es coherente con la ley de Amdahl. El recorte y la consolidación conservan trabajo secuencial, y el pool añade costos de coordinación. [Amdahl, 1967](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)

Las **50 mediciones** coincidieron con su referencia secuencial en conteo por mosaico y clase. Las cajas y las confianzas coincidieron dentro de las tolerancias de **1 píxel por componente** y **0,0001**, respectivamente. [Resultados completos](resultados/benchmark_fotos_aereas.csv)

## 5. Limitaciones

El experimento cubrió dos fotos, una cuadrícula fija y un solo equipo. La comparación con los lotes corresponde a la configuración controlada de CPU con un hilo interno de PyTorch. La contribución individual de la planificación, la sincronización y la contención de memoria queda por determinar mediante perfilado. La validación comprobó la equivalencia entre modos. Evaluar la precisión del conteo requeriría anotaciones de referencia para las fotografías.

## 6. Conclusiones

La paralelización por mosaicos redujo la latencia y preservó las detecciones dentro de las tolerancias definidas. Para la carga evaluada, **ocho hilos ofrecieron la menor latencia**, de **3,88 a 3,91 segundos por foto**. Cuatro hilos alcanzaron una aceleración de **2,84× a 2,85×** con mayor eficiencia por trabajador. El número de hilos puede elegirse según la latencia requerida y la capacidad de CPU que se quiera dedicar a la detección.
