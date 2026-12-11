# Informe técnico — Inferencia paralela por mosaico y por foto aérea

## 1. Objetivo

Reducir el tiempo de detección de plantas de banano y plátano en fotografías aéreas mediante un pool de hilos en CPU. Se evaluaron dos estrategias con los mismos pesos de DETR, cuadrícula y umbral: paralelizar los mosaicos para reducir la latencia de una foto y paralelizar fotos completas para reducir el tiempo total de un lote.

## 2. Fundamentación de Sistemas Operativos

En el **paralelismo por mosaicos**, el hilo coordinador genera los recortes de una foto y los encola. Cada trabajador redimensiona y normaliza su recorte, ejecuta DETR y traslada sus detecciones a las coordenadas de la foto original. El coordinador recoge los resultados en el orden de la cuadrícula y los consolida. [Inferencia por mosaicos](codigo/reconocer.py#L76)

En el **paralelismo por foto completa**, cada tarea ejecuta la detección de una imagen de principio a fin y procesa sus mosaicos en secuencia. El coordinador recoge un resultado por foto. En ambos casos, los trabajadores toman tareas a medida que quedan libres, comparten el espacio de direcciones del proceso y leen una sola instancia del modelo en modo de evaluación. [Inferencia por foto](codigo/reconocer.py#L121)

El sistema operativo puede planificar los trabajadores en distintas CPU lógicas. En CPython, el bloqueo global del intérprete (GIL) limita la ejecución simultánea de código Python, mientras que las operaciones nativas de PyTorch pueden ejecutarse en paralelo. Se fijó en uno el número de hilos internos de PyTorch por operación y entre operaciones para controlar el paralelismo anidado y reducir el riesgo de sobresuscripción. [Documentación de Python sobre hilos](https://docs.python.org/3.11/library/threading.html) · [Documentación de PyTorch sobre hilos internos](https://docs.pytorch.org/docs/stable/torch.html#parallelism)

## 3. Metodología

Los experimentos se ejecutaron en Linux con un Intel Core i5-12500H, 16 CPU lógicas disponibles, Python 3.11.17 y PyTorch 2.5.1 para CPU. Se usaron las mismas dos fotografías aéreas, de **8064 × 6048** y **2440 × 1830** píxeles, con **16 mosaicos por foto** (4 × 4) y un umbral de confianza de **0,90**. [Foto de Bangladés](https://commons.wikimedia.org/wiki/File:Aerial_view_of_a_banana_plantation_in_Bangladesh.jpg) · [Foto de Santa Lucía](https://www.pexels.com/photo/aerial-view-of-banana-plantation-and-road-29440273/)

**Por mosaicos.** La línea base secuencial hizo una llamada al modelo por mosaico. Se comparó con el procesamiento original por lotes de hasta cuatro y con el pool de 2, 4 y 8 hilos. Se realizó un calentamiento por modo y foto, seguido de cinco repeticiones medidas. El cronómetro abarcó desde la preparación de la cuadrícula hasta la consolidación de las detecciones, incluida la creación y el cierre del pool. [Script del benchmark por mosaicos](codigo/benchmark_mosaicos.py#L89) · [CSV con las 50 mediciones](resultados/benchmark_fotos_aereas.csv)

**Por foto completa.** Se comparó un recorrido secuencial de las fotos con los pools de 2, 4 y 8 hilos. Se midieron dos cargas: un lote con las dos fotos originales y otro de ocho tareas con cuatro copias de cada foto, cada una procesada desde cero. Se calentó cada configuración con el lote de dos fotos y se hicieron dos repeticiones medidas por configuración y tamaño de lote. El tiempo incluye la inferencia de todas las fotos y el ciclo de vida del pool. [Script del benchmark por foto](codigo/benchmark_fotos.py) · [CSV por foto completa](resultados/benchmark_por_foto.csv)

En ambos experimentos se rotó el orden de los modos entre repeticiones. La lectura de archivos, la preparación de las copias, la carga del modelo, el dibujo y la verificación de las salidas quedaron fuera del cronómetro.

## 4. Resultados y análisis de la aceleración

La aceleración $S_p$ se calculó dividiendo el tiempo mediano secuencial entre el tiempo mediano de la configuración evaluada para la misma carga. Por mosaicos, la carga es una foto. Por foto completa, la carga es un lote de dos u ocho tareas.

### 4.1. Paralelismo por mosaicos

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

### 4.2. Paralelismo por foto completa

| Configuración | Lote de 2 fotos, mediana | Aceleración | Lote de 8 tareas, mediana | Aceleración |
|---|---:|---:|---:|---:|
| Secuencial | 28,10 s | 1,00× | 114,47 s | 1,00× |
| Pool de 2 hilos | 14,87 s | 1,89× | 60,14 s | 1,90× |
| Pool de 4 hilos | 14,83 s | 1,90× | 36,70 s | 3,12× |
| Pool de 8 hilos | 14,60 s | 1,93× | **29,06 s** | **3,94×** |

En el lote de dos fotos, todos los pools tuvieron un máximo de dos trabajadores activos. Por eso, los tiempos de 2, 4 y 8 hilos configurados fueron similares. Con ocho tareas, el pool de ocho pudo repartir más trabajo y aumentó el rendimiento de **4,19 a 16,52 fotos por minuto** frente al secuencial. Pasar de cuatro a ocho hilos redujo el tiempo del lote de **36,70 a 29,06 s**, aproximadamente un **21 %**.

Las **60 tareas ejecutadas en paralelo** coincidieron con su referencia secuencial en conteos por mosaico, clases, cajas y confianzas, con las mismas tolerancias del experimento por mosaicos. Bangladés conservó **2 detecciones** y Santa Lucía **6** en todas las configuraciones. [Mediciones y comprobaciones por lote](resultados/benchmark_por_foto.csv)

### 4.3. Cuándo conviene cada estrategia

- **Por mosaicos:** conviene cuando importa el tiempo de respuesta de una foto y la cuadrícula elegida ofrece varias tareas independientes. En una cuadrícula 4 × 4, una sola foto proporciona 16 tareas al pool. Esto permite aprovechar varios trabajadores incluso cuando se procesa una imagen a la vez.
- **Por foto completa:** conviene cuando hay varias imágenes disponibles y el objetivo es terminar el lote antes o aumentar las fotos por minuto. El máximo de trabajadores útiles queda limitado por las fotos pendientes. Con dos fotos, dos hilos ya cubren la concurrencia disponible. Con más fotos, el experimento mostró mejoras al aumentar el pool a cuatro y ocho.

La cuadrícula y el umbral pueden elegirse primero según la calidad de detección. Luego se mide el rendimiento con esa configuración fija. Las aceleraciones de las dos tablas usan unidades de trabajo distintas, y una comparación directa de estrategias para procesar el mismo lote requeriría medir ambas sobre ese lote.

## 5. Limitaciones

Los experimentos cubrieron dos fotos, una cuadrícula fija y un solo equipo. El lote de ocho tareas repitió las dos entradas y se midió dos veces por configuración, por lo que aporta evidencia sobre la capacidad de repartir trabajo en este equipo. Queda por medir el comportamiento con lotes de fotos distintas y el costo de decodificarlas. La contribución de la planificación, la sincronización y la contención de memoria requiere perfilado. La validación comprobó equivalencia entre modos. Evaluar la precisión del conteo en estas fotos requeriría anotaciones de referencia.

## 6. Conclusiones

Las dos estrategias redujeron el tiempo frente a su línea base secuencial y preservaron las detecciones dentro de las tolerancias. Por mosaicos, ocho hilos redujeron la latencia individual a **3,88–3,91 s por foto**. Por foto completa, ocho hilos redujeron el tiempo del lote de ocho tareas de **114,47 a 29,06 s**. La elección depende de la unidad que interesa acelerar y de cuántas tareas puede mantener ocupadas el pool.
