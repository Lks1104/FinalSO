# Inferencia paralela por mosaicos en CPU

Trabajo final de Sistemas Operativos. El objetivo es reducir la latencia de detección de plantas en fotografías aéreas y medir cómo cambia al aumentar el número de hilos. La aplicación usa un modelo DETR entrenado para una sola clase, `planta`, y Streamlit permite comparar los modos de inferencia sobre la misma imagen.

## Diseño y línea base

| Modo | Ejecución |
|---|---|
| Secuencial | Procesa un mosaico por llamada al modelo. Es la línea base de la aceleración. |
| Lotes originales | Agrupa hasta cuatro mosaicos por llamada y procesa los lotes uno tras otro. |
| Pool de hilos | Encola un mosaico por tarea y lo asigna a uno de los trabajadores disponibles. |

El hilo principal divide la foto en una cuadrícula de N × N y genera los recortes. En el modo paralelo, los trabajadores comparten el modelo en memoria, lo usan en modo evaluación y devuelven sus propias detecciones. El hilo principal reúne los resultados en orden de cuadrícula y los ordena por coordenadas. La creación del pool, la espera de los resultados y el cierre forman parte del costo de procesar cada foto.

El experimento mantiene un hilo interno de PyTorch por operación y uno entre operaciones para controlar el paralelismo interno y reducir la sobresuscripción. La cantidad de trabajadores se varía con la carga fija. [Implementación de la inferencia](codigo/reconocer.py#L76) · [DETR](https://arxiv.org/abs/2005.12872)

## Instalación

Ejecuta los comandos desde la raíz del repositorio. El experimento se realizó en Linux con Python 3.11.17, PyTorch 2.5.1 para CPU y un Intel Core i5-12500H con 16 CPU lógicas disponibles.

Con Git LFS instalado, descarga el checkpoint y prepara un entorno virtual con Python 3.11:

```bash
git lfs install
git lfs pull --include="modelos/detr_plantas_front.pt"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

El benchmark usa `modelos/detr_plantas_front.pt` por defecto. Si tienes el checkpoint original `modelos/detr_plantas_mejor.pt`, puedes generar el archivo con `python exportar_modelo.py`. El script de benchmark avisa si el archivo es un puntero de Git LFS. [Dependencias](requirements.txt) · [Exportador del modelo](exportar_modelo.py)

## Ejecutar el benchmark

### Prueba rápida

Usa un recorte incluido en el repositorio. La cuadrícula de 2 × 2 genera cuatro tareas y permite verificar el recorrido completo y la exportación a CSV.

```bash
python codigo/benchmark_mosaicos.py images/test/L_tile_0001_0005_jpg_0_0.jpg \
  --mosaicos 2 --trabajadores 2 4 --repeticiones 1 --csv benchmark_prueba.csv
```

### Reproducir el experimento de fotos aéreas

Descarga las fotos desde sus páginas originales y guárdalas en la raíz del proyecto con los nombres indicados.

- `bangladesh.jpg`, 8064 × 6048 píxeles, de The Roving Rokibul. [Foto de Bangladés en Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Aerial_view_of_a_banana_plantation_in_Bangladesh.jpg)
- `santa_lucia.jpg`, 2440 × 1830 píxeles, de Mervin Felix. [Foto de Santa Lucía en Pexels](https://www.pexels.com/photo/aerial-view-of-banana-plantation-and-road-29440273/)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python codigo/benchmark_mosaicos.py \
  bangladesh.jpg santa_lucia.jpg --mosaicos 4 --trabajadores 2 4 8 \
  --hilos-torch 1 --calentamiento 1 --repeticiones 5 --umbral 0.90 \
  --csv benchmark_fotos_aereas_repeticion.csv
```

- Cada foto se divide en 16 mosaicos. El benchmark carga el mismo checkpoint en CPU, calienta cada configuración y rota el orden de los modos entre repeticiones.
- La latencia incluye el recorte, preprocesamiento, inferencia y consolidación. Quedan fuera del cronómetro la lectura de la foto, la carga del modelo, el dibujo y la comprobación de detecciones.
- La consola muestra la mediana, el mínimo y el máximo de la latencia, los mosaicos por segundo y la aceleración. La aceleración se calcula dividiendo la mediana secuencial entre la mediana del modo evaluado. El CSV registra una fila por repetición. Usa un nombre nuevo para cada ejecución.
- La salida se compara con la referencia secuencial. Deben coincidir los conteos por mosaico y las clases, con tolerancias de 1 píxel por componente de caja y 0,0001 en confianza. Si hay diferencias, el script guarda el CSV y termina con código 1.

Consulta las opciones con `python codigo/benchmark_mosaicos.py --help`. [Script del benchmark](codigo/benchmark_mosaicos.py)

### Comparar el paralelismo por foto completa

Esta prueba mide el **tiempo total de un lote de fotos**. Cada tarea procesa una foto
completa con sus mosaicos en secuencia. Todos los trabajadores comparten el mismo modelo
en CPU y PyTorch usa un hilo interno por operación y uno entre operaciones.

Con las mismas dos fotos del experimento anterior, ejecuta:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python codigo/benchmark_fotos.py \
  bangladesh.jpg santa_lucia.jpg --mosaicos 4 --umbral 0.90 \
  --trabajadores 2 4 8 --copias 1 4 --calentamiento 1 --repeticiones 2 \
  --csv benchmark_por_foto_repeticion.csv
```

Con `--copias 1 4` se miden dos cargas. La primera tiene dos tareas, así que los
pools de 4 y 8 pueden usar como máximo dos trabajadores. La segunda tiene ocho
tareas, cuatro copias de cada foto, con una inferencia nueva por tarea. Se calienta
cada configuración con el lote de dos fotos antes de medir.

La medición incluye el ciclo de vida del pool y la inferencia del lote. La decodificación
de las fotos, las copias en memoria y la verificación quedan fuera. El CSV guarda el
tiempo por lote, las fotos procesadas por minuto y la comprobación por tarea frente
al secuencial con las mismas tolerancias del benchmark por mosaicos.
[Script del benchmark por foto](codigo/benchmark_fotos.py)

### Generar las gráficas

Instala Matplotlib en el entorno virtual y ejecuta el script desde la raíz:

```bash
python -m pip install matplotlib
python codigo/graficar_benchmark.py
```

El script lee el CSV del informe y guarda `latencia_por_modo.png` y
`aceleracion_por_hilos.png` en `resultados/`. La primera gráfica muestra la mediana
y el rango mínimo–máximo. La segunda compara la aceleración observada con el escalado
ideal. Para graficar otro CSV y elegir el directorio de salida, usa:

```bash
python codigo/graficar_benchmark.py benchmark_prueba.csv --salida graficas_prueba
```

Si el CSV contiene varias cuadrículas, el script genera un par de PNG por cuadrícula
con un sufijo como `_3x3`. [Generador de gráficas](codigo/graficar_benchmark.py)

## Demostración en Streamlit

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m streamlit run codigo/app.py
```

Abre la URL que indique Streamlit y carga una foto. Usa la misma cuadrícula y umbral al cambiar entre **Lotes de hasta 4 (CPU)**, **Secuencial (CPU)** y **Pool de hilos (CPU)**. En el modo paralelo, ajusta el número de trabajadores en la barra lateral. La interfaz muestra la foto anotada, el conteo y el tiempo de detección. Usa el benchmark para obtener mediciones repetidas. [Aplicación](codigo/app.py)

Para comparar un lote, elige **Varias fotos (CPU)**, carga las imágenes y fija una
cuadrícula y un umbral comunes. **Comparar configuraciones** procesa el mismo lote en
modo secuencial y con 2, 4 y 8 hilos. La interfaz muestra el tiempo total, las fotos
por minuto, el máximo de trabajadores que el lote puede ocupar y el conteo por foto
en cada configuración. La interfaz mide una ejecución por configuración. Para medir
varias repeticiones con calentamiento, usa el [benchmark por foto](codigo/benchmark_fotos.py).

## Alcance de los resultados

El experimento mide rendimiento en CPU y equivalencia entre modos para dos fotos y una cuadrícula fija. La precisión del detector requiere anotaciones de referencia. Una planta cortada por el borde de un mosaico puede contarse dos veces u omitirse. La aceleración observada depende del equipo, del número de mosaicos y del costo de coordinar los hilos.

El detector se entrenó con datos del proyecto de aforamiento digital de UNIBAN, que combina los conjuntos de Roboflow *platano-lasuiza* de Daniel F. Tovar y *Banana Tree Detection* de Elliot Su.
