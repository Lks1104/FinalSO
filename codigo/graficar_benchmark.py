"""Genera gráficas PNG de latencia y aceleración a partir de un CSV del benchmark."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

CSV_PREDETERMINADO = Path(__file__).resolve().parents[1] / "resultados/benchmark_fotos_aereas.csv"
FOTOS_CONOCIDAS = {"bangladesh.jpg": "Bangladés", "santa_lucia.jpg": "Santa Lucía"}
COLORES = ("#175E82", "#A44620", "#42744C", "#69457B", "#946000", "#424B65")
MARCADORES = ("o", "s", "^", "D", "v", "P")
ESTILO = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": "#17273B",
    "axes.labelcolor": "#17273B",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#C8D3DC",
    "axes.axisbelow": True,
    "xtick.color": "#46566A",
    "ytick.color": "#17273B",
    "figure.facecolor": "white",
    "figure.constrained_layout.w_pad": .18,
    "figure.constrained_layout.h_pad": .14,
    "axes.facecolor": "white",
}


def leer_mediciones(ruta):
    """Agrupa muestras en segundos por cuadrícula, imagen, modo y trabajadores."""
    cuadriculas = defaultdict(lambda: defaultdict(list))
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        requeridas = {"imagen", "mosaicos_por_lado", "modo", "trabajadores", "tiempo_ms"}
        faltantes = requeridas - set(lector.fieldnames or [])
        if faltantes:
            raise ValueError("Faltan columnas: " + ", ".join(sorted(faltantes)))
        for fila in lector:
            try:
                imagen = fila["imagen"].strip()
                lado = int(fila["mosaicos_por_lado"])
                modo = fila["modo"]
                hilos = int(fila["trabajadores"])
                segundos = float(fila["tiempo_ms"]) / 1000
            except (ValueError, AttributeError, TypeError) as error:
                raise ValueError(f"Fila {lector.line_num}: medición inválida.") from error
            if (not imagen or lado < 1 or hilos < 1 or modo not in ("secuencial", "lotes", "hilos")
                    or (modo != "hilos" and hilos != 1) or not math.isfinite(segundos) or segundos <= 0):
                raise ValueError(f"Fila {lector.line_num}: medición inválida.")
            cuadriculas[lado][imagen, modo, hilos].append(segundos)
    if not cuadriculas:
        raise ValueError("El CSV no contiene mediciones.")
    return cuadriculas


def decimal(numero):
    return f"{numero:.2f}".replace(".", ",")


def figura_latencia(lado, datos, fotos, modos):
    maximo = max(max(tiempos) for tiempos in datos.values())
    alto = max(5.4, 2.1 + .65 * len(modos))
    figura, eje = plt.subplots(figsize=(9, alto), layout="constrained")
    eje.set_title(f"Latencia de inferencia por foto · {lado} × {lado}", loc="left",
                  fontsize=18, fontweight="bold", pad=42)
    separacion = .62 / len(fotos)
    for i, (foto, nombre, color, marcador) in enumerate(fotos):
        for posicion, (modo, hilos, _) in enumerate(modos):
            tiempos = datos[foto, modo, hilos]
            centro, minimo, fin = median(tiempos), min(tiempos), max(tiempos)
            y = posicion + (i - (len(fotos) - 1) / 2) * separacion
            eje.errorbar(centro, y, xerr=[[centro - minimo], [fin - centro]], fmt=marcador,
                         color=color, capsize=3, elinewidth=1.5, markersize=6,
                         label=nombre if posicion == 0 else None)
            eje.annotate(decimal(centro), (fin, y), xytext=(5, 0), textcoords="offset points",
                         va="center", color=color, fontsize=10)
    eje.set_yticks(range(len(modos)), [etiqueta for _, _, etiqueta in modos])
    eje.invert_yaxis()
    eje.set_xlim(0, maximo * 1.16)
    eje.set_xlabel("Latencia por foto (s) · Mediana y rango mínimo–máximo")
    eje.xaxis.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:g}".replace(".", ",")))
    eje.grid(axis="x", color="#DCE4EC")
    eje.spines["left"].set_visible(False)
    eje.tick_params(length=0, pad=7)
    eje.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=min(len(fotos), 3),
               frameon=False, borderaxespad=0, fontsize=10)
    return figura


def figura_aceleracion(lado, datos, fotos, hilos):
    figura, eje = plt.subplots(figsize=(9, 5.4), layout="constrained")
    eje.set_title(f"Aceleración al aumentar el número de hilos · {lado} × {lado}", loc="left",
                  fontsize=17, fontweight="bold", pad=42)
    ideal, = eje.plot([1, max(hilos)], [1, max(hilos)], "--", linewidth=1.5,
                      color="#6A7889", label="Escalado ideal")
    lineas = []
    maximo = max(hilos)
    for i, (foto, nombre, color, marcador) in enumerate(fotos):
        base = median(datos[foto, "secuencial", 1])
        valores = [base / median(datos[foto, "hilos", n]) for n in hilos]
        maximo = max(maximo, *valores)
        linea, = eje.plot(hilos, valores, color=color, marker=marcador,
                          linestyle="-" if i % 2 == 0 else "--", label=nombre, linewidth=2)
        lineas.append(linea)
        if len(fotos) <= 2:
            for n, valor in zip(hilos, valores):
                primer_punto = n == hilos[0] and i == 0
                eje.annotate(decimal(valor) + "×", (n, valor),
                             xytext=(-8 if primer_punto else 5, 10 if i == 0 else -13),
                             textcoords="offset points", ha="right" if primer_punto else "left",
                             va="center", fontsize=10, color=color)
    if 1 not in hilos:
        eje.scatter([1], [1], color="#46566A", s=24, zorder=4)
        eje.annotate("Secuencial", (1, 1), xytext=(6, -9), textcoords="offset points",
                     fontsize=9, va="center", color="#46566A")
    eje.set_xticks(sorted({1, *hilos}))
    eje.set_xlim(1 - max(.30, max(hilos) * .05), max(hilos) + max(.65, max(hilos) * .10))
    eje.set_ylim(0, maximo * 1.12)
    eje.set_xlabel("Número de hilos")
    eje.set_ylabel("Aceleración frente al modo secuencial")
    eje.yaxis.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:g}×"))
    eje.grid(axis="y", color="#DCE4EC")
    eje.tick_params(length=0, pad=6)
    eje.legend(handles=[*lineas, ideal], loc="lower left", bbox_to_anchor=(0, 1.02),
               ncol=min(len(fotos) + 1, 3), frameon=False, borderaxespad=0, fontsize=10)
    return figura


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=CSV_PREDETERMINADO,
                        help="CSV del benchmark (por defecto, el del informe)")
    parser.add_argument("--salida", type=Path, help="directorio de salida (por defecto, junto al CSV)")
    args = parser.parse_args()
    salida = args.salida if args.salida is not None else args.csv.parent

    try:
        cuadriculas = leer_mediciones(args.csv)
        with plt.rc_context(ESTILO):
            for lado, datos in sorted(cuadriculas.items()):
                imagenes = sorted({imagen for imagen, _, _ in datos})
                hilos = sorted({n for _, modo, n in datos if modo == "hilos"})
                modos = [("secuencial", 1, "Secuencial"), ("lotes", 1, "Lotes originales")]
                modos += [("hilos", n, f"Pool · {n} hilos") for n in hilos]
                if not hilos or any((imagen, modo, n) not in datos
                                    for imagen in imagenes for modo, n, _ in modos):
                    raise ValueError(f"La cuadrícula {lado} × {lado} tiene configuraciones incompletas.")
                fotos = []
                for i, imagen in enumerate(imagenes):
                    archivo = PurePosixPath(imagen.replace("\\", "/")).name
                    nombre = FOTOS_CONOCIDAS.get(archivo, archivo)
                    fotos.append((imagen, nombre, COLORES[i % len(COLORES)],
                                  MARCADORES[i % len(MARCADORES)]))
                sufijo = f"_{lado}x{lado}" if len(cuadriculas) > 1 else ""
                salida.mkdir(parents=True, exist_ok=True)
                for nombre, figura in (
                    ("latencia_por_modo", figura_latencia(lado, datos, fotos, modos)),
                    ("aceleracion_por_hilos", figura_aceleracion(lado, datos, fotos, hilos)),
                ):
                    ruta = salida / f"{nombre}{sufijo}.png"
                    figura.savefig(ruta, dpi=240, metadata={"Source": args.csv.name})
                    plt.close(figura)
                    print(ruta)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
