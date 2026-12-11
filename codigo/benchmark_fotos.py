"""Compara la inferencia secuencial y un pool de hilos con una foto completa por tarea."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmark_mosaicos import comparar, entero_no_negativo, entero_positivo, probabilidad


def medir(imagenes, copias, trabajadores, args, inferir, metadatos):
    muestras = []
    referencia = None
    for repeticion in range(args.repeticiones):
        inicio = repeticion % len(trabajadores)
        orden = trabajadores[inicio:] + trabajadores[:inicio]
        for posicion, hilos in enumerate(orden, start=1):
            comienzo = perf_counter()
            resultados = inferir(imagenes, hilos)
            segundos = perf_counter() - comienzo
            if referencia is None:  # La primera medición siempre es la secuencial.
                referencia = resultados
            diferencias = [
                comparar(base, actual, args.tolerancia_px, args.tolerancia_conf)
                for base, actual in zip(referencia, resultados, strict=True)
            ]
            muestras.append({
                **metadatos, "copias_por_foto": copias, "fotos_por_lote": len(imagenes),
                "modo": "secuencial" if hilos == 1 else "hilos",
                "trabajadores": hilos, "max_trabajadores_activos": min(hilos, len(imagenes)),
                "repeticion": repeticion + 1, "posicion": posicion,
                "tiempo_lote_s": segundos, "fotos_por_minuto": 60 * len(imagenes) / segundos,
                "conteos_por_tarea": json.dumps([len(dets) for dets, _, _ in resultados]),
                "fotos_verificadas": diferencias.count(""), "coincide": not any(diferencias),
                "diferencias_por_tarea": json.dumps(diferencias, ensure_ascii=False),
            })
            print(f"  Repetición {repeticion + 1}/{args.repeticiones} | {hilos} trabajador(es)"
                  f" | {segundos:.2f} s | coinciden {diferencias.count('')}/{len(imagenes)}",
                  flush=True)

    base = median(m["tiempo_lote_s"] for m in muestras if m["trabajadores"] == 1)
    print("Trabajadores  Máximo activo  Mediana s   Fotos/min   Aceleración  Coinciden", flush=True)
    for hilos in trabajadores:
        grupo = [m for m in muestras if m["trabajadores"] == hilos]
        mediana = median(m["tiempo_lote_s"] for m in grupo)
        aceleracion = base / mediana
        verificadas = sum(m["fotos_verificadas"] for m in grupo)
        for muestra in grupo:
            muestra["mediana_lote_s"] = mediana
            muestra["aceleracion_vs_secuencial"] = aceleracion
        print(f"{hilos:>12} {min(hilos, len(imagenes)):>13} {mediana:>10.2f}"
              f" {60 * len(imagenes) / mediana:>11.2f} {aceleracion:>12.2f}x"
              f" {verificadas:>5}/{len(imagenes) * len(grupo)}", flush=True)
    return muestras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenes", nargs="+", type=Path)
    parser.add_argument("--modelo", type=Path,
                        default=Path(__file__).resolve().parents[1] / "modelos/detr_plantas_front.pt")
    parser.add_argument("--mosaicos", type=entero_positivo, default=4,
                        help="lado de la cuadrícula, fijo para todas las fotos y configuraciones")
    parser.add_argument("--trabajadores", nargs="+", type=entero_positivo, default=[2, 4, 8])
    parser.add_argument("--copias", nargs="+", type=entero_positivo, default=[1],
                        help="cada valor crea un lote con esa cantidad de copias por foto")
    parser.add_argument("--calentamiento", type=entero_no_negativo, default=1,
                        help="ejecuciones previas por configuración con una copia de cada foto")
    parser.add_argument("--repeticiones", type=entero_positivo, default=3)
    parser.add_argument("--umbral", type=probabilidad, help="por defecto se usa el del modelo")
    parser.add_argument("--tolerancia-px", type=entero_no_negativo, default=1)
    parser.add_argument("--tolerancia-conf", type=probabilidad, default=1e-4)
    parser.add_argument("--csv", type=Path, help="ruta nueva para guardar cada ejecución del lote")
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error(f"El CSV ya existe: {args.csv}")

    import torch
    from PIL import Image, ImageOps

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from reconocer import cargar_modelo, detectar_fotos

    try:
        with args.modelo.open("rb") as archivo:
            if archivo.readline(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                parser.error(f"{args.modelo} es un puntero de Git LFS. Descarga los pesos con git lfs pull.")
        originales = []
        for ruta in args.imagenes:
            with Image.open(ruta) as archivo:
                imagen = ImageOps.exif_transpose(archivo).convert("RGB")
            if args.mosaicos > min(imagen.size):
                parser.error(f"La cuadrícula excede las dimensiones de {ruta} ({imagen.width}×{imagen.height}).")
            originales.append(imagen)
        modelo, info = cargar_modelo(args.modelo, dispositivo="cpu")
    except OSError as error:
        parser.error(str(error))

    trabajadores = list(dict.fromkeys([1, *args.trabajadores]))
    umbral = info["umbral"] if args.umbral is None else args.umbral
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    metadatos = {
        "imagenes_en_orden": json.dumps([str(ruta) for ruta in args.imagenes], ensure_ascii=False),
        "dimensiones_en_orden": json.dumps([imagen.size for imagen in originales]),
        "modelo": str(args.modelo), "mosaicos_por_lado": args.mosaicos, "umbral": umbral,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "sistema": platform.platform(), "cpus_disponibles": cpus,
        "hilos_torch": torch.get_num_threads(), "hilos_interop": torch.get_num_interop_threads(),
        "calentamiento": args.calentamiento, "tolerancia_px": args.tolerancia_px,
        "tolerancia_conf": args.tolerancia_conf,
    }

    def inferir(imagenes, hilos):
        return detectar_fotos(imagenes, modelo, info, umbral, args.mosaicos, trabajadores=hilos)

    print(f"CPU | Cuadrícula {args.mosaicos}×{args.mosaicos} | Umbral {umbral}"
          f" | {len(originales)} fotos de entrada", flush=True)
    for _ in range(args.calentamiento):
        for hilos in trabajadores:
            inferir(originales, hilos)
            print(f"  Calentamiento con {hilos} trabajador(es) completado.", flush=True)

    filas = []
    for copias in dict.fromkeys(args.copias):
        # Objetos PIL independientes para que ninguna tarea comparta un recorte o imagen mutable.
        imagenes = originales + [imagen.copy() for _ in range(copias - 1) for imagen in originales]
        print(f"\nLote de {len(imagenes)} fotos ({copias} copia(s) por entrada)", flush=True)
        filas.extend(medir(imagenes, copias, trabajadores, args, inferir, metadatos))
        del imagenes

    if args.csv:
        try:
            with args.csv.open("x", encoding="utf-8", newline="") as archivo:
                escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
                escritor.writeheader()
                escritor.writerows(filas)
        except OSError as error:
            parser.error(str(error))
        print(f"\nMuestras guardadas en {args.csv}")
    return int(any(not fila["coincide"] for fila in filas))


if __name__ == "__main__":
    raise SystemExit(main())
