"""Compara la inferencia secuencial, por lotes y con hilos sobre las mismas fotos."""

import argparse
import csv
import os
import platform
from pathlib import Path
from statistics import median


def entero_positivo(valor):
    numero = int(valor)
    if numero < 1:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return numero


def entero_no_negativo(valor):
    numero = int(valor)
    if numero < 0:
        raise argparse.ArgumentTypeError("debe ser un entero no negativo")
    return numero


def probabilidad(valor):
    numero = float(valor)
    if not 0 <= numero <= 1:
        raise argparse.ArgumentTypeError("debe estar entre 0 y 1")
    return numero


def comparar(referencia, resultado, tolerancia_px, tolerancia_conf):
    esperadas, _, conteos_esperados = referencia
    actuales, _, conteos_actuales = resultado
    if conteos_esperados != conteos_actuales:
        return "conteos por mosaico distintos"
    if esperadas == actuales:
        return ""

    # Busca un emparejamiento uno a uno aunque el redondeo cambie el orden de las cajas.
    candidatos = []
    for esperada in esperadas:
        opciones = []
        for indice, actual in enumerate(actuales):
            if esperada["clase"] != actual["clase"]:
                continue
            diferencia = max(abs(a - b) for a, b in zip(esperada["caja"], actual["caja"]))
            diferencia_conf = abs(esperada["confianza"] - actual["confianza"])
            if diferencia <= tolerancia_px and diferencia_conf <= tolerancia_conf:
                opciones.append((diferencia, diferencia_conf, indice))
        candidatos.append([indice for _, _, indice in sorted(opciones)])

    actual_por_esperada = {}
    esperada_por_actual = {}
    for origen in range(len(esperadas)):
        pendientes = [origen]
        visitados = {origen}
        predecesores = {}
        for esperada in pendientes:
            libre = None
            for actual in candidatos[esperada]:
                if actual in predecesores:
                    continue
                predecesores[actual] = esperada
                if actual not in esperada_por_actual:
                    libre = actual
                    break
                anterior = esperada_por_actual[actual]
                if anterior not in visitados:
                    visitados.add(anterior)
                    pendientes.append(anterior)
            if libre is not None:
                break
        else:
            return "clases, cajas o confianzas fuera de tolerancia"

        # Reasigna las parejas del camino encontrado hasta incluir la detección nueva.
        while True:
            esperada = predecesores[libre]
            anterior = actual_por_esperada.get(esperada)
            actual_por_esperada[esperada] = libre
            esperada_por_actual[libre] = esperada
            if anterior is None:
                break
            libre = anterior
    return ""


def medir(img, modelo, info, mosaicos, args, detectar):
    configuraciones = [("secuencial", 1), ("lotes", 1)]
    configuraciones.extend(("hilos", n) for n in args.trabajadores)

    def correr(configuracion):
        modo, trabajadores = configuracion
        return detectar(img, modelo, info, args.umbral, mosaicos,
                        modo=modo, trabajadores=trabajadores)

    referencia = None
    for _ in range(args.calentamiento):
        for configuracion in configuraciones:
            resultado = correr(configuracion)
            if configuracion[0] == "secuencial":
                referencia = resultado

    muestras = []
    for repeticion in range(args.repeticiones):
        # Rota el primer modo para repartir el efecto del orden entre las configuraciones.
        inicio = repeticion % len(configuraciones)
        orden = configuraciones[inicio:] + configuraciones[:inicio]
        for posicion, (modo, trabajadores) in enumerate(orden, start=1):
            resultado = correr((modo, trabajadores))
            dets, ms, _ = resultado
            diferencia = comparar(referencia, resultado, args.tolerancia_px, args.tolerancia_conf)
            muestras.append({
                "modo": modo, "trabajadores": trabajadores,
                "max_hilos_pool": min(trabajadores, mosaicos ** 2) if modo == "hilos" else 0,
                "repeticion": repeticion + 1, "posicion": posicion,
                "tiempo_ms": ms, "plantas": len(dets), "coincide": not diferencia,
                "diferencia": diferencia,
            })

    mediana_base = median(m["tiempo_ms"] for m in muestras if m["modo"] == "secuencial")
    for modo, trabajadores in configuraciones:
        grupo = [m for m in muestras if (m["modo"], m["trabajadores"]) == (modo, trabajadores)]
        tiempos = [m["tiempo_ms"] for m in grupo]
        mediana = median(tiempos)
        correctas = sum(m["coincide"] for m in grupo)
        nombre = f"hilos ({trabajadores})" if modo == "hilos" else modo
        print(f"{nombre:<12} {mediana:>10.2f} {min(tiempos):>10.2f} {max(tiempos):>10.2f}"
              f" {1000 * mosaicos ** 2 / mediana:>12.2f} {mediana_base / mediana:>10.2f}x"
              f" {correctas:>4}/{len(grupo)}", flush=True)
        if correctas != len(grupo):
            motivos = sorted({m["diferencia"] for m in grupo if m["diferencia"]})
            print("  Diferencias: " + ", ".join(motivos))
    return muestras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenes", nargs="+", type=Path)
    parser.add_argument("--modelo", type=Path,
                        default=Path(__file__).resolve().parents[1] / "modelos/detr_plantas_front.pt")
    parser.add_argument("--mosaicos", nargs="+", type=entero_positivo, default=[1, 4, 6],
                        help="lados de la cuadrícula (N genera N × N mosaicos)")
    parser.add_argument("--trabajadores", nargs="+", type=entero_positivo, default=[2, 4, 8])
    parser.add_argument("--hilos-torch", type=entero_positivo, default=1,
                        help="hilos internos de PyTorch por operación, iguales para todos los modos")
    parser.add_argument("--calentamiento", type=entero_positivo, default=1)
    parser.add_argument("--repeticiones", type=entero_positivo, default=5)
    parser.add_argument("--umbral", type=probabilidad, help="por defecto se usa el del modelo")
    parser.add_argument("--tolerancia-px", type=entero_no_negativo, default=1)
    parser.add_argument("--tolerancia-conf", type=probabilidad, default=1e-4)
    parser.add_argument("--csv", type=Path, help="ruta nueva para guardar cada repetición")
    args = parser.parse_args()
    args.mosaicos = list(dict.fromkeys(args.mosaicos))
    args.trabajadores = list(dict.fromkeys(args.trabajadores))
    if args.csv and args.csv.exists():
        parser.error(f"El CSV ya existe: {args.csv}")
    try:
        with args.modelo.open("rb") as archivo:
            if archivo.readline(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                parser.error(f"{args.modelo} es un puntero de Git LFS. Descarga los pesos con git lfs pull.")
    except OSError as error:
        parser.error(str(error))

    import torch
    from PIL import Image, ImageOps

    torch.set_num_threads(args.hilos_torch)
    torch.set_num_interop_threads(1)

    from reconocer import cargar_modelo, detectar

    modelo, info = cargar_modelo(args.modelo, dispositivo="cpu")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    entorno = {
        "modelo": str(args.modelo), "umbral": info["umbral"] if args.umbral is None else args.umbral,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "sistema": platform.platform(), "cpus_disponibles": cpus,
        "hilos_torch": torch.get_num_threads(), "hilos_interop": torch.get_num_interop_threads(),
        "calentamiento": args.calentamiento,
        "tolerancia_px": args.tolerancia_px, "tolerancia_conf": args.tolerancia_conf,
    }
    print(f"CPU | PyTorch {entorno['torch']} | CPU lógicas disponibles: {cpus}"
          f" | hilos internos: {entorno['hilos_torch']} | umbral: {entorno['umbral']}", flush=True)

    filas = []
    for ruta in args.imagenes:
        try:
            with Image.open(ruta) as archivo:
                img = ImageOps.exif_transpose(archivo).convert("RGB")
        except OSError as error:
            parser.error(str(error))
        if max(args.mosaicos) > min(img.size):
            parser.error(f"La cuadrícula excede las dimensiones de {ruta} ({img.width}×{img.height}).")
        for mosaicos in args.mosaicos:
            print(f"\n{ruta} ({img.width}×{img.height}) | cuadrícula {mosaicos}×{mosaicos}", flush=True)
            print("Modo         Mediana ms    Mín. ms    Máx. ms    Mosaicos/s   Aceleración  Coinciden")
            muestras = medir(img, modelo, info, mosaicos, args, detectar)
            filas.extend({**entorno, "imagen": str(ruta), "ancho": img.width,
                          "alto": img.height, "mosaicos_por_lado": mosaicos, **muestra}
                         for muestra in muestras)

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
