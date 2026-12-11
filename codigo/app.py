"""Aplicación para detectar plantas de plátano y banano en fotos aéreas.

Detecta plantas en una foto o compara el procesamiento de varias fotos en CPU.
Cómo se corre (desde la carpeta del proyecto):  streamlit run codigo/app.py
Qué escribe: nada.
"""
import io
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from reconocer import cargar_modelo, detectar, detectar_fotos, dibujar, sugerir_mosaicos


@st.cache_resource
def modelo_en_memoria(dispositivo):
    return cargar_modelo(dispositivo=dispositivo)


def comparar_fotos(modelo, info):
    archivos = st.file_uploader("Abrir imágenes aéreas", type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True)
    if not archivos:
        st.info("Carga varias fotos para comparar el tiempo total de procesarlas en CPU.")
        return

    imagenes = []
    for archivo in archivos:
        try:
            with Image.open(archivo) as imagen:
                imagenes.append(ImageOps.exif_transpose(imagen).convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error(f"No se pudo abrir {archivo.name}. Retira ese archivo para comparar el lote.")
            return

    with st.sidebar:
        umbral = st.slider("Umbral de confianza", 0.10, 0.99, info["umbral"], 0.01)
        max_mosaicos = min(6, min(min(imagen.size) for imagen in imagenes))
        mosaicos = 1
        if max_mosaicos > 1:
            mosaicos = st.slider("Mosaicos por lado (N × N)", 1, max_mosaicos, min(4, max_mosaicos))

    cantidad = len(imagenes)
    st.caption(f"{cantidad} foto(s) · Cuadrícula {mosaicos} × {mosaicos} · Umbral {umbral:.2f}")
    if not st.button("Comparar configuraciones", type="primary"):
        return

    tiempos = []
    conteos = {"Imagen": [archivo.name for archivo in archivos]}
    for hilos, nombre in ((1, "Secuencial"), (2, "2 hilos"), (4, "4 hilos"), (8, "8 hilos")):
        with st.spinner(f"Procesando el lote en modo {nombre.lower()}…"):
            inicio = perf_counter()
            resultados = detectar_fotos(imagenes, modelo, info, umbral, mosaicos, trabajadores=hilos)
            segundos = perf_counter() - inicio
        tiempos.append({"Configuración": nombre, "Máximo activo": min(hilos, cantidad),
                        "Tiempo total (s)": segundos, "Fotos por minuto": 60 * cantidad / segundos})
        conteos[nombre] = [len(detecciones) for detecciones, _, _ in resultados]

    st.subheader("Tiempo y rendimiento del lote")
    st.dataframe(tiempos, hide_index=True, column_config={
        "Tiempo total (s)": st.column_config.NumberColumn(format="%.2f"),
        "Fotos por minuto": st.column_config.NumberColumn(format="%.2f"),
    })
    st.caption("Una medición por configuración. El tiempo incluye la inferencia y el pool, "
               "con las fotos ya decodificadas.")
    st.subheader("Plantas detectadas por imagen")
    st.dataframe(conteos, hide_index=True)


def main():
    st.set_page_config(page_title="Contador de plantas (UNIBAN)", layout="wide")
    st.title("Contador de plantas de plátano y banano")
    with st.sidebar:
        st.header("Ajustes")
        modos = {
            "Lotes de hasta 4 (automático)": ("lotes", None),
            "Lotes de hasta 4 (CPU)": ("lotes", "cpu"),
            "Secuencial (CPU)": ("secuencial", "cpu"),
            "Pool de hilos (CPU)": ("hilos", "cpu"),
            "Varias fotos (CPU)": ("fotos", "cpu"),
        }
        modo, dispositivo = modos[st.selectbox("Modo de inferencia", list(modos))]
        trabajadores = st.slider("Hilos trabajadores", 1, 8, 4) if modo == "hilos" else 4
    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, info = modelo_en_memoria(dispositivo)
    m = info["metricas"]
    st.caption("Modelo: DETR (ResNet-50), una sola clase («planta»; no distingue plátano de banano)."
               + (f" En prueba: AP@0.5 = {m['AP50']:.2f}, error medio de conteo = {m['MAE_conteo']:.1f} plantas por imagen."
                  if m else "") + f" Ejecución en {info['dispositivo']}.")

    if modo == "fotos":
        comparar_fotos(modelo, info)
        return

    archivo = st.file_uploader("Abrir una imagen aérea (vista cenital)", type=["jpg", "jpeg", "png"])
    if archivo is None:
        st.info("Sube una foto de dron tomada desde arriba. Si es muy grande (ortomosaico), "
                "divídela en mosaicos con el control de la izquierda.")
        return
    try:
        img = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")
    except Exception:
        st.error("No se pudo leer la imagen.")
        return

    with st.sidebar:
        umbral = st.slider("Umbral de confianza", 0.10, 0.99, info["umbral"], 0.01,
                           help="Solo se cuentan las plantas con confianza mayor a este valor. "
                                "El valor inicial es el que dio el mejor conteo en validación.")
        max_mosaicos = min(6, *img.size)
        mosaicos = 1
        if max_mosaicos > 1:
            mosaicos = st.slider("Mosaicos por lado (N × N)", 1, max_mosaicos,
                                 min(max_mosaicos, sugerir_mosaicos(*img.size)),
                                 key=f"mos_{archivo.name}_{img.size}",
                                 help="El modelo mira 640×640 px por vez y detecta máximo 100 plantas por mosaico. "
                                      "Las fotos grandes deben partirse para que las plantas no queden diminutas.")
        st.caption(f"Foto de {img.width}×{img.height} px → {mosaicos * mosaicos} mosaico(s) de "
                   f"≈{img.width // mosaicos}×{img.height // mosaicos} px.")

    dets, ms, por_mosaico = detectar(img, modelo, info, umbral, mosaicos,
                                    modo=modo, trabajadores=trabajadores)
    anotada = dibujar(img, dets)

    col_img, col_res = st.columns([3, 2])
    with col_img:
        st.image(anotada)
        buf = io.BytesIO()
        anotada.save(buf, format="PNG")
        st.download_button("Descargar imagen con detecciones", buf.getvalue(), "plantas_detectadas.png", "image/png")
    with col_res:
        st.metric("Plantas detectadas", len(dets))
        st.metric("Tiempo de procesamiento", f"{ms:.0f} ms")
        if dets:
            st.metric("Confianza media", f"{np.mean([d['confianza'] for d in dets]) * 100:.1f} %")

    if dets:
        st.subheader("Detalle por planta")
        st.dataframe({"N.º": list(range(1, len(dets) + 1)),
                      "Confianza": [f"{d['confianza'] * 100:.1f} %" for d in dets],
                      "Ancho (px)": [d["caja"][2] for d in dets],
                      "Alto (px)": [d["caja"][3] for d in dets]}, hide_index=True)
    else:
        st.warning("No se encontraron plantas. Prueba bajar el umbral o cambiar el número de mosaicos.")

    if max(por_mosaico) >= 0.9 * info["consultas"]:
        st.warning(f"Algún mosaico llegó a {max(por_mosaico)} plantas, cerca del máximo de {info['consultas']} "
                   "que puede detectar el modelo. Aumenta el número de mosaicos.")
    if mosaicos > 1:
        st.caption("Con varios mosaicos, una planta cortada por la línea de división puede contarse dos veces "
                   "o no detectarse; el conteo total es aproximado en esas zonas.")


main()
