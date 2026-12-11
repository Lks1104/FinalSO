"""Detección y conteo de plantas en una foto aérea (lo usa la aplicación).

Qué hace: carga el modelo DETR entrenado, parte la foto en mosaicos si hace falta, redimensiona
cada mosaico a 640x640 (igual que en el entrenamiento), predice y devuelve las cajas en
coordenadas de la foto original, con su confianza.
Cómo se corre: no se corre; se importa. El modelo se carga una sola vez (cargar_modelo).
Qué escribe: nada.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from detr_modelo import DETR

RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "modelos" / "detr_plantas_front.pt"
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
COLOR_CAJA = (230, 40, 40)


def cargar_modelo(ruta=RUTA_MODELO, *, dispositivo=None):
    """Devuelve (modelo, info). Acepta el archivo exportado (detr_plantas_front.pt) o el
    checkpoint crudo detr_plantas_mejor.pt del cuaderno (en ese caso el umbral es 0.9)."""
    ck = torch.load(ruta, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    modelo = DETR(**cfg)
    modelo.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()})
    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    dispositivo = torch.device(dispositivo)
    modelo.to(dispositivo).eval()
    info = {"clases": ck.get("clases", ["planta"]), "umbral": float(ck.get("umbral", 0.9)),
            "lado": int(cfg["img_size"]), "consultas": int(cfg["num_queries"]),
            "metricas": ck.get("metricas", {}), "dispositivo": str(dispositivo)}
    return modelo, info


def sugerir_mosaicos(ancho, alto):
    """Heurística: un mosaico por cada ~800 px del lado mayor (en el entrenamiento, las fotos de
    1024-1280 px se partieron en 2x2). Es solo el valor inicial: el usuario puede cambiarlo."""
    return int(min(6, max(1, round(max(ancho, alto) / 800))))


def _tensor(img, lado):
    if img.size != (lado, lado):
        img = img.resize((lado, lado))          # mismo resize que YoloDataset
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return (x - MEDIA) / STD


@torch.no_grad()
def _inferir_lote(recortes, cajas_mosaico, modelo, info, umbral, dispositivo):
    x = torch.stack([_tensor(recorte, info["lado"]) for recorte in recortes]).to(dispositivo)
    out = modelo(x)
    prob = out["pred_logits"].softmax(-1)[..., :-1].cpu()  # sin la clase «sin objeto»
    conf, clase = prob.max(-1)
    cajas = out["pred_boxes"].cpu()
    resultados = []
    for b, (x0, y0, x1, y1) in enumerate(cajas_mosaico):
        tw, th = x1 - x0, y1 - y0
        k = conf[b] > umbral
        dets = []
        for (cx, cy, w, h), c, cl in zip(cajas[b][k].tolist(), conf[b][k].tolist(), clase[b][k].tolist()):
            bx, by = x0 + (cx - w / 2) * tw, y0 + (cy - h / 2) * th
            dets.append({"caja": (int(bx), int(by), int(w * tw), int(h * th)), "clase": info["clases"][cl],
                         "confianza": float(c), "area_px": int(w * tw * h * th)})
        resultados.append(dets)
    return resultados


def detectar(img, modelo, info, umbral=None, mosaicos=1, *, modo="lotes", trabajadores=4):
    """img: PIL.Image. Devuelve (detecciones, milisegundos, detecciones_por_mosaico).
    Cada detección: caja (x, y, w, h) en píxeles de la foto, clase, confianza y area_px.
    Modos: "lotes" (hasta 4 por llamada), "secuencial" y "hilos" (solo CPU)."""
    if modo not in ("lotes", "secuencial", "hilos"):
        raise ValueError(f"Modo de inferencia desconocido: {modo}")
    if not 1 <= mosaicos <= min(img.size):
        raise ValueError("La cuadrícula debe tener al menos un píxel por mosaico.")
    disp = next(modelo.parameters()).device
    if modo == "hilos":
        if disp.type != "cpu" or modelo.training:
            raise ValueError("El modo hilos requiere un modelo en CPU y en modo evaluación.")
        if trabajadores < 1:
            raise ValueError("Debe haber al menos un hilo trabajador.")

    t0 = time.perf_counter()
    umbral = info["umbral"] if umbral is None else umbral
    img = img.convert("RGB")
    W, H = img.size
    xs = np.linspace(0, W, mosaicos + 1).round().astype(int)
    ys = np.linspace(0, H, mosaicos + 1).round().astype(int)
    cajas_mosaico = [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(mosaicos) for i in range(mosaicos)]
    if modo == "hilos":
        def inferir_mosaico(recorte, caja):
            return _inferir_lote([recorte], [caja], modelo, info, umbral, disp)[0]

        # El hilo principal hace los recortes. map entrega las salidas en orden de cuadrícula.
        with ThreadPoolExecutor(max_workers=min(trabajadores, len(cajas_mosaico)),
                                initializer=torch.init_num_threads) as pool:
            recortes = (img.crop(caja) for caja in cajas_mosaico)
            resultados = list(pool.map(inferir_mosaico, recortes, cajas_mosaico))
    else:
        resultados = []
        tam_lote = 4 if modo == "lotes" else 1
        for ini in range(0, len(cajas_mosaico), tam_lote):
            lote = cajas_mosaico[ini:ini + tam_lote]
            recortes = [img.crop(caja) for caja in lote]
            resultados.extend(_inferir_lote(recortes, lote, modelo, info, umbral, disp))

    por_mosaico = [len(resultado) for resultado in resultados]
    dets = [det for resultado in resultados for det in resultado]
    dets.sort(key=lambda d: (d["caja"][1], d["caja"][0]))
    return dets, (time.perf_counter() - t0) * 1000.0, por_mosaico


def detectar_fotos(imagenes, modelo, info, umbral=None, mosaicos=1, *, trabajadores=1):
    """Procesa fotos en CPU con mosaicos secuenciales y devuelve un resultado por entrada."""
    if trabajadores < 1:
        raise ValueError("Debe haber al menos un hilo trabajador.")
    if next(modelo.parameters()).device.type != "cpu" or modelo.training:
        raise ValueError("La inferencia por foto requiere un modelo en CPU y en modo evaluación.")
    if not imagenes:
        return []

    def inferir_foto(img):
        return detectar(img, modelo, info, umbral, mosaicos, modo="secuencial")

    if trabajadores == 1:
        return [inferir_foto(img) for img in imagenes]
    with ThreadPoolExecutor(max_workers=min(trabajadores, len(imagenes)),
                            initializer=torch.init_num_threads) as pool:
        return list(pool.map(inferir_foto, imagenes))


def dibujar(img, dets, lado_max=1600, mosaicos=1):
    """Copia de la foto (reducida a lado_max como mucho) con un rectángulo por planta."""
    img = img.convert("RGB")
    s = min(1.0, lado_max / max(img.size))
    if s < 1.0:
        img = img.resize((int(img.width * s), int(img.height * s)))
    d = ImageDraw.Draw(img)
    for p in dets:
        x, y, w, h = [v * s for v in p["caja"]]
        d.rectangle([x, y, x + w, y + h], outline=COLOR_CAJA, width=2)
        if len(dets) <= 80:
            d.text((x + 2, max(y - 11, 0)), f"{p['confianza']:.2f}", fill=COLOR_CAJA)
    return img
