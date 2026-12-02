"""Pipeline 3: red convolucional (CNN), con PyTorch en CPU.

Tarea: clasificar el recorte de cámara de un objeto en su categoría agrupada
(vehiculo, peaton, otros). Datos: recortes.npy + recortes_etiquetas.csv.
Métricas: exactitud y matriz de confusión en validación y prueba (más exactitud
balanceada y F1 macro, porque las clases están desbalanceadas).

Guarda un checkpoint al final de cada época en `<salida>/<job_id>/checkpoint.pt` para
reanudar un trabajo reasignado sin empezar de cero.

Hiperparámetros (config):
    filtros            filtros del primer bloque; cada bloque siguiente duplica
    capas              número de bloques conv -> batchnorm -> relu -> maxpool
    tasa_aprendizaje   learning rate de Adam
    epocas
    tamano_imagen      lado en píxeles (los recortes se guardan a 64 y se reducen si se pide menos)
    tamano_lote
    aumentar           volteo horizontal aleatorio en entrenamiento
    aumentar_color     variación aleatoria de brillo y contraste (ayuda con escenas de noche)
    balancear_clases   pesar la pérdida por el inverso de la frecuencia de cada clase
    visibilidad_minima 1..4: descarta recortes de objetos muy tapados (1 = usar todos)
    semilla
    hilos              hilos de CPU para PyTorch

Ejemplo:
    python pipelines/cnn.py --config '{"filtros": 32, "tamano_imagen": 32, "epocas": 8}'
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catalogo  # noqa: E402
import comun  # noqa: E402

MODELO = "cnn"
DEFAULTS = catalogo.DEFAULTS[MODELO]


class CNN(nn.Module):
    def __init__(self, filtros: int, capas: int, n_clases: int):
        super().__init__()
        bloques, c_in = [], 3
        for i in range(capas):
            c_out = filtros * 2 ** i
            bloques += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                        nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.caracteristicas = nn.Sequential(*bloques)
        self.clasificador = nn.Linear(c_in, n_clases)

    def forward(self, x):
        x = self.caracteristicas(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.clasificador(x)


def cargar(config, datos_dir):
    etiquetas = pd.read_csv(Path(datos_dir) / "recortes_etiquetas.csv")
    recortes = np.load(Path(datos_dir) / "recortes.npy", mmap_mode="r")
    clases = json.loads((Path(datos_dir) / "particion.json").read_text())["clases_cnn"]
    tam = int(config["tamano_imagen"])
    if not 8 <= tam <= recortes.shape[1]:
        raise ValueError(f"tamano_imagen debe estar entre 8 y {recortes.shape[1]}")
    if not 1 <= int(config["visibilidad_minima"]) <= 4:
        raise ValueError("visibilidad_minima debe estar entre 1 y 4")

    etiquetas = etiquetas[etiquetas["visibilidad"] >= config["visibilidad_minima"]]
    datos = {}
    for p in ("train", "val", "test"):
        e = etiquetas[etiquetas["particion"] == p]
        x = torch.from_numpy(np.ascontiguousarray(recortes[e["indice"].to_numpy()])).permute(0, 3, 1, 2)
        if tam != recortes.shape[1]:                       # reducir una sola vez, en uint8
            x = F.interpolate(x.float(), size=(tam, tam), mode="bilinear",
                              antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        datos[p] = (x.contiguous(), torch.tensor(e["clase"].to_numpy(), dtype=torch.long))

    # normalización por canal con estadísticas de train
    xt = datos["train"][0].float() / 255
    media, desv = xt.mean(dim=(0, 2, 3)), xt.std(dim=(0, 2, 3))
    return datos, clases, media.view(1, 3, 1, 1), desv.view(1, 3, 1, 1)


def a_float(x_uint8, media, desv):
    return (x_uint8.float() / 255 - media) / desv


def predecir(modelo, x, media, desv, lote=512) -> np.ndarray:
    modelo.eval()
    salida = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            salida.append(modelo(a_float(x[i:i + lote], media, desv)).argmax(1))
    return torch.cat(salida).numpy()


def metricas_clasificacion(y_real, y_pred, clases) -> dict:
    k = len(clases)
    matriz = np.zeros((k, k), dtype=int)                    # filas: real, columnas: predicha
    np.add.at(matriz, (y_real, y_pred), 1)
    recall = np.divide(np.diag(matriz), matriz.sum(1), out=np.zeros(k), where=matriz.sum(1) > 0)
    precision = np.divide(np.diag(matriz), matriz.sum(0), out=np.zeros(k), where=matriz.sum(0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(k), where=(precision + recall) > 0)
    return {
        "exactitud": float(np.trace(matriz) / matriz.sum()),
        "exactitud_balanceada": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "recall_por_clase": dict(zip(clases, recall.round(4).tolist())),
        "matriz_confusion": {"clases": clases, "filas_real_columnas_pred": matriz.tolist()},
        "n": int(matriz.sum()),
    }


def entrenar(config, datos_dir, salida, reporte):
    for clave in ("epocas", "tamano_lote", "filtros", "capas"):
        if int(config[clave]) <= 0:
            raise ValueError(f"{clave} debe ser positivo")
    datos, clases, media, desv = cargar(config, datos_dir)
    if int(config["tamano_imagen"]) < 2 ** int(config["capas"]):
        raise ValueError("demasiadas capas para ese tamano_imagen")
    x_train, y_train = datos["train"]

    modelo = CNN(int(config["filtros"]), int(config["capas"]), len(clases))
    optim = torch.optim.Adam(modelo.parameters(), lr=config["tasa_aprendizaje"])
    gen = torch.Generator().manual_seed(config["semilla"])   # orden de lotes y aumentos
    pesos = None
    if config["balancear_clases"]:
        conteo = torch.bincount(y_train, minlength=len(clases)).float()
        pesos = conteo.sum() / (len(clases) * conteo.clamp(min=1))
    historial, inicio = [], 1

    ruta_ckpt = salida / "checkpoint.pt"
    if ruta_ckpt.exists():                                    # reanudar trabajo reasignado
        ck = torch.load(ruta_ckpt, weights_only=False)
        modelo.load_state_dict(ck["modelo"])
        optim.load_state_dict(ck["optimizador"])
        gen.set_state(ck["generador"])
        historial, inicio = ck["historial"], ck["epoca"] + 1
        print(f"  reanudando desde la época {ck['epoca']}", flush=True)

    n, lote = len(y_train), int(config["tamano_lote"])
    for epoca in range(inicio, int(config["epocas"]) + 1):
        modelo.train()
        orden = torch.randperm(n, generator=gen)
        voltear = torch.rand(n, generator=gen) < 0.5
        brillo = (torch.rand(n, generator=gen) - 0.5) * 0.8      # ±0.4 desviaciones
        contraste = 0.6 + torch.rand(n, generator=gen) * 0.8     # ×[0.6, 1.4]
        suma, aciertos = 0.0, 0
        for i in range(0, n, lote):
            idx = orden[i:i + lote]
            xb = a_float(x_train[idx], media, desv)
            if config["aumentar"]:
                v = voltear[idx]
                xb[v] = xb[v].flip(3)
            if config["aumentar_color"]:
                prom = xb.mean(dim=(1, 2, 3), keepdim=True)
                xb = (xb - prom) * contraste[idx].view(-1, 1, 1, 1) + prom + brillo[idx].view(-1, 1, 1, 1)
            optim.zero_grad()
            logits = modelo(xb)
            perdida = F.cross_entropy(logits, y_train[idx], weight=pesos)
            perdida.backward()
            optim.step()
            suma += perdida.item() * len(idx)
            aciertos += (logits.argmax(1) == y_train[idx]).sum().item()
        perdida_epoca = suma / n
        x_val, y_val = datos["val"]
        exactitud_val = float((predecir(modelo, x_val, media, desv) == y_val.numpy()).mean())
        historial.append({"epoca": epoca, "perdida": perdida_epoca,
                          "exactitud_train": aciertos / n, "exactitud_val": exactitud_val})
        tmp = comun.ruta_temporal(ruta_ckpt)
        torch.save({"epoca": epoca, "modelo": modelo.state_dict(), "optimizador": optim.state_dict(),
                    "generador": gen.get_state(), "historial": historial}, tmp)
        comun.confirmar(tmp, ruta_ckpt)
        reporte(epoca, int(config["epocas"]), perdida_epoca, {"exactitud_val": exactitud_val})

    metricas = {p: metricas_clasificacion(datos[p][1].numpy(),
                                          predecir(modelo, datos[p][0], media, desv), clases)
                for p in ("train", "val", "test")}

    ruta = salida / "modelo.pt"
    tmp = comun.ruta_temporal(ruta)
    torch.save({"modelo": modelo.state_dict(), "config": config, "clases": clases,
                "media": media, "desv": desv}, tmp)
    comun.confirmar(tmp, ruta)
    return metricas, ruta, {"historial": historial}


def ejecutar(config=None, datos_dir=None, salida_dir=None, reporte=None) -> dict:
    return comun.correr_trabajo(MODELO, entrenar, config, datos_dir, salida_dir, reporte)


if __name__ == "__main__":
    comun.cli(ejecutar, MODELO)
