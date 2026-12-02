"""Pipeline 2: perceptrón multicapa (MLP), con PyTorch en CPU.

Misma tarea y datos que la regresión lineal (objetos.csv -> num_lidar_pts), para comparar
contra ella. Métricas: RMSE y R² en validación y prueba, en la escala original.

Guarda un checkpoint al final de cada época en `<salida>/<job_id>/checkpoint.pt`: si el
trabajo se interrumpe y se reasigna, continúa desde la última época con exactamente el
mismo resultado que si no se hubiera interrumpido.

Hiperparámetros (config):
    capas_ocultas      lista de neuronas por capa, p. ej. [64, 32]
    tasa_aprendizaje   learning rate de Adam
    epocas
    tamano_lote
    log_variables      usar log de distancia, ancho, largo y alto
    log_objetivo       entrenar sobre log(1 + y)
    objetivo           columna a predecir (por defecto num_lidar_pts)
    semilla
    hilos              hilos de CPU para PyTorch

Ejemplo:
    python pipelines/mlp.py --config '{"capas_ocultas": [128, 64], "tasa_aprendizaje": 0.001, "epocas": 40}'
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catalogo  # noqa: E402
import comun  # noqa: E402

MODELO = "mlp"
DEFAULTS = catalogo.DEFAULTS[MODELO]


def red(n_entradas: int, capas: list[int]) -> nn.Sequential:
    if not capas or any(int(c) <= 0 for c in capas):
        raise ValueError(f"capas_ocultas inválidas: {capas!r}")
    partes, previo = [], n_entradas
    for n in capas:
        partes += [nn.Linear(previo, int(n)), nn.ReLU()]
        previo = int(n)
    partes.append(nn.Linear(previo, 1))
    return nn.Sequential(*partes)


def preparar(config, datos_dir):
    tablas = comun.cargar_tabla(datos_dir, config["objetivo"])
    columnas = comun.COLUMNAS_ENTRADA
    prep = comun.preprocesador_tabular(normalizar=True, log_variables=config["log_variables"], denso=True)
    prep.fit(tablas["train"][columnas])
    X = {p: torch.tensor(prep.transform(t[columnas]), dtype=torch.float32) for p, t in tablas.items()}
    y = {p: t[config["objetivo"]].to_numpy(float) for p, t in tablas.items()}

    # el objetivo se estandariza (en escala log si se pide) con estadísticas de train
    z = np.log1p(y["train"]) if config["log_objetivo"] else y["train"]
    media, desv = float(z.mean()), float(z.std())
    return prep, X, y, media, desv


def a_escala_original(salida_red: np.ndarray, config, media, desv) -> np.ndarray:
    z = salida_red * desv + media
    return np.clip(np.expm1(z), 0, None) if config["log_objetivo"] else z


def predecir(modelo, X, config, media, desv) -> np.ndarray:
    modelo.eval()
    with torch.no_grad():
        salida = modelo(X).squeeze(1).numpy()
    return a_escala_original(salida, config, media, desv)


def entrenar(config, datos_dir, salida, reporte):
    for clave in ("epocas", "tamano_lote"):
        if int(config[clave]) <= 0:
            raise ValueError(f"{clave} debe ser positivo")
    prep, X, y, media, desv = preparar(config, datos_dir)
    z_train = np.log1p(y["train"]) if config["log_objetivo"] else y["train"]
    y_train = torch.tensor((z_train - media) / desv, dtype=torch.float32)

    modelo = red(X["train"].shape[1], config["capas_ocultas"])
    optim = torch.optim.Adam(modelo.parameters(), lr=config["tasa_aprendizaje"])
    perdida_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(config["semilla"])   # orden de los lotes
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
        suma = 0.0
        for i in range(0, n, lote):
            idx = orden[i:i + lote]
            optim.zero_grad()
            perdida = perdida_fn(modelo(X["train"][idx]).squeeze(1), y_train[idx])
            perdida.backward()
            optim.step()
            suma += perdida.item() * len(idx)
        perdida_epoca = suma / n
        rmse_val = comun.metricas_regresion(y["val"], predecir(modelo, X["val"], config, media, desv))["rmse"]
        historial.append({"epoca": epoca, "perdida": perdida_epoca, "rmse_val": rmse_val})
        tmp = comun.ruta_temporal(ruta_ckpt)
        torch.save({"epoca": epoca, "modelo": modelo.state_dict(), "optimizador": optim.state_dict(),
                    "generador": gen.get_state(), "historial": historial}, tmp)
        comun.confirmar(tmp, ruta_ckpt)
        reporte(epoca, int(config["epocas"]), perdida_epoca, {"rmse_val": rmse_val})

    metricas = {p: comun.metricas_regresion(y[p], predecir(modelo, X[p], config, media, desv))
                for p in ("train", "val", "test")}

    ruta = salida / "modelo.pt"
    tmp = comun.ruta_temporal(ruta)
    torch.save({"modelo": modelo.state_dict(), "config": config, "preprocesador": prep,
                "media_objetivo": media, "desv_objetivo": desv}, tmp)
    comun.confirmar(tmp, ruta)
    return metricas, ruta, {"historial": historial}


def ejecutar(config=None, datos_dir=None, salida_dir=None, reporte=None) -> dict:
    return comun.correr_trabajo(MODELO, entrenar, config, datos_dir, salida_dir, reporte)


if __name__ == "__main__":
    comun.cli(ejecutar, MODELO)
