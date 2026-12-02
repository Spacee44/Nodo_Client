"""Pipeline 1: regresión lineal (línea base), con scikit-learn.

Tarea: predecir el número de puntos de lidar de un objeto (`num_lidar_pts`) a partir de su
distancia, tamaño (ancho, largo, alto), categoría y visibilidad. Datos: objetos.csv.
Métricas: RMSE y R² en validación y prueba, siempre en la escala original del objetivo.

Hiperparámetros (config):
    tipo          "ridge" | "lasso" | "ols"
    alpha         regularización (ignorado con "ols")
    normalizar    estandarizar las variables numéricas
    log_variables usar log de distancia, ancho, largo y alto
    log_objetivo  entrenar sobre log(1 + y) y regresar con exp(.) - 1
    objetivo      columna a predecir (por defecto num_lidar_pts)
    semilla

Ejemplo:
    python pipelines/lineal.py --config '{"tipo": "lasso", "alpha": 0.1}'
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catalogo  # noqa: E402
import comun  # noqa: E402

MODELO = "lineal"
DEFAULTS = catalogo.DEFAULTS[MODELO]


def construir(config: dict) -> TransformedTargetRegressor | Pipeline:
    tipo = config["tipo"]
    if tipo == "ridge":
        reg = Ridge(alpha=config["alpha"], random_state=config["semilla"])
    elif tipo == "lasso":
        reg = Lasso(alpha=config["alpha"], max_iter=20_000, random_state=config["semilla"])
    elif tipo == "ols":
        reg = LinearRegression()
    else:
        raise ValueError(f"tipo de regresión desconocido: {tipo!r} (ridge, lasso u ols)")

    prep = comun.preprocesador_tabular(config["normalizar"], config["log_variables"])
    modelo = Pipeline([("prep", prep), ("reg", reg)])
    if config["log_objetivo"]:
        modelo = TransformedTargetRegressor(regressor=modelo, func=np.log1p,
                                            inverse_func=np.expm1, check_inverse=False)
    return modelo


def entrenar(config, datos_dir, salida, reporte):
    tablas = comun.cargar_tabla(datos_dir, config["objetivo"])
    columnas = comun.COLUMNAS_ENTRADA
    y = {p: t[config["objetivo"]].to_numpy(float) for p, t in tablas.items()}

    modelo = construir(config)
    modelo.fit(tablas["train"][columnas], y["train"])

    metricas = {}
    for p, tabla in tablas.items():
        pred = modelo.predict(tabla[columnas])
        if config["log_objetivo"]:
            pred = np.clip(pred, 0, None)        # un conteo no puede ser negativo
        metricas[p] = comun.metricas_regresion(y[p], pred)
    reporte(1, 1, metricas["train"]["rmse"] ** 2, {"rmse_val": metricas["val"]["rmse"]})

    ruta = salida / "modelo.pkl"
    tmp = comun.ruta_temporal(ruta)
    with open(tmp, "wb") as f:
        pickle.dump({"modelo": modelo, "config": config, "columnas": columnas}, f)
    comun.confirmar(tmp, ruta)
    return metricas, ruta, {}


def ejecutar(config=None, datos_dir=None, salida_dir=None, reporte=None) -> dict:
    return comun.correr_trabajo(MODELO, entrenar, config, datos_dir, salida_dir, reporte)


if __name__ == "__main__":
    comun.cli(ejecutar, MODELO)
