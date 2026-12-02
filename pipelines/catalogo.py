"""Catálogo de modelos: valores por defecto, job_id, grid search y conjunto de referencia.

Este módulo solo usa la biblioteca estándar: lo importan tanto los pipelines (nodos) como
el coordinador, que así calcula exactamente el mismo job_id sin instalar PyTorch.
"""
from __future__ import annotations

import hashlib
import itertools
import json

DEFAULTS = {
    "lineal": {
        "tipo": "ridge",
        "alpha": 1.0,
        "normalizar": True,
        "log_variables": True,
        "log_objetivo": True,
        "objetivo": "num_lidar_pts",
        "semilla": 42,
    },
    "mlp": {
        "capas_ocultas": [64, 32],
        "tasa_aprendizaje": 1e-3,
        "epocas": 40,
        "tamano_lote": 128,
        "log_variables": True,
        "log_objetivo": True,
        "objetivo": "num_lidar_pts",
        "semilla": 42,
        "hilos": 1,
    },
    "cnn": {
        "filtros": 16,
        "capas": 3,
        "tasa_aprendizaje": 1e-3,
        "epocas": 10,
        "tamano_imagen": 64,
        "tamano_lote": 64,
        "aumentar": True,
        "aumentar_color": True,
        "balancear_clases": True,
        "visibilidad_minima": 2,
        "semilla": 42,
        "hilos": 1,
    },
}
MODELOS = tuple(DEFAULTS)

# Plazo máximo por trabajo, en segundos (patrón Timeout): una CNN necesita más que una regresión.
PLAZOS_S = {"lineal": 120, "mlp": 600, "cnn": 1800}

# Prioridad en la cola: primero los trabajos largos (reduce el tiempo total del conjunto).
PRIORIDAD = {"cnn": 3, "mlp": 2, "lineal": 1}


def costo_estimado(modelo: str, config: dict) -> float:
    """Costo relativo de un trabajo dentro de su modelo (para ordenar la cola)."""
    if modelo == "cnn":
        return config["epocas"] * config["filtros"] * config["tamano_imagen"] ** 2 * 2 ** config["capas"]
    if modelo == "mlp":
        return config["epocas"] * sum(config["capas_ocultas"])
    return 1.0


def prioridad(modelo: str, config: dict) -> int:
    """Primero por tipo de modelo (CNN > MLP > lineal) y dentro de cada tipo el más costoso
    primero (Longest Processing Time): el trabajo largo no queda para el final."""
    return PRIORIDAD[modelo] * 10 ** 12 + min(int(costo_estimado(modelo, config)), 10 ** 12 - 1)

# Métrica de validación con la que se elige la mejor configuración de un grid search.
SELECCION = {
    "lineal": ("r2", "max"),
    "mlp": ("r2", "max"),
    "cnn": ("exactitud", "max"),
}

# Conjunto de referencia del enunciado: 8 + 18 + 8 = 34 trabajos.
REFERENCIA = {
    "lineal": {"base": {}, "grid": {"tipo": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10]}},
    "mlp": {"base": {}, "grid": {"capas_ocultas": [[32], [64, 32], [128, 64]],
                                 "tasa_aprendizaje": [1e-3, 3e-3, 1e-2],
                                 "epocas": [20, 40]}},
    "cnn": {"base": {"epocas": 12}, "grid": {"filtros": [16, 32],
                                             "tasa_aprendizaje": [1e-3, 3e-3],
                                             "tamano_imagen": [32, 64]}},
}


def validar_modelo(modelo: str) -> None:
    if modelo not in DEFAULTS:
        raise ValueError(f"tipo de modelo no soportado: {modelo!r}; use uno de {list(MODELOS)}")


def completar_config(modelo: str, config: dict | None) -> dict:
    """Mezcla con los valores por defecto y rechaza claves desconocidas (INVALID_ARGUMENT)."""
    validar_modelo(modelo)
    config = dict(config or {})
    defaults = DEFAULTS[modelo]
    desconocidas = sorted(set(config) - set(defaults))
    if desconocidas:
        raise ValueError(f"claves de configuración desconocidas para {modelo}: {desconocidas}; "
                         f"permitidas: {sorted(defaults)}")
    return {**defaults, **config}


def calcular_job_id(modelo: str, config: dict, version_datos: str) -> str:
    """Identificador determinista: sha256(modelo, config completa con semilla, versión de datos)."""
    contenido = json.dumps({"modelo": modelo, "config": config, "datos": version_datos},
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()[:16]


def expandir_grid(modelo: str, base: dict | None, grid: dict | None) -> list[dict]:
    """Producto cartesiano de las listas de `grid` sobre `base`, ya completado con defaults."""
    base = dict(base or {})
    if not grid:
        return [completar_config(modelo, base)]
    if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError("grid debe ser un objeto {hiperparámetro: [valores, ...]} con listas no vacías")
    claves = sorted(grid)
    return [completar_config(modelo, {**base, **dict(zip(claves, valores))})
            for valores in itertools.product(*(grid[k] for k in claves))]


def mejor_de(modelo: str, resultados: list[dict]) -> dict | None:
    """El mejor resultado según la métrica de validación del modelo."""
    metrica, sentido = SELECCION[modelo]
    candidatos = [r for r in resultados if r and "val" in r.get("metricas", {})]
    if not candidatos:
        return None
    clave = lambda r: r["metricas"]["val"][metrica]  # noqa: E731
    return max(candidatos, key=clave) if sentido == "max" else min(candidatos, key=clave)
