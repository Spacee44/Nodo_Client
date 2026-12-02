"""Utilidades compartidas por los tres pipelines (lineal, mlp, cnn).

Todos los pipelines tienen la misma interfaz:

    ejecutar(config: dict, datos_dir=None, salida_dir=None, reporte=None) -> dict

- `config`: hiperparámetros. Las claves que falten toman su valor por defecto y una
  clave desconocida se rechaza con ValueError (equivale a INVALID_ARGUMENT en gRPC).
- `datos_dir`: carpeta con los datos preparados por `preparar_datos.py`.
- `salida_dir`: carpeta raíz de resultados; cada trabajo escribe en `<salida_dir>/<job_id>/`.
- `reporte`: función opcional `reporte(epoca, total, perdida, extra)` que se llama al
  terminar cada época (la usará el agente del nodo para `ReportarAvance`).

Devuelve un diccionario con el job_id, la configuración completa, las métricas, la
ruta del modelo guardado y el tiempo de entrenamiento.

Idempotencia:
- El job_id es determinista: sha256(modelo, config completa con semilla, versión de datos).
- Si `<salida>/<job_id>/resultado.json` ya existe, se devuelve sin volver a entrenar.
- Los archivos se escriben en un temporal y se renombran al final (escritura atómica).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import catalogo

RAIZ = Path(__file__).resolve().parent.parent
DATOS_POR_DEFECTO = RAIZ / "datos"
RESULTADOS_POR_DEFECTO = RAIZ / "resultados"

# Variables de entrada para la tarea tabular (regresión lineal y MLP).
COLUMNAS_CONTINUAS = ["distancia", "ancho", "largo", "alto"]       # positivas: admiten log
COLUMNAS_NUMERICAS = COLUMNAS_CONTINUAS + ["visibilidad"]
COLUMNA_CATEGORIA = "categoria"
COLUMNAS_ENTRADA = COLUMNAS_NUMERICAS + [COLUMNA_CATEGORIA]

CLASES_CNN = ["vehiculo", "peaton", "otros"]

Reporte = Callable[[int, int, float, dict], None]


# ---------------------------------------------------------------- configuración


def version_datos(datos_dir: Path) -> str:
    ruta = Path(datos_dir) / "version.json"
    if not ruta.exists():
        raise FileNotFoundError(f"no existe {ruta}: corre primero preparar_datos.py")
    return json.loads(ruta.read_text())["version"]


calcular_job_id = catalogo.calcular_job_id


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


# ---------------------------------------------------------------- escritura atómica
def ruta_temporal(ruta: Path) -> Path:
    return ruta.with_name(ruta.name + ".tmp")


def confirmar(tmp: Path, ruta: Path) -> None:
    """Fuerza el temporal a disco y lo renombra al nombre final (operación atómica)."""
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, ruta)


def escribir_json_atomico(ruta: Path, obj) -> None:
    tmp = ruta_temporal(ruta)
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    confirmar(tmp, ruta)


# ---------------------------------------------------------------- datos tabulares
def cargar_tabla(datos_dir: Path, objetivo: str) -> dict[str, pd.DataFrame]:
    """Devuelve {'train', 'val', 'test'} con las filas que tienen objetivo válido."""
    df = pd.read_csv(Path(datos_dir) / "objetos.csv")
    if objetivo not in df.columns:
        raise ValueError(f"objetivo desconocido: {objetivo!r}")
    if objetivo in COLUMNAS_NUMERICAS:
        raise ValueError(f"el objetivo {objetivo!r} también es variable de entrada")
    df = df[np.isfinite(df[objetivo])]
    return {p: df[df["particion"] == p].reset_index(drop=True) for p in ("train", "val", "test")}


def preprocesador_tabular(normalizar: bool = True, log_variables: bool = True, denso: bool = False):
    """Prepara las variables: log de distancia y tamaño (opcional), estandarización
    (opcional) y one-hot de la categoría. Se ajusta solo con train.

    El log ayuda porque los puntos de lidar siguen aproximadamente una ley de potencias
    (≈ tamaño / distancia²), que en escala logarítmica es lineal."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    escala = StandardScaler() if normalizar else "passthrough"
    continuas = make_pipeline(FunctionTransformer(np.log), escala) if log_variables else escala
    return ColumnTransformer([
        ("continuas", continuas, COLUMNAS_CONTINUAS),
        ("visibilidad", escala, ["visibilidad"]),
        ("categoria", OneHotEncoder(handle_unknown="ignore", sparse_output=not denso), [COLUMNA_CATEGORIA]),
    ])


def _rmse_r2(y_real, y_pred):
    rmse = float(np.sqrt(np.mean((y_real - y_pred) ** 2)))
    ss_res = float(np.sum((y_real - y_pred) ** 2))
    ss_tot = float(np.sum((y_real - y_real.mean()) ** 2))
    return rmse, 1.0 - ss_res / ss_tot


def metricas_regresion(y_real, y_pred) -> dict:
    """RMSE y R² en la escala original; si el objetivo no es negativo, también en log(1 + y)."""
    y_real = np.asarray(y_real, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse, r2 = _rmse_r2(y_real, y_pred)
    m = {"rmse": rmse, "r2": r2, "n": int(len(y_real))}
    if (y_real >= 0).all():
        m["rmse_log"], m["r2_log"] = _rmse_r2(np.log1p(y_real), np.log1p(np.clip(y_pred, 0, None)))
    return m


# ---------------------------------------------------------------- ejecución de un trabajo
def reporte_consola(epoca: int, total: int, perdida: float, extra: dict) -> None:
    detalle = "  ".join(f"{k}={v:.4f}" for k, v in extra.items())
    print(f"  época {epoca:3d}/{total}  pérdida={perdida:.4f}  {detalle}", flush=True)


def correr_trabajo(modelo: str, entrenar: Callable, config: dict | None,
                   datos_dir=None, salida_dir=None, reporte: Reporte | None = None) -> dict:
    """Envoltura común: valida config, calcula job_id, entrena y guarda el resultado."""
    datos_dir = Path(datos_dir or DATOS_POR_DEFECTO)
    salida_dir = Path(salida_dir or RESULTADOS_POR_DEFECTO)
    config = catalogo.completar_config(modelo, config)
    version = version_datos(datos_dir)
    job_id = calcular_job_id(modelo, config, version)

    salida = salida_dir / job_id
    ruta_resultado = salida / "resultado.json"
    if ruta_resultado.exists():                      # trabajo repetido: no se re-entrena
        return json.loads(ruta_resultado.read_text())

    salida.mkdir(parents=True, exist_ok=True)
    fijar_semillas(config["semilla"])
    if "hilos" in config:
        import torch
        torch.set_num_threads(config["hilos"])

    inicio = time.perf_counter()
    metricas, archivo_modelo, extra = entrenar(config, datos_dir, salida, reporte or reporte_consola)
    duracion = time.perf_counter() - inicio

    resultado = {
        "job_id": job_id,
        "modelo": modelo,
        "config": config,
        "version_datos": version,
        "metricas": metricas,
        "archivo_modelo": str(archivo_modelo.relative_to(salida_dir)),
        "tiempo_entrenamiento_s": round(duracion, 3),
        "nodo": socket.gethostname(),
        "terminado": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    escribir_json_atomico(ruta_resultado, resultado)
    return resultado


def cli(ejecutar: Callable, nombre: str) -> None:
    """Línea de comandos común:  python <modelo>.py --config '{"alpha": 1}'"""
    p = argparse.ArgumentParser(description=f"Pipeline de entrenamiento: {nombre}")
    p.add_argument("--config", default="{}", help="JSON con hiperparámetros")
    p.add_argument("--config-archivo", type=Path, help="archivo JSON con hiperparámetros")
    p.add_argument("--datos", type=Path, default=DATOS_POR_DEFECTO)
    p.add_argument("--salida", type=Path, default=RESULTADOS_POR_DEFECTO)
    a = p.parse_args()
    config = json.loads(a.config_archivo.read_text() if a.config_archivo else a.config)
    try:
        r = ejecutar(config, a.datos, a.salida)
    except ValueError as e:
        print(f"INVALID_ARGUMENT: {e}", file=sys.stderr)
        sys.exit(2)
    resumen = {k: r[k] for k in ("job_id", "modelo", "config", "metricas",
                                 "archivo_modelo", "tiempo_entrenamiento_s")}
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
