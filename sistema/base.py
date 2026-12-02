"""Mide T_base: el conjunto de referencia corrido SIN distribuir (un solo proceso, sin
coordinador ni gRPC), en la misma computadora. Se compara contra T_distribuido:

    reducción (%) = (T_base - T_distribuido) / T_base * 100

Cada corrida usa una carpeta de resultados vacía, para que la idempotencia de los
pipelines no devuelva resultados ya calculados.

Uso:
    python sistema/base.py --reporte base.json
    python sistema/base.py --solo lineal          # prueba rápida
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "pipelines"))
import catalogo  # noqa: E402
import comun  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", type=Path, default=comun.DATOS_POR_DEFECTO)
    p.add_argument("--solo", choices=catalogo.MODELOS, help="medir un solo modelo")
    p.add_argument("--reporte", default="")
    a = p.parse_args()

    modelos = [a.solo] if a.solo else ["cnn", "mlp", "lineal"]
    trabajos = [(m, cfg) for m in modelos
                for cfg in catalogo.expandir_grid(m, catalogo.REFERENCIA[m]["base"], catalogo.REFERENCIA[m]["grid"])]
    print(f"{len(trabajos)} trabajos en secuencia ...", flush=True)
    silencio = lambda *_: None  # noqa: E731

    detalle, por_modelo = [], {m: 0.0 for m in modelos}
    with tempfile.TemporaryDirectory(prefix="tbase_") as salida:
        t0 = time.perf_counter()
        for i, (modelo, cfg) in enumerate(trabajos, 1):
            ti = time.perf_counter()
            r = importlib.import_module(modelo).ejecutar(cfg, a.datos, salida, silencio)
            dt = time.perf_counter() - ti
            por_modelo[modelo] += dt
            detalle.append({"job_id": r["job_id"], "modelo": modelo, "tiempo_s": dt, "metricas": r["metricas"]})
            print(f"  {i:2d}/{len(trabajos)} {modelo:<6} {r['job_id']}  {dt:6.1f} s", flush=True)
        total = time.perf_counter() - t0

    print(f"\nT_base = {total:.1f} s   " + "  ".join(f"{m} {t:.1f} s" for m, t in por_modelo.items()))
    if a.reporte:
        Path(a.reporte).write_text(json.dumps({"t_base_s": total, "por_modelo_s": por_modelo,
                                               "trabajos": detalle}, indent=2, ensure_ascii=False))
        print(f"reporte guardado en {a.reporte}")


if __name__ == "__main__":
    main()
