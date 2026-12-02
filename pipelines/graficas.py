"""Genera las figuras de resultados a partir de `resultados/<job_id>/`.

Figuras (PNG, 200 dpi) en `figuras/`:
    cnn_matriz_confusion.png       matriz de confusión de la CNN (validación y prueba)
    cnn_ejemplos.png               recortes de prueba con su clase real y la predicha
    regresion_metricas.png         R², R² en escala log y RMSE: regresión lineal vs MLP
    regresion_real_vs_predicho.png puntos de lidar reales vs predichos (prueba)
    curvas_entrenamiento.png       pérdida y métrica de validación por época (MLP y CNN)

Por defecto toma el resultado más reciente de cada modelo; se puede elegir con --lineal,
--mlp y --cnn <job_id>.

Uso:
    python pipelines/graficas.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnn  # noqa: E402
import comun  # noqa: E402
import mlp  # noqa: E402

# ---------------------------------------------------------------- estilo
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
SERIE = {"val": "#257de0", "test": "#f47230"}            # categóricos 1 y 2 (validados)
NOMBRE_PART = {"train": "Entrenamiento", "val": "Validación", "test": "Prueba"}
NOMBRE_MOD = {"lineal": "Regresión lineal", "mlp": "MLP", "cnn": "CNN"}
NOMBRE_CLASE = {"vehiculo": "Vehículo", "peaton": "Peatón", "otros": "Otros"}
RAMPA_AZUL = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("azul", RAMPA_AZUL)

plt.rcParams.update({
    "font.size": 10, "text.color": TEXTO, "axes.labelcolor": TEXTO_2, "axes.edgecolor": REJILLA,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": TEXTO, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False, "figure.titlesize": 13, "figure.titleweight": "bold",
})


def titulo(fig, texto, subtitulo):
    fig.suptitle(texto, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.935, subtitulo, ha="left", va="top", color=TEXTO_2, fontsize=9.5)


def resultado(salida: Path, modelo: str, job_id: str | None) -> dict:
    if job_id:
        return json.loads((salida / job_id / "resultado.json").read_text())
    candidatos = [json.loads(p.read_text()) for p in salida.glob("*/resultado.json")]
    candidatos = [r for r in candidatos if r["modelo"] == modelo]
    if not candidatos:
        sys.exit(f"no hay resultados de {modelo} en {salida}: entrena primero")
    return max(candidatos, key=lambda r: r["terminado"])


# ---------------------------------------------------------------- CNN
def matriz_confusion(r: dict, destino: Path):
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 4.9), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
    for eje, p in zip(ejes, ("val", "test")):
        m = r["metricas"][p]
        mat = np.array(m["matriz_confusion"]["filas_real_columnas_pred"])
        clases = [NOMBRE_CLASE[c] for c in m["matriz_confusion"]["clases"]]
        frac = mat / mat.sum(1, keepdims=True)
        eje.imshow(frac, cmap=CMAP, vmin=0, vmax=1)
        eje.grid(False)
        for i in range(len(clases)):
            for j in range(len(clases)):
                oscuro = frac[i, j] > 0.55
                eje.text(j, i - 0.09, f"{frac[i, j]:.0%}", ha="center", va="center", fontsize=13,
                         fontweight="bold", color="white" if oscuro else TEXTO)
                eje.text(j, i + 0.2, f"{mat[i, j]:,}".replace(",", " "), ha="center", va="center",
                         fontsize=9, color="white" if oscuro else TEXTO_2)
        eje.set_xticks(range(len(clases)), clases)
        eje.set_yticks(range(len(clases)), clases)
        eje.set_xlabel("Clase predicha")
        eje.set_ylabel("Clase real")
        eje.tick_params(length=0)
        for s in eje.spines.values():
            s.set_visible(False)
        eje.set_title(f"{NOMBRE_PART[p]}  ·  exactitud {m['exactitud']:.1%}  ·  "
                      f"balanceada {m['exactitud_balanceada']:.1%}", fontsize=10.5)
    titulo(fig, "CNN: matriz de confusión",
           f"Porcentaje por fila (de cada clase real, qué se predijo) y número de recortes  ·  job {r['job_id']}")
    fig.savefig(destino / "cnn_matriz_confusion.png", dpi=200)
    plt.close(fig)


def ejemplos_cnn(r: dict, salida: Path, destino: Path, por_clase: int = 6):
    config = r["config"]
    ck = torch.load(salida / r["archivo_modelo"], weights_only=False)
    modelo = cnn.CNN(config["filtros"], config["capas"], len(ck["clases"]))
    modelo.load_state_dict(ck["modelo"])
    datos, clases, media, desv = cnn.cargar(config, comun.DATOS_POR_DEFECTO)
    x, y = datos["test"]
    pred = cnn.predecir(modelo, x, ck["media"], ck["desv"])
    y = y.numpy()

    # recortes a 64 px para verlos bien, aunque el modelo use otro tamaño
    import pandas as pd
    etq = pd.read_csv(comun.DATOS_POR_DEFECTO / "recortes_etiquetas.csv")
    etq = etq[(etq["visibilidad"] >= config["visibilidad_minima"]) & (etq["particion"] == "test")]
    originales = np.load(comun.DATOS_POR_DEFECTO / "recortes.npy", mmap_mode="r")
    indices = etq["indice"].to_numpy()

    rng = np.random.default_rng(0)
    fig, ejes = plt.subplots(len(clases), 2 * por_clase, figsize=(13, 1.45 * len(clases) + 1.1))
    for i, c in enumerate(clases):
        for k, correcto in enumerate((True, False)):
            cand = np.flatnonzero((y == i) & ((pred == i) == correcto))
            elegidos = rng.choice(cand, min(por_clase, len(cand)), replace=False) if len(cand) else []
            for j in range(por_clase):
                eje = ejes[i, k * por_clase + j]
                eje.set_axis_off()
                if j < len(elegidos):
                    n = elegidos[j]
                    eje.imshow(originales[indices[n]])
                    color = "#008a17" if correcto else "#dc3c3d"
                    eje.add_patch(plt.Rectangle((0, 0), 63, 63, fill=False, lw=3, ec=color))
                    eje.set_title(("✓ " if correcto else "✗ ") + NOMBRE_CLASE[clases[pred[n]]],
                                  fontsize=8, color=TEXTO if correcto else "#b02a2b",
                                  fontweight="normal", loc="center", pad=2)
        ejes[i, 0].text(-12, 32, NOMBRE_CLASE[c], ha="right", va="center", fontsize=10.5,
                        fontweight="bold", color=TEXTO)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.76, bottom=0.01, wspace=0.08, hspace=0.35)
    fig.text(0.08 + 0.915 * 0.25, 0.82, "Aciertos", ha="center", fontsize=10.5, color=TEXTO_2)
    fig.text(0.08 + 0.915 * 0.75, 0.82, "Errores (título = clase predicha)", ha="center",
             fontsize=10.5, color=TEXTO_2)
    fig.suptitle("CNN: ejemplos del conjunto de prueba", x=0.01, ha="left", y=0.99, va="top")
    fig.text(0.01, 0.915, "Cada fila es la clase real; verde = acierto, rojo = error",
             color=TEXTO_2, fontsize=9.5, va="top")
    fig.savefig(destino / "cnn_ejemplos.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- regresión
def barras(eje, valores: dict, formato: str, titulo_eje: str, mejor_alto: bool = True):
    modelos = list(valores)
    x = np.arange(len(modelos))
    ancho = 0.36
    for k, p in enumerate(("val", "test")):
        v = [valores[m][p] for m in modelos]
        pos = x + (k - 0.5) * (ancho + 0.03)
        barras_ = eje.bar(pos, v, ancho, color=SERIE[p], label=NOMBRE_PART[p])
        for b, valor in zip(barras_, v):
            eje.text(b.get_x() + b.get_width() / 2, b.get_height(), formato.format(valor),
                     ha="center", va="bottom", fontsize=9, color=TEXTO)
    eje.set_xticks(x, [NOMBRE_MOD[m] for m in modelos])
    eje.tick_params(axis="x", length=0)
    eje.grid(axis="x", visible=False)
    eje.set_title(titulo_eje)
    eje.margins(y=0.15)
    eje.set_ylim(bottom=0)
    eje.text(0, 1.0, "más alto es mejor" if mejor_alto else "más bajo es mejor",
             transform=eje.transAxes, fontsize=8.5, color=TEXTO_2, va="bottom")


def metricas_regresion(rl: dict, rm: dict, destino: Path):
    res = {"lineal": rl, "mlp": rm}
    fig, ejes = plt.subplots(1, 3, figsize=(12, 4.4), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.84))
    barras(ejes[0], {m: {p: r["metricas"][p]["r2"] for p in ("val", "test")} for m, r in res.items()},
           "{:.2f}", "R² (escala original)\n")
    barras(ejes[1], {m: {p: r["metricas"][p]["r2_log"] for p in ("val", "test")} for m, r in res.items()},
           "{:.2f}", "R² en escala log(1 + y)\n")
    barras(ejes[2], {m: {p: r["metricas"][p]["rmse"] for p in ("val", "test")} for m, r in res.items()},
           "{:.0f}", "RMSE (puntos de lidar)\n", mejor_alto=False)
    for e in ejes[:2]:
        e.set_ylim(0, 1.0)
    ejes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.97), ncols=2, handlelength=1, fontsize=9)
    titulo(fig, "Regresión lineal vs MLP: predicción del número de puntos de lidar",
           f"Datos: objetos.csv  ·  variables: distancia, tamaño, categoría y visibilidad  ·  "
           f"jobs {rl['job_id']} y {rm['job_id']}")
    fig.savefig(destino / "regresion_metricas.png", dpi=200)
    plt.close(fig)


def predicciones_regresion(rl: dict, rm: dict, salida: Path):
    """Predicciones en prueba de los dos modelos tabulares (escala original)."""
    tabla = comun.cargar_tabla(comun.DATOS_POR_DEFECTO, rl["config"]["objetivo"])["test"]
    with open(salida / rl["archivo_modelo"], "rb") as f:
        pl = pickle.load(f)
    pred_l = np.clip(pl["modelo"].predict(tabla[pl["columnas"]]), 0, None)

    ck = torch.load(salida / rm["archivo_modelo"], weights_only=False)
    x = torch.tensor(ck["preprocesador"].transform(tabla[comun.COLUMNAS_ENTRADA]), dtype=torch.float32)
    red = mlp.red(x.shape[1], ck["config"]["capas_ocultas"])
    red.load_state_dict(ck["modelo"])
    pred_m = mlp.predecir(red, x, ck["config"], ck["media_objetivo"], ck["desv_objetivo"])
    return tabla[rl["config"]["objetivo"]].to_numpy(float), {"lineal": pred_l, "mlp": pred_m}


def real_vs_predicho(rl: dict, rm: dict, salida: Path, destino: Path):
    y, preds = predicciones_regresion(rl, rm, salida)
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 5.1), constrained_layout=True, sharex=True, sharey=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
    lim = (0.8, max(y.max(), max(p.max() for p in preds.values())) * 1.5)
    for eje, (m, pred), r in zip(ejes, preds.items(), (rl, rm)):
        eje.scatter(y + 1, pred + 1, s=9, color=SERIE["val"], alpha=0.25, linewidths=0)
        eje.plot(lim, lim, color=TEXTO_2, lw=1.2, ls="--")
        eje.text(lim[1] / 1.6, lim[1] / 1.1, "predicción perfecta", rotation=45, ha="right",
                 va="top", fontsize=8.5, color=TEXTO_2, rotation_mode="anchor")
        eje.set_xscale("log")
        eje.set_yscale("log")
        eje.set_xlim(lim)
        eje.set_ylim(lim)
        eje.set_aspect("equal")
        met = r["metricas"]["test"]
        eje.set_title(f"{NOMBRE_MOD[m]}  ·  R² {met['r2']:.2f}  ·  R² log {met['r2_log']:.2f}  ·  "
                      f"RMSE {met['rmse']:.0f}", fontsize=10.5)
        eje.set_xlabel("Puntos de lidar reales + 1")
    ejes[0].set_ylabel("Puntos de lidar predichos + 1")
    titulo(fig, "Puntos de lidar: real vs predicho (conjunto de prueba)",
           f"{len(y):,} objetos de las escenas de prueba; ejes logarítmicos".replace(",", " "))
    fig.savefig(destino / "regresion_real_vs_predicho.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- curvas
def curvas(rm: dict, rc: dict, destino: Path):
    fig, ejes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    hm, hc = rm["historial"], rc["historial"]
    em, ec = [h["epoca"] for h in hm], [h["epoca"] for h in hc]

    def linea(eje, x, y, color, etiqueta=None):
        eje.plot(x, y, color=color, lw=2, marker="o", ms=4 if len(x) <= 15 else 0, label=etiqueta)
        if etiqueta:
            eje.annotate(etiqueta, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                         va="center", fontsize=9, color=TEXTO)

    linea(ejes[0, 0], em, [h["perdida"] for h in hm], SERIE["val"])
    ejes[0, 0].set_title("MLP: pérdida de entrenamiento (MSE, objetivo estandarizado)")
    linea(ejes[0, 1], em, [h["rmse_val"] for h in hm], SERIE["val"])
    ejes[0, 1].set_title("MLP: RMSE en validación (puntos de lidar)")
    linea(ejes[1, 0], ec, [h["perdida"] for h in hc], SERIE["val"])
    ejes[1, 0].set_title("CNN: pérdida de entrenamiento (entropía cruzada)")
    linea(ejes[1, 1], ec, [h["exactitud_train"] for h in hc], SERIE["val"], "Entrenamiento")
    linea(ejes[1, 1], ec, [h["exactitud_val"] for h in hc], SERIE["test"], "Validación")
    ejes[1, 1].set_title("CNN: exactitud")
    ejes[1, 1].set_ylim(0, 1)
    ejes[1, 1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ejes[1, 1].set_xlim(right=ec[-1] + 2.2)
    ejes[1, 1].legend(loc="lower left", ncols=2, fontsize=9, handlelength=1.2)
    for e in ejes.flat:
        e.set_xlabel("Época")
    titulo(fig, "Curvas de entrenamiento",
           f"MLP: job {rm['job_id']}  ·  CNN: job {rc['job_id']}  ·  "
           "la distancia entre entrenamiento y validación en la CNN indica sobreajuste a las escenas vistas")
    fig.savefig(destino / "curvas_entrenamiento.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resultados", type=Path, default=comun.RESULTADOS_POR_DEFECTO)
    p.add_argument("--destino", type=Path, default=comun.RAIZ / "figuras")
    p.add_argument("--lineal")
    p.add_argument("--mlp")
    p.add_argument("--cnn")
    a = p.parse_args()
    a.destino.mkdir(parents=True, exist_ok=True)
    rl = resultado(a.resultados, "lineal", a.lineal)
    rm = resultado(a.resultados, "mlp", a.mlp)
    rc = resultado(a.resultados, "cnn", a.cnn)

    matriz_confusion(rc, a.destino)
    ejemplos_cnn(rc, a.resultados, a.destino)
    metricas_regresion(rl, rm, a.destino)
    real_vs_predicho(rl, rm, a.resultados, a.destino)
    curvas(rm, rc, a.destino)
    for f in sorted(a.destino.glob("*.png")):
        print(f)


if __name__ == "__main__":
    main()
