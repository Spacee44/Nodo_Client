"""Preparación de datos (se corre UNA sola vez, antes de medir).

Lee nuScenes con nuscenes-devkit y genera en `datos/`:

- objetos.csv           una fila por objeto anotado: categoría, tamaño (ancho, largo, alto),
                        distancia al vehículo, visibilidad, puntos de lidar y radar, velocidad.
- recortes.npy          (N, 64, 64, 3) uint8: recorte de cada objeto en la cámara donde se
                        ve más grande, cuadrado y reducido a 64x64.
- recortes_etiquetas.csv  una fila por recorte (misma posición que en recortes.npy) con su
                        categoría agrupada (vehiculo, peaton, otros) y su partición.
- particion.json        escenas de train / val / test (partición por escena, no al azar).
- version.json          hash de los archivos: entra en el job_id de cada trabajo.

Uso:
    python pipelines/preparar_datos.py --dataroot Datasets/nuscenes --version v1.0-mini
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import CLASES_CNN, RAIZ, confirmar, escribir_json_atomico, ruta_temporal  # noqa: E402

# Partición fija por escena (v1.0-mini). Se repartieron a mano para que val y test tengan
# escenas de Boston y de Singapur, de día y de noche:
#   train 6 escenas (~63 % de los objetos), val 2 (~16 %), test 2 (~21 %).
PARTICION_MINI = {
    "train": ["scene-0061", "scene-0655", "scene-0757", "scene-0796", "scene-0916", "scene-1100"],
    "val":   ["scene-0553", "scene-1077"],
    "test":  ["scene-0103", "scene-1094"],
}

CAMARAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def agrupar_categoria(categoria: str) -> str:
    if categoria.startswith("vehicle."):
        return "vehiculo"
    if categoria.startswith("human.pedestrian."):
        return "peaton"
    return "otros"          # barreras, conos, objetos empujables, escombros, racks, animales


def tabla_de_objetos(nusc, escena_a_particion: dict) -> pd.DataFrame:
    filas = []
    for muestra in nusc.sample:
        escena = nusc.get("scene", muestra["scene_token"])["name"]
        lidar = nusc.get("sample_data", muestra["data"]["LIDAR_TOP"])
        ego = np.array(nusc.get("ego_pose", lidar["ego_pose_token"])["translation"])
        for token in muestra["anns"]:
            a = nusc.get("sample_annotation", token)
            centro = np.array(a["translation"])
            vx, vy, _ = nusc.box_velocity(token)          # NaN si no se puede estimar
            ancho, largo, alto = a["size"]                 # nuScenes guarda [w, l, h]
            filas.append({
                "token": token,
                "escena": escena,
                "particion": escena_a_particion[escena],
                "muestra": muestra["token"],
                "instancia": a["instance_token"],
                "timestamp": muestra["timestamp"],
                "categoria": a["category_name"],
                "categoria_agrupada": agrupar_categoria(a["category_name"]),
                "ancho": ancho, "largo": largo, "alto": alto,
                "distancia": float(np.hypot(*(centro[:2] - ego[:2]))),
                "visibilidad": int(a["visibility_token"]),   # 1: 0-40 %, ..., 4: 80-100 %
                "num_lidar_pts": a["num_lidar_pts"],
                "num_radar_pts": a["num_radar_pts"],
                "vx": vx, "vy": vy,
                "velocidad": float(np.hypot(vx, vy)),
            })
    df = pd.DataFrame(filas)
    return df.sort_values(["escena", "timestamp", "token"]).reset_index(drop=True)


def mejores_cajas_2d(nusc, min_lado: int) -> dict:
    """Para cada anotación, la cámara donde su caja proyectada se ve más grande."""
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points

    mejor = {}
    for muestra in nusc.sample:
        for camara in CAMARAS:
            sd = nusc.get("sample_data", muestra["data"][camara])
            ruta, cajas, K = nusc.get_sample_data(sd["token"], box_vis_level=BoxVisibility.ANY)
            W, H = sd["width"], sd["height"]
            for caja in cajas:
                esquinas = caja.corners()
                if (esquinas[2] <= 0.1).any():           # parte de la caja está detrás de la cámara
                    continue
                pts = view_points(esquinas, K, normalize=True)[:2]
                x0, y0 = max(pts[0].min(), 0), max(pts[1].min(), 0)
                x1, y1 = min(pts[0].max(), W), min(pts[1].max(), H)
                if x1 - x0 < min_lado or y1 - y0 < min_lado:
                    continue
                area = (x1 - x0) * (y1 - y0)
                if area > mejor.get(caja.token, (0,))[0]:
                    mejor[caja.token] = (area, ruta, camara, (x0, y0, x1, y1))
    return mejor


def recortar(mejor: dict, objetos: pd.DataFrame, tam: int):
    """Recorte cuadrado centrado en la caja (relleno negro si sale de la imagen)."""
    por_imagen = defaultdict(list)
    for token, (_, ruta, camara, caja) in mejor.items():
        por_imagen[ruta].append((token, camara, caja))

    recortes, info = {}, {}
    for ruta, lista in por_imagen.items():
        with Image.open(ruta) as img:
            img = img.convert("RGB")
            for token, camara, (x0, y0, x1, y1) in lista:
                lado = max(x1 - x0, y1 - y0) * 1.1
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                caja = tuple(int(round(v)) for v in (cx - lado / 2, cy - lado / 2,
                                                     cx + lado / 2, cy + lado / 2))
                r = img.crop(caja).resize((tam, tam), Image.Resampling.LANCZOS)
                recortes[token] = np.asarray(r, dtype=np.uint8)
                info[token] = {"camara": camara, "ancho_px": round(x1 - x0, 1),
                               "alto_px": round(y1 - y0, 1)}

    # mismo orden que objetos.csv (escena, timestamp, token)
    orden = [t for t in objetos["token"] if t in recortes]
    arreglo = np.stack([recortes[t] for t in orden])
    o = objetos.set_index("token").loc[orden]
    etiquetas = pd.DataFrame({
        "indice": np.arange(len(orden)),
        "token": orden,
        "escena": o["escena"].values,
        "particion": o["particion"].values,
        "categoria": o["categoria"].values,
        "clase_nombre": o["categoria_agrupada"].values,
        "clase": [CLASES_CNN.index(c) for c in o["categoria_agrupada"]],
        "visibilidad": o["visibilidad"].values,
        "camara": [info[t]["camara"] for t in orden],
        "ancho_px": [info[t]["ancho_px"] for t in orden],
        "alto_px": [info[t]["alto_px"] for t in orden],
    })
    return arreglo, etiquetas


def hash_archivos(rutas) -> str:
    h = hashlib.sha256()
    for ruta in rutas:
        with open(ruta, "rb") as f:
            for bloque in iter(lambda: f.read(1 << 20), b""):
                h.update(bloque)
    return h.hexdigest()[:12]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataroot", type=Path, default=RAIZ / "Datasets" / "nuscenes")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--salida", type=Path, default=RAIZ / "datos")
    p.add_argument("--tam", type=int, default=64, help="lado del recorte en píxeles")
    p.add_argument("--min-lado", type=int, default=16,
                   help="lado mínimo (px) de la caja visible para guardar el recorte")
    a = p.parse_args()

    from nuscenes.nuscenes import NuScenes
    t0 = time.time()
    nusc = NuScenes(version=a.version, dataroot=str(a.dataroot), verbose=False)
    escenas = {s["name"] for s in nusc.scene}
    particion = PARTICION_MINI
    if escenas != {e for lista in particion.values() for e in lista}:
        sys.exit(f"la partición fija no corresponde a las escenas de {a.version}: {sorted(escenas)}")
    escena_a_particion = {e: p for p, lista in particion.items() for e in lista}
    a.salida.mkdir(parents=True, exist_ok=True)

    print("1/3 tabla de objetos ...", flush=True)
    objetos = tabla_de_objetos(nusc, escena_a_particion)
    ruta_obj = a.salida / "objetos.csv"
    tmp = ruta_temporal(ruta_obj)
    objetos.to_csv(tmp, index=False)
    confirmar(tmp, ruta_obj)

    print("2/3 proyección de cajas a las cámaras ...", flush=True)
    mejor = mejores_cajas_2d(nusc, a.min_lado)

    print("3/3 recortes ...", flush=True)
    arreglo, etiquetas = recortar(mejor, objetos, a.tam)
    ruta_rec = a.salida / "recortes.npy"
    tmp = ruta_temporal(ruta_rec)
    with open(tmp, "wb") as f:
        np.save(f, arreglo)
    confirmar(tmp, ruta_rec)
    ruta_etq = a.salida / "recortes_etiquetas.csv"
    tmp = ruta_temporal(ruta_etq)
    etiquetas.to_csv(tmp, index=False)
    confirmar(tmp, ruta_etq)

    ruta_part = a.salida / "particion.json"
    escribir_json_atomico(ruta_part, {"version_nuscenes": a.version, **particion,
                                      "clases_cnn": CLASES_CNN})
    version = f"{a.version}-{hash_archivos([ruta_obj, ruta_rec, ruta_etq, ruta_part])}"
    escribir_json_atomico(a.salida / "version.json", {
        "version": version,
        "nuscenes": a.version,
        "tam_recorte": a.tam,
        "min_lado_px": a.min_lado,
        "objetos": len(objetos),
        "recortes": len(etiquetas),
    })

    print(f"\nlisto en {time.time() - t0:.0f} s  ->  {a.salida}   (versión {version})")
    print(f"objetos.csv: {len(objetos)} filas")
    print(objetos.groupby("particion").size().to_string())
    print(f"recortes.npy: {arreglo.shape}")
    print(pd.crosstab(etiquetas["particion"], etiquetas["clase_nombre"]).to_string())


if __name__ == "__main__":
    main()
