"""Cliente de línea de comandos del sistema (el "Usuario" del diagrama).

Ejemplos (COORDINADOR=host:puerto o --coordinador; por defecto localhost:50051):

    python sistema/cliente.py enviar --modelo cnn --config '{"epocas": 5}'
    python sistema/cliente.py enviar --modelo lineal --grid '{"alpha": [0.01, 0.1, 1, 10]}'
    python sistema/cliente.py referencia            # los 34 trabajos; mide T_distribuido
    python sistema/cliente.py estado                # todo el sistema
    python sistema/cliente.py estado --grupo <grupo_id>
    python sistema/cliente.py resultado <job_id> --descargar modelos/
    python sistema/cliente.py eventos --avance      # stream en tiempo real
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import grpc

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "pipelines"))
import catalogo  # noqa: E402
import entrenamiento_pb2 as pb  # noqa: E402
import entrenamiento_pb2_grpc as pb_grpc  # noqa: E402
from reintentos import OPCIONES_CANAL, llamar  # noqa: E402

FINALES = ("TERMINADO", "FALLIDO")


def stub(direccion: str) -> pb_grpc.ClientesStub:
    return pb_grpc.ClientesStub(grpc.insecure_channel(direccion, options=OPCIONES_CANAL))


def enviar(s, modelo: str, config: dict, grid: dict | None) -> pb.RespuestaEnvio:
    return llamar(s.EnviarTrabajo, pb.SolicitudTrabajo(
        modelo=modelo, config_json=json.dumps(config), grid_json=json.dumps(grid) if grid else ""),
        timeout=10)


def consultar(s, job_id="", grupo_id="") -> pb.Estado:
    return llamar(s.ConsultarEstado, pb.Consulta(job_id=job_id, grupo_id=grupo_id), timeout=10)


def resumen_metricas(modelo: str, metricas_json: str) -> str:
    if not metricas_json:
        return ""
    m = json.loads(metricas_json)
    if modelo == "cnn":
        return f"val exactitud {m['val']['exactitud']:.3f} · test {m['test']['exactitud']:.3f}"
    return f"val R² {m['val']['r2']:.3f} · test R² {m['test']['r2']:.3f} · test RMSE {m['test']['rmse']:.1f}"


def imprimir_estado(e: pb.Estado, detalle: bool) -> None:
    print("trabajos:", "  ".join(f"{k} {v}" for k, v in e.conteo.items()))
    for n in e.nodos:
        print(f"  nodo {n.nodo_id:<18} {n.estado:<6} circuito {n.circuito:<11} "
              f"latido hace {n.segundos_desde_latido:4.1f} s  libres {dict(n.slots_libres)}  "
              f"corriendo {len(n.trabajos)}")
    if detalle:
        for t in e.trabajos:
            avance = f"época {t.epoca}/{t.epocas}" if t.epocas and t.estado == "CORRIENDO" else ""
            print(f"  {t.job_id} {t.modelo:<6} {t.estado:<10} {t.nodo:<16} reasig {t.reasignaciones} "
                  f"{avance} {resumen_metricas(t.modelo, t.metricas_json)} {t.error[:60]}")
    if e.mejor_json:
        m = json.loads(e.mejor_json)
        print(f"mejor configuración: {m['job_id']}  {json.dumps(m['config'], ensure_ascii=False)}")


def esperar(s, grupos: list[str], cada: float = 2.0) -> list[pb.Estado]:
    ultimo = ""
    while True:
        estados = [consultar(s, grupo_id=g) for g in grupos]
        conteo = {}
        for e in estados:
            for k, v in e.conteo.items():
                conteo[k] = conteo.get(k, 0) + v
        linea = "  ".join(f"{k} {v}" for k, v in conteo.items())
        if linea != ultimo:
            print(f"[{time.strftime('%H:%M:%S')}] {linea}", flush=True)
            ultimo = linea
        if all(t.estado in FINALES for e in estados for t in e.trabajos):
            return estados
        time.sleep(cada)


# ===================================================================== comandos
def cmd_enviar(s, a):
    r = enviar(s, a.modelo, json.loads(a.config), json.loads(a.grid) if a.grid else None)
    print(f"grupo {r.grupo_id}: {len(r.trabajos)} trabajo(s)")
    for t in r.trabajos:
        print(f"  {t.job_id}  {t.estado:<10} {'nuevo' if t.nuevo else 'ya existía'}")
    if a.esperar:
        imprimir_estado(esperar(s, [r.grupo_id])[0], detalle=True)


def cmd_referencia(s, a):
    """Envía el conjunto de referencia (34 trabajos) y mide T_distribuido."""
    t0 = time.time()
    grupos = {}
    for modelo in ("cnn", "mlp", "lineal"):
        ref = catalogo.REFERENCIA[modelo]
        r = enviar(s, modelo, ref["base"], ref["grid"])
        grupos[modelo] = r.grupo_id
        print(f"{modelo:<6} grupo {r.grupo_id}: {len(r.trabajos)} trabajos "
              f"({sum(t.nuevo for t in r.trabajos)} nuevos)")
    estados = dict(zip(grupos, esperar(s, list(grupos.values()))))
    total = time.time() - t0

    print(f"\nT_distribuido = {total:.1f} s")
    reporte = {"t_distribuido_s": total, "inicio": t0, "modelos": {}}
    for modelo, e in estados.items():
        mejor = json.loads(e.mejor_json) if e.mejor_json else None
        nodos = {}
        for t in e.trabajos:
            nodos[t.nodo] = nodos.get(t.nodo, 0) + 1
        print(f"{modelo:<6} {dict(e.conteo)}  por nodo {nodos}")
        if mejor:
            print(f"       mejor {mejor['job_id']} {json.dumps(mejor['config'], ensure_ascii=False)}")
            print(f"       {resumen_metricas(modelo, json.dumps(mejor['metricas']))}")
        reporte["modelos"][modelo] = {
            "grupo_id": grupos[modelo], "conteo": dict(e.conteo), "por_nodo": nodos, "mejor": mejor,
            "trabajos": [{"job_id": t.job_id, "estado": t.estado, "nodo": t.nodo, "tiempo_s": t.tiempo_s,
                          "reasignaciones": t.reasignaciones, "config": json.loads(t.config_json),
                          "metricas": json.loads(t.metricas_json) if t.metricas_json else None}
                         for t in e.trabajos]}
    if a.reporte:
        Path(a.reporte).write_text(json.dumps(reporte, indent=2, ensure_ascii=False))
        print(f"reporte guardado en {a.reporte}")


def cmd_estado(s, a):
    try:
        e = consultar(s, a.job or "", a.grupo or "")
    except grpc.RpcError as err:
        sys.exit(f"{err.code().name}: {err.details()}")
    imprimir_estado(e, detalle=a.detalle or bool(a.job or a.grupo))


def cmd_esperar(s, a):
    for e in esperar(s, a.grupos):
        imprimir_estado(e, detalle=True)


def cmd_resultado(s, a):
    try:
        r = llamar(s.ObtenerResultado, pb.SolicitudResultado(job_id=a.job_id, incluir_modelo=bool(a.descargar)),
                   timeout=60)
    except grpc.RpcError as err:
        sys.exit(f"{err.code().name}: {err.details()}")
    if not r.resultado_json:
        print(f"{a.job_id}: {r.estado} (todavía sin resultado)")
        return
    res = json.loads(r.resultado_json)
    print(json.dumps({k: res[k] for k in ("job_id", "modelo", "config", "metricas", "tiempo_entrenamiento_s",
                                          "nodo")}, indent=2, ensure_ascii=False))
    if a.descargar:
        destino = Path(a.descargar) / a.job_id
        destino.mkdir(parents=True, exist_ok=True)
        (destino / r.nombre_modelo).write_bytes(r.modelo)
        (destino / "resultado.json").write_text(r.resultado_json)
        print(f"modelo guardado en {destino / r.nombre_modelo}")


def cmd_eventos(s, a):
    try:
        for ev in s.SuscribirEventos(pb.SolicitudEventos(incluir_avance=a.avance)):
            hora = time.strftime("%H:%M:%S", time.localtime(ev.tiempo))
            if ev.tipo == "estado_inicial":
                d = json.loads(ev.datos_json)
                print(f"[{hora}] estado inicial: {d['conteo']}  nodos {[n['nodo_id'] for n in d['nodos']]}")
                continue
            print(f"[{hora}] {ev.tipo:<20} {ev.job_id:<16} {ev.nodo_id:<16} {ev.datos_json}", flush=True)
    except KeyboardInterrupt:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinador", default=os.environ.get("COORDINADOR", "localhost:50051"))
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("enviar", help="enviar un trabajo o un grid search")
    q.add_argument("--modelo", required=True)
    q.add_argument("--config", default="{}")
    q.add_argument("--grid", default="")
    q.add_argument("--esperar", action="store_true")
    q.set_defaults(f=cmd_enviar)

    q = sub.add_parser("referencia", help="enviar el conjunto de referencia y medir T_distribuido")
    q.add_argument("--reporte", default="", help="archivo JSON donde guardar la medición")
    q.set_defaults(f=cmd_referencia)

    q = sub.add_parser("estado", help="estado del sistema, de un trabajo o de un grupo")
    q.add_argument("--job")
    q.add_argument("--grupo")
    q.add_argument("--detalle", action="store_true")
    q.set_defaults(f=cmd_estado)

    q = sub.add_parser("esperar", help="esperar a que terminen uno o más grupos")
    q.add_argument("grupos", nargs="+")
    q.set_defaults(f=cmd_esperar)

    q = sub.add_parser("resultado", help="métricas y modelo de un trabajo")
    q.add_argument("job_id")
    q.add_argument("--descargar", default="", help="carpeta donde guardar el modelo")
    q.set_defaults(f=cmd_resultado)

    q = sub.add_parser("eventos", help="ver los eventos en tiempo real")
    q.add_argument("--avance", action="store_true", help="incluir el avance por época")
    q.set_defaults(f=cmd_eventos)

    a = p.parse_args()
    s = stub(a.coordinador)
    try:
        a.f(s, a)
    except grpc.RpcError as err:
        sys.exit(f"{err.code().name}: {err.details()}")


if __name__ == "__main__":
    main()
