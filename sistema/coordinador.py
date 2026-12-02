"""Coordinador del servidor distribuido de pipelines de entrenamiento.

Corre en UNA computadora (la del usuario) y atiende por gRPC (puerto 50051):
  - a los clientes (EnviarTrabajo, ConsultarEstado, ObtenerResultado, SuscribirEventos), y
  - a los nodos worker (Registrar, Latido, PedirTrabajo, ReportarAvance, SubirCheckpoint,
    ReportarResultado).

Patrones (ver el diagrama de arquitectura):
  P1 Coordinador con cola de trabajos  cola en SQLite con estados PENDIENTE, CORRIENDO,
                                       TERMINADO y FALLIDO; asigna y reasigna.
  P2 Health check y heartbeat          N latidos perdidos seguidos -> nodo CAIDO y sus
                                       trabajos vuelven a la cola; nodo no registrado no
                                       recibe trabajo.
  P3 Timeout                           plazo por trabajo según el modelo; si vence, se reasigna.
  P4 Retry con backoff                 lo aplican nodos y cliente (sistema/reintentos.py); aquí
                                       un trabajo que falla se reintenta hasta --max-intentos.
  P5 Idempotencia                      job_id determinista, envío repetido sin re-ejecutar,
                                       un solo resultado por job_id, escritura atómica.
  R1 Bulkhead                          los nodos declaran slots por modelo; el stream de eventos
                                       tiene un límite de suscriptores y colas acotadas.
  R2 Circuit breaker                   por nodo: CERRADO -> ABIERTO tras fallos seguidos ->
                                       SEMIABIERTO (un trabajo de prueba) -> CERRADO.
  R3 Consumidores competidores         los nodos piden trabajo cuando tienen un slot libre.

Recuperación: el estado vive en SQLite (modo WAL) dentro de --estado. Si el coordinador se
cae y se reinicia, recarga la cola; los trabajos que estaban corriendo esperan a que su nodo
se vuelva a registrar y, si no lo hace, se reasignan.

Uso:
    python sistema/coordinador.py --datos datos --estado estado_coordinador
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import queue
import signal
import sqlite3
import sys
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path

import grpc

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "pipelines"))
import catalogo  # noqa: E402
import entrenamiento_pb2 as pb  # noqa: E402
import entrenamiento_pb2_grpc as pb_grpc  # noqa: E402
from reintentos import OPCIONES_CANAL  # noqa: E402

log = logging.getLogger("coordinador")

PENDIENTE, CORRIENDO, TERMINADO, FALLIDO = "PENDIENTE", "CORRIENDO", "TERMINADO", "FALLIDO"
VIVO, CAIDO = "VIVO", "CAIDO"
CERRADO, ABIERTO, SEMIABIERTO = "CERRADO", "ABIERTO", "SEMIABIERTO"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS trabajos (
    job_id TEXT PRIMARY KEY,
    modelo TEXT NOT NULL,
    config_json TEXT NOT NULL,
    estado TEXT NOT NULL,
    prioridad INTEGER NOT NULL,
    orden INTEGER NOT NULL,
    nodo TEXT,
    intento INTEGER NOT NULL DEFAULT 0,
    fallos INTEGER NOT NULL DEFAULT 0,
    reasignaciones INTEGER NOT NULL DEFAULT 0,
    lease_expira REAL,
    epoca INTEGER NOT NULL DEFAULT 0,
    epocas INTEGER NOT NULL DEFAULT 0,
    perdida REAL,
    error TEXT,
    creado REAL NOT NULL,
    actualizado REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS trabajos_cola ON trabajos (estado, prioridad DESC, orden);
CREATE TABLE IF NOT EXISTS grupos (
    grupo_id TEXT PRIMARY KEY,
    modelo TEXT NOT NULL,
    job_ids_json TEXT NOT NULL,
    creado REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS resultados (
    job_id TEXT PRIMARY KEY,
    resultado_json TEXT NOT NULL,
    archivo_modelo TEXT NOT NULL,
    nodo TEXT NOT NULL,
    recibido REAL NOT NULL
);
"""


# ===================================================================== eventos
class Broker:
    """Publica eventos a los suscriptores del stream (dashboard, cliente `eventos`).

    Bulkhead: cada suscriptor tiene una cola acotada; si un suscriptor es lento se le
    descartan eventos en lugar de frenar al coordinador.
    """

    def __init__(self, capacidad: int = 2000):
        self.capacidad = capacidad
        self.suscriptores: list[tuple[queue.Queue, bool]] = []
        self.lock = threading.Lock()

    def suscribir(self, incluir_avance: bool) -> queue.Queue:
        q = queue.Queue(maxsize=self.capacidad)
        with self.lock:
            self.suscriptores.append((q, incluir_avance))
        return q

    def desuscribir(self, q: queue.Queue) -> None:
        with self.lock:
            self.suscriptores = [(s, a) for s, a in self.suscriptores if s is not q]

    def publicar(self, tipo: str, job_id: str = "", nodo_id: str = "", **datos) -> None:
        ev = pb.Evento(tiempo=time.time(), tipo=tipo, job_id=job_id, nodo_id=nodo_id,
                       datos_json=json.dumps(datos, ensure_ascii=False))
        if tipo != "avance":
            detalle = " ".join(f"{k}={v}" for k, v in datos.items() if k not in ("metricas",))
            log.info("%-20s %s %s %s", tipo, job_id, nodo_id, detalle)
        with self.lock:
            for q, incluir_avance in self.suscriptores:
                if tipo == "avance" and not incluir_avance:
                    continue
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass


# ===================================================================== nodos
@dataclass
class Nodo:
    nodo_id: str
    host: str = ""
    cpus: int = 0
    slots: dict = field(default_factory=dict)
    slots_libres: dict = field(default_factory=dict)
    estado: str = VIVO
    ultimo_latido: float = field(default_factory=time.time)
    registrado: bool = True
    # circuit breaker
    circuito: str = CERRADO
    fallos_seguidos: int = 0
    abierto_hasta: float = 0.0
    prueba_en_curso: bool = False


# ===================================================================== coordinador
class Coordinador:
    def __init__(self, dir_estado: Path, version_datos: str, intervalo_latido: float = 2.0,
                 latidos_perdidos: int = 3, max_intentos: int = 3, plazos: dict | None = None,
                 cb_umbral: int = 3, cb_enfriamiento: float = 30.0, broker: Broker | None = None):
        self.dir_estado = Path(dir_estado)
        self.dir_artefactos = self.dir_estado / "artefactos"
        self.dir_artefactos.mkdir(parents=True, exist_ok=True)
        self.version_datos = version_datos
        self.intervalo_latido = intervalo_latido
        self.latidos_perdidos = latidos_perdidos
        self.max_intentos = max_intentos
        self.plazos = {**catalogo.PLAZOS_S, **(plazos or {})}
        self.cb_umbral = cb_umbral
        self.cb_enfriamiento = cb_enfriamiento
        self.eventos = broker or Broker()
        self.nodos: dict[str, Nodo] = {}
        self.lock = threading.RLock()

        self.db = sqlite3.connect(self.dir_estado / "estado.db", check_same_thread=False,
                                  isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(ESQUEMA)
        self._recuperar()

    # ------------------------------------------------------------- utilidades
    def _trabajo(self, job_id: str):
        return self.db.execute("SELECT * FROM trabajos WHERE job_id = ?", (job_id,)).fetchone()

    def _actualizar(self, job_id: str, **campos) -> None:
        campos["actualizado"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in campos)
        self.db.execute(f"UPDATE trabajos SET {sets} WHERE job_id = ?", (*campos.values(), job_id))

    def _escribir_atomico(self, ruta: Path, datos: bytes) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(ruta.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(datos)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ruta)

    def _recuperar(self) -> None:
        """Al arrancar: recarga la cola. Los trabajos CORRIENDO esperan a que su nodo
        reaparezca; si no manda latidos a tiempo, el monitor los reasigna."""
        conteo = dict(self.db.execute("SELECT estado, COUNT(*) FROM trabajos GROUP BY estado").fetchall())
        ahora = time.time()
        for (nodo_id,) in self.db.execute(
                "SELECT DISTINCT nodo FROM trabajos WHERE estado = ? AND nodo IS NOT NULL", (CORRIENDO,)):
            self.nodos[nodo_id] = Nodo(nodo_id=nodo_id, registrado=False, ultimo_latido=ahora)
        if conteo:
            log.info("estado recuperado de disco: %s", conteo)

    # ------------------------------------------------------------- circuit breaker
    def _cb_exito(self, nodo_id: str) -> None:
        n = self.nodos.get(nodo_id)
        if not n:
            return
        if n.circuito != CERRADO:
            self.eventos.publicar("circuito_cerrado", nodo_id=nodo_id)
        n.circuito, n.fallos_seguidos, n.prueba_en_curso = CERRADO, 0, False

    def _cb_fallo(self, nodo_id: str | None) -> None:
        n = self.nodos.get(nodo_id or "")
        if not n:
            return
        n.fallos_seguidos += 1
        n.prueba_en_curso = False
        if n.circuito == SEMIABIERTO or n.fallos_seguidos >= self.cb_umbral:
            n.circuito = ABIERTO
            n.abierto_hasta = time.time() + self.cb_enfriamiento
            self.eventos.publicar("circuito_abierto", nodo_id=nodo_id, fallos_seguidos=n.fallos_seguidos,
                                  reintento_en_s=self.cb_enfriamiento)

    def _cb_permite(self, n: Nodo) -> bool:
        if n.circuito == CERRADO:
            return True
        if n.circuito == ABIERTO and time.time() >= n.abierto_hasta:
            n.circuito = SEMIABIERTO
            self.eventos.publicar("circuito_semiabierto", nodo_id=n.nodo_id)
        if n.circuito == SEMIABIERTO and not n.prueba_en_curso:
            return True
        return False

    # ------------------------------------------------------------- cola
    def _reencolar(self, t, motivo: str, contar_fallo: bool) -> None:
        fallos = t["fallos"] + (1 if contar_fallo else 0)
        if contar_fallo and fallos >= self.max_intentos:
            self._actualizar(t["job_id"], estado=FALLIDO, fallos=fallos, nodo=None, lease_expira=None,
                             error=f"{motivo} (agotó {self.max_intentos} intentos)")
            self.eventos.publicar("trabajo_fallido", t["job_id"], t["nodo"] or "", motivo=motivo,
                                  intentos=fallos)
            return
        self._actualizar(t["job_id"], estado=PENDIENTE, fallos=fallos, nodo=None, lease_expira=None,
                         reasignaciones=t["reasignaciones"] + 1, error=motivo)
        self.eventos.publicar("trabajo_reasignado", t["job_id"], t["nodo"] or "", motivo=motivo,
                              desde_epoca=t["epoca"])

    # ============================================================= API de clientes
    def enviar(self, modelo: str, config: dict, grid: dict | None):
        configs = catalogo.expandir_grid(modelo, config, grid)       # ValueError -> INVALID_ARGUMENT
        ahora = time.time()
        creados = []
        with self.lock:
            orden = self.db.execute("SELECT COALESCE(MAX(orden), 0) FROM trabajos").fetchone()[0]
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for cfg in configs:
                    job_id = catalogo.calcular_job_id(modelo, cfg, self.version_datos)
                    t = self._trabajo(job_id)
                    if t is None:
                        orden += 1
                        self.db.execute(
                            "INSERT INTO trabajos (job_id, modelo, config_json, estado, prioridad, orden, "
                            "creado, actualizado) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (job_id, modelo, json.dumps(cfg, sort_keys=True), PENDIENTE,
                             catalogo.prioridad(modelo, cfg), orden, ahora, ahora))
                        creados.append((job_id, PENDIENTE, True, cfg))
                    elif t["estado"] == FALLIDO:                # volver a enviar un fallido lo reintenta
                        self._actualizar(job_id, estado=PENDIENTE, fallos=0, error=None)
                        creados.append((job_id, PENDIENTE, False, cfg))
                    else:                                       # envío repetido: no se re-ejecuta
                        creados.append((job_id, t["estado"], False, cfg))
                ids = sorted(c[0] for c in creados)
                grupo_id = hashlib.sha256((modelo + ",".join(ids)).encode()).hexdigest()[:12]
                self.db.execute("INSERT OR IGNORE INTO grupos VALUES (?, ?, ?, ?)",
                                (grupo_id, modelo, json.dumps(ids), ahora))
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise
        nuevos = sum(c[2] for c in creados)
        self.eventos.publicar("trabajo_creado", grupo_id=grupo_id, modelo=modelo, trabajos=len(creados),
                              nuevos=nuevos, repetidos=len(creados) - nuevos)
        return grupo_id, creados

    def _trabajos_de(self, job_id: str = "", grupo_id: str = ""):
        if job_id:
            t = self._trabajo(job_id)
            if t is None:
                raise KeyError(f"no existe el trabajo {job_id}")
            return [t], None
        if grupo_id:
            g = self.db.execute("SELECT * FROM grupos WHERE grupo_id = ?", (grupo_id,)).fetchone()
            if g is None:
                raise KeyError(f"no existe el grupo {grupo_id}")
            ids = json.loads(g["job_ids_json"])
            marcas = ",".join("?" * len(ids))
            filas = self.db.execute(f"SELECT * FROM trabajos WHERE job_id IN ({marcas}) ORDER BY orden", ids)
            return filas.fetchall(), g["modelo"]
        return self.db.execute("SELECT * FROM trabajos ORDER BY orden").fetchall(), None

    def _resultado(self, job_id: str) -> dict | None:
        r = self.db.execute("SELECT resultado_json FROM resultados WHERE job_id = ?", (job_id,)).fetchone()
        return json.loads(r[0]) if r else None

    def estado(self, job_id: str = "", grupo_id: str = "") -> dict:
        with self.lock:
            filas, modelo_grupo = self._trabajos_de(job_id, grupo_id)
            trabajos = []
            for t in filas:
                r = self._resultado(t["job_id"]) if t["estado"] == TERMINADO else None
                trabajos.append({**dict(t), "resultado": r})
            ahora = time.time()
            nodos = []
            for n in self.nodos.values():
                corriendo = [x[0] for x in self.db.execute(
                    "SELECT job_id FROM trabajos WHERE estado = ? AND nodo = ?", (CORRIENDO, n.nodo_id))]
                nodos.append({"nodo_id": n.nodo_id, "host": n.host, "estado": n.estado,
                              "circuito": n.circuito, "trabajos": corriendo,
                              "segundos_desde_latido": ahora - n.ultimo_latido,
                              "slots": n.slots, "slots_libres": n.slots_libres})
        conteo = {e: 0 for e in (PENDIENTE, CORRIENDO, TERMINADO, FALLIDO)}
        for t in trabajos:
            conteo[t["estado"]] += 1
        conteo["REASIGNACIONES"] = sum(t["reasignaciones"] for t in trabajos)
        mejor = None
        if modelo_grupo:
            mejor = catalogo.mejor_de(modelo_grupo, [t["resultado"] for t in trabajos])
        return {"trabajos": trabajos, "nodos": nodos, "conteo": conteo, "mejor": mejor}

    def resultado(self, job_id: str, incluir_modelo: bool):
        with self.lock:
            t = self._trabajo(job_id)
            if t is None:
                raise KeyError(f"no existe el trabajo {job_id}")
            fila = self.db.execute("SELECT * FROM resultados WHERE job_id = ?", (job_id,)).fetchone()
        if fila is None:
            return t["estado"], "", b"", ""
        ruta = self.dir_artefactos / fila["archivo_modelo"]
        datos = ruta.read_bytes() if incluir_modelo else b""
        return t["estado"], fila["resultado_json"], datos, ruta.name

    # ============================================================= API de nodos
    def registrar(self, nodo_id: str, host: str, slots: dict, version: str, en_curso: list, cpus: int):
        if version != self.version_datos:
            raise PermissionError(f"el nodo tiene datos {version!r} y el coordinador {self.version_datos!r}: "
                                  "copie la carpeta datos/ del coordinador")
        with self.lock:
            n = self.nodos.get(nodo_id) or Nodo(nodo_id=nodo_id)
            reaparece = n.estado == CAIDO or not n.registrado
            n.host, n.slots, n.slots_libres, n.cpus = host, dict(slots), dict(slots), cpus
            n.estado, n.ultimo_latido, n.registrado = VIVO, time.time(), True
            self.nodos[nodo_id] = n
        self.eventos.publicar("nodo_registrado", nodo_id=nodo_id, host=host, slots=slots,
                              en_curso=len(en_curso), reaparece=reaparece)

    def latido(self, nodo_id: str, slots_libres: dict, en_curso: list[str]):
        with self.lock:
            n = self.nodos.get(nodo_id)
            if n is None or not n.registrado or n.estado == CAIDO:
                return True, []                                  # que se vuelva a registrar
            n.ultimo_latido = time.time()
            n.slots_libres = dict(slots_libres)
            cancelar = []
            for job_id in en_curso:
                t = self._trabajo(job_id)
                if t is None or t["estado"] != CORRIENDO or t["nodo"] != nodo_id:
                    cancelar.append(job_id)
        return False, cancelar

    def pedir(self, nodo_id: str, modelos: list[str]):
        modelos = [m for m in modelos if m in catalogo.DEFAULTS]
        with self.lock:
            n = self.nodos.get(nodo_id)
            if n is None or not n.registrado or n.estado != VIVO or not modelos:
                return None
            if not self._cb_permite(n):
                return None
            marcas = ",".join("?" * len(modelos))
            t = self.db.execute(
                f"SELECT * FROM trabajos WHERE estado = ? AND modelo IN ({marcas}) "
                "ORDER BY prioridad DESC, orden LIMIT 1", (PENDIENTE, *modelos)).fetchone()
            if t is None:
                return None
            if n.circuito == SEMIABIERTO:
                n.prueba_en_curso = True
            plazo = float(self.plazos[t["modelo"]])
            intento = t["intento"] + 1
            self._actualizar(t["job_id"], estado=CORRIENDO, nodo=nodo_id, intento=intento,
                             lease_expira=time.time() + plazo)
            ckpt = self.dir_artefactos / t["job_id"] / "checkpoint.pt"
            datos_ckpt = ckpt.read_bytes() if ckpt.exists() else b""
        self.eventos.publicar("trabajo_asignado", t["job_id"], nodo_id, modelo=t["modelo"], intento=intento,
                              plazo_s=plazo, desde_checkpoint=bool(datos_ckpt), epoca=t["epoca"])
        return {"job_id": t["job_id"], "modelo": t["modelo"], "config_json": t["config_json"],
                "plazo_s": plazo, "intento": intento, "checkpoint": datos_ckpt}

    def _es_dueno(self, t, nodo_id: str, intento: int) -> bool:
        return t is not None and t["estado"] == CORRIENDO and t["nodo"] == nodo_id and t["intento"] == intento

    def avance(self, job_id, nodo_id, intento, epoca, epocas, perdida, extra: dict) -> bool:
        """Devuelve True si el nodo debe cancelar (el trabajo ya no es suyo)."""
        with self.lock:
            t = self._trabajo(job_id)
            if not self._es_dueno(t, nodo_id, intento):
                return True
            self._actualizar(job_id, epoca=epoca, epocas=epocas, perdida=perdida)
        self.eventos.publicar("avance", job_id, nodo_id, epoca=epoca, epocas=epocas, perdida=perdida, **extra)
        return False

    def checkpoint(self, job_id, nodo_id, intento, epoca, datos: bytes) -> bool:
        with self.lock:
            t = self._trabajo(job_id)
            if not self._es_dueno(t, nodo_id, intento):
                return False
            self._escribir_atomico(self.dir_artefactos / job_id / "checkpoint.pt", datos)
        return True

    def reportar(self, job_id, nodo_id, intento, exito, resultado_json, modelo: bytes, nombre_modelo,
                 error, reintentable) -> tuple[bool, str]:
        with self.lock:
            t = self._trabajo(job_id)
            if t is None:
                return False, "trabajo desconocido"
            if not exito:
                if not self._es_dueno(t, nodo_id, intento):
                    return False, "el trabajo ya no es de este nodo"
                self._cb_fallo(nodo_id)
                if reintentable:
                    self._reencolar(t, f"error en {nodo_id}: {error}", contar_fallo=True)
                else:
                    self._actualizar(job_id, estado=FALLIDO, nodo=None, lease_expira=None, error=error)
                    self.eventos.publicar("trabajo_fallido", job_id, nodo_id, motivo=error, reintentable=False)
                return True, "error registrado"

            # éxito: un solo resultado por job_id; el primero que llega gana
            ya = self.db.execute("SELECT nodo FROM resultados WHERE job_id = ?", (job_id,)).fetchone()
            if ya is not None or t["estado"] == TERMINADO:
                self.eventos.publicar("resultado_duplicado", job_id, nodo_id, conservado_de=ya[0] if ya else "")
                return False, "duplicado descartado: ya hay un resultado para este job_id"
            resultado = json.loads(resultado_json)
            if resultado.get("job_id") != job_id:
                return False, f"el resultado es de {resultado.get('job_id')}, no de {job_id}"
            nombre = Path(nombre_modelo).name or "modelo.bin"
            carpeta = self.dir_artefactos / job_id
            self._escribir_atomico(carpeta / nombre, modelo)
            self._escribir_atomico(carpeta / "resultado.json", resultado_json.encode("utf-8"))
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT INTO resultados VALUES (?, ?, ?, ?, ?)",
                            (job_id, resultado_json, f"{job_id}/{nombre}", nodo_id, time.time()))
            self._actualizar(job_id, estado=TERMINADO, nodo=nodo_id, lease_expira=None, error=None)
            self.db.execute("COMMIT")
            self._cb_exito(nodo_id)
            ckpt = carpeta / "checkpoint.pt"
            if ckpt.exists():
                ckpt.unlink()
        resumen = {p: {k: v for k, v in m.items() if isinstance(v, (int, float))}
                   for p, m in resultado["metricas"].items() if p in ("val", "test")}
        self.eventos.publicar("trabajo_terminado", job_id, nodo_id, modelo=t["modelo"],
                              tiempo_s=resultado.get("tiempo_entrenamiento_s"), metricas=resumen,
                              nodo_asignado=t["nodo"] or "")
        return True, "resultado guardado"

    # ============================================================= monitor
    def revisar(self) -> None:
        """Health check y timeouts. Lo llama un hilo cada segundo."""
        ahora = time.time()
        limite = self.intervalo_latido * self.latidos_perdidos
        with self.lock:
            for n in self.nodos.values():
                if n.estado == VIVO and ahora - n.ultimo_latido > limite:
                    n.estado = CAIDO
                    self.eventos.publicar("nodo_caido", nodo_id=n.nodo_id,
                                          sin_latido_s=round(ahora - n.ultimo_latido, 1))
                    self._cb_fallo(n.nodo_id)
                    for t in self.db.execute("SELECT * FROM trabajos WHERE estado = ? AND nodo = ?",
                                             (CORRIENDO, n.nodo_id)).fetchall():
                        self._reencolar(t, f"nodo {n.nodo_id} caído", contar_fallo=False)
            for t in self.db.execute("SELECT * FROM trabajos WHERE estado = ? AND lease_expira < ?",
                                     (CORRIENDO, ahora)).fetchall():
                self._cb_fallo(t["nodo"])
                self._reencolar(t, f"plazo vencido en {t['nodo']} ({self.plazos[t['modelo']]:.0f} s)",
                                contar_fallo=True)


# ===================================================================== servicios gRPC
def _pb_trabajo(t: dict) -> pb.EstadoTrabajo:
    r = t.get("resultado") or {}
    return pb.EstadoTrabajo(
        job_id=t["job_id"], modelo=t["modelo"], config_json=t["config_json"], estado=t["estado"],
        nodo=t["nodo"] or "", intento=t["intento"], reasignaciones=t["reasignaciones"], epoca=t["epoca"],
        epocas=t["epocas"], perdida=t["perdida"] or 0.0,
        metricas_json=json.dumps(r.get("metricas", {})) if r else "", error=t["error"] or "",
        tiempo_s=r.get("tiempo_entrenamiento_s", 0.0) if r else 0.0)


def _pb_estado(e: dict) -> pb.Estado:
    mejor = e["mejor"]
    return pb.Estado(
        trabajos=[_pb_trabajo(t) for t in e["trabajos"]],
        nodos=[pb.EstadoNodo(nodo_id=n["nodo_id"], host=n["host"], estado=n["estado"], circuito=n["circuito"],
                             trabajos=n["trabajos"], segundos_desde_latido=n["segundos_desde_latido"],
                             slots=n["slots"], slots_libres=n["slots_libres"]) for n in e["nodos"]],
        conteo=e["conteo"],
        mejor_job_id=mejor["job_id"] if mejor else "",
        mejor_json=json.dumps({"job_id": mejor["job_id"], "config": mejor["config"],
                               "metricas": mejor["metricas"]}, ensure_ascii=False) if mejor else "")


class ServicioClientes(pb_grpc.ClientesServicer):
    def __init__(self, c: Coordinador, max_suscriptores: int):
        self.c = c
        self.cupo = threading.BoundedSemaphore(max_suscriptores)

    def EnviarTrabajo(self, req, ctx):
        try:
            config = json.loads(req.config_json or "{}")
            grid = json.loads(req.grid_json) if req.grid_json else None
            if not isinstance(config, dict):
                raise ValueError("config_json debe ser un objeto JSON")
            grupo_id, creados = self.c.enviar(req.modelo, config, grid)
        except (ValueError, json.JSONDecodeError) as e:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        return pb.RespuestaEnvio(grupo_id=grupo_id, trabajos=[
            pb.TrabajoCreado(job_id=j, estado=s, nuevo=n, config_json=json.dumps(cfg, sort_keys=True))
            for j, s, n, cfg in creados])

    def ConsultarEstado(self, req, ctx):
        try:
            return _pb_estado(self.c.estado(req.job_id, req.grupo_id))
        except KeyError as e:
            ctx.abort(grpc.StatusCode.NOT_FOUND, str(e))

    def ObtenerResultado(self, req, ctx):
        try:
            estado, resultado_json, datos, nombre = self.c.resultado(req.job_id, req.incluir_modelo)
        except KeyError as e:
            ctx.abort(grpc.StatusCode.NOT_FOUND, str(e))
        return pb.Resultado(job_id=req.job_id, estado=estado, resultado_json=resultado_json,
                            modelo=datos, nombre_modelo=nombre)

    def SuscribirEventos(self, req, ctx):
        if not self.cupo.acquire(blocking=False):            # bulkhead del dashboard
            ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "demasiados suscriptores")
        q = self.c.eventos.suscribir(req.incluir_avance)
        try:
            inicial = json.dumps(self.c.estado(), default=str, ensure_ascii=False)
            yield pb.Evento(tiempo=time.time(), tipo="estado_inicial", datos_json=inicial)
            while ctx.is_active():
                try:
                    yield q.get(timeout=1.0)
                except queue.Empty:
                    continue
        finally:
            self.c.eventos.desuscribir(q)
            self.cupo.release()


class ServicioNodos(pb_grpc.NodosServicer):
    def __init__(self, c: Coordinador):
        self.c = c

    def Registrar(self, req, ctx):
        try:
            self.c.registrar(req.nodo_id, req.host, dict(req.slots), req.version_datos,
                             list(req.trabajos_en_curso), req.cpus)
        except PermissionError as e:
            ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
        return pb.RespuestaRegistro(aceptado=True, mensaje="registrado",
                                    intervalo_latido_s=self.c.intervalo_latido)

    def Latido(self, req, ctx):
        reregistrar, cancelar = self.c.latido(req.nodo_id, dict(req.slots_libres), list(req.trabajos_en_curso))
        return pb.RespuestaLatido(reregistrar=reregistrar, cancelar=cancelar)

    def PedirTrabajo(self, req, ctx):
        a = self.c.pedir(req.nodo_id, list(req.modelos))
        if a is None:
            return pb.Asignacion(hay_trabajo=False)
        return pb.Asignacion(hay_trabajo=True, **a)

    def ReportarAvance(self, req, ctx):
        try:
            extra = json.loads(req.extra_json or "{}")
        except json.JSONDecodeError:
            extra = {}
        cancelar = self.c.avance(req.job_id, req.nodo_id, req.intento, req.epoca, req.epocas, req.perdida, extra)
        return pb.Ack(aceptado=not cancelar, cancelar=cancelar)

    def SubirCheckpoint(self, req, ctx):
        ok = self.c.checkpoint(req.job_id, req.nodo_id, req.intento, req.epoca, req.datos)
        return pb.Ack(aceptado=ok, cancelar=not ok)

    def ReportarResultado(self, req, ctx):
        try:
            ok, mensaje = self.c.reportar(req.job_id, req.nodo_id, req.intento, req.exito, req.resultado_json,
                                          req.modelo, req.nombre_modelo, req.error, req.reintentable)
        except (json.JSONDecodeError, KeyError) as e:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, f"resultado mal formado: {e}")
        return pb.Ack(aceptado=ok, mensaje=mensaje)


# ===================================================================== main
def _plazos(texto: str) -> dict:
    if not texto:
        return {}
    pares = (p.split("=") for p in texto.split(","))
    return {k.strip(): float(v) for k, v in pares}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    e = os.environ.get
    p.add_argument("--puerto", type=int, default=int(e("PUERTO", 50051)))
    p.add_argument("--estado", type=Path, default=Path(e("ESTADO_DIR", "estado_coordinador")))
    p.add_argument("--datos", type=Path, default=Path(e("DATOS_DIR", "datos")),
                   help="carpeta datos/ (solo se lee version.json)")
    p.add_argument("--intervalo-latido", type=float, default=float(e("INTERVALO_LATIDO", 2.0)))
    p.add_argument("--latidos-perdidos", type=int, default=int(e("LATIDOS_PERDIDOS", 3)))
    p.add_argument("--max-intentos", type=int, default=int(e("MAX_INTENTOS", 3)))
    p.add_argument("--plazos", default=e("PLAZOS", ""), help='p. ej. "cnn=1800,mlp=600,lineal=120"')
    p.add_argument("--cb-umbral", type=int, default=int(e("CB_UMBRAL", 3)))
    p.add_argument("--cb-enfriamiento", type=float, default=float(e("CB_ENFRIAMIENTO", 30)))
    p.add_argument("--max-suscriptores", type=int, default=int(e("MAX_SUSCRIPTORES", 8)))
    a = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    version = json.loads((a.datos / "version.json").read_text())["version"]
    coord = Coordinador(a.estado, version, a.intervalo_latido, a.latidos_perdidos, a.max_intentos,
                        _plazos(a.plazos), a.cb_umbral, a.cb_enfriamiento)

    servidor = grpc.server(futures.ThreadPoolExecutor(max_workers=32 + a.max_suscriptores),
                           options=OPCIONES_CANAL)
    pb_grpc.add_ClientesServicer_to_server(ServicioClientes(coord, a.max_suscriptores), servidor)
    pb_grpc.add_NodosServicer_to_server(ServicioNodos(coord), servidor)
    servidor.add_insecure_port(f"[::]:{a.puerto}")
    servidor.start()
    log.info("coordinador escuchando en :%d  ·  datos %s  ·  estado en %s", a.puerto, version, a.estado)

    parar = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: parar.set())
    signal.signal(signal.SIGINT, lambda *_: parar.set())
    while not parar.wait(1.0):
        try:
            coord.revisar()
        except Exception:                                      # el monitor no debe morir
            log.exception("error en el monitor")
    log.info("deteniendo el coordinador")
    servidor.stop(grace=2).wait()


if __name__ == "__main__":
    main()
