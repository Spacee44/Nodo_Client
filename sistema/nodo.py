"""Agente del nodo worker (corre en cada computadora de los compañeros del equipo).

Se conecta al coordinador por gRPC, se registra y:
  - manda un latido cada 2 s con sus slots libres (health check / heartbeat),
  - pide trabajo solo cuando tiene un slot libre para ese modelo (consumidores competidores
    + bulkhead: --slots "lineal=2,mlp=2,cnn=1"),
  - corre cada pipeline en un subproceso con el plazo del trabajo (timeout),
  - reporta el avance por época, sube el checkpoint de cada época y entrega el resultado,
  - reintenta las llamadas que fallan con backoff exponencial y jitter.

Si el coordinador le dice que un trabajo ya no es suyo (se reasignó o ya lo terminó otro
nodo), mata el subproceso. Si el coordinador se cae, los trabajos siguen corriendo y el
agente reintenta hasta que vuelve.

Uso:
    python sistema/nodo.py --coordinador 192.168.1.164:50051 --nodo-id laptop-ana
    python sistema/nodo.py --healthcheck        # para el HEALTHCHECK de Docker
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import multiprocessing as mp
import os
import queue
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

# Los pipelines corren en subprocesos: sin esto gRPC imprime avisos de fork en cada trabajo.
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "false")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

AQUI = Path(__file__).resolve().parent
PIPELINES = AQUI.parent / "pipelines"
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(PIPELINES))

log = logging.getLogger("nodo")


# ===================================================================== subproceso del pipeline
def _vigilar_padre(pid_padre: int) -> None:
    """Si el agente muere (kill -9), el subproceso también termina."""
    while True:
        if os.getppid() != pid_padre:
            os._exit(1)
        time.sleep(1)


def correr_pipeline(modelo: str, config: dict, datos: str, salida: str, cola, pid_padre: int) -> None:
    threading.Thread(target=_vigilar_padre, args=(pid_padre,), daemon=True).start()
    sys.path.insert(0, str(PIPELINES))
    try:
        modulo = importlib.import_module(modelo)

        def reporte(epoca, total, perdida, extra):
            cola.put(("avance", int(epoca), int(total), float(perdida), dict(extra)))

        resultado = modulo.ejecutar(config, datos, salida, reporte)
        cola.put(("fin", resultado))
    except ValueError as e:                       # configuración inválida: no tiene caso reintentar
        cola.put(("error", f"configuración inválida: {e}", False))
    except BaseException as e:                    # noqa: BLE001
        cola.put(("error", f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-600:]}", True))


# ===================================================================== agente
class Agente:
    def __init__(self, direccion: str, nodo_id: str, datos: Path, trabajo_dir: Path, slots: dict):
        import grpc
        import entrenamiento_pb2 as pb
        import entrenamiento_pb2_grpc as pb_grpc
        from reintentos import OPCIONES_CANAL

        self.grpc, self.pb = grpc, pb
        self.canal = grpc.insecure_channel(direccion, options=OPCIONES_CANAL)
        self.stub = pb_grpc.NodosStub(self.canal)
        self.direccion = direccion
        self.nodo_id = nodo_id
        self.datos = datos.resolve()
        self.trabajo_dir = trabajo_dir.resolve()
        self.trabajo_dir.mkdir(parents=True, exist_ok=True)
        self.slots = slots
        self.version = json.loads((self.datos / "version.json").read_text())["version"]
        self.intervalo = 2.0
        self.en_curso: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.parar = threading.Event()
        self.ctx = mp.get_context("spawn")

    # ------------------------------------------------------------- utilidades
    def llamar(self, metodo, solicitud, timeout, intentos=5, tope=8.0):
        from reintentos import llamar
        return llamar(metodo, solicitud, timeout=timeout, intentos=intentos, tope=tope)

    def libres(self) -> dict:
        with self.lock:
            ocupados = {m: 0 for m in self.slots}
            for e in self.en_curso.values():
                ocupados[e["modelo"]] += 1
        return {m: self.slots[m] - ocupados[m] for m in self.slots}

    def _marcar_listo(self) -> None:
        (self.trabajo_dir / ".latido").write_text(f"{time.time()} {self.intervalo}")

    # ------------------------------------------------------------- registro y latido
    def registrar(self) -> None:
        espera = 1.0
        while not self.parar.is_set():
            with self.lock:
                en_curso = list(self.en_curso)
            try:
                r = self.stub.Registrar(self.pb.InfoNodo(
                    nodo_id=self.nodo_id, host=socket.gethostname(), slots=self.slots,
                    version_datos=self.version, trabajos_en_curso=en_curso, cpus=os.cpu_count() or 1),
                    timeout=5)
                self.intervalo = r.intervalo_latido_s or 2.0
                self._marcar_listo()
                log.info("registrado en %s como %s · slots %s · datos %s",
                         self.direccion, self.nodo_id, self.slots, self.version)
                return
            except self.grpc.RpcError as e:
                if e.code() == self.grpc.StatusCode.FAILED_PRECONDITION:
                    log.error("el coordinador rechazó el nodo: %s", e.details())
                    os._exit(3)
                log.warning("no se pudo registrar (%s); reintento en %.0f s", e.code().name, espera)
                self.parar.wait(espera)
                espera = min(espera * 2, 15)

    def hilo_latido(self) -> None:
        while not self.parar.wait(self.intervalo):
            with self.lock:
                en_curso = list(self.en_curso)
            try:
                r = self.stub.Latido(self.pb.LatidoNodo(nodo_id=self.nodo_id, slots_libres=self.libres(),
                                                        trabajos_en_curso=en_curso), timeout=3)
            except self.grpc.RpcError as e:
                log.warning("latido sin respuesta (%s)", e.code().name)
                continue
            self._marcar_listo()
            if r.reregistrar:
                log.info("el coordinador pide volver a registrarse")
                self.registrar()
            for job_id in r.cancelar:
                self.cancelar(job_id, "el coordinador lo reasignó")

    def cancelar(self, job_id: str, motivo: str) -> None:
        with self.lock:
            e = self.en_curso.get(job_id)
        if e and not e["cancelado"].is_set():
            log.info("cancelando %s: %s", job_id, motivo)
            e["cancelado"].set()

    # ------------------------------------------------------------- pedir trabajo
    def bucle(self) -> None:
        while not self.parar.is_set():
            libres = [m for m, n in self.libres().items() if n > 0]
            if not libres:
                self.parar.wait(0.5)
                continue
            try:
                a = self.llamar(self.stub.PedirTrabajo,
                                self.pb.PeticionTrabajo(nodo_id=self.nodo_id, modelos=libres), timeout=5, intentos=3)
            except self.grpc.RpcError as e:
                log.warning("PedirTrabajo falló (%s)", e.code().name)
                self.parar.wait(2)
                continue
            if not a.hay_trabajo:
                self.parar.wait(1.0)
                continue
            info = {"modelo": a.modelo, "cancelado": threading.Event()}
            with self.lock:
                self.en_curso[a.job_id] = info
            threading.Thread(target=self.ejecutar, args=(a, info), daemon=True).start()

    # ------------------------------------------------------------- ejecutar un trabajo
    def ejecutar(self, a, info) -> None:
        job_id = a.job_id
        try:
            self._ejecutar(a, info)
        except Exception:                                  # noqa: BLE001
            log.exception("error inesperado ejecutando %s", job_id)
        finally:
            with self.lock:
                self.en_curso.pop(job_id, None)

    def _subir_checkpoint(self, a, epoca: int, enviado: dict) -> bool:
        ruta = self.trabajo_dir / a.job_id / "checkpoint.pt"
        if not ruta.exists() or ruta.stat().st_mtime_ns == enviado.get("mtime"):
            return True
        datos = ruta.read_bytes()
        try:
            r = self.llamar(self.stub.SubirCheckpoint, self.pb.Checkpoint(
                job_id=a.job_id, nodo_id=self.nodo_id, intento=a.intento, epoca=epoca, datos=datos),
                timeout=30, intentos=3)
        except self.grpc.RpcError:
            return True                                    # no es fatal: se intenta en la siguiente época
        enviado["mtime"] = ruta.stat().st_mtime_ns
        return not r.cancelar

    def _ejecutar(self, a, info) -> None:
        job_id = a.job_id
        config = json.loads(a.config_json)
        carpeta = self.trabajo_dir / job_id
        carpeta.mkdir(parents=True, exist_ok=True)
        if a.checkpoint:                                   # reanudar lo que otro nodo dejó a medias
            tmp = carpeta / "checkpoint.pt.tmp"
            tmp.write_bytes(a.checkpoint)
            os.replace(tmp, carpeta / "checkpoint.pt")
        log.info("▶ %s %s (intento %d, plazo %.0f s%s)", a.modelo, job_id, a.intento, a.plazo_s,
                 ", desde checkpoint" if a.checkpoint else "")

        cola = self.ctx.Queue()
        proc = self.ctx.Process(target=correr_pipeline, daemon=True,
                                args=(a.modelo, config, str(self.datos), str(self.trabajo_dir), cola, os.getpid()))
        inicio = time.time()
        proc.start()
        enviado: dict = {}
        fin = None
        try:
            while True:
                if info["cancelado"].is_set():
                    return                                 # otro nodo se quedó con el trabajo
                if time.time() - inicio > a.plazo_s:
                    self._reportar_error(a, f"plazo de {a.plazo_s:.0f} s vencido en {self.nodo_id}", True)
                    return
                try:
                    msg = cola.get(timeout=0.5)
                except queue.Empty:
                    if not proc.is_alive():
                        self._reportar_error(a, f"el subproceso terminó con código {proc.exitcode}", True)
                        return
                    continue
                if msg[0] == "avance":
                    _, epoca, total, perdida, extra = msg
                    try:
                        r = self.llamar(self.stub.ReportarAvance, self.pb.Avance(
                            job_id=job_id, nodo_id=self.nodo_id, intento=a.intento, epoca=epoca, epocas=total,
                            perdida=perdida, extra_json=json.dumps(extra)), timeout=3, intentos=2)
                        if r.cancelar:
                            self.cancelar(job_id, "ya no es de este nodo")
                            continue
                    except self.grpc.RpcError:
                        pass                               # el avance no es crítico
                    if a.modelo != "lineal" and not self._subir_checkpoint(a, epoca, enviado):
                        self.cancelar(job_id, "ya no es de este nodo")
                elif msg[0] == "error":
                    self._reportar_error(a, msg[1], msg[2])
                    return
                elif msg[0] == "fin":
                    fin = msg[1]
                    break
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(5)

        if fin["job_id"] != job_id:
            self._reportar_error(a, f"el nodo calculó job_id {fin['job_id']} y el coordinador {job_id}: "
                                    "datos o código distintos", False)
            return
        ruta_modelo = self.trabajo_dir / fin["archivo_modelo"]
        try:
            r = self.llamar(self.stub.ReportarResultado, self.pb.ResultadoNodo(
                job_id=job_id, nodo_id=self.nodo_id, intento=a.intento, exito=True,
                resultado_json=json.dumps(fin, ensure_ascii=False), modelo=ruta_modelo.read_bytes(),
                nombre_modelo=ruta_modelo.name), timeout=60, intentos=8, tope=15)
            log.info("✔ %s %s en %.1f s · %s", a.modelo, job_id, fin["tiempo_entrenamiento_s"], r.mensaje)
        except self.grpc.RpcError as e:
            log.error("no se pudo entregar el resultado de %s (%s); queda en %s",
                      job_id, e.code().name, carpeta)

    def _reportar_error(self, a, error: str, reintentable: bool) -> None:
        log.warning("✘ %s %s: %s", a.modelo, a.job_id, error[:300])
        try:
            self.llamar(self.stub.ReportarResultado, self.pb.ResultadoNodo(
                job_id=a.job_id, nodo_id=self.nodo_id, intento=a.intento, exito=False, error=error[:2000],
                reintentable=reintentable), timeout=10, intentos=5)
        except self.grpc.RpcError:
            pass                                           # el plazo del coordinador lo cubrirá

    # ------------------------------------------------------------- arranque
    def correr(self) -> None:
        self.registrar()
        threading.Thread(target=self.hilo_latido, daemon=True).start()
        self.bucle()


# ===================================================================== main
def slots_por_defecto() -> str:
    cpus = os.cpu_count() or 2
    return f"lineal=2,mlp={max(1, cpus // 4)},cnn={max(1, cpus // 4)}"


def leer_slots(texto: str) -> dict:
    slots = {}
    for par in texto.split(","):
        modelo, n = par.split("=")
        modelo = modelo.strip()
        if modelo not in ("lineal", "mlp", "cnn"):
            raise SystemExit(f"modelo desconocido en --slots: {modelo}")
        slots[modelo] = int(n)
    return slots


def healthcheck(trabajo_dir: Path) -> int:
    """0 si el agente está registrado y su último latido respondido es reciente."""
    try:
        marca, intervalo = (trabajo_dir / ".latido").read_text().split()
        return 0 if time.time() - float(marca) < 3 * float(intervalo) + 1 else 1
    except (OSError, ValueError):
        return 1


def main():
    e = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinador", default=e("COORDINADOR", "localhost:50051"), help="host:puerto")
    p.add_argument("--nodo-id", default=e("NODO_ID", socket.gethostname()))
    p.add_argument("--datos", type=Path, default=Path(e("DATOS_DIR", AQUI.parent / "datos")))
    p.add_argument("--trabajo-dir", type=Path, default=Path(e("TRABAJO_DIR", AQUI.parent / "trabajo_nodo")),
                   help="carpeta local de trabajo (checkpoints y resultados del nodo)")
    p.add_argument("--slots", default=e("SLOTS", slots_por_defecto()), help='p. ej. "lineal=2,mlp=2,cnn=1"')
    p.add_argument("--limpiar", action="store_true", default=e("LIMPIAR", "") == "1",
                   help="borrar la carpeta de trabajo al iniciar (antes de cada medición)")
    p.add_argument("--healthcheck", action="store_true")
    a = p.parse_args()

    if a.healthcheck:
        sys.exit(healthcheck(a.trabajo_dir))
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)-7s [{a.nodo_id}] %(message)s",
                        datefmt="%H:%M:%S")
    if a.limpiar and a.trabajo_dir.exists():
        shutil.rmtree(a.trabajo_dir)
    agente = Agente(a.coordinador, a.nodo_id, a.datos, a.trabajo_dir, leer_slots(a.slots))

    def detener(*_):
        log.info("deteniendo el nodo")
        agente.parar.set()
    signal.signal(signal.SIGTERM, detener)
    signal.signal(signal.SIGINT, detener)
    agente.correr()


if __name__ == "__main__":
    main()
