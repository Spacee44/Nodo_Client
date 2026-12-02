"""Timeout y retry con backoff exponencial y jitter para las llamadas gRPC.

Cada llamada lleva un deadline (timeout). Si falla por una causa pasajera (coordinador
caído, red lenta), se reintenta esperando cada vez más, con un tope y con jitter
("full jitter": espera aleatoria entre 0 y el tope del intento) para que varios nodos no
reintenten todos al mismo tiempo. Es seguro reintentar porque las operaciones son
idempotentes (job_id determinista, un solo resultado por job_id).
"""
from __future__ import annotations

import logging
import random
import time

import grpc

TRANSITORIOS = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
    grpc.StatusCode.ABORTED,
}

OPCIONES_CANAL = [
    ("grpc.max_send_message_length", 64 * 1024 * 1024),
    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
    ("grpc.keepalive_time_ms", 20_000),
    ("grpc.keepalive_permit_without_calls", 1),
]

log = logging.getLogger("reintentos")


def llamar(metodo, solicitud, *, timeout: float, intentos: int = 5, base: float = 0.5,
           tope: float = 8.0, nombre: str = ""):
    """Llama `metodo(solicitud, timeout=...)` con reintentos para errores transitorios.

    `intentos` es el número máximo de intentos; los errores no transitorios
    (INVALID_ARGUMENT, NOT_FOUND, FAILED_PRECONDITION, ...) se propagan de inmediato.
    """
    for i in range(intentos):
        try:
            return metodo(solicitud, timeout=timeout)
        except grpc.RpcError as e:
            if e.code() not in TRANSITORIOS or i == intentos - 1:
                raise
            espera = random.uniform(0, min(tope, base * 2 ** i))
            log.warning("%s falló (%s), reintento %d/%d en %.1f s",
                        nombre or getattr(metodo, "_method", "llamada"), e.code().name,
                        i + 1, intentos - 1, espera)
            time.sleep(espera)
