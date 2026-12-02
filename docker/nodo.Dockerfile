# Imagen preparada del NODO worker: los tres pipelines con versiones fijas, solo CPU.
# Ningún trabajo instala nada mientras corre.
FROM python:3.10.20-slim

WORKDIR /app
COPY docker/requirements-nodo.txt .
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch==2.14.1 \
 && pip install --no-cache-dir -r requirements-nodo.txt

COPY pipelines/ pipelines/
COPY sistema/ sistema/

ENV PYTHONUNBUFFERED=1 \
    DATOS_DIR=/datos \
    TRABAJO_DIR=/trabajo

# Listo = registrado en el coordinador y con un latido respondido hace poco.
HEALTHCHECK --interval=5s --timeout=3s --start-period=30s --retries=3 \
    CMD python sistema/nodo.py --healthcheck || exit 1

CMD ["python", "sistema/nodo.py"]
