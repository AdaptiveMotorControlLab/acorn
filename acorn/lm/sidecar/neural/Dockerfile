# syntax=docker/dockerfile:1
# Neural LM rescoring. transformers / accelerate / bitsandbytes live here, not on the host.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir \
        torch==2.4.1 \
        --index-url https://download.pytorch.org/whl/cu121 \
    && python3 -m pip install --no-cache-dir \
        transformers==4.44.2 \
        accelerate==0.34.2 \
        bitsandbytes==0.43.3 \
        numpy

COPY worker.py /opt/acorn_lm/neural_worker.py
WORKDIR /work
ENTRYPOINT ["python3", "/opt/acorn_lm/neural_worker.py"]
