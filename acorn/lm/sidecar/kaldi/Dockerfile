# syntax=docker/dockerfile:1
# Kaldi/WeNet sidecar. Do not COPY TLG.fst into the image (9–122G).
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl git gnupg dirmngr \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.9 python3.9-dev python3.9-venv \
        build-essential cmake ninja-build autoconf automake libtool \
        zlib1g-dev libboost-all-dev \
    && curl -sS https://bootstrap.pypa.io/pip/3.9/get-pip.py | python3.9 \
    && rm -rf /var/lib/apt/lists/*

ARG CORP_SHA=8d87b9478aa2fb084e7b2fd32a827edc0ffa269f
RUN git clone --filter=blob:none --sparse https://github.com/cffan/CORP.git /tmp/corp \
    && cd /tmp/corp \
    && git checkout ${CORP_SHA} \
    && git sparse-checkout set \
        LanguageModelDecoder/runtime/server/x86 \
        LanguageModelDecoder/runtime/core \
    && test ! -e srilm-1.7.3 \
    && test ! -d LanguageModelDecoder/runtime/srilm-1.7.3 \
    && find LanguageModelDecoder -name CMakeLists.txt -print0 | xargs -0 sed -i \
         's|https://boostorg.jfrog.io/artifactory/main/release/1.75.0/source/boost_1_75_0.tar.gz|https://archives.boost.io/release/1.75.0/source/boost_1_75_0.tar.gz|g'

WORKDIR /tmp/corp/LanguageModelDecoder/runtime/server/x86
RUN python3.9 -m pip install --no-cache-dir numpy==1.25.0 \
    && python3.9 -m pip install --no-cache-dir torch==1.13.1+cpu \
        -f https://download.pytorch.org/whl/torch_stable.html \
    && python3.9 setup.py install \
    && mkdir -p /opt/lm_decoder/lib \
    && cp -a fc_base/libtorch-src/lib/. /opt/lm_decoder/lib/ \
    && cp -a fc_base/openfst-subbuild/openfst-populate-prefix/lib/. /opt/lm_decoder/lib/ \
    && rm -rf /tmp/corp

ENV PYTHONPATH=/usr/lib/python3.9/site-packages
ENV LD_LIBRARY_PATH=/opt/lm_decoder/lib

COPY decode_worker.py /opt/acorn_lm/decode_worker.py
WORKDIR /job
ENTRYPOINT ["python3.9", "/opt/acorn_lm/decode_worker.py"]
