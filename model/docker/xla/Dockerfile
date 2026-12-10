# syntax=docker/dockerfile:1.7
#
# OpenXLA (JAX/XLA:CPU) benchmark image.
# Supports both default XLA:CPU (YNNPACK __ynn_fusion) and XLA:CPU with oneDNN
# (XLA_FLAGS="--xla_cpu_experimental_onednn_custom_call=true --xla_cpu_experimental_ynn_fusion_type=invalid").

ARG AEB_BASE_IMAGE=aeb/base:latest
FROM ${AEB_BASE_IMAGE}

COPY bin/ /opt/aeb/bin/
COPY harness/ /opt/aeb/harness/
RUN chmod -R 0755 /opt/aeb/bin

ARG DEBIAN_FRONTEND=noninteractive
ARG JAX_VERSION=0.12.2.dev20261208
ARG FLAX_VERSION=0.12.12
ARG FLAX_GIT_REF=485e81854669c5464699cec8fb982a67977d5e75
ARG QWIX_VERSION=0.1.10
ARG TUNIX_VERSION=0.1.8
ARG SAFETENSORS_VERSION=0.8.0
ARG JAXTYPING_VERSION=0.3.11
ARG TOKENIZERS_VERSION=0.23.3

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgomp1 python3-pip \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir --only-binary=:all: \
      --extra-index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/ \
      "jax==${JAX_VERSION}" \
      "jaxlib==${JAX_VERSION}" \
      "flax==${FLAX_VERSION}" \
      "qwix==${QWIX_VERSION}" \
      "safetensors==${SAFETENSORS_VERSION}" \
      "jaxtyping==${JAXTYPING_VERSION}" \
      "etils[epath]" \
      "huggingface_hub" \
      "numpy==2.3.3" \
      "tokenizers==${TOKENIZERS_VERSION}" \
 && python3 -m pip install --break-system-packages --no-cache-dir --no-deps --force-reinstall \
      "git+https://github.com/google/flax.git@${FLAX_GIT_REF}" \
 && python3 -m pip install --break-system-packages --no-cache-dir --no-deps --only-binary=:all: \
      "google-tunix==${TUNIX_VERSION}" \
 && python3 -c "import pathlib, importlib.util; p = pathlib.Path(importlib.util.find_spec('tunix').origin); p.write_text('__version__ = \"${TUNIX_VERSION}\"\\n')"

RUN printf '{"framework":"xla","ref":"jax==%s","commit":"jaxlib==%s","runtime":"jaxlib==%s","tunix":"google-tunix==%s","qwix":"qwix==%s","flax":"flax==%s","tokenizers":"tokenizers==%s","built_at":"%s"}\n' \
      "${JAX_VERSION}" "${JAX_VERSION}" "${JAX_VERSION}" "${TUNIX_VERSION}" "${QWIX_VERSION}" "${FLAX_VERSION}" "${TOKENIZERS_VERSION}" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      > /opt/aeb/build-info.json

ENV PYTHONPATH="/opt/aeb/harness" \
    AEB_MODELS_DIR=/models \
    AEB_RESULTS_DIR=/results \
    TZ=UTC

VOLUME ["/models", "/results"]
WORKDIR /work
CMD ["aeb-sysinfo"]
