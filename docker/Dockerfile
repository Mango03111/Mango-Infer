ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_VERSION=2.6.0
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MANGO_HOST=0.0.0.0 \
    MANGO_PORT=8003 \
    XDG_CACHE_HOME=/cache \
    TORCH_HOME=/cache/torch \
    TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
    TRITON_CACHE_DIR=/cache/triton \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --extra-index-url "${TORCH_INDEX}" "torch==${TORCH_VERSION}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

ARG MANGO_EXTRAS=serve
ARG FLASH_ATTN_WHEEL
# Build FlashAttention in the environment that already contains PyTorch.
# A compatible wheel avoids requiring a CUDA compiler in the base image.
RUN --mount=type=cache,target=/root/.cache/pip \
    case ",${MANGO_EXTRAS}," in \
      *,optimized,*) \
        if [ -n "${FLASH_ATTN_WHEEL}" ]; then \
            python -m pip install --no-deps "${FLASH_ATTN_WHEEL}"; \
        else \
            command -v nvcc >/dev/null || { \
                echo 'optimized requires FLASH_ATTN_WHEEL or a build base with nvcc' >&2; exit 2; \
            }; \
            python -m pip install 'setuptools>=68' wheel packaging psutil ninja \
            && python -m pip install --no-build-isolation --no-deps 'flash-attn>=2.8'; \
        fi ;; \
    esac

WORKDIR /opt/mango
COPY pyproject.toml README.md LICENSE ./
COPY mango ./mango
COPY configs ./configs
COPY scripts ./scripts
ARG PIP_INDEX_URL
RUN --mount=type=cache,target=/root/.cache/pip \
    printf 'torch==%s\n' "${TORCH_VERSION}" > /tmp/torch-constraints.txt \
    && python -m pip install -c /tmp/torch-constraints.txt -e ".[${MANGO_EXTRAS}]" \
    && python -m pip check \
    && python -c 'import uvicorn' \
    && command -v mango-serve >/dev/null

EXPOSE 8003
ENV FLASHINFER_WORKSPACE_BASE=/cache
STOPSIGNAL SIGTERM
ENTRYPOINT ["mango-serve"]
