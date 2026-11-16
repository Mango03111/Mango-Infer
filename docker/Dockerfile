# Runtime image. CUDA is supplied by the NVIDIA Container Toolkit at runtime.
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_VERSION=2.6.0
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MANGO_CONFIG=/opt/mango/configs/serving/docker.toml

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mango
COPY pyproject.toml README.md LICENSE ./
COPY mango ./mango
COPY configs ./configs
COPY scripts ./scripts
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --extra-index-url "${TORCH_INDEX}" \
       "torch==${TORCH_VERSION}" \
    && python -m pip install --no-cache-dir -e '.[serve]' \
    && chmod +x scripts/*.sh scripts/mango-serve-*

EXPOSE 8003
STOPSIGNAL SIGTERM
ENTRYPOINT ["/opt/mango/scripts/container-entrypoint.sh"]
