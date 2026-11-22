# Run Mango-Infer with Docker

Run these commands from the repository root. Install Docker with BuildKit and
configure the NVIDIA Container Toolkit for GPU access. Choose the image tag,
model path and physical GPU for your host.

## Build an image

```bash
export MANGO_IMAGE=mango-infer:serve
docker build -f docker/Dockerfile -t "$MANGO_IMAGE" .
```

| Build argument | Default | Purpose |
|---|---|---|
| `BASE_IMAGE` | `python:3.12-slim` | Base with Python 3.12 or newer, pip and apt. Use a CUDA development base with those prerequisites for the FlashAttention source build. |
| `TORCH_INDEX` | `https://download.pytorch.org/whl/cu124` | Additional PyTorch wheel index. Select a CUDA build supported by the driver and GPU on the deployment host. |
| `TORCH_VERSION` | `2.6.0` | PyTorch version. Add the CUDA suffix (for example `+cu124`) to require a specific wheel variant. |
| `PIP_INDEX_URL` | Unset | Optional primary index for Mango-Infer and its extras, such as a public PyPI mirror. |
| `MANGO_EXTRAS` | `serve` | Include `serve` for the HTTP entry point. Add `optimized` to install FlashAttention and FlashInfer. |
| `FLASH_ATTN_WHEEL` | Unset | Optional wheel URL matching the Python version, PyTorch release and ABI, CUDA build and target architecture. Without this argument the optimized build uses the base image's CUDA toolchain. |

Pass any override with `--build-arg NAME=value`. To build with a compatible
FlashAttention wheel, set `FLASH_ATTN_WHEEL` to its URL and run:

```bash
docker build -f docker/Dockerfile -t "$MANGO_IMAGE" \
  --build-arg MANGO_EXTRAS=serve,optimized \
  --build-arg FLASH_ATTN_WHEEL="$FLASH_ATTN_WHEEL" .
```

Installing the optimized dependencies makes the backends available. Select the
execution options when starting the server. For a source build, pass `BASE_IMAGE`
and the matching `TORCH_INDEX` and `TORCH_VERSION` as needed and omit
`FLASH_ATTN_WHEEL`. The CUDA compiler must be on `PATH` and compatible with
PyTorch. Consult `docker run --rm "$MANGO_IMAGE" --help` for runtime flags.

## Start the server

Set `MODEL_DIR` to the absolute path of the checkpoint directory and
`MANGO_GPU_ID` to an index or UUID from `nvidia-smi -L`. The sample uses one GPU,
which appears to PyTorch as `cuda:0` inside the container.

```bash
MANGO_CONTAINER_NAME=mango-service
MANGO_CACHE_VOLUME=mango-service-cache

docker run -d --name "$MANGO_CONTAINER_NAME" --init --stop-timeout 40 \
  --gpus "device=${MANGO_GPU_ID:?Set a GPU index or UUID}" --shm-size 1g \
  --publish "127.0.0.1:${MANGO_PORT:-8003}:8003" \
  --mount "type=bind,src=${MODEL_DIR:?Set the checkpoint directory},dst=/models/model,readonly" \
  --mount "type=volume,src=$MANGO_CACHE_VOLUME,dst=/cache" \
  "$MANGO_IMAGE" --model /models/model --device cuda:0 --dtype bfloat16 \
  --max-model-len 1024 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --num-blocks 8 --enable-prefix-caching

curl -fsS "http://127.0.0.1:${MANGO_PORT:-8003}/health/ready"
docker inspect --format '{{.Config.Image}} {{.Name}}' "$MANGO_CONTAINER_NAME"
docker port "$MANGO_CONTAINER_NAME"
MANGO_CONTAINER_NAME="$MANGO_CONTAINER_NAME" scripts/mango-serve-logs
MANGO_CONTAINER_NAME="$MANGO_CONTAINER_NAME" scripts/mango-serve-stop
```

The container defaults to `0.0.0.0:8003`. To change the internal port, update
both the port mapping and the server's `--port`. Docker options go before the
image name. Service flags after the image name go directly to `mango-serve`.
For example, an optimized image can use `--attention flash --cuda-graph
--async-decode`. Use `--compile-prefill` to compile the FlashAttention prefill
path. `--fast-ops` also needs a CUDA toolchain with `nvcc` and `ninja`, or a
compatible precompiled FlashInfer kernel cache. You can also mount a TOML file and explicitly pass
`--config /path/in/container.toml`.

The model bind mount is read-only. `/cache` is writable and holds Torch,
TorchInductor, Triton, Hugging Face and FlashInfer data. Use a named volume
or replace the cache mount with a host bind mount. Start with `--shm-size` for
private IPC, or select `--ipc host` to share the host IPC namespace. Docker also
accepts `--ulimit memlock=-1`, `--ulimit stack=67108864` and runtime environment
overrides such as `--env NCCL_DEBUG=INFO`. Docker accepts a device list such as
`--gpus '"device=0,1"'` when multiple GPUs need to be visible. TP/PP/DP
multi-process execution is available with known correctness, sharding and
serving limitations; consult the current roadmap and distributed PR record.
FP8 execution currently remains single-GPU only.

## Run with Compose

Build or pull the selected image first. Set `MANGO_MODEL_DIR` to `MODEL_DIR` for
a single checkpoint, or to a directory containing one or more checkpoints.
`MANGO_MODEL` must match the mounted path inside the container.

```bash
export MANGO_MODEL_DIR="$MODEL_DIR" MANGO_MODEL=/models MANGO_GPU_ID
export MANGO_PORT=8003

docker compose -f docker/compose.yaml up -d --pull never --wait
docker compose -f docker/compose.yaml ps
docker compose -f docker/compose.yaml logs --tail 100 -f
docker compose -f docker/compose.yaml down
```

The provided service reserves one physical GPU. `MANGO_CONTAINER_PORT` changes
both the internal listening port and the readiness probe. Other optional inputs
include `MANGO_PUBLISH_HOST`, `MANGO_CACHE_VOLUME` (a named volume),
`MANGO_IPC_MODE`, `MANGO_SHM_SIZE`, `MANGO_STOP_GRACE_PERIOD`,
`MANGO_MEMLOCK_LIMIT`, `MANGO_STACK_LIMIT`, `NCCL_DEBUG`,
`TORCH_NCCL_ASYNC_ERROR_HANDLING`, `NCCL_SOCKET_IFNAME` and `NCCL_IB_DISABLE`.
The default cache volume is scoped to the Compose project and survives `down`.
For extra service arguments, use `docker compose -f docker/compose.yaml run
--rm --service-ports mango-infer --max-model-len 1024 ...` in place of `up`, or
supply a Compose override file that sets the service `command` list.

## Develop in a container

```bash
docker build -f docker/Dockerfile.dev -t mango-infer:dev \
  --build-arg BASE_IMAGE="$MANGO_IMAGE" .
docker run --rm -it --mount "type=bind,src=$PWD,dst=/workspace" mango-infer:dev
```

The development image opens Bash and loads Python modules from the mounted
checkout. Use the runtime image for the service entry point.
