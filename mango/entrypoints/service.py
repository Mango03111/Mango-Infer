"""Small ASGI JSON/NDJSON generation service using AsyncEngine."""

from __future__ import annotations

import asyncio
import json
import os
import tomllib
from contextlib import suppress

from mango.engine.stream import StreamCoalescer
from mango.entrypoints.config import find_config, load_config_defaults
from mango.entrypoints.openai.api_server import OpenAIService
from mango.entrypoints.streaming import StreamOptions, encode_event
from mango.observability import ServingStats
from mango.sampling import SamplingParams


class GenerationService:
    """POST /generate, GET /health and GET /metrics; no OpenAI API emulation.

    ASGI lifespan owns the supplied AsyncEngine. Each HTTP connection observes
    disconnects concurrently with submission/generation/sending. No socket or
    model work runs in the scheduler's owner thread.
    """

    def __init__(self, engine, *, max_body_bytes=65536, model_name="mango-model",
                 stats=None, warmup_prompt=None, warmup_tokens=0):
        self.engine = engine
        self.max_body_bytes = max_body_bytes
        if warmup_tokens < 0:
            raise ValueError("warmup_tokens must be non-negative")
        self.stats = stats or ServingStats(engine)
        self.warmup_prompt = warmup_prompt
        self.warmup_tokens = int(warmup_tokens)
        self.openai = OpenAIService(engine, model_name=model_name, stats=self.stats)

    @staticmethod
    async def _json(send, status, payload):
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json; charset=utf-8")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": json.dumps(payload, ensure_ascii=False).encode(),
                "more_body": False,
            }
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    try:
                        await self.engine.start()
                        if self.warmup_tokens:
                            if not self.warmup_prompt:
                                raise ValueError("warmup_prompt is required when warmup_tokens is set")
                            await self.engine.generate(
                                self.warmup_prompt,
                                sampling_params=SamplingParams(
                                    max_new_tokens=self.warmup_tokens, ignore_eos=True
                                ),
                            )
                        await send({"type": "lifespan.startup.complete"})
                    except Exception as exc:  # noqa: BLE001 - report ASGI startup failure
                        await send({"type": "lifespan.startup.failed", "message": str(exc)})
                        return
                elif event["type"] == "lifespan.shutdown":
                    await self.engine.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        method, path = scope["method"], scope["path"]
        if path.startswith("/v1/"):
            await self.openai(scope, receive, send)
            return
        if (method, path) == ("GET", "/health"):
            await self._json(
                send,
                200 if self.engine.is_ready else 503,
                {"status": "ok" if self.engine.is_ready else "unavailable"},
            )
            return
        if (method, path) == ("GET", "/metrics"):
            await self._json(send, 200, await self.stats.metrics_snapshot())
            return
        if (method, path) == ("GET", "/metrics/prometheus"):
            body = (await self.stats.prometheus()).encode()
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/plain; version=0.0.4; charset=utf-8")],
            })
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return
        if (method, path) != ("POST", "/generate"):
            await self._json(send, 404, {"error": "unknown endpoint"})
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                await self._json(send, 413, {"error": "request body too large"})
                return
            if not message.get("more_body", False):
                break
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict) or set(payload) - {
                "prompt", "sampling", "stream", "stream_options"
            }:
                raise ValueError("expected prompt, sampling, stream and optional stream_options fields")
            prompt = payload["prompt"]
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("prompt must be a non-empty string")
            streaming = payload.get("stream", False)
            if type(streaming) is not bool:
                raise ValueError("stream must be a boolean")
            if "stream_options" in payload and not streaming:
                raise ValueError("stream_options requires stream=true")
            options = StreamOptions(**payload.get("stream_options", {}))
            params = SamplingParams(**payload.get("sampling", {}))
        except (ValueError, TypeError, KeyError) as exc:
            await self._json(send, 400, {"error": str(exc)})
            return

        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        async def produce():
            finished = False
            try:
                stream = await self.engine.submit(prompt, sampling_params=params)
                await self.stats.begin(stream.request_id, kind="generate")
            except RuntimeError as exc:
                await self._json(send, 503, {"error": str(exc)})
                return
            try:
                if streaming:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": [
                                (b"content-type", b"application/x-ndjson; charset=utf-8"),
                                (b"x-mango-stream-version", str(options.version).encode()),
                            ],
                        }
                    )
                coalescer = StreamCoalescer(options.interval)
                tokens = []
                async for chunk in stream:
                    tokens[chunk.token_offset :] = chunk.token_ids
                    await self.stats.observe(chunk.request_id, token_count=len(tokens),
                                             prompt_tokens=chunk.prompt_token_count)
                    if streaming:
                        if chunk.finished:
                            finished = True
                            await self.stats.finish(chunk.request_id, status=chunk.status.value,
                                                    finish_reason=chunk.finish_reason, error=chunk.error)
                        chunk = coalescer.push(chunk)
                        if chunk is None:
                            continue
                        await send(
                            {
                                "type": "http.response.body",
                                "body": encode_event(chunk, format=options.format).encode(),
                                "more_body": not chunk.finished,
                            }
                        )
                    elif chunk.finished:
                        finished = True
                        await self.stats.finish(chunk.request_id, status=chunk.status.value,
                                                finish_reason=chunk.finish_reason, error=chunk.error)
                        result = chunk.to_dict()
                        result["token_ids"] = tokens
                        result["token_offset"] = 0
                        result["text_offset"] = 0
                        result["delta_text"] = chunk.text
                        await self._json(send, 200, result)
            finally:
                await stream.aclose()
                if not finished and "stream" in locals():
                    await self.stats.finish(stream.request_id, status="cancelled",
                                            error="connection closed before terminal event")

        producer = asyncio.create_task(produce())
        watcher = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait((producer, watcher), return_when=asyncio.FIRST_COMPLETED)
            if producer in done:
                await producer
        finally:
            for task in (producer, watcher):
                if not task.done():
                    task.cancel()
            for task in (producer, watcher):
                with suppress(asyncio.CancelledError):
                    await task


def main(argv=None):
    """Run the optional HTTP server using the same runtime flags as the CLI."""
    from mango.engine import AsyncEngine
    from mango.entrypoints.cli import _engine_args, build_parser

    parser = build_parser()
    parser.prog = "mango-serve"
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-requests", type=int, default=128)
    parser.add_argument("--stream-buffer-size", type=int, default=64)
    parser.add_argument("--config", help="optional TOML defaults file")
    parser.add_argument("--pid-file", default=None, help="write the serving process PID here")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    parser.add_argument("--log-format", choices=["text", "json"], default="text")
    parser.add_argument("--online-stats-interval", type=float, default=1.0)
    parser.add_argument("--disable-online-stats", action="store_true")
    parser.add_argument("--warmup-prompt", default=None)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    argv = list(__import__("sys").argv[1:] if argv is None else argv)
    config_path = find_config(argv)
    if config_path is not None:
        try:
            parser.set_defaults(config=str(config_path), **load_config_defaults(config_path))
        except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
            parser.error(f"invalid config: {exc}")
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("--model is required")
    if args.warmup_tokens < 0:
        parser.error("--warmup-tokens must be non-negative")
    if args.warmup_tokens and not args.warmup_prompt:
        parser.error("--warmup-prompt is required when --warmup-tokens is set")
    from mango.utils.logging import configure_logging, get_logger, log_fields
    configure_logging(level=args.log_level, format=args.log_format)
    logger = get_logger("service")
    try:
        import uvicorn
    except ImportError:
        parser.error("install the 'serve' extra to run HTTP: uv pip install -e '.[serve]'")
    engine = AsyncEngine.from_pretrained(
        _engine_args(args),
        max_requests=args.max_requests,
        stream_buffer_size=args.stream_buffer_size,
    )
    import pathlib
    model_name = pathlib.Path(args.model).name
    pid_path = pathlib.Path(args.pid_file).expanduser() if args.pid_file else None
    if pid_path is not None:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()) + "\n", encoding="ascii")
    stats = ServingStats(engine, interval=args.online_stats_interval,
                         enabled=not args.disable_online_stats)
    log_fields(logger, 20, "service configuration", model=args.model, device=args.device,
               attention=args.attention, fast_ops=args.fast_ops, cuda_graph=args.cuda_graph,
               compile_prefill=args.compile_prefill, async_decode=args.async_decode,
               host=args.host, port=args.port, online_stats=not args.disable_online_stats,
               online_stats_interval=args.online_stats_interval, config=args.config,
               warmup_tokens=args.warmup_tokens)
    try:
        uvicorn.run(
            GenerationService(engine, model_name=model_name, stats=stats,
                              warmup_prompt=args.warmup_prompt, warmup_tokens=args.warmup_tokens),
            host=args.host,
            port=args.port,
            lifespan="on",
        )
    finally:
        if pid_path is not None:
            with suppress(FileNotFoundError):
                if pid_path.read_text(encoding="ascii").strip() == str(os.getpid()):
                    pid_path.unlink()


if __name__ == "__main__":
    main()
