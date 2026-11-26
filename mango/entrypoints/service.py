"""ASGI generation service with health probes and HTTP controls."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import uuid
from contextlib import suppress
from pathlib import Path

from mango import __version__
from mango.distributed.errors import RequestCapacityExceeded
from mango.engine.stream import StreamCoalescer
from mango.entrypoints.launch import engine_launch_fields
from mango.entrypoints.openai.api_server import OpenAIService
from mango.entrypoints.streaming import StreamOptions, encode_event
from mango.observability import ServingStats
from mango.sampling import SamplingParams


class GenerationService:
    """ASGI service for native and OpenAI-compatible generation endpoints.

    The service owns the supplied ``AsyncEngine`` through ASGI lifespan. Health
    probes and metrics remain unauthenticated so an orchestrator can monitor a
    protected service, while generation endpoints may require a bearer token.
    """

    def __init__(
        self,
        engine,
        *,
        max_body_bytes=65536,
        model_name="mango-model",
        stats=None,
        warmup_prompt=None,
        warmup_tokens=0,
        api_keys=(),
        cors_origins=(),
        http_timeout_seconds=None,
        shutdown_timeout_seconds=30.0,
        version=__version__,
    ):
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be positive")
        if warmup_tokens < 0:
            raise ValueError("warmup_tokens must be non-negative")
        if http_timeout_seconds is not None and http_timeout_seconds <= 0:
            http_timeout_seconds = None
        if shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown_timeout_seconds must be positive")
        self.engine = engine
        self.max_body_bytes = int(max_body_bytes)
        self.model_name = model_name
        self.version = version
        self.stats = stats or ServingStats(engine)
        self.warmup_prompt = warmup_prompt
        self.warmup_tokens = int(warmup_tokens)
        self.api_keys = frozenset(str(key) for key in (api_keys or ()) if str(key))
        self.cors_origins = tuple(str(origin) for origin in (cors_origins or ()) if str(origin))
        self.http_timeout_seconds = http_timeout_seconds
        self.shutdown_timeout_seconds = float(shutdown_timeout_seconds)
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

    @staticmethod
    def _headers(scope):
        return {key.lower(): value for key, value in scope.get("headers", [])}

    @staticmethod
    def _request_id(scope):
        raw = GenerationService._headers(scope).get(b"x-request-id", b"")
        try:
            value = raw.decode("ascii").strip()
        except UnicodeDecodeError:
            value = ""
        if not value or len(value) > 128 or any(ord(char) < 0x21 for char in value):
            value = f"req-{uuid.uuid4().hex}"
        return value

    def _cors_origin(self, origin):
        if not origin or not self.cors_origins:
            return None
        if "*" in self.cors_origins:
            return "*"
        return origin if origin in self.cors_origins else None

    def _cors_headers(self, scope):
        headers = self._headers(scope)
        origin = headers.get(b"origin", b"").decode("utf-8", "ignore")
        allowed = self._cors_origin(origin)
        if allowed is None:
            return []
        requested = headers.get(b"access-control-request-headers", b"").decode(
            "ascii", "ignore"
        )
        allow_headers = requested or "authorization, content-type, x-api-key, x-request-id"
        return [
            (b"access-control-allow-origin", allowed.encode()),
            (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
            (b"access-control-allow-headers", allow_headers.encode()),
            (b"access-control-expose-headers", b"x-request-id"),
            (b"vary", b"Origin"),
        ]

    @staticmethod
    def _protected(path):
        return path == "/generate" or path.startswith("/v1/")

    def _authorized(self, scope):
        if not self.api_keys:
            return True
        headers = self._headers(scope)
        provided = headers.get(b"x-api-key", b"").decode("utf-8", "ignore").strip()
        authorization = headers.get(b"authorization", b"").decode("utf-8", "ignore").strip()
        if authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        return provided in self.api_keys

    async def _handle_http(self, scope, receive, send):
        method, path = scope["method"], scope["path"]
        if path.startswith("/v1/"):
            await self.openai(scope, receive, send)
            return
        if (method, path) == ("GET", "/health/live"):
            await self._json(send, 200, {"status": "ok"})
            return
        if (method, path) in (("GET", "/health"), ("GET", "/health/ready")):
            ready = self.engine.is_ready
            await self._json(send, 200 if ready else 503, {
                "status": "ok" if ready else "unavailable",
                "ready": ready,
            })
            return
        if (method, path) in (("GET", "/version"), ("GET", "/server_info")):
            await self._json(send, 200, {
                "service": "mango-infer",
                "version": self.version,
                "model": self.model_name,
                "ready": self.engine.is_ready,
            })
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
            except RequestCapacityExceeded as exc:
                await self._json(send, 429, {"error": str(exc)})
                return
            except RuntimeError as exc:
                await self._json(send, 503, {"error": str(exc)})
                return
            except ValueError as exc:
                await self._json(send, 400, {"error": str(exc)})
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
                    tokens[chunk.token_offset:] = chunk.token_ids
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
                            warmup = getattr(self.engine, "warmup", self.engine.generate)
                            await warmup(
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
                    try:
                        await asyncio.wait_for(
                            self.engine.aclose(), timeout=self.shutdown_timeout_seconds
                        )
                    except TimeoutError:
                        # The process can still exit cleanly after a stuck shutdown hook.
                        pass
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return
        if scope["type"] != "http":
            return

        request_id = self._request_id(scope)
        response_started = response_finished = False

        async def controlled_send(message):
            nonlocal response_started, response_finished
            if message["type"] == "http.response.start":
                response_started = True
                headers = list(message.get("headers", []))
                header_names = {key.lower() for key, _ in headers}
                if b"x-request-id" not in header_names:
                    headers.append((b"x-request-id", request_id.encode("ascii")))
                headers.extend(self._cors_headers(scope))
                message = {**message, "headers": headers}
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                response_finished = True
            await send(message)

        if scope["method"] == "OPTIONS":
            cors_headers = self._cors_headers(scope)
            if cors_headers:
                await controlled_send({"type": "http.response.start", "status": 204,
                                       "headers": []})
                await controlled_send({"type": "http.response.body", "body": b"", "more_body": False})
            else:
                await self._json(controlled_send, 404, {"error": "unknown endpoint"})
            return
        if self._protected(scope["path"]) and not self._authorized(scope):
            await self._json(controlled_send, 401, {
                "error": {
                    "message": "Invalid or missing API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            })
            return

        try:
            if self.http_timeout_seconds is None:
                await self._handle_http(scope, receive, controlled_send)
            else:
                async with asyncio.timeout(self.http_timeout_seconds):
                    await self._handle_http(scope, receive, controlled_send)
        except TimeoutError:
            if not response_started:
                await self._json(controlled_send, 504, {
                    "error": "request timed out",
                    "type": "timeout_error",
                })
            elif not response_finished:
                await controlled_send({"type": "http.response.body", "body": b"", "more_body": False})


def build_service_parser():
    from mango.entrypoints.cli import build_parser

    parser = build_parser()
    parser.prog = "mango-serve"
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--root-path", default="")
    parser.add_argument("--max-requests", type=int, default=128)
    parser.add_argument("--stream-buffer-size", type=int, default=64)
    parser.add_argument("--max-body-bytes", type=int, default=65536)
    parser.add_argument("--api-key", action="append", dest="api_keys", default=None)
    parser.add_argument("--cors-origin", action="append", dest="cors_origins", default=None)
    parser.add_argument("--http-timeout-seconds", type=float, default=None)
    parser.add_argument("--shutdown-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--disable-access-log", action="store_true", default=False)
    parser.add_argument("--pid-file", default=None, help="write the serving process PID here")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    parser.add_argument("--log-format", choices=["text", "json"], default="text")
    parser.add_argument("--online-stats-interval", type=float, default=1.0)
    parser.add_argument("--disable-online-stats", action="store_true", default=False)
    parser.add_argument("--warmup-prompt", default=None)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    return parser


def main(argv=None):
    """Run the optional HTTP server using the same runtime flags as the CLI."""
    from mango.engine import AsyncEngine
    from mango.entrypoints.cli import _engine_args
    from mango.utils.logging import configure_logging, get_logger, log_fields

    parser = build_service_parser()
    args, sources = parser.resolve(argv)
    if not args.model:
        parser.error("--model is required")
    if args.warmup_tokens < 0:
        parser.error("--warmup-tokens must be non-negative")
    if args.warmup_tokens and not args.warmup_prompt:
        parser.error("--warmup-prompt is required when --warmup-tokens is set")
    for name in ("max_body_bytes", "max_requests", "stream_buffer_size", "online_stats_interval",
                 "shutdown_timeout_seconds"):
        value = getattr(args, name)
        if value <= 0 or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.http_timeout_seconds is not None and (
        args.http_timeout_seconds < 0 or not math.isfinite(args.http_timeout_seconds)
    ):
        parser.error("--http-timeout-seconds must be finite and non-negative")
    configure_logging(level=args.log_level, format=args.log_format)
    logger = get_logger("service")
    try:
        import uvicorn
    except ImportError:
        parser.error("install the 'serve' extra to run HTTP: uv pip install -e '.[serve]'")
    try:
        engine_args = _engine_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        engine = AsyncEngine.from_pretrained(
            engine_args,
            max_requests=args.max_requests,
            stream_buffer_size=args.stream_buffer_size,
        )
    except ValueError as exc:
        parser.error(str(exc))
    model_name = Path(args.model).name
    pid_path = Path(args.pid_file).expanduser() if args.pid_file else None
    if pid_path is not None:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()) + "\n", encoding="ascii")
    stats = ServingStats(engine, interval=args.online_stats_interval,
                         enabled=not args.disable_online_stats)
    config_fields = {
        **engine_launch_fields(engine_args, sources),
        "model": args.model, "device": args.device, "attention": args.attention,
        "fast_ops": args.fast_ops, "cuda_graph": args.cuda_graph,
        "compile_prefill": args.compile_prefill, "async_decode": args.async_decode,
        "host": args.host, "port": args.port, "root_path": args.root_path,
        "api_key_auth": bool(args.api_keys), "cors_origins": args.cors_origins or [],
        "http_timeout_seconds": args.http_timeout_seconds,
        "shutdown_timeout_seconds": args.shutdown_timeout_seconds,
        "max_body_bytes": args.max_body_bytes,
        "online_stats": not args.disable_online_stats,
        "online_stats_interval": args.online_stats_interval, "config": args.config,
        "warmup_tokens": args.warmup_tokens,
    }
    if args.log_format == "text":
        logger.info("service configuration %s", json.dumps(config_fields, ensure_ascii=False))
    else:
        log_fields(logger, logging.INFO, "service configuration", **config_fields)
    try:
        uvicorn.run(
            GenerationService(
                engine,
                model_name=model_name,
                stats=stats,
                warmup_prompt=args.warmup_prompt,
                warmup_tokens=args.warmup_tokens,
                max_body_bytes=args.max_body_bytes,
                api_keys=args.api_keys,
                cors_origins=args.cors_origins,
                http_timeout_seconds=args.http_timeout_seconds,
                shutdown_timeout_seconds=args.shutdown_timeout_seconds,
            ),
            host=args.host,
            port=args.port,
            root_path=args.root_path,
            access_log=not args.disable_access_log,
            lifespan="on",
        )
    finally:
        if pid_path is not None:
            with suppress(FileNotFoundError):
                if pid_path.read_text(encoding="ascii").strip() == str(os.getpid()):
                    pid_path.unlink()


if __name__ == "__main__":
    main()
