"""Child process for one independent online inference replica."""

from __future__ import annotations

import asyncio
from contextlib import suppress

import torch

from mango.engine.async_engine import AsyncEngine
from mango.engine.engine import Engine


def run_replica(connection, args, max_requests, stream_buffer_size):
    def factory():
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return Engine.from_pretrained(args)

    async def run():
        engine = AsyncEngine(factory, max_requests=max_requests, stream_buffer_size=stream_buffer_size)
        requests = {}

        async def generate(operation, request_id, value, options):
            stream = None
            try:
                submit = engine.submit if operation == "submit_text" else engine.submit_tokens
                stream = await submit(value, **options)
                connection.send(("accepted", request_id, None))
                async for chunk in stream:
                    connection.send(("chunk", request_id, chunk))
                if not engine.is_ready:
                    raise RuntimeError("replica engine is unavailable")
            except (OSError, EOFError):
                raise
            except Exception as exc:  # noqa: BLE001 - reply to each request even if admission fails
                invalid = isinstance(exc, (ValueError, TypeError))
                connection.send(("error", request_id, (invalid, str(exc))))
            finally:
                if stream is not None:
                    await stream.aclose()

        async def cancel(request_id):
            request = requests.get(request_id)
            if request is not None:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
            connection.send(("cancelled", request_id, None))

        try:
            await engine.start()
            connection.send(("ready", None, None))
            while True:
                operation, request_id, payload = await asyncio.to_thread(connection.recv)
                if operation == "stop":
                    break
                if operation in {"submit_text", "submit_tokens"}:
                    value, options = payload
                    task = asyncio.create_task(generate(operation, request_id, value, options))
                    requests[request_id] = task
                    task.add_done_callback(lambda task, rid=request_id: requests.pop(rid, None))
                elif operation == "cancel":
                    await cancel(request_id)
                elif operation == "metrics":
                    if not engine.is_ready:
                        raise RuntimeError("replica engine is unavailable")
                    connection.send(("metrics", request_id, await engine.metrics()))
        finally:
            await engine.aclose()
            if requests:
                await asyncio.gather(*requests.values(), return_exceptions=True)

    try:
        asyncio.run(run())
    except (OSError, EOFError):
        pass
    except Exception as exc:
        with suppress(OSError, EOFError):
            connection.send(("failed", None, str(exc)))
        raise
    finally:
        connection.close()
