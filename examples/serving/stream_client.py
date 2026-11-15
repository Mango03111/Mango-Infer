"""Readable native NDJSON client. Run from the repository root with PYTHONPATH=."""

import argparse
import json
import sys
import urllib.error
import urllib.request

from mango.entrypoints.streaming import StreamAccumulator, TextRenderer, TextRewriteError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003/generate")
    parser.add_argument("--prompt", default="请解释 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--legacy", action="store_true", help="also works with the older service")
    parser.add_argument("--jsonl", action="store_true", help="forward machine-readable events")
    args = parser.parse_args(argv)
    if args.interval < 1 or (args.legacy and args.interval != 1):
        parser.error("interval must be positive; older services support only interval=1")
    payload = {
        "prompt": args.prompt, "stream": True,
        "sampling": {"max_new_tokens": args.max_new_tokens, "temperature": 0},
    }
    if not args.legacy:
        payload["stream_options"] = {"format": "delta", "interval": args.interval}
    req = urllib.request.Request(
        args.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    state, renderer = StreamAccumulator(), TextRenderer(sys.stdout)
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            for line in response:
                event = json.loads(line)
                text = state.update(event)
                if args.jsonl:
                    sys.stdout.write(line.decode())
                    sys.stdout.flush()
                else:
                    renderer.update(text, finished=state.finished)
                if state.finished:
                    if event.get("error") or event.get("status") != "finished":
                        print(f"generation ended: {event['finish_reason']}: {event['error']}",
                              file=sys.stderr)
                        return 1
                    return 0
        raise ValueError("connection ended without a terminal event")
    except (ValueError, urllib.error.URLError, TextRewriteError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130  # Closing the HTTP socket cancels a live request.


if __name__ == "__main__":
    raise SystemExit(main())
