"""Replay full-prefix decoding of real generated tokens without model work."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from mango.models import Tokenizer


def profile(tokenizer, tokens, repeats):
    records = []
    for length in (32, 256, 512):
        if length > len(tokens):
            continue
        sample = tokens[:length]
        timings = []
        for repeat in range(repeats + 1):
            old = ""
            rewrites = empty = 0
            cpu, start = time.thread_time(), time.perf_counter()
            for index in range(1, length + 1):
                text = tokenizer.decode(sample[:index])
                if index < length:
                    text = text.rstrip("\ufffd")
                rewrites += not text.startswith(old)
                empty += text == old
                old = text
            wall_ms = (time.perf_counter() - start) * 1000
            cpu_ms = (time.thread_time() - cpu) * 1000
            if repeat:
                timings.append({"wall_ms": wall_ms, "thread_cpu_ms": cpu_ms})
        records.append({
            "output_tokens": length, "decode_calls": length,
            "wall_ms": statistics.median(x["wall_ms"] for x in timings),
            "thread_cpu_ms": statistics.median(x["thread_cpu_ms"] for x in timings),
            "prefix_rewrites": rewrites, "empty_text_updates": empty,
            "text_sha256": hashlib.sha256(old.encode()).hexdigest(),
            "token_sha256": hashlib.sha256(json.dumps(sample).encode()).hexdigest(),
            "samples": timings,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True, help="complete CLI --json output")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    tokens = json.loads(Path(args.input).read_text())["token_ids"]
    tokenizer = Tokenizer.from_pretrained(args.model)
    result = {
        "model": args.model, "repeats": args.repeats, "warmup": 1,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        "measurement": "CPU-only replay; thread_time CPU and perf_counter wall; no model steps",
        "records": profile(tokenizer, tokens, args.repeats),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
