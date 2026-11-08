"""Run native single-GPU generation from the repository root."""

import argparse
import json

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.models import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", default="请用一句话解释 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--attention", choices=["sdpa", "flash"], default="flash")
    parser.add_argument("--fast-ops", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--compile-prefill", action="store_true")
    parser.add_argument("--async-decode", action="store_true")
    args = parser.parse_args()
    runner = ModelRunner.from_pretrained(args.model, device=args.device)
    tokenizer = Tokenizer.from_pretrained(args.model)
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            attention_backend=args.attention,
            fast_ops=args.fast_ops,
            cuda_graph=args.cuda_graph,
            compile_prefill=args.compile_prefill,
            async_decode=args.async_decode,
        ),
    )
    prompt = tokenizer.encode_chat([{"role": "user", "content": args.prompt}])
    try:
        req = runtime.add_request(prompt, max_new_tokens=args.max_new_tokens)
        runtime.run()
        print(tokenizer.decode(req.generated_ids))
        print(json.dumps(runtime.stats, ensure_ascii=False))
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
