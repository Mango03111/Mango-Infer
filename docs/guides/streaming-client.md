# Native streaming client

Start the local service as described in the repository README. With a server
running the current source, print incremental text with:

```bash
PYTHONPATH=. python examples/serving/stream_client.py \
  --url http://127.0.0.1:8003/generate \
  --prompt '请解释 KV Cache。' --max-new-tokens 256 --interval 4
```

`--jsonl` forwards versioned machine-readable events. `--legacy` omits the new
options so the client can also connect to an older server (interval must be 1).
Ctrl-C closes the socket and the server cancels an unfinished request.

The client reconstructs text and tokens using replacement offsets. It never
appends a complete historical snapshot as new content. ANSI terminals can redraw
a tokenizer rewrite; a pipe reports such a rewrite as an error, since it cannot
undo bytes already written. Use `--jsonl` for lossless machine consumption.

This client consumes native NDJSON, rather than OpenAI SSE. Displayed thinking
text and a model's own repetition are governed by model input and sampling;
removing repeated transport history does not alter model generation.
