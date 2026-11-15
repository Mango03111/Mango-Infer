import io
import json
from dataclasses import replace

import pytest

from mango.control.request import RequestStatus
from mango.engine.stream import StreamCoalescer, StreamOutput
from mango.entrypoints import cli
from mango.entrypoints.streaming import (
    StreamAccumulator,
    StreamOptions,
    TextRenderer,
    TextRewriteError,
    encode_event,
    stream_payload,
)


def chunks():
    previous = ""
    for i, text in enumerate(("", "中", "中文", "中文", "中文。", "中文。！")):
        finished = i == 5
        yield StreamOutput(
            "req", (i + 1,), i, text, text[len(previous):], len(previous), 3,
            RequestStatus.FINISHED if finished else RequestStatus.DECODING, finished,
            "length" if finished else None,
        )
        previous = text


@pytest.mark.parametrize("interval,expected", [(1, 6), (2, 4), (4, 3), (99, 2)])
@pytest.mark.parametrize("format", ["delta", "legacy"])
def test_coalescing_preserves_unicode_empty_delta_first_and_terminal(interval, expected, format):
    coalescer, state = StreamCoalescer(interval), StreamAccumulator()
    outputs = [out for chunk in chunks() if (out := coalescer.push(chunk)) is not None]
    assert len(outputs) == expected
    assert outputs[0].token_ids == (1,) and outputs[0].delta_text == ""
    assert sum(out.finished for out in outputs) == 1
    for out in outputs:
        event = json.loads(encode_event(out, format=format))
        state.update(event)
        assert ("text" in event) == (format == "legacy")
    assert state.token_ids == [1, 2, 3, 4, 5, 6]
    assert state.text == "中文。！" and state.finished
    assert coalescer.push(outputs[-1]) is None
    with pytest.raises(ValueError, match="terminal"):
        state.update(event)


def test_rewrite_and_terminal_reset_are_replacements_not_appends():
    first = replace(next(chunks()), text="old", delta_text="old")
    rewrite = replace(first, token_ids=(2,), token_offset=1, text="new", delta_text="new")
    reset = replace(
        rewrite, token_ids=(1, 2, 3), token_offset=0, text="new!", delta_text="new!",
        finished=True, status=RequestStatus.CANCELLED, finish_reason="slow_consumer",
    )
    coalescer, state = StreamCoalescer(99), StreamAccumulator()
    for chunk in (first, rewrite, reset):
        output = coalescer.push(chunk)
        assert output is not None
        state.update(json.loads(encode_event(output)))
    assert output.token_offset == output.text_offset == 0
    assert state.text == "new!" and state.token_ids == [1, 2, 3]


def test_tokenless_terminal_and_special_tokens_are_not_lost():
    first = next(chunks())
    terminal = replace(first, token_ids=(), token_offset=1, finished=True, finish_reason="eos")
    coalescer = StreamCoalescer(8)
    assert coalescer.push(first) == first
    final = coalescer.push(terminal)
    assert final.finished and final.token_ids == () and final.delta_text == ""


@pytest.mark.parametrize("interval", [0, -1, True, 1.5, "2", None])
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        StreamOptions(interval=interval)
    with pytest.raises(ValueError):
        StreamCoalescer(interval)


def test_versions_validate_without_silent_interpretation():
    event = stream_payload(next(chunks()))
    for changes in ({"version": 3}, {"version": True}, {"token_offset": 5}, {"text_offset": 1}):
        with pytest.raises(ValueError):
            StreamAccumulator().update({**event, **changes})
    state = StreamAccumulator()
    state.update(event)
    with pytest.raises(ValueError, match="request_id"):
        state.update({**event, "request_id": "another"})
    with pytest.raises(ValueError, match="snapshot"):
        StreamAccumulator().update({**event, "version": 1, "text": "bad"})
    with pytest.raises(ValueError):
        StreamOptions(format="sse")
    with pytest.raises(ValueError):
        stream_payload(next(chunks()), format="sse")


def test_text_pipe_appends_once_and_rejects_rewrites():
    output = io.StringIO()
    renderer = TextRenderer(output)
    for text in ("", "中", "中文", "中文"):
        renderer.update(text)
    renderer.update("中文。", finished=True)
    renderer.update("中文。", finished=True)
    assert output.getvalue() == "中文。\n"
    renderer = TextRenderer(io.StringIO())
    renderer.update("old")
    with pytest.raises(TextRewriteError, match="jsonl"):
        renderer.update("new")


def test_terminal_can_redraw_a_text_replacement():
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    output = Terminal()
    renderer = TextRenderer(output)
    renderer.update("one")
    renderer.update("two", finished=True)
    assert output.getvalue() == "\x1b[sone\x1b[u\x1b[Jtwo\n"


@pytest.mark.parametrize("format", ["text", "jsonl", "legacy-jsonl"])
def test_cli_modes_close_engine_and_keep_stdout_parseable(monkeypatch, capsys, format):
    class FakeEngine:
        closed = False
        iterator_closed = False

        def generate_stream(self, *args, **kwargs):
            try:
                yield from chunks()
            finally:
                self.iterator_closed = True

        def close(self):
            self.closed = True

    engine = FakeEngine()
    monkeypatch.setattr(cli.Engine, "from_pretrained", lambda args: engine)
    assert cli.main([
        "--model", "unused", "--stream", "--stream-format", format, "--stream-interval", "4",
    ]) == 0
    out, err = capsys.readouterr()
    assert not err and engine.closed and engine.iterator_closed
    if format == "text":
        assert out == "中文。！\n"
    else:
        events = [json.loads(line) for line in out.splitlines()]
        assert len(events) == 3
        assert ("text" in events[0]) == (format == "legacy-jsonl")
        state = StreamAccumulator()
        for event in events:
            state.update(event)
        assert state.text == "中文。！" and state.finished


def test_cli_pipe_rewrite_cancels_and_reports_to_stderr(monkeypatch, capsys):
    closed = []

    class FakeEngine:
        def generate_stream(self, *args, **kwargs):
            try:
                first = replace(next(chunks()), text="old", delta_text="old")
                yield first
                yield replace(first, token_offset=1, text="new", delta_text="new")
                pytest.fail("rewrite must close the iterator")
            finally:
                closed.append("iterator")

        def close(self):
            closed.append("engine")

    monkeypatch.setattr(cli.Engine, "from_pretrained", lambda args: FakeEngine())
    assert cli.main(["--model", "unused", "--stream", "--stream-format", "text"]) == 1
    out, err = capsys.readouterr()
    assert out == "old" and "jsonl" in err and closed == ["iterator", "engine"]


def test_cli_invalid_options_fail_before_model_load(monkeypatch):
    monkeypatch.setattr(cli.Engine, "from_pretrained", lambda args: pytest.fail("must not load"))
    for options in (["--stream-interval", "0"], ["--json", "--stream"]):
        with pytest.raises(SystemExit):
            cli.main(["--model", "unused", *options])
