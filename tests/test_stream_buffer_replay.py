"""Regression test: ``server.stream_buffer_full`` on the translated relay path.

Question under test: when a stream hits ``stream_buffer_full`` and the request
has to be translated (client dialect != upstream dialect), are the buffered
upstream chunks replayed twice to the client?

The whole upstream response is drained into ``buffered`` before commit. Both
relay paths must then deliver exactly those bytes, once, in order:

* native path:      ``itertools.chain(prefix, rest)`` with ``rest == iter(())``
* translated path:  ``_translated_stream_response(..., prefix=join(buffered))``
                    over a replay object that must yield nothing

This test drives the translated path (Anthropic client, OpenAI-style upstream)
with three distinct content chunks and asserts each one reaches the client
exactly once, in order, as text deltas.

It checks both stream shapes on purpose:

* a stream ending with ``data: [DONE]`` -- the usual one
* a stream ending at ``finish_reason`` with no ``[DONE]`` -- also legal

The second shape matters: an SSE parser stops at ``[DONE]``, so a duplicated
buffer can look harmless when the sentinel is present, and only doubles the
client's text when it is absent.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from llmproxy.dialects import get_inbound

CANDS = [("p1", {"base_url": "http://p1.example/v1", "api_key": "k"}, "m1")]

# Distinct, non-overlapping markers so a duplicated byte run is unambiguous.
UPSTREAM_TEXT = ["Alpha-01 ", "Bravo-02 ", "Charlie-03"]


def _load_server(monkeypatch, tmp_path: Path, server_block: dict | None = None):
    cfg = {
        "providers": {
            "p1": {"base_url": "http://p1.example/v1", "api_key": "k",
                   "model_filter": None},
        },
        "believed_free": [],
        "model_reasoning": {},
        "model_capabilities": {},
        "free_limits": {},
        "server": {
            "host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
            "request_timeout": 5, "stream_timeout": 5, **(server_block or {}),
        },
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    monkeypatch.setenv("LLMPROXY_CONFIG", str(p))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    server_mod._reset_usage()
    server_mod._reset_toolcall_health()
    return server_mod


class FakeStreamResp:
    """Minimal stand-in for a requests.Response holding an SSE stream."""

    def __init__(self, chunks):
        self.status_code = 200
        self._chunks = list(chunks)
        self.content = b""
        self.headers = {"Content-Type": "text/event-stream"}

    def iter_content(self, chunk_size=None):
        yield from self._chunks

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def _delta_frame(delta, finish=None) -> bytes:
    return _sse({"id": "s", "choices": [{"index": 0, "delta": delta,
                                         "finish_reason": finish}]})


def _upstream_stream(terminal: bytes) -> list[bytes]:
    frames = [_delta_frame({"role": "assistant"})]
    frames += [_delta_frame({"content": text}) for text in UPSTREAM_TEXT]
    frames += [_delta_frame({}, "stop")]
    if terminal:
        frames.append(terminal)
    return frames


def _run_once(server, monkeypatch, terminal: bytes) -> tuple[str, list[str]]:
    monkeypatch.setattr(
        server.requests, "post",
        lambda url, **kw: FakeStreamResp(_upstream_stream(terminal)),
    )
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", CANDS, {"messages": []}, 5,
            inbound=get_inbound("anthropic"),
        )
        body = b"".join(resp.response).decode("utf-8")
    return body, _client_text_deltas(body)


def _client_text_deltas(body: str) -> list[str]:
    """Extract the Anthropic text deltas the client actually received."""
    texts = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta":
                texts.append(delta.get("text") or "")
    return texts


def test_translated_relay_replays_buffered_chunks_exactly_once(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"stream_buffer_full": True})
    expected = "".join(UPSTREAM_TEXT)

    for terminal in (b"data: [DONE]\n\n", b""):
        label = "with [DONE]" if terminal else "without [DONE]"
        body, deltas = _run_once(server, monkeypatch, terminal)
        received = "".join(deltas)

        # The whole point: each upstream chunk appears once, in order, and nothing more.
        assert received == expected, (
            f"{label}: client text {received!r} != upstream text {expected!r}; "
            f"text deltas seen: {deltas!r}"
        )
        assert len(deltas) == len(UPSTREAM_TEXT), (
            f"{label}: {len(UPSTREAM_TEXT)} upstream content chunks produced "
            f"{len(deltas)} client text deltas (duplication on replay?)"
        )
        for marker in UPSTREAM_TEXT:
            assert body.count(marker.strip()) == 1, (
                f"{label}: {marker.strip()!r} reached the client "
                f"{body.count(marker.strip())} times"
            )
        assert body.count("event: message_stop") == 1
