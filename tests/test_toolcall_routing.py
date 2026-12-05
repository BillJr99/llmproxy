"""Server integration of tool-call repair: validation, retry, failover, demotion.

Covers the incident shape: a flagship candidate answers a tool request with
DeepSeek DSML in the text or with an empty ``{}`` arguments object. The proxy
must repair the first, and retry then fail over on the second before anything
reaches the client.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import requests
from flask import Response

from llmproxy.dialects import get_inbound, get_outbound

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]
PAYLOAD = {"messages": [{"role": "user", "content": "list files"}], "tools": TOOLS}

CANDS = [
    ("p1", {"base_url": "http://p1.example/v1", "api_key": "k"}, "m1"),
    ("p2", {"base_url": "http://p2.example/v1", "api_key": "k"}, "m2"),
]

DSML = (
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜function_calls>"
)


def _load_server(monkeypatch, tmp_path: Path, server_block: dict | None = None):
    cfg = {
        "providers": {
            "p1": {"base_url": "http://p1.example/v1", "api_key": "k", "model_filter": None},
            "p2": {"base_url": "http://p2.example/v1", "api_key": "k", "model_filter": None},
        },
        "believed_free": [],
        "model_reasoning": {},
        "model_capabilities": {},
        "free_limits": {},
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
                   "request_timeout": 5, "stream_timeout": 5, **(server_block or {})},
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


@pytest.fixture
def server(monkeypatch, tmp_path: Path):
    return _load_server(monkeypatch, tmp_path)


def _completion(content=None, tool_args=None):
    msg = {"role": "assistant", "content": content}
    finish = "stop"
    if tool_args is not None:
        msg["tool_calls"] = [{"id": "c", "type": "function",
                              "function": {"name": "bash", "arguments": tool_args}}]
        finish = "tool_calls"
    return json.dumps({"id": "x", "object": "chat.completion",
                       "choices": [{"index": 0, "message": msg, "finish_reason": finish}]}).encode()


# ── non-streaming ───────────────────────────────────────────────────────────

def test_nonstream_dsml_repaired_in_place(server, monkeypatch):
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_completion(DSML), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    with server.app.test_request_context():
        resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5,
                                                   route_reason="flagship_scored")
    body = json.loads(resp.get_data())
    msg = body["choices"][0]["message"]
    assert calls == ["p1"]
    assert msg["content"] is None
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
    assert body["choices"][0]["finish_reason"] == "tool_calls"


def test_nonstream_empty_args_retried_same_route_then_ok(server, monkeypatch):
    seq = iter([_completion(tool_args="{}"), _completion(tool_args='{"command": "ls"}')])
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(next(seq), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    with server.app.test_request_context():
        resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5,
                                                   route_reason="flagship_scored")
        reason = server.g.llmproxy_route_reason
    assert calls == ["p1", "p1"]
    assert resp.status_code == 200
    assert "toolcall_invalid=p1/m1" in reason
    assert "failover" not in reason


def test_nonstream_invalid_twice_fails_over(server, monkeypatch):
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        if pn == "p1":
            return Response(_completion(tool_args=""), status=200, content_type="application/json")
        return Response(_completion(tool_args='{"command": "ls"}'), status=200,
                        content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    with server.app.test_request_context():
        resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5,
                                                   route_reason="flagship_scored")
        reason = server.g.llmproxy_route_reason
        selected = server.g.llmproxy_selected_model
    assert calls == ["p1", "p1", "p2"]
    assert selected == "p2/m2"
    body = json.loads(resp.get_data())
    assert json.loads(body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "command": "ls"}
    assert "failover#1" in reason


def test_nonstream_no_same_route_retry_after_a_failover(server, monkeypatch):
    """A candidate reached by failover is never retried in place.

    m1 misses a forced tool call (the existing capability failover); m2 then
    returns an invalid call. m2 must be tried exactly once: the walk is
    already a failover, so a same-route retry would hit one upstream twice.
    """
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(payload["model"])
        if payload["model"] == "m1":
            return Response(_completion("no call"), status=200, content_type="application/json")
        return Response(_completion(tool_args="{}"), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    forced = {**PAYLOAD, "tool_choice": "required"}
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, forced, 5)
    assert calls == ["m1", "m2"]
    assert resp.status_code == 200


def test_nonstream_failover_target_invalid_moves_on_without_retry(server, monkeypatch):
    three = CANDS + [("p3", {"base_url": "http://p3.example/v1", "api_key": "k"}, "m3")]
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(payload["model"])
        if payload["model"] == "m1":
            return Response(b'{"error": "boom"}', status=500, content_type="application/json")
        if payload["model"] == "m2":
            return Response(_completion(tool_args="{}"), status=200, content_type="application/json")
        return Response(_completion(tool_args='{"command": "ls"}'), status=200,
                        content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", three, PAYLOAD, 5)
    assert calls == ["m1", "m2", "m3"]


def test_stream_no_same_route_retry_after_a_failover(server, monkeypatch):
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        if "p1" in url:
            return FakeStreamResp([b'data: {"error":{"message":"down"}}\n\n'])
        return FakeStreamResp(_tool_stream(["{}"]))

    monkeypatch.setattr(server.requests, "post", fake_post)
    resp, _body, _reason = _run_stream(server)
    assert [("p1" in u) for u in posts] == [True, False]
    assert resp.status_code == 200


def test_nonstream_last_candidate_invalid_is_returned(server, monkeypatch):
    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        return Response(_completion(tool_args="{}"), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS[:1], PAYLOAD, 5)
    assert resp.status_code == 200


def test_nonstream_validation_can_be_disabled(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_validate": False})
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_completion(tool_args="{}"), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert calls == ["p1"]


def test_nonstream_repair_can_be_disabled(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_repair": False})

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        return Response(_completion(DSML), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert "DSML" in json.loads(resp.get_data())["choices"][0]["message"]["content"]


def test_nonstream_without_tools_untouched(server, monkeypatch):
    raw = _completion(DSML)

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        return Response(raw, status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS,
                                               {"messages": []}, 5)
    assert resp.get_data() == raw


# ── demotion ────────────────────────────────────────────────────────────────

def test_repeated_invalid_calls_demote_from_tools(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_demote_threshold": 2,
                                                   "toolcall_demote_cooldown_seconds": 300})
    assert server._capability_state("p1", "m1", "tools", {}) == server._CAP_UNKNOWN
    assert server._note_toolcall_result("p1", "m1", ["bad"]) is False
    assert server._note_toolcall_result("p1", "m1", ["bad"]) is True
    assert server._toolcall_demoted("p1", "m1")
    assert server._capability_state("p1", "m1", "tools", {}) == server._CAP_KNOWN_INCAPABLE
    # Only tool requests are affected, and other targets are not.
    assert server._capability_state("p1", "m1", "vision", {}) == server._CAP_UNKNOWN
    assert server._capability_state("p2", "m2", "tools", {}) == server._CAP_UNKNOWN
    # The general cooling key is untouched: non-tool requests still use it first.
    assert not server._is_candidate_saturated("p1", "m1")
    ordered, dropped = server._apply_capability_gate(CANDS, {"tools"}, {}, "t")
    assert [c[0] for c in ordered] == ["p2"] and dropped == 1


def test_demotion_disabled_by_zero_threshold(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_demote_threshold": 0})
    for _ in range(5):
        assert server._note_toolcall_result("p1", "m1", ["bad"]) is False
    assert not server._toolcall_demoted("p1", "m1")


def test_cycling_invalid_calls_feed_demotion(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_demote_threshold": 2})

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        if pn == "p1":
            return Response(_completion(tool_args="{}"), status=200, content_type="application/json")
        return Response(_completion(tool_args='{"command": "ls"}'), status=200,
                        content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert server._toolcall_demoted("p1", "m1")
    assert not server._toolcall_demoted("p2", "m2")


# ── streaming ───────────────────────────────────────────────────────────────

class FakeStreamResp:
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


def _sse(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def _delta_frame(delta, finish=None):
    return _sse({"id": "s", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


ROLE = _delta_frame({"role": "assistant"})
DONE = b"data: [DONE]\n\n"


def _tool_stream(args_fragments):
    frames = [ROLE, _delta_frame({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                                                  "function": {"name": "bash", "arguments": ""}}]})]
    for frag in args_fragments:
        frames.append(_delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": frag}}]}))
    frames += [_delta_frame({}, "tool_calls"), DONE]
    return frames


def _dsml_stream(size=7):
    frames = [ROLE]
    for i in range(0, len(DSML), size):
        frames.append(_delta_frame({"content": DSML[i:i + size]}))
    return frames + [_delta_frame({}, "stop"), DONE]


def _run_stream(server, cands=CANDS, payload=PAYLOAD, config=None):
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", cands, payload, 5, config=config,
            route_reason="flagship_scored",
        )
        body = b"".join(resp.response)
        reason = getattr(server.g, "llmproxy_route_reason", None)
    return resp, body, reason


def _chunks(body):
    out = []
    for part in body.split(b"\n\n"):
        if part.startswith(b"data: {"):
            out.append(json.loads(part[6:]))
    return out


def _stream_calls(body):
    calls = {}
    for c in _chunks(body):
        for ch in c.get("choices") or []:
            for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                entry = calls.setdefault(tc["index"], ["", ""])
                fn = tc.get("function") or {}
                entry[0] = fn.get("name") or entry[0]
                entry[1] += fn.get("arguments") or ""
    return [tuple(v) for _k, v in sorted(calls.items())]


def test_stream_dsml_rewritten_to_tool_calls(server, monkeypatch):
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(_dsml_stream())

    monkeypatch.setattr(server.requests, "post", fake_post)
    resp, body, _reason = _run_stream(server)
    assert resp.status_code == 200
    assert len(posts) == 1
    assert "DSML" not in body.decode()
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert b'"finish_reason":"tool_calls"' in body.replace(b" ", b"")
    assert body.rstrip().endswith(b"data: [DONE]")


def test_stream_invalid_call_retried_then_failed_over(server, monkeypatch):
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        if "p1" in url:
            return FakeStreamResp(_tool_stream(["{}"]))
        return FakeStreamResp(_tool_stream(['{"command"', ': "ls"}']))

    monkeypatch.setattr(server.requests, "post", fake_post)
    resp, body, reason = _run_stream(server)
    assert [("p1" in u) for u in posts] == [True, True, False]
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert "toolcall_invalid=p1/m1" in reason
    assert "failover#1" in reason


def test_stream_invalid_then_valid_on_retry(server, monkeypatch):
    seq = iter([_tool_stream([""]), _tool_stream(['{"command": "pwd"}'])])
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(next(seq))

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, reason = _run_stream(server)
    assert len(posts) == 2 and all("p1" in u for u in posts)
    assert _stream_calls(body) == [("bash", '{"command": "pwd"}')]
    assert "failover" not in reason


def test_stream_prose_first_commits_and_only_records(server, monkeypatch):
    frames = [ROLE, _delta_frame({"content": "Sure, running it now. "}),
              _delta_frame({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                                            "function": {"name": "bash", "arguments": "{}"}}]}),
              _delta_frame({}, "tool_calls"), DONE]
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(frames)

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, _reason = _run_stream(server)
    assert len(posts) == 1
    assert body.count(b"data: ") == len(frames)
    assert server._TOOLCALL_HEALTH.count(server._toolcall_key("p1", "m1"), 600) == 1


def test_stream_plain_text_reply_unchanged(server, monkeypatch):
    frames = [ROLE, _delta_frame({"content": "Hello"}), _delta_frame({"content": " world"}),
              _delta_frame({}, "stop"), DONE]
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(frames))
    _resp, body, _reason = _run_stream(server)
    assert body == b"".join(frames)


def test_stream_without_tools_untouched(server, monkeypatch):
    frames = _dsml_stream()
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(frames))
    _resp, body, _reason = _run_stream(server, payload={"messages": []})
    assert b"DSML" in body


def test_stream_last_candidate_invalid_still_served(server, monkeypatch):
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: FakeStreamResp(_tool_stream(["{}"])))
    resp, body, _reason = _run_stream(server, cands=CANDS[:1])
    assert resp.status_code == 200
    assert _stream_calls(body) == [("bash", "{}")]


def test_stream_anthropic_inbound_gets_tool_use(server, monkeypatch):
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(_dsml_stream()))
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", CANDS, PAYLOAD, 5,
            inbound=get_inbound("anthropic"), route_reason="flagship_scored",
        )
        body = b"".join(resp.response).decode()
    assert "tool_use" in body
    assert "DSML" not in body
    assert '\\"command\\"' in body or '"command"' in body


# ── review fix round 1 (PR #193): codex and agy findings ───────────────────


class HangingStreamResp(FakeStreamResp):
    """Sends its frames, then keeps the connection open until *release*."""

    def __init__(self, chunks, release: threading.Event):
        super().__init__(chunks)
        self._release = release

    def iter_content(self, chunk_size=None):
        yield from self._chunks
        self._release.wait(10)
        raise requests.exceptions.ReadTimeout("read timed out after the stream ended")


class OneShotStreamResp(FakeStreamResp):
    """Like requests.Response: a second iter_content on a consumed body fails."""

    def __init__(self, chunks):
        super().__init__(chunks)
        self._gen = None

    def iter_content(self, chunk_size=None):
        if self._gen is not None:
            raise requests.exceptions.StreamConsumedError()
        self._gen = iter(list(self._chunks))
        return self._gen


def _tool_opening():
    return [ROLE, _delta_frame({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                                                "function": {"name": "bash", "arguments": ""}}]})]


USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def _tool_stream_with_usage(args_fragments):
    frames = _tool_stream(args_fragments)
    return frames[:-1] + [_sse({"id": "s", "choices": [], "usage": USAGE}), DONE]


# codex 4 / agy 1: the hold honors semantic completion and a wall-clock bound

def test_stream_hold_stops_at_done_without_eof(server, monkeypatch):
    release = threading.Event()
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return HangingStreamResp(_tool_stream(['{"command": "ls"}']), release)

    monkeypatch.setattr(server.requests, "post", fake_post)
    started = time.monotonic()
    try:
        resp, body, _reason = _run_stream(server)
    finally:
        release.set()
    assert time.monotonic() - started < 3
    assert len(posts) == 1
    assert resp.status_code == 200
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert b"error" not in body
    assert body.rstrip().endswith(b"data: [DONE]")


def test_hold_wall_clock_bound_on_silent_upstream(server):
    release = threading.Event()

    def silent():
        release.wait(10)
        yield DONE

    buffered = _tool_opening()
    started = time.monotonic()
    decision, detail, rest = server._hold_tool_stream(
        silent(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=0.3,
    )
    elapsed = time.monotonic() - started
    release.set()
    assert (decision, detail) == ("tool", "partial")
    assert elapsed < 2
    # Nothing read by the helper thread is lost: the relay continues from rest.
    assert list(rest) == [DONE]


def test_hold_zero_seconds_reads_nothing(server):
    reads = []

    def upstream():
        reads.append(1)
        yield DONE

    buffered = _tool_opening()
    decision, detail, rest = server._hold_tool_stream(
        upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=0,
    )
    assert (decision, detail) == ("tool", "partial")
    assert reads == []
    assert list(rest) == [DONE]


def test_hold_finish_then_silence_completes_after_grace(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)
    release = threading.Event()

    def upstream():
        yield _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]})
        yield _delta_frame({}, "tool_calls")
        release.wait(10)

    buffered = _tool_opening()
    started = time.monotonic()
    decision, detail, _rest = server._hold_tool_stream(
        upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=30,
    )
    release.set()
    assert (decision, detail) == ("tool", "complete")
    assert time.monotonic() - started < 2
    assert server._stream_toolcall_problems(
        buffered, get_outbound(None), server._toolcall_policy(PAYLOAD, "chat/completions")
    ) == ([], False)


# codex 7 / agy 2: one invalid response is counted once

def test_stream_invalid_response_counted_once(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_same_route_retries": 0,
                                                   "toolcall_demote_threshold": 2})
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: FakeStreamResp(_tool_stream(["{}"])))
    _resp, body, _reason = _run_stream(server, cands=CANDS[:1])
    assert _stream_calls(body) == [("bash", "{}")]
    assert server._TOOLCALL_HEALTH.count(server._toolcall_key("p1", "m1"), 600) == 1
    assert not server._toolcall_demoted("p1", "m1")


def test_stream_translated_invalid_response_counted_once(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_same_route_retries": 0,
                                                   "toolcall_demote_threshold": 2})
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: FakeStreamResp(_tool_stream(["{}"])))
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", CANDS[:1], PAYLOAD, 5, inbound=get_inbound("anthropic"),
        )
        b"".join(resp.response)
    assert server._TOOLCALL_HEALTH.count(server._toolcall_key("p1", "m1"), 600) == 1
    assert not server._toolcall_demoted("p1", "m1")


# agy 2: a fully read response is never re-read from the exhausted upstream

@pytest.mark.parametrize("frames", [
    [ROLE, _delta_frame({"content": "\n"}), _delta_frame({}, "stop"), DONE],
    [ROLE, _delta_frame({"content": "Hello there"}), _delta_frame({}, "stop"), DONE],
    _tool_stream(['{"command": "ls"}']),
])
def test_stream_translated_relay_after_hold_reads_upstream_once(server, monkeypatch, frames):
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return OneShotStreamResp(frames)

    monkeypatch.setattr(server.requests, "post", fake_post)
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", CANDS, PAYLOAD, 5, inbound=get_inbound("anthropic"),
        )
        body = b"".join(resp.response).decode()
    assert len(posts) == 1
    assert "StreamConsumed" not in body and "Upstream error" not in body
    assert "message_stop" in body


# agy 4: repair and validation are independent switches

def test_nonstream_validation_works_with_repair_off(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_repair": False})
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        if pn == "p1":
            return Response(_completion(tool_args="{}"), status=200, content_type="application/json")
        return Response(_completion(tool_args='{"command": "ls"}'), status=200,
                        content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert calls == ["p1", "p1", "p2"]


def test_stream_validation_works_with_repair_off(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_repair": False})
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        if "p1" in url:
            return FakeStreamResp(_tool_stream(["{}"]))
        return FakeStreamResp(_dsml_stream())

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, _reason = _run_stream(server)
    assert [("p1" in u) for u in posts] == [True, True, False]
    # Repair is off: the DSML text reaches the client as it was.
    assert "DSML" in body.decode()


def test_validate_off_repairs_but_never_counts(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_validate": False})
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_completion(tool_args="{}"), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert calls == ["p1"]
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: FakeStreamResp(_tool_stream(["{}"])))
    _resp, _body, _reason = _run_stream(server)
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(_dsml_stream()))
    _resp, body, _reason = _run_stream(server)
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert server._TOOLCALL_HEALTH.count(server._toolcall_key("p1", "m1"), 600) == 0


# codex 5 / agy 6: stream_buffer_full validates, and replays once

def test_stream_buffer_full_validates_tool_calls(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"stream_buffer_full": True})
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        if "p1" in url:
            return FakeStreamResp(_tool_stream(["{}"]))
        return FakeStreamResp(_tool_stream(['{"command": "ls"}']))

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, reason = _run_stream(server)
    assert [("p1" in u) for u in posts] == [True, True, False]
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert "toolcall_invalid=p1/m1" in reason


def test_stream_buffer_full_translated_replays_once(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"stream_buffer_full": True})
    frames = [ROLE, _delta_frame({"content": "Hello"}), _delta_frame({"content": " world"}),
              _delta_frame({}, "stop"), DONE]
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(frames))
    with server.app.test_request_context():
        resp = server._proxy_cycling_streaming(
            "chat/completions", "t", CANDS, {"messages": []}, 5, inbound=get_inbound("anthropic"),
        )
        body = b"".join(resp.response).decode()
    assert body.count('"Hello"') == 1
    assert body.count("event: message_stop") == 1


# codex 6: a discarded held attempt is charged exactly once

def test_stream_discarded_attempt_charged_once(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_same_route_retries": 0})
    charged = []
    real = server._record_usage

    def spy(provider_name, upstream_model, **kw):
        charged.append((provider_name, upstream_model, kw.get("usage")))
        return real(provider_name, upstream_model, **kw)

    monkeypatch.setattr(server, "_record_usage", spy)

    def fake_post(url, **kw):
        if "p1" in url:
            return FakeStreamResp(_tool_stream_with_usage(["{}"]))
        return FakeStreamResp(_tool_stream(['{"command": "ls"}']))

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, _reason = _run_stream(server)
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    p1 = [c for c in charged if c[0] == "p1"]
    assert len(p1) == 1
    assert p1[0][2]["completion_tokens"] == 7


# codex 11 / agy 5: same-route retries above one are honoured

def test_nonstream_two_same_route_retries(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_same_route_retries": 2})
    seq = iter([_completion(tool_args="{}"), _completion(tool_args=""),
                _completion(tool_args='{"command": "ls"}')])
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(next(seq), status=200, content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    with server.app.test_request_context():
        server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5,
                                            route_reason="flagship_scored")
        reason = server.g.llmproxy_route_reason
    assert calls == ["p1", "p1", "p1"]
    assert "failover" not in reason


def test_stream_two_same_route_retries(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"toolcall_same_route_retries": 2})
    seq = iter([_tool_stream(["{}"]), _tool_stream([""]), _tool_stream(['{"command": "pwd"}'])])
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(next(seq))

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, reason = _run_stream(server)
    assert len(posts) == 3 and all("p1" in u for u in posts)
    assert _stream_calls(body) == [("bash", '{"command": "pwd"}')]
    assert "failover" not in reason


# codex 1: tool_choice limits recovery on the server paths

def test_nonstream_tool_choice_none_keeps_markup_as_text(server, monkeypatch):
    monkeypatch.setattr(server, "_proxy_request", lambda *a, **k: Response(
        _completion(DSML), status=200, content_type="application/json"))
    resp = server._proxy_cycling_non_streaming(
        "chat/completions", "t", CANDS, {**PAYLOAD, "tool_choice": "none"}, 5)
    msg = json.loads(resp.get_data())["choices"][0]["message"]
    assert "DSML" in msg["content"] and "tool_calls" not in msg


def test_nonstream_named_tool_choice_recovers_only_that_tool(server, monkeypatch):
    tools = TOOLS + [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    payload = {**PAYLOAD, "tools": tools,
               "tool_choice": {"type": "function", "function": {"name": "read"}}}
    monkeypatch.setattr(server, "_proxy_request", lambda *a, **k: Response(
        _completion(DSML), status=200, content_type="application/json"))
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS[1:], payload, 5)
    msg = json.loads(resp.get_data())["choices"][0]["message"]
    assert "tool_calls" not in msg and "DSML" in msg["content"]


def test_stream_tool_choice_none_keeps_markup_as_text(server, monkeypatch):
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(_dsml_stream())

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, _reason = _run_stream(server, payload={**PAYLOAD, "tool_choice": "none"})
    assert len(posts) == 1
    assert "DSML" in body.decode()
    assert _stream_calls(body) == []


# codex 8: malformed native envelopes are invalid; id/type fills reach the client

def test_nonstream_non_object_function_is_invalid(server, monkeypatch):
    bad = json.dumps({"id": "x", "object": "chat.completion", "choices": [{
        "index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "c", "type": "function", "function": "bash"}]}}]}).encode()
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        if pn == "p1":
            return Response(bad, status=200, content_type="application/json")
        return Response(_completion(tool_args='{"command": "ls"}'), status=200,
                        content_type="application/json")

    monkeypatch.setattr(server, "_proxy_request", fake)
    server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    assert calls == ["p1", "p1", "p2"]


def test_nonstream_missing_id_is_filled_in_the_body(server, monkeypatch):
    body = json.dumps({"id": "x", "object": "chat.completion", "choices": [{
        "index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None,
                    "tool_calls": [{"function": {"name": "bash",
                                                 "arguments": '{"command": "ls"}'}}]}}]}).encode()
    monkeypatch.setattr(server, "_proxy_request", lambda *a, **k: Response(
        body, status=200, content_type="application/json"))
    resp = server._proxy_cycling_non_streaming("chat/completions", "t", CANDS, PAYLOAD, 5)
    call = json.loads(resp.get_data())["choices"][0]["message"]["tool_calls"][0]
    assert call["id"].startswith("call_") and call["type"] == "function"


def test_stream_double_encoded_native_args_repaired_when_held(server, monkeypatch):
    frames = _tool_stream(['"{\\"command\\": ', '\\"ls\\"}"'])
    posts = []

    def fake_post(url, **kw):
        posts.append(url)
        return FakeStreamResp(frames)

    monkeypatch.setattr(server.requests, "post", fake_post)
    _resp, body, _reason = _run_stream(server)
    assert len(posts) == 1
    calls = _stream_calls(body)
    assert len(calls) == 1 and json.loads(calls[0][1]) == {"command": "ls"}


# ── review fix round 2 (PR #193): codex review2 and agy review2 ─────────────

ANTH = get_outbound("anthropic")
RESP_OUT = get_outbound("responses")


def _ev(name, obj):
    return f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode()


def _anth_opening():
    return [
        _ev("message_start", {"type": "message_start",
                              "message": {"model": "m", "usage": {"input_tokens": 5}}}),
        _ev("content_block_start", {"type": "content_block_start", "index": 0,
                                    "content_block": {"type": "tool_use", "id": "t1",
                                                      "name": "bash", "input": {}}}),
    ]


def _anth_args(text):
    return _ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                       "delta": {"type": "input_json_delta", "partial_json": text}})


def _anth_end():
    return [
        _ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                              "usage": {"output_tokens": 7}}),
        _ev("message_stop", {"type": "message_stop"}),
    ]


def _policy(server, payload=PAYLOAD):
    return server._toolcall_policy(payload, "chat/completions")


# codex2 1: Anthropic tool_choice none survives canonicalization

def test_anthropic_tool_choice_none_disables_recovery(server):
    body = {"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "bash", "input_schema": TOOLS[0]["function"]["parameters"]}],
            "tool_choice": {"type": "none"}}
    canonical = get_inbound("anthropic").to_canonical_request(body)
    assert canonical.get("tool_choice") == "none"
    policy = _policy(server, canonical)
    assert policy.recover == {}
    example = '{"name": "bash", "arguments": {"command": "ls"}}'
    out, _notes, _problems = server._repair_completion_body(_completion(example), policy)
    msg = json.loads(out)["choices"][0]["message"]
    assert msg["content"] == example
    assert not msg.get("tool_calls")


# codex2 2 / agy2 3: native end markers are read from parsed events

def test_hold_argument_text_naming_end_marker_is_not_terminal(server):
    buffered = _anth_opening()
    frames = [_anth_args('{"command": "echo message_stop response.completed'),
              _anth_args(' done"}'), *_anth_end()]
    decision, detail, _rest = server._hold_tool_stream(
        iter(frames), buffered, ANTH, max_bytes=10**6, max_seconds=5,
    )
    assert (decision, detail) == ("tool", "complete")
    assert buffered[-1] == frames[-1]
    assert server._stream_toolcall_problems(buffered, ANTH, _policy(server)) == ([], False)


def test_hold_responses_completed_waits_for_its_data_line(server):
    release = threading.Event()
    opening = [
        _ev("response.created", {"type": "response.created", "response": {"model": "m"}}),
        _ev("response.output_item.added", {
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": ""}}),
    ]
    completed = json.dumps({"type": "response.completed", "response": {
        "model": "m", "status": "completed",
        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}}})

    def upstream():
        yield _ev("response.function_call_arguments.delta", {
            "type": "response.function_call_arguments.delta", "output_index": 0,
            "delta": '{"command": "ls"}'})
        yield b"event: response.completed\n"
        yield f"data: {completed}\n\n".encode()
        release.wait(10)

    buffered = list(opening)
    try:
        decision, detail, _rest = server._hold_tool_stream(
            upstream(), buffered, RESP_OUT, max_bytes=10**6, max_seconds=5,
        )
    finally:
        release.set()
    assert (decision, detail) == ("tool", "complete")
    assert b'"usage"' in b"".join(buffered)


# codex2 3 / agy2 2: the synthetic finish of a partial native copy is not a finish

def test_hold_anthropic_slow_arguments_not_cut_by_grace(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)

    def upstream():
        time.sleep(0.6)
        yield _anth_args('{"command": "ls"}')
        yield from _anth_end()

    buffered = _anth_opening()
    decision, detail, _rest = server._hold_tool_stream(
        upstream(), buffered, ANTH, max_bytes=10**6, max_seconds=5,
    )
    assert (decision, detail) == ("tool", "complete")
    assert server._stream_toolcall_problems(buffered, ANTH, _policy(server)) == ([], False)


# codex2 3 / agy2 1: after the grace period the relay does not wait on the socket

def test_stream_finish_then_silence_relay_ends_after_grace(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)
    release = threading.Event()
    frames = _tool_stream(['{"command": "ls"}'])[:-1]  # no [DONE], connection stays open
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: HangingStreamResp(frames, release))
    started = time.monotonic()
    try:
        _resp, body, _reason = _run_stream(server, cands=CANDS[:1])
    finally:
        release.set()
    assert time.monotonic() - started < 3
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]
    assert b"timed out" not in body and b"error" not in body


# codex2 3: the opening window is wall-clock bounded for a tool request

def test_open_window_bounded_on_silent_preamble(server):
    release = threading.Event()
    later = _delta_frame({"content": "hi"})

    class Resp(FakeStreamResp):
        def iter_content(self, chunk_size=None):
            yield ROLE
            release.wait(10)
            yield later

    started = time.monotonic()
    error_body, buffered, rest, reason = server._open_stream_window(
        Resp([]), get_outbound(None), max_bytes=10**6, max_seconds=0.3, bounded=True,
    )
    elapsed = time.monotonic() - started
    release.set()
    assert elapsed < 2
    assert (error_body, buffered, reason) == (None, [ROLE], "budget")
    assert list(rest) == [later]


# codex2 4: the helper thread never reads past the end marker

def test_prefetch_does_not_read_after_done(server, monkeypatch):
    readers = []

    class Capture(server._PrefetchIter):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            readers.append(self)

    monkeypatch.setattr(server, "_PrefetchIter", Capture)
    release = threading.Event()
    after = []

    def upstream():
        yield _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]})
        yield _delta_frame({}, "tool_calls")
        yield DONE
        after.append("read after [DONE]")
        release.wait(10)

    try:
        decision, detail, rest = server._hold_tool_stream(
            upstream(), _tool_opening(), get_outbound(None), max_bytes=10**6, max_seconds=5,
        )
        assert (decision, detail) == ("tool", "complete")
        assert list(rest) == []
        for r in readers:
            r._thread.join(1)
        assert after == []
        assert readers and not any(r._thread.is_alive() for r in readers)
    finally:
        release.set()


# codex2 5: full-buffer mode keeps the remainder past the byte cap

def test_stream_buffer_full_cap_keeps_remainder(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, {"stream_buffer_full": True,
                                                   "stream_buffer_max_bytes": 400})
    args = '{"command": "' + "x" * 600 + '"}'
    frags = [args[i:i + 50] for i in range(0, len(args), 50)]
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kw: FakeStreamResp(_tool_stream(frags)))
    _resp, body, _reason = _run_stream(server, cands=CANDS[:1])
    assert _stream_calls(body) == [("bash", args)]
    assert b'"finish_reason":"tool_calls"' in body.replace(b" ", b"")
    assert body.rstrip().endswith(b"data: [DONE]")


# codex2 6: structured JSON output streams through intact

def test_stream_json_schema_text_reaches_client(server, monkeypatch):
    text = '{"type": ["string", "null"], "description": "x"}'
    frames = [ROLE, _delta_frame({"content": text}), _delta_frame({}, "stop"), DONE]
    monkeypatch.setattr(server.requests, "post", lambda url, **kw: FakeStreamResp(frames))
    _resp, body, _reason = _run_stream(server, cands=CANDS[:1])
    got = "".join((c["choices"][0]["delta"].get("content") or "")
                  for c in _chunks(body) if c.get("choices"))
    assert got == text


# codex2 7: a repair error never hides validation

def test_repair_body_malformed_native_name_is_a_problem(server):
    body = json.dumps({"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "a", "type": "function", "function": {"name": [], "arguments": "{}"}}]}}]}).encode()
    _out, _notes, problems = server._repair_completion_body(body, _policy(server))
    assert problems == ["tool call has no function name"]


def test_repair_body_normalizer_crash_still_validates(server, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("normalizer bug")

    monkeypatch.setattr(server._toolcall, "normalize_completion", boom)
    _out, _notes, problems = server._repair_completion_body(_completion(tool_args="{}"), _policy(server))
    assert problems == ["bash: missing required argument 'command'"]


# ── review fix round 3 (PR #193): codex review3 findings ───────────────────



def _choice_frame(index, delta, finish=None):
    return _sse({"id": "s", "choices": [{"index": index, "delta": delta, "finish_reason": finish}]})


class _SilentSSEServer:
    """A real HTTP server on loopback: sends *frames* chunked, then stays silent."""

    def __init__(self, frames):
        self._frames = frames
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}/"
        self.conns = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        try:
            conn, _ = self._sock.accept()
        except OSError:
            return
        self.conns.append(conn)
        conn.recv(65536)
        out = [b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
               b"Transfer-Encoding: chunked\r\n\r\n"]
        for f in self._frames:
            out.append(f"{len(f):x}\r\n".encode() + f + b"\r\n")
        conn.sendall(b"".join(out))  # and then nothing: the connection stays open

    def shutdown(self):
        for c in self.conns:
            with contextlib.suppress(OSError):
                c.shutdown(socket.SHUT_RDWR)
            c.close()
        self._sock.close()




# codex3 1: closing a held response never blocks on a reader stuck in a socket read

def test_held_close_does_not_block_on_reading_socket(server):
    upstream = _SilentSSEServer([ROLE])
    try:
        resp = requests.get(upstream.url, stream=True, timeout=30)
        reader = server._PrefetchIter(resp.iter_content(chunk_size=None))
        assert reader.get(5)[0] == "chunk"
        time.sleep(0.3)  # the helper thread is now blocked in a socket read
        held = server._HeldUpstream(resp, reader)
        closed = threading.Event()
        threading.Thread(target=lambda: (held.close(), closed.set()), daemon=True).start()
        assert closed.wait(3), "close blocked on the reading socket"
        reader._thread.join(3)
        assert not reader._thread.is_alive(), "helper thread still blocked in its read"
    finally:
        upstream.shutdown()


def test_stream_finish_then_silent_real_socket_request_ends(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)
    frames = _tool_stream(['{"command": "ls"}'])[:-1]  # no [DONE], socket stays open
    upstream = _SilentSSEServer(frames)
    session = requests.Session()

    def fake_post(url, **kw):
        return session.get(upstream.url, stream=True, timeout=30)

    monkeypatch.setattr(server.requests, "post", fake_post)
    result = {}

    def run():
        result["out"] = _run_stream(server, cands=CANDS[:1])

    worker = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    worker.start()
    try:
        worker.join(5)
        assert not worker.is_alive(), "request hung on the open upstream socket"
    finally:
        upstream.shutdown()
        worker.join(5)
        session.close()
    assert time.monotonic() - started < 6
    _resp, body, _reason = result["out"]
    assert _stream_calls(body) == [("bash", '{"command": "ls"}')]


# codex3 3: grace is cancelled when another choice opens

def test_hold_grace_cleared_when_another_choice_opens(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 1.0)

    def upstream():
        yield _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]})
        yield _delta_frame({}, "tool_calls")
        yield _choice_frame(1, {"role": "assistant", "tool_calls": [
            {"index": 0, "id": "c2", "type": "function", "function": {"name": "bash", "arguments": ""}}]})
        time.sleep(1.5)
        yield _choice_frame(1, {"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "pwd"}'}}]})
        yield _choice_frame(1, {}, "tool_calls")
        yield DONE

    buffered = _tool_opening()
    decision, detail, rest = server._hold_tool_stream(
        upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=5,
    )
    assert (decision, detail) == ("tool", "complete")
    assert b"pwd" in b"".join(buffered) + b"".join(rest)


# codex3 3: with n=2 requested, one finished choice does not start the grace

def test_hold_waits_for_every_requested_choice(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)

    def upstream():
        yield _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]})
        yield _delta_frame({}, "tool_calls")
        time.sleep(0.6)
        yield _choice_frame(1, {"role": "assistant", "tool_calls": [
            {"index": 0, "id": "c2", "type": "function",
             "function": {"name": "bash", "arguments": '{"command": "pwd"}'}}]})
        yield _choice_frame(1, {}, "tool_calls")
        yield DONE

    buffered = _tool_opening()
    decision, detail, rest = server._hold_tool_stream(
        upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=5,
        choices=2,
    )
    assert (decision, detail) == ("tool", "complete")
    assert b"pwd" in b"".join(buffered) + b"".join(rest)


# codex3 4: the post-grace drain honors the byte cap

def test_hold_grace_drain_honors_byte_cap(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.0)
    usage = _sse({"id": "s", "choices": [], "usage": USAGE})
    n = 200

    def upstream():
        for _ in range(n):
            yield usage

    buffered = _tool_opening() + [
        _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]}),
        _delta_frame({}, "tool_calls"),
    ]
    start_bytes = sum(len(c) for c in buffered)
    start_len = len(buffered)
    cap = start_bytes + 3 * len(usage)
    reader = server._PrefetchIter(upstream())
    waited = time.monotonic() + 5
    while reader._q.qsize() < 10 and time.monotonic() < waited:
        time.sleep(0.01)  # let the helper queue well past the cap
    decision, detail, rest = server._hold_tool_stream(
        reader, buffered, get_outbound(None), max_bytes=cap, max_seconds=5,
    )
    assert decision == "tool"
    assert detail == "partial"
    assert sum(len(c) for c in buffered) <= cap + len(usage)
    assert (len(buffered) - start_len) + len(list(rest)) == n


def test_stream_n2_second_choice_reaches_client(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.2)

    class Lazy(FakeStreamResp):
        def iter_content(self, chunk_size=None):
            yield from _tool_opening()
            yield _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]})
            yield _delta_frame({}, "tool_calls")
            time.sleep(0.6)
            yield _choice_frame(1, {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "c2", "type": "function",
                 "function": {"name": "bash", "arguments": '{"command": "pwd"}'}}]})
            yield _choice_frame(1, {}, "tool_calls")
            yield DONE

    monkeypatch.setattr(server.requests, "post", lambda url, **kw: Lazy([]))
    _resp, body, _reason = _run_stream(server, cands=CANDS[:1], payload=dict(PAYLOAD, n=2))
    assert b"pwd" in body


# codex4 R3-3: an upstream that ignores n=2 is not inferred finished at the hold
# deadline: the hold returns partial with the live reader (the relay streams on),
# and closing that held response still never blocks on the open socket

def test_hold_deadline_partial_when_upstream_ignores_n(server):
    frames = _tool_stream(['{"command": "ls"}'])[:-1]  # choice 0 only, no [DONE]
    upstream = _SilentSSEServer(frames)
    session = requests.Session()
    try:
        resp = session.get(upstream.url, stream=True, timeout=30)
        chunks = resp.iter_content(chunk_size=None)
        buffered = [next(chunks)]
        started = time.monotonic()
        decision, detail, rest = server._hold_tool_stream(
            chunks, buffered, get_outbound(None), max_bytes=10**6, max_seconds=0.6,
            choices=2,
        )
        assert time.monotonic() - started < 3
        assert (decision, detail) == ("tool", "partial")
        assert isinstance(rest, server._PrefetchIter) and rest.reading
        closed = threading.Event()
        held = server._HeldUpstream(resp, rest)
        threading.Thread(target=lambda: (held.close(), closed.set()), daemon=True).start()
        assert closed.wait(3), "close blocked on the reader of an open socket"
        rest._thread.join(3)
        assert not rest._thread.is_alive()
    finally:
        upstream.shutdown()
        session.close()


def test_hold_complete_rest_keeps_the_reader_for_close(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.1)
    frames = _tool_stream(['{"command": "ls"}'])[:-1]
    upstream = _SilentSSEServer(frames)
    session = requests.Session()
    try:
        resp = session.get(upstream.url, stream=True, timeout=30)
        chunks = resp.iter_content(chunk_size=None)
        buffered = [next(chunks)]
        decision, detail, rest = server._hold_tool_stream(
            chunks, buffered, get_outbound(None), max_bytes=10**6, max_seconds=5,
        )
        assert (decision, detail) == ("tool", "complete")
        closed = threading.Event()
        held = server._HeldUpstream(resp, rest)
        threading.Thread(target=lambda: (held.close(), closed.set()), daemon=True).start()
        assert closed.wait(3), "close blocked on the hold's own reader"
    finally:
        upstream.shutdown()
        session.close()


# ── review fix round 4 (PR #193): codex review4 findings ───────────────────

_CHOICE1_CALL = [
    _choice_frame(1, {"role": "assistant", "tool_calls": [
        {"index": 0, "id": "c2", "type": "function",
         "function": {"name": "bash", "arguments": '{"command": "pwd"}'}}]}),
    _choice_frame(1, {}, "tool_calls"),
    DONE,
]


def _finished_choice0():
    return _tool_opening() + [
        _delta_frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls"}'}}]}),
        _delta_frame({}, "tool_calls"),
    ]


# R3-3: choice 1 of n=2 arrives after the hold deadline; the hold keeps the
# reader and returns partial, so the relay still delivers it (as 8bc0bf3d did)

def test_hold_deadline_keeps_reader_while_requested_choice_missing(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.1)
    release = threading.Event()

    def upstream():
        release.wait(10)
        yield from _CHOICE1_CALL

    buffered = _finished_choice0()
    started = time.monotonic()
    try:
        decision, detail, rest = server._hold_tool_stream(
            upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=0.5,
            choices=2,
        )
        assert time.monotonic() - started < 3
        assert (decision, detail) == ("tool", "partial")
    finally:
        release.set()
    assert b"pwd" in b"".join(rest)


# R3-3: a split event for choice 1 (its first half arrived before the deadline)
# still counts as a missing choice

def test_hold_deadline_split_event_for_later_choice_counts(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.1)
    release = threading.Event()
    first = _CHOICE1_CALL[0]
    half = len(first) // 2

    def upstream():
        yield first[:half]
        release.wait(10)
        yield first[half:]
        yield from _CHOICE1_CALL[1:]

    buffered = _finished_choice0()
    try:
        decision, detail, rest = server._hold_tool_stream(
            upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=0.5,
            choices=2,
        )
        assert (decision, detail) == ("tool", "partial")
    finally:
        release.set()
    whole = b"".join(buffered) + b"".join(rest)
    assert b"pwd" in whole and whole.count(first) == 1


# R3-3: with n=1, an event half received when the grace runs out is not the end:
# the hold keeps the reader so the rest of that event is relayed, not cut off

def test_hold_grace_keeps_reader_for_half_received_event(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 0.1)
    release = threading.Event()
    usage = _sse({"id": "s", "choices": [], "usage": USAGE})

    def upstream():
        yield usage[:10]
        release.wait(10)
        yield usage[10:]
        yield DONE

    buffered = _finished_choice0()
    try:
        decision, detail, rest = server._hold_tool_stream(
            upstream(), buffered, get_outbound(None), max_bytes=10**6, max_seconds=0.5,
        )
        assert (decision, detail) == ("tool", "partial")
    finally:
        release.set()
    assert usage in b"".join(buffered) + b"".join(rest)


class _FloodReader:
    """Stands in for a hold reader whose queue never runs dry (a fast upstream
    that keeps sending after every choice finished): ``get`` always has a chunk."""

    def __init__(self, server, item, stop, snapshot=64, limit=50_000_000):
        class Flood(server._PrefetchIter):
            def get(inner, timeout):  # noqa: N805, ARG002 - test double
                if stop.is_set() or inner.left <= 0:
                    return "end", None
                inner.left -= 1
                inner.taken += 1
                return "chunk", item

            def queued(inner):  # noqa: N805 - what the queue held at this moment
                return snapshot

        self.reader = Flood(iter(()))
        self.reader.left = limit
        self.reader.taken = 0


def _run_hold_bounded(server, reader, buffered, *, max_bytes, max_seconds, stop, join_s):
    result = {}

    def run():
        result["out"] = server._hold_tool_stream(
            reader, buffered, get_outbound(None), max_bytes=max_bytes, max_seconds=max_seconds,
        )

    worker = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    worker.start()
    try:
        worker.join(join_s)
        alive = worker.is_alive()
    finally:
        stop.set()
        worker.join(10)
    return alive, time.monotonic() - started, result.get("out")


# R3-4: at the deadline every requested choice finished and trailing data is
# already queued (and keeps coming): the final look takes a finite snapshot,
# bounded in time, and ends instead of reading up to the byte cap

def test_hold_deadline_final_look_is_bounded_with_trailing_data(server, monkeypatch):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", 30.0)  # the deadline comes first
    stop = threading.Event()
    usage = _sse({"id": "s", "choices": [], "usage": USAGE})
    flood = _FloodReader(server, usage, stop)
    alive, _elapsed, out = _run_hold_bounded(
        server, flood.reader, _finished_choice0(), max_bytes=10**9, max_seconds=0.4,
        stop=stop, join_s=3,
    )
    assert not alive, "post-deadline drain kept reading newly queued chunks"
    assert out[:2] == ("tool", "complete")


# R3-4: empty chunks are charged to the final look's budget (grace expiry and
# deadline paths alike), so an upstream sending only empty chunks cannot hold it

@pytest.mark.parametrize("grace,max_seconds", [(0.05, 5.0), (30.0, 0.4)])
def test_hold_final_look_charges_empty_chunks(server, monkeypatch, grace, max_seconds):
    monkeypatch.setattr(server, "_TOOLCALL_FINISH_GRACE_S", grace)
    stop = threading.Event()
    flood = _FloodReader(server, b"", stop)
    alive, _elapsed, out = _run_hold_bounded(
        server, flood.reader, _finished_choice0(), max_bytes=10**6, max_seconds=max_seconds,
        stop=stop, join_s=2,
    )
    assert not alive, "empty chunks kept the hold reading"
    assert out[:2] == ("tool", "complete")
