"""Server integration of tool-call repair: validation, retry, failover, demotion.

Covers the incident shape: a flagship candidate answers a tool request with
DeepSeek DSML in the text or with an empty ``{}`` arguments object. The proxy
must repair the first, and retry then fail over on the second before anything
reaches the client.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from flask import Response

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
    from llmproxy.dialects import get_inbound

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
