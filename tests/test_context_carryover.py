"""Context windows for free routes, virtual-model windows and session affinity.

Three related fixes, each pinned here:

1. The models that actually serve the free virtuals (``llmproxy/flagship__free``
   above all) publish no ``context_length``, so context-aware routing was blind
   for nearly all free traffic. They now have known windows (a built-in table
   plus windows borrowed from other providers listing the same weights), the
   pass is on by default, and it DROPS a candidate known to be too small
   instead of only demoting it.
2. Virtual models advertise the largest window in their pool, and a request
   no candidate can hold gets one ``context_length_exceeded`` 400 at once.
3. A client session header is an affinity key, and every reply says which
   model served it and whether the conversation stayed on its pinned model.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


def _make_server(monkeypatch, tmp_path: Path, server_extra: dict | None = None):
    cfg = {
        "providers": {
            "fakeprov": {"base_url": "http://upstream.example/v1", "api_key": "k",
                         "model_filter": None},
        },
        "believed_free": ["fakeprov/free-model", "fakeprov/small", "fakeprov/big"],
        "model_reasoning": {}, "model_capabilities": {}, "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
                   "request_timeout": 5, "stream_timeout": 5,
                   **(server_extra or {})},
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
    server_mod.app.config["TESTING"] = True
    server_mod._reset_affinity_pins()
    return server_mod


@pytest.fixture
def server(monkeypatch, tmp_path):
    return _make_server(monkeypatch, tmp_path)


_OK = (
    b'{"id":"c1","object":"chat.completion","model":"m",'
    b'"choices":[{"index":0,"message":{"role":"assistant","content":"hi"},'
    b'"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,'
    b'"total_tokens":2}}'
)


class _Elapsed:
    def total_seconds(self):
        return 0.01


class _FakeResp:
    def __init__(self, status=200, body=_OK, chunks=None):
        self.status_code = status
        self._body = body
        self._chunks = chunks
        self.headers = {"Content-Type": "application/json"}
        self.elapsed = _Elapsed()

    @property
    def content(self):
        return self._body

    def iter_content(self, chunk_size=None):
        yield from (self._chunks if self._chunks is not None else [self._body])

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


CFG = {"base_url": "http://upstream.example/v1", "api_key": "k"}
SMALL = ("fakeprov", CFG, "small")
BIG = ("fakeprov", CFG, "big")
UNKNOWN = ("fakeprov", CFG, "mystery")
WINDOWS = {"fakeprov/small": 8192, "fakeprov/big": 200000}


def _long(tokens: int) -> dict:
    return {"messages": [{"role": "user", "content": "x" * (tokens * 4)}]}


def _record_upstream(monkeypatch, server, factory=_FakeResp):
    """Stub the upstream and return the list of upstream model ids called."""
    called: list[str] = []

    def post(url, headers=None, json=None, stream=False, timeout=None):
        called.append((json or {}).get("model"))
        return factory()

    monkeypatch.setattr(server.requests, "post", post)
    return called


def _pool(monkeypatch, server, cands, windows=WINDOWS):
    monkeypatch.setattr(server, "_get_virtual_candidates", lambda _mid: list(cands))
    monkeypatch.setattr(server, "_virtual_fallback_candidates", lambda _mid: ([], []))
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: dict(windows))


# ── 1. known windows for the free routes ───────────────────────────────────

# Every model that served llmproxy/flagship__free in the 24 h of logs read on
# 2026-12-04, plus the rest of that pool as listed by /v1/models then.
FLAGSHIP_FREE_SERVERS = [
    ("tokenrouter", "deepseek/deepseek-v4.1-flash-1017-free"),
    ("aihubmix", "coding-glm-5.3-free"),
    ("teamorouter", "gemini-4-hydrogen-free"),
    ("aihubmix", "coding-kimi-k3-free"),
    ("opencode-console", "deepseek-v4.1-flash-free"),
    ("tokenharbor", "deepseek-v4.1-flash:free"),
]


@pytest.mark.parametrize("provider,upstream", FLAGSHIP_FREE_SERVERS)
def test_every_flagship_free_server_has_a_known_window(server, provider, upstream):
    """Known with no config, no discovery and no inference: the built-in table."""
    window = server._model_context_window(provider, upstream, {}, {}, {})
    assert isinstance(window, int) and window >= 128000


def test_config_overrides_the_builtin_table(server):
    ctx = {"aihubmix/coding-glm-5.3-free": 32768}
    assert server._model_context_window("aihubmix", "coding-glm-5.3-free", ctx, {}, {}) == 32768


def test_a_provider_reported_window_beats_the_builtin_table(server):
    disc = {"teamorouter/gemini-4-hydrogen-free": 65536}
    assert server._model_context_window(
        "teamorouter", "gemini-4-hydrogen-free", {}, disc, {}) == 65536


def test_inference_borrows_the_most_common_sibling_window(server):
    known = {
        "nous/deepseek/foo-1": 1048576,
        "kilo/deepseek/foo-1": 1048576,
        "scaleway/foo-1": 256000,
    }
    routes = {("tr", "deepseek/foo-1-free"), ("nous", "deepseek/foo-1"), ("x", "bar-2")}
    out = server._infer_sibling_context(routes, known)
    assert out == {"tr/deepseek/foo-1-free": 1048576}


def test_inference_tie_goes_to_the_smaller_window(server):
    known = {"a/foo-1": 1000, "b/foo-1": 2000}
    out = server._infer_sibling_context({("c", "foo-1:free")}, known)
    assert out == {"c/foo-1:free": 1000}


def test_rebuild_fills_the_inferred_map(server, monkeypatch):
    models = [
        {"id": "p__vendor/thing-9", "context_length": 131072, "_route": ("p", "vendor/thing-9")},
        {"id": "q__thing-9-free", "_route": ("q", "thing-9-free")},
    ]
    monkeypatch.setattr(server, "_fetch_provider_models", lambda *a, **k: list(models))
    server._rebuild_route_cache({"p": {"base_url": "http://p/v1"},
                                 "q": {"base_url": "http://q/v1"}}, 5)
    assert "q/thing-9-free" not in server._get_model_context_snapshot()
    assert server._get_model_context_inferred() == {"q/thing-9-free": 131072}
    assert server._model_context_window("q", "thing-9-free", {}, {}) == 131072


# ── 1b. context fit drops, on by default ────────────────────────────────────

def test_context_aware_routing_defaults_on_and_off_is_honoured(server):
    assert server._context_aware_routing_enabled({"server": {}}) is True
    assert server._context_aware_routing_enabled(
        {"server": {"context_aware_routing": False}}) is False


def test_fit_is_identity_when_nothing_overflows(server):
    cands = [SMALL, BIG, UNKNOWN]
    kept, dropped = server._apply_context_fit(cands, {"messages": []}, {}, WINDOWS, {}, {})
    assert kept is cands and dropped == []


def test_fit_drops_the_known_too_small_and_keeps_unknown_last(server):
    cands = [UNKNOWN, SMALL, BIG]
    kept, dropped = server._apply_context_fit(cands, _long(100_000), {}, WINDOWS, {}, {})
    assert kept == [BIG, UNKNOWN]
    assert dropped == [SMALL]


def test_routing_skips_a_too_small_model(server, monkeypatch):
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [SMALL, BIG])
    body = {"model": "llmproxy__free", **_long(100_000)}
    r = server.app.test_client().post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.data
    assert called == ["big"]
    assert "context_dropped=1" in r.headers["X-LLMProxy-Route-Reason"]


def test_nothing_fits_is_one_context_length_exceeded(server, monkeypatch):
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [SMALL, BIG])
    body = {"model": "llmproxy__free", **_long(400_000)}
    r = server.app.test_client().post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    err = r.get_json()["error"]
    assert err["code"] == "context_length_exceeded"
    assert err["type"] == "invalid_request_error"
    assert "200000" in err["message"]
    assert called == [], "no upstream may be tried when nothing can hold the request"


def test_explicit_off_still_tries_the_small_model(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"context_aware_routing": False})
    called: list[str] = []

    def post(url, headers=None, json=None, stream=False, timeout=None):
        model = (json or {}).get("model")
        called.append(model)
        # "big" refuses, so the walk must reach "small" unless it was dropped.
        if model == "big":
            return _FakeResp(status=503, body=b'{"error":{"message":"down"}}')
        return _FakeResp()

    monkeypatch.setattr(server.requests, "post", post)
    _pool(monkeypatch, server, [SMALL, BIG])
    body = {"model": "llmproxy__free", **_long(100_000)}
    r = server.app.test_client().post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    assert "small" in called, "with context fit off, the small model is not dropped"


# ── 2. virtual models advertise a window ───────────────────────────────────

def test_virtual_window_is_the_pool_maximum(server, monkeypatch):
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: dict(WINDOWS))
    assert server._virtual_context_length([SMALL, BIG, UNKNOWN]) == 200000


def test_virtual_window_is_the_minimum_when_routing_is_off(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"context_aware_routing": False})
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: dict(WINDOWS))
    assert server._virtual_context_length([SMALL, BIG, UNKNOWN]) == 8192


def test_virtual_window_is_absent_when_nothing_is_known(server, monkeypatch):
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: {})
    assert server._virtual_context_length([UNKNOWN]) is None


def test_model_detail_for_a_virtual_reports_its_window(server, monkeypatch):
    _pool(monkeypatch, server, [SMALL, BIG])
    r = server.app.test_client().get("/v1/models/llmproxy__free")
    assert r.status_code == 200
    assert r.get_json()["context_length"] == 200000


def test_listing_entry_for_a_virtual_gets_its_window(server, monkeypatch):
    _pool(monkeypatch, server, [SMALL, BIG])
    with server._model_route_cache_lock:
        server._model_route_cache["fakeprov__big"] = ("fakeprov", "big")
    entry = {"id": "llmproxy__free", "object": "model"}
    server._advertise_virtual_context(entry)
    assert entry["context_length"] == 200000
    assert entry["max_model_len"] == 200000


def test_listing_never_fetches_for_a_virtual_window(server, monkeypatch):
    """An empty route cache means no discovery yet: skip rather than rebuild."""
    with server._model_route_cache_lock:
        server._model_route_cache.clear()
    monkeypatch.setattr(server, "_get_virtual_candidates",
                        lambda _mid: pytest.fail("must not look up the pool"))
    entry = {"id": "llmproxy__free", "object": "model"}
    server._advertise_virtual_context(entry)
    assert "context_length" not in entry


# ── 3. session affinity ─────────────────────────────────────────────────────

@pytest.mark.parametrize("header", [
    "X-Session-Id", "X-Conversation-Id", "session_id", "X-Claude-Code-Session-Id",
])
def test_a_session_header_is_the_affinity_key(server, header):
    with server.app.test_request_context(headers={header: "sess-42"}):
        assert server._affinity_key({"messages": [{"role": "user", "content": "hi"}]}) \
            == "session:sess-42"


def test_prompt_cache_key_still_wins_over_a_header(server):
    with server.app.test_request_context(headers={"X-Session-Id": "sess-42"}):
        assert server._affinity_key({"prompt_cache_key": "pck", "messages": []}) == "pck"


def test_session_header_list_is_configurable(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"affinity_session_headers": ["X-My-Run"]})
    with server.app.test_request_context(headers={"X-Session-Id": "a", "X-My-Run": "b"}):
        assert server._affinity_key({"messages": []}) == "session:b"


def test_no_header_outside_a_request(server):
    assert server._session_affinity_header() is None


def _affinity_server(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"free_tier_cache_affinity": True})
    _pool(monkeypatch, server, [("fakeprov", CFG, "free-model"), ("fakeprov", CFG, "big")],
          windows={})
    return server


def _chat(server, headers=None, stream=False):
    body = {"model": "llmproxy__free", "stream": stream,
            "messages": [{"role": "user", "content": "hi"}]}
    return server.app.test_client().post("/v1/chat/completions", json=body,
                                         headers=headers or {})


def test_affinity_headers_miss_then_hit(monkeypatch, tmp_path):
    server = _affinity_server(monkeypatch, tmp_path)
    _record_upstream(monkeypatch, server)
    first = _chat(server, {"X-Session-Id": "s1"})
    assert first.status_code == 200
    served = first.headers["X-LLMProxy-Model"]
    assert served == first.headers["X-LLMProxy-Selected-Model"]
    assert first.headers["X-LLMProxy-Affinity"] == "miss"
    second = _chat(server, {"X-Session-Id": "s1"})
    assert second.headers["X-LLMProxy-Affinity"] == "hit"
    assert second.headers["X-LLMProxy-Model"] == served


def test_affinity_header_moved_when_the_pin_is_elsewhere(monkeypatch, tmp_path):
    server = _affinity_server(monkeypatch, tmp_path)
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        return _FakeResp(status=503, body=b'{"error":{"message":"down"}}') \
            if calls["n"] == 1 else _FakeResp()

    _record_upstream(monkeypatch, server, factory)
    # Pin the conversation to "big", which is listed second; make it fail
    # once so the turn is served by the other model.
    server._record_affinity_success("session:s2", "fakeprov", "big")
    r = _chat(server, {"X-Session-Id": "s2"})
    assert r.status_code == 200
    assert r.headers["X-LLMProxy-Model"] == "fakeprov/free-model"
    assert r.headers["X-LLMProxy-Affinity"] == "moved"


def test_affinity_header_none_without_a_key(monkeypatch, tmp_path):
    server = _affinity_server(monkeypatch, tmp_path)
    _record_upstream(monkeypatch, server)
    r = _chat(server)
    assert r.headers["X-LLMProxy-Affinity"] == "none"


def test_affinity_headers_on_a_stream(monkeypatch, tmp_path):
    server = _affinity_server(monkeypatch, tmp_path)
    chunks = [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n', b"data: [DONE]\n\n"]
    _record_upstream(monkeypatch, server, lambda: _FakeResp(chunks=chunks))
    first = _chat(server, {"X-Session-Id": "s3"}, stream=True)
    assert first.headers["X-LLMProxy-Affinity"] == "miss"
    assert first.headers["X-LLMProxy-Model"].startswith("fakeprov/")
    assert b"[DONE]" in first.data
    second = _chat(server, {"X-Session-Id": "s3"}, stream=True)
    assert second.headers["X-LLMProxy-Affinity"] == "hit"
    assert b"[DONE]" in second.data


def test_no_affinity_header_when_pinning_is_off(server, monkeypatch):
    _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [("fakeprov", CFG, "free-model")], windows={})
    r = _chat(server, {"X-Session-Id": "s4"})
    assert r.status_code == 200
    assert "X-LLMProxy-Affinity" not in r.headers
    assert r.headers["X-LLMProxy-Model"] == "fakeprov/free-model"
