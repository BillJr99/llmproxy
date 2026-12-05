"""Context windows for free routes, virtual-model windows and session affinity.

Three related fixes, each pinned here:

1. The models that actually serve the free virtuals (``llmproxy/flagship__free``
   above all) publish no ``context_length``, so context-aware routing was blind
   for nearly all free traffic. They now have known windows (a built-in table
   plus windows borrowed from other providers listing the same weights), the
   pass is on by default, and it DROPS a candidate known to be too small
   instead of only demoting it.
2. Virtual models advertise the largest reported window in their pool, and a
   request whose raw prompt no candidate can hold gets one
   ``context_length_exceeded`` 400 at once.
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
        "believed_free": ["fakeprov/free-model", "fakeprov/small", "fakeprov/big",
                          "fakeprov/mystery", "fakeprov/mid", "fakeprov/small2"],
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
WINDOWS = {"fakeprov/small": 32768, "fakeprov/big": 200000}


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


def test_inference_takes_the_largest_sibling_window(server):
    """agy finding 2: a tie (or a majority of capped gateways) must not pick the smaller."""
    known = {"a/foo-1": 32768, "b/foo-1": 131072}
    out = server._infer_sibling_context({("c", "foo-1:free")}, known)
    assert out == {"c/foo-1:free": 131072}
    known = {"a/foo-1": 32768, "b/foo-1": 32768, "d/foo-1": 131072}
    assert server._infer_sibling_context({("c", "foo-1:free")}, known) == {"c/foo-1:free": 131072}


def test_inference_ignores_an_output_cap_when_a_real_window_exists(server):
    known = {"capped_gw/foo-1": 8192, "x/foo-1": 8192, "full_gw/foo-1": 65536}
    out = server._infer_sibling_context({("other", "foo-1-free")}, known)
    assert out == {"other/foo-1-free": 65536}
    # Only small values known: the largest of them is still the best guess.
    out = server._infer_sibling_context({("other", "foo-1-free")}, {"a/foo-1": 4096, "b/foo-1": 8192})
    assert out == {"other/foo-1-free": 8192}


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
    kept, dropped, demoted = server._apply_context_fit(cands, {"messages": []}, {}, WINDOWS, {}, {})
    assert kept is cands and dropped == [] and demoted == 0


def test_fit_drops_the_known_too_small_and_keeps_unknown_last(server):
    cands = [UNKNOWN, SMALL, BIG]
    kept, dropped, demoted = server._apply_context_fit(cands, _long(100_000), {}, WINDOWS, {}, {})
    assert kept == [BIG, UNKNOWN]
    assert dropped == [SMALL] and demoted == 0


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
    assert server._virtual_context_length([SMALL, BIG, UNKNOWN]) == 32768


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
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        assert server._affinity_key(payload) \
            == server._scoped_affinity_key("session", "sess-42", payload)


def test_prompt_cache_key_still_wins_over_a_header(server):
    with server.app.test_request_context(headers={"X-Session-Id": "sess-42"}):
        assert server._affinity_key({"prompt_cache_key": "mine", "messages": []}).startswith("pck:")


def test_session_header_list_is_configurable(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"affinity_session_headers": ["X-My-Run"]})
    with server.app.test_request_context(headers={"X-Session-Id": "a", "X-My-Run": "b"}):
        assert server._affinity_key({"messages": []}) \
            == server._scoped_affinity_key("session", "b", {"messages": []})


def test_no_header_outside_a_request(server):
    assert server._session_affinity_header() is None


def _affinity_server(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"free_tier_cache_affinity": True})
    _pool(monkeypatch, server, [("fakeprov", CFG, "free-model"), ("fakeprov", CFG, "big")],
          windows={})
    return server


# The address Flask's test client sends from; affinity keys are scoped by it.
_CLIENT_ADDR = {"REMOTE_ADDR": "127.0.0.1"}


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
    with server.app.test_request_context(headers={"X-Session-Id": "s2"},
                                         environ_base=_CLIENT_ADDR):
        key = server._affinity_key({"model": "llmproxy__free", "messages": []})
    server._record_affinity_success(key, "fakeprov", "big")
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


# ── fix round 1 (agy and codex reviews of PR #194) ─────────────────────────────────────

MID = ("fakeprov", CFG, "mid")
POOL_128K = {"fakeprov/mid": 128000}


def _sized(tokens: int, max_tokens: int | None = None) -> dict:
    body = {"model": "llmproxy__free", **_long(tokens)}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


@pytest.mark.parametrize("tokens,max_tokens", [(96_000, 4096), (50_000, 65536)])
def test_agy1_prompt_that_fits_is_never_refused(server, monkeypatch, tokens, max_tokens):
    """agy finding 1: the buffered estimate must not 400 a prompt the window holds."""
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [MID], windows=POOL_128K)
    r = server.app.test_client().post("/v1/chat/completions", json=_sized(tokens, max_tokens))
    assert r.status_code == 200, r.data
    assert called == ["mid"]


def test_agy1_buffered_overflow_only_demotes(server):
    """Over the 1.3x estimate but under the raw one: tried last, not dropped."""
    cands = [MID, BIG]
    windows = {"fakeprov/mid": 128000, "fakeprov/big": 200000}
    kept, dropped, demoted = server._apply_context_fit(cands, _long(96_000), {}, windows, {}, {})
    assert kept == [BIG, MID]
    assert dropped == [] and demoted == 1


def test_agy1_unbuffered_need_uses_a_modest_reserve(server):
    payload = {**_long(50_000), "max_tokens": 65536}
    assert server._hard_context_tokens(payload, {}) == 50_000 + server._CONTEXT_OUTPUT_RESERVE
    assert server._hard_context_tokens({**_long(1000), "max_tokens": 100}, {}) == 1100
    assert server._required_context_tokens(payload, {}) > 100_000


def test_agy1_an_output_cap_reported_as_context_is_only_demoted(server):
    """A gateway reporting 8192 as context_length stays as a fallback."""
    cands = [SMALL, BIG]
    windows = {"fakeprov/small": 8192, "fakeprov/big": 200000}
    kept, dropped, demoted = server._apply_context_fit(cands, _long(20_000), {}, windows, {}, {})
    assert kept == [BIG, SMALL]
    assert dropped == [] and demoted == 1


def test_agy1_config_window_is_trusted_even_when_small(server):
    kept, dropped, _d = server._apply_context_fit(
        [SMALL, BIG], _long(20_000), {"fakeprov/small": 8192}, {"fakeprov/big": 200000}, {}, {})
    assert kept == [BIG] and dropped == [SMALL]


def test_agy1_last_resort_when_only_the_reserve_overflows(server, monkeypatch):
    """Raw prompt fits the largest window, prompt plus reserve does not: try it, no 400."""
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [MID], windows={"fakeprov/mid": 100_000})
    r = server.app.test_client().post("/v1/chat/completions", json=_sized(98_000))
    assert r.status_code == 200, r.data
    assert called == ["mid"]
    assert "context_last_resort=1" in r.headers["X-LLMProxy-Route-Reason"]


def test_agy1_400_only_when_raw_prompt_exceeds_every_window(server, monkeypatch):
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [MID], windows={"fakeprov/mid": 100_000})
    r = server.app.test_client().post("/v1/chat/completions", json=_sized(100_500))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "context_length_exceeded"
    assert called == []


def test_agy2_borrowed_window_never_drops(server):
    inferred = {"fakeprov/mystery": 8192 * 4}
    kept, dropped, demoted = server._apply_context_fit(
        [UNKNOWN, BIG], _long(100_000), {}, {"fakeprov/big": 200000}, {}, inferred)
    assert dropped == [] and demoted == 1
    assert kept == [BIG, UNKNOWN]


def test_agy2_borrowed_window_never_causes_a_400(server, monkeypatch):
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [UNKNOWN], windows={})
    monkeypatch.setattr(server, "_model_context_inferred", {"fakeprov/mystery": 32768})
    r = server.app.test_client().post("/v1/chat/completions", json=_sized(100_000))
    assert r.status_code == 200, r.data
    assert called == ["mystery"]


def _affinity_pool(monkeypatch, tmp_path, windows):
    server = _make_server(monkeypatch, tmp_path, {"free_tier_cache_affinity": True})
    _pool(monkeypatch, server, [("fakeprov", CFG, "free-model"), ("fakeprov", CFG, "big")],
          windows=windows)
    return server


def test_agy3_no_affinity_header_on_context_length_exceeded(monkeypatch, tmp_path):
    server = _affinity_pool(monkeypatch, tmp_path,
                            {"fakeprov/free-model": 32768, "fakeprov/big": 32768})
    _record_upstream(monkeypatch, server)
    with server.app.test_request_context(headers={"X-Session-Id": "s5"},
                                         environ_base=_CLIENT_ADDR):
        key = server._affinity_key({"model": "llmproxy__free", "messages": []})
    server._record_affinity_success(key, "fakeprov", "big")
    r = server.app.test_client().post("/v1/chat/completions", json=_sized(100_000),
                                      headers={"X-Session-Id": "s5"})
    assert r.status_code == 400
    assert "X-LLMProxy-Affinity" not in r.headers


def test_agy3_no_affinity_header_when_every_candidate_failed(monkeypatch, tmp_path):
    server = _affinity_pool(monkeypatch, tmp_path, {})
    _record_upstream(monkeypatch, server,
                     lambda: _FakeResp(status=503, body=b'{"error":{"message":"down"}}'))
    r = _chat(server, {"X-Session-Id": "s6"})
    assert r.status_code >= 500
    assert "X-LLMProxy-Affinity" not in r.headers


def test_agy3_outcome_is_none_without_a_served_model(server):
    with server.app.test_request_context():
        server.g.llmproxy_affinity = {"keyed": True, "pin": "fakeprov/big"}
        assert server._affinity_outcome(None) is None
        # Selected but never committed (every candidate failed): no outcome.
        assert server._affinity_outcome("fakeprov/big") is None
        server._note_affinity_commit("fakeprov", "big")
        assert server._affinity_outcome("fakeprov/big") == "hit"


def test_agy4_route_reason_counts_drops_in_the_fallback_tail(server, monkeypatch):
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [BIG])
    monkeypatch.setattr(server, "_virtual_fallback_candidates",
                        lambda _mid: ([SMALL, ("fakeprov", CFG, "small2")], []))
    windows = {**WINDOWS, "fakeprov/small2": 32768}
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: dict(windows))
    r = server.app.test_client().post(
        "/v1/chat/completions", json={"model": "llmproxy/flagship__free", **_long(100_000)})
    assert r.status_code == 200, r.data
    assert called == ["big"]
    assert "context_dropped=2" in r.headers["X-LLMProxy-Route-Reason"]


def test_agy4_prefer_known_moves_unknown_behind_known_fits(server):
    cands = [UNKNOWN, BIG]
    kept, dropped, demoted = server._apply_context_fit(
        cands, _long(10), {}, WINDOWS, {}, {}, prefer_known=True)
    assert kept == [BIG, UNKNOWN] and dropped == [] and demoted == 0
    same, _dr, _de = server._apply_context_fit(cands, _long(10), {}, WINDOWS, {}, {})
    assert same is cands


def test_agy5_session_keys_are_scoped_by_caller_and_model(server):
    payload = {"model": "llmproxy__free", "messages": []}
    keys = set()
    for auth in ("Bearer a", "Bearer b"):
        with server.app.test_request_context(
                headers={"X-Session-Id": "default", "Authorization": auth}):
            keys.add(server._affinity_key(payload))
            keys.add(server._affinity_key({**payload, "model": "llmproxy__local"}))
    assert len(keys) == 4
    assert all(k.startswith("session:") for k in keys)
    assert not any("Bearer" in k or "default" in k for k in keys), "keys are opaque"


def test_agy5_prompt_cache_key_cannot_collide_with_a_session_key(server):
    with server.app.test_request_context(headers={"X-Session-Id": "x"}):
        session_key = server._affinity_key({"messages": []})
    with server.app.test_request_context():
        explicit = server._affinity_key({"prompt_cache_key": session_key, "messages": []})
    assert explicit.startswith("pck:") and explicit != session_key


def test_agy6_virtual_window_ignores_guessed_windows_when_reported_ones_exist(server, monkeypatch):
    monkeypatch.setattr(server, "_get_model_context_snapshot", lambda: {"fakeprov/mid": 128000})
    monkeypatch.setattr(server, "_model_context_inferred", {"fakeprov/mystery": 1048576})
    table = ("aihubmix", CFG, "coding-glm-5.3-free")
    assert server._virtual_context_length([MID, table, UNKNOWN]) == 128000
    # A pool with only guessed windows still advertises one.
    assert server._virtual_context_length([table, UNKNOWN]) == 1048576


def test_agy6_virtual_window_ignores_a_reported_output_cap(server, monkeypatch):
    monkeypatch.setattr(server, "_get_model_context_snapshot",
                        lambda: {"fakeprov/small": 8192, "fakeprov/mid": 128000})
    assert server._virtual_context_length([SMALL, MID]) == 128000


# codex review

def test_codex1_explicit_small_output_cap_is_honoured(server, monkeypatch):
    """codex 1: a tiny prompt with max_tokens 1 fits a 4096 window."""
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [MID], windows={"fakeprov/mid": 4096})
    r = server.app.test_client().post(
        "/v1/chat/completions",
        json={"model": "llmproxy__free", "max_tokens": 1,
              "messages": [{"role": "user", "content": "abcd"}]})
    assert r.status_code == 200, r.data
    assert called == ["mid"]


def test_codex3_context_order_never_crosses_a_cost_tier(server):
    """A paid model known to fit must not jump ahead of a free unknown one."""
    paid = ("fakeprov", CFG, "paidmodel")       # not believed_free: paid tier
    cands = [UNKNOWN, SMALL, paid]
    windows = {"fakeprov/small": 32768, "fakeprov/paidmodel": 200000}
    assert server._cost_tier("fakeprov", "paidmodel", CFG, server.load_config()) \
        == server._TIER_PAID
    kept, dropped, _d = server._apply_context_fit(
        cands, _long(100_000), {}, windows, server.load_config(), {})
    assert dropped == [SMALL]
    assert kept == [UNKNOWN, paid]


def test_codex4_unknown_goes_behind_fits_in_every_band(server, monkeypatch):
    """The overflow decision is pool-wide: a drop in the gated tail still demotes an unknown primary."""
    windows = {"fakeprov/small": 32768, "fakeprov/big": 200000}
    assert server._context_overflows_any(
        [[UNKNOWN, BIG], [], [], [SMALL]], _long(100_000), {}, windows, {})
    kept, _dr, _de = server._apply_context_fit(
        [UNKNOWN, BIG], _long(100_000), {}, windows, {}, {}, prefer_known=True)
    assert kept == [BIG, UNKNOWN]


def test_codex5_loadbalanced_window_ignores_paid_when_implicit_paid_is_off(server, monkeypatch):
    paid = ("fakeprov", CFG, "paidmodel")
    monkeypatch.setattr(server, "_get_model_context_snapshot",
                        lambda: {"fakeprov/mid": 65536, "fakeprov/paidmodel": 131072})
    assert server._virtual_context_length([MID, paid], model_id="llmproxy__loadbalanced") == 65536
    assert server._virtual_context_length([MID, paid]) == 131072


def test_codex5_routing_off_minimum_includes_the_fallback_tail(monkeypatch, tmp_path):
    server = _make_server(monkeypatch, tmp_path, {"context_aware_routing": False})
    monkeypatch.setattr(server, "_get_model_context_snapshot",
                        lambda: {"fakeprov/big": 131072, "fakeprov/small": 32768})
    monkeypatch.setattr(server, "_virtual_fallback_candidates", lambda _mid: ([SMALL], []))
    assert server._virtual_context_length([BIG], model_id="llmproxy/flagship__free") == 32768


# ── fix round 2 (codex review 2) ────────────────────────────────────────────

PAID = ("fakeprov", CFG, "paidmodel")       # not believed_free: paid tier


@pytest.mark.parametrize("paid_window", [103_000, 200_000])
def test_codex2_1_reserve_only_miss_keeps_its_cost_tier(server, paid_window):
    """codex r2 #1: a free route that holds the raw prompt but not the reserve
    stays ahead of a paid route, whether the paid one also misses the reserve
    (103k) or fits outright (200k)."""
    windows = {"fakeprov/mid": 101_000, "fakeprov/paidmodel": paid_window}
    kept, dropped, _d = server._apply_context_fit(
        [MID, PAID], _long(100_000), {}, windows, server.load_config(), {})
    assert dropped == []
    assert kept == [MID, PAID]


def test_codex2_1_reserve_only_miss_keeps_primary_ahead_of_the_tail(server, monkeypatch):
    """The primary pool's tight-but-holding route is tried before the fallback tail."""
    called = _record_upstream(monkeypatch, server)
    _pool(monkeypatch, server, [MID],
          windows={"fakeprov/mid": 101_000, "fakeprov/big": 200_000})
    monkeypatch.setattr(server, "_virtual_fallback_candidates", lambda _mid: ([BIG], []))
    r = server.app.test_client().post(
        "/v1/chat/completions", json={"model": "llmproxy/flagship__free", **_long(100_000)})
    assert r.status_code == 200, r.data
    assert called == ["mid"]
    assert "context_last_resort=1" in r.headers["X-LLMProxy-Route-Reason"]


def test_codex2_2_anonymous_callers_get_separate_session_keys(server):
    """codex r2 #2: no Authorization (or one shared credential) is scoped by client address."""
    payload = {"model": "llmproxy__free", "messages": []}

    def key(addr, auth=None):
        headers = {"X-Session-Id": "default"}
        if auth:
            headers["Authorization"] = auth
        with server.app.test_request_context(headers=headers,
                                             environ_base={"REMOTE_ADDR": addr}):
            return server._affinity_key(payload)

    assert key("10.1.0.1") != key("10.1.0.2")
    assert key("10.1.0.1", "Bearer shared") != key("10.1.0.2", "Bearer shared")
    # The same caller keeps its pin across turns.
    assert key("10.1.0.1") == key("10.1.0.1")
    assert key("10.1.0.1", "Bearer shared") == key("10.1.0.1", "Bearer shared")


def test_codex2_3_rejected_200_never_reports_moved(monkeypatch, tmp_path):
    """codex r2 #3: a final HTTP 200 that failed the usable-body check served nothing."""
    server = _affinity_pool(monkeypatch, tmp_path, {})
    _record_upstream(monkeypatch, server,
                     lambda: _FakeResp(status=200, body=b'{"error":{"message":"quota exceeded"}}'))
    with server.app.test_request_context(headers={"X-Session-Id": "s7"},
                                         environ_base=_CLIENT_ADDR):
        key = server._affinity_key({"model": "llmproxy__free", "messages": []})
    server._record_affinity_success(key, "fakeprov", "free-model")
    r = _chat(server, {"X-Session-Id": "s7"})
    assert r.status_code == 200
    assert r.headers.get("X-LLMProxy-Affinity") != "moved"
    assert "X-LLMProxy-Affinity" not in r.headers
    assert server._affinity_pinned_target(key)[1] == "free-model"


def test_codex2_4_ollama_show_uses_the_fallback_when_the_primary_is_empty(server, monkeypatch):
    """codex r2 #4: chat proceeds to the fallback tail, so /api/show must not 503."""
    _pool(monkeypatch, server, [], windows={"fakeprov/mid": 65_536})
    monkeypatch.setattr(server, "_virtual_fallback_candidates", lambda _mid: ([MID], []))
    r = server.app.test_client().post("/api/show", json={"model": "llmproxy/flagship__free"})
    assert r.status_code == 200, r.data
    assert r.get_json()["model_info"]["llmproxy.context_length"] == 65_536


def test_codex2_4_ollama_show_still_503s_when_nothing_is_reachable(server, monkeypatch):
    _pool(monkeypatch, server, [], windows={})
    r = server.app.test_client().post("/api/show", json={"model": "llmproxy/flagship__free"})
    assert r.status_code == 503


# ── #193 x #194: context fallback then tool-call repair on the fallback ────

_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "run",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"]}}}]
_DSML_CALL = (
    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"bash\">\n"
    "<｜DSML｜parameter name=\"command\" string=\"true\">ls -la</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n</｜DSML｜function_calls>"
)
_QWEN_CALL = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la"}}\n</tool_call>'


def _sse_frame(delta, finish=None):
    return b"data: " + json.dumps(
        {"id": "s", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
        ensure_ascii=False).encode() + b"\n\n"


def _markup_stream(text, size=9):
    frames = [_sse_frame({"role": "assistant"})]
    frames += [_sse_frame({"content": text[i:i + size]}) for i in range(0, len(text), size)]
    return frames + [_sse_frame({}, "stop"), b"data: [DONE]\n\n"]


@pytest.mark.parametrize("markup", [_DSML_CALL, _QWEN_CALL], ids=["dsml", "qwen"])
def test_tool_request_falls_back_on_context_and_fallback_markup_is_repaired(
        server, monkeypatch, markup):
    called = _record_upstream(monkeypatch, server,
                              lambda: _FakeResp(chunks=_markup_stream(markup)))
    _pool(monkeypatch, server, [SMALL, BIG])
    body = {"model": "llmproxy__free", "stream": True, "tools": _TOOLS, **_long(100_000)}
    r = server.app.test_client().post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.data
    assert called == ["big"], "the too-small primary must be skipped for the fallback"
    assert "context_dropped=1" in r.headers["X-LLMProxy-Route-Reason"]
    calls, finishes, text = {}, [], ""
    for part in r.data.split(b"\n\n"):
        if not part.startswith(b"data: {"):
            continue
        for ch in json.loads(part[6:]).get("choices") or []:
            delta = ch.get("delta") or {}
            text += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                entry = calls.setdefault(tc["index"], ["", ""])
                entry[0] += (tc.get("function") or {}).get("name") or ""
                entry[1] += (tc.get("function") or {}).get("arguments") or ""
            if ch.get("finish_reason"):
                finishes.append(ch["finish_reason"])
    assert [(n, json.loads(a)) for n, a in calls.values()] == [("bash", {"command": "ls -la"})]
    assert "DSML" not in text and "<tool_call>" not in text
    assert finishes == ["tool_calls"]


@pytest.mark.parametrize("markup", [_DSML_CALL, _QWEN_CALL], ids=["dsml", "qwen"])
def test_tool_request_falls_back_on_context_non_streaming_repaired(server, monkeypatch, markup):
    completion = json.dumps({
        "id": "c1", "object": "chat.completion", "model": "big",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": markup},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }).encode()
    called = _record_upstream(monkeypatch, server, lambda: _FakeResp(body=completion))
    _pool(monkeypatch, server, [SMALL, BIG])
    body = {"model": "llmproxy__free", "tools": _TOOLS, **_long(100_000)}
    r = server.app.test_client().post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.data
    assert called == ["big"]
    assert "context_dropped=1" in r.headers["X-LLMProxy-Route-Reason"]
    choice = r.get_json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        ("bash", {"command": "ls -la"})]
