"""Regression tests for the PR 191 review findings (fix round 1).

One section per finding: spend persistence with one worker, the admin key's
pinned destination, fusion budgets, paid calls with no usage, tiered and
1-hour cache pricing, reseller ids, and the warn-fraction-needs-a-budget rule.
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import pytest

from llmproxy import billing, state, usage
from llmproxy.providers import PricingEntry, lookup_pricing

ROOT = Path(__file__).resolve().parent.parent


def _pricing():
    return usage.load_detailed_pricing_map(force=True)


class _FakeResponse:
    def __init__(self, body: dict, status_code: int = 200):
        self.status_code = status_code
        self.headers = {"Content-Type": "application/json"}
        self.content = json.dumps(body).encode("utf-8")
        import datetime as _dt
        self.elapsed = _dt.timedelta(milliseconds=5)


class _FakeStream:
    """A streamed upstream response that never sends a usage chunk."""

    def __init__(self, chunks: list[bytes]):
        self.status_code = 200
        self.headers = {"Content-Type": "text/event-stream"}
        self._chunks = chunks
        self.content = b""

    def iter_content(self, chunk_size=None):
        yield from self._chunks

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _setup_app(monkeypatch, tmp_path: Path, cfg: dict):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("LLMPROXY_CONFIG", str(cfg_path))
    monkeypatch.setenv("LLMPROXY_STATE_DIR", str(tmp_path))

    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    state.configure(None)
    state.configure_billing(tmp_path / "billing.db")
    monkeypatch.setattr(state, "_BACKEND", None)

    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    server_mod.app.config["TESTING"] = True
    return server_mod


# ── finding: spend must survive a restart with the default single worker ──────

def test_single_worker_spend_survives_a_restart(tmp_path, monkeypatch):
    from llmproxy import __main__ as m

    monkeypatch.setattr(m, "get_state_dir", lambda: tmp_path)
    assert m._prepare_shared_state(1, {}) == 1
    assert state.shared_db_path() is None          # routing state stays per-process
    assert state.billing_db_path() == str(tmp_path / "billing.db")
    b1 = state.get_backend()
    assert b1.kind == "memory"
    b1.record_monthly_spend("2026-11", "openai", computed_cost=50.0)
    b1.upsert_billing_reconcile("2026-11", "openai", 61.0, source="t")

    state.set_backend(None)                         # a process restart
    m._prepare_shared_state(1, {})
    b2 = state.get_backend()
    assert b2 is not b1
    assert b2.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(50.0)
    assert b2.billing_reconcile_rows("2026-11")["openai"]["reported_cost"] == pytest.approx(61.0)
    # and usage reset still leaves it alone
    b2.reset_usage()
    assert b2.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(50.0)


def test_multi_worker_spend_survives_the_boot_truncate(tmp_path, monkeypatch):
    from llmproxy import __main__ as m

    monkeypatch.setattr(m, "get_state_dir", lambda: tmp_path)
    m._prepare_shared_state(2, {})
    state.get_backend().record_monthly_spend("2026-11", "anthropic", computed_cost=7.5)
    state.set_backend(None)
    m._prepare_shared_state(2, {})                  # truncates routing tables
    rows = state.get_backend().monthly_spend_rows("2026-11")
    assert rows["anthropic"]["computed_cost"] == pytest.approx(7.5)


def test_switching_worker_count_keeps_spend(tmp_path, monkeypatch):
    """One ledger whatever the worker count, so 1 -> 4 -> 1 loses nothing."""
    from llmproxy import __main__ as m

    monkeypatch.setattr(m, "get_state_dir", lambda: tmp_path)
    m._prepare_shared_state(1, {})
    state.get_backend().record_monthly_spend("2026-11", "openai", computed_cost=1.0)
    state.set_backend(None)
    m._prepare_shared_state(4, {})
    state.get_backend().record_monthly_spend("2026-11", "openai", computed_cost=2.0)
    state.set_backend(None)
    m._prepare_shared_state(1, {})
    assert state.get_backend().monthly_spend_rows("2026-11")["openai"]["computed_cost"] == \
        pytest.approx(3.0)


def test_unopenable_billing_ledger_fails_closed_loudly(monkeypatch, caplog):
    import logging

    from llmproxy import __main__ as m

    monkeypatch.setattr(m, "get_state_dir", lambda: "/proc/llmproxy-does-not-exist")
    with caplog.at_level(logging.ERROR, logger="llmproxy"):
        assert m._prepare_billing_ledger() is None
    assert state.billing_db_path() is None
    assert state.billing_unavailable_reason()
    assert "billing.db" in caplog.text and "REFUSED" in caplog.text


# ── finding: the admin key goes only to the pinned first-party hosts ──────────

class _R:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {"data": [], "has_more": False}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _recording_get(seen):
    def fake_get(url, headers=None, params=None, timeout=None):
        seen.append(url)
        return _R()
    return fake_get


@pytest.mark.parametrize("name,cfg", [
    # named openai, but routed through a gateway
    ("openai", {"base_url": "https://gateway.example.net/v1/acct/gw/openai"}),
    # an Anthropic-compatible third party
    ("anthropic", {"base_url": "https://anthropic-compatible.example.com/v1",
                   "protocol": "anthropic"}),
    ("myclaude", {"base_url": "https://relay.example.org/v1", "protocol": "anthropic"}),
    # first-party host over plain http, or a look-alike host
    ("openai", {"base_url": "http://api.openai.com/v1"}),
    ("openai", {"base_url": "https://api.openai.com.evil.example/v1"}),
])
def test_admin_key_never_leaves_for_a_non_first_party_host(name, cfg):
    seen: list[str] = []
    cfg = {**cfg, "admin_api_key": "literal-admin-key-for-test"}
    res = billing.reconcile_provider_billing(name, cfg, None, month="2026-11",
                                             http_get=_recording_get(seen))
    assert res is None
    assert seen == []


@pytest.mark.parametrize("name,base,expect", [
    ("openai", "https://api.openai.com/v1", "https://api.openai.com/v1/organization/costs"),
    ("work-oai", "https://api.openai.com/v1", "https://api.openai.com/v1/organization/costs"),
    ("anthropic", "https://api.anthropic.com/v1",
     "https://api.anthropic.com/v1/organizations/cost_report"),
    ("openai", "", "https://api.openai.com/v1/organization/costs"),
])
def test_first_party_hosts_reconcile_at_the_pinned_origin(name, base, expect):
    seen: list[str] = []
    cfg = {"admin_api_key": "literal-admin-key-for-test"}
    if base:
        cfg["base_url"] = base
    res = billing.reconcile_provider_billing(name, cfg, None, month="2026-11",
                                             http_get=_recording_get(seen))
    assert res is not None and "error" not in res
    assert seen and all(u == expect for u in seen)


def test_default_getter_refuses_redirects(monkeypatch):
    captured = {}

    def fake_requests_get(url, **kw):
        captured.update(kw)
        return _R(status=302)

    monkeypatch.setattr(billing.requests, "get", fake_requests_get)
    res = billing.reconcile_provider_billing(
        "openai", {"base_url": "https://api.openai.com/v1", "admin_api_key": "k-test"},
        None, month="2026-11",
    )
    assert captured.get("allow_redirects") is False
    assert "redirect refused" in res["error"]
    assert "k-test" not in res["error"]


def test_billing_report_marks_gateway_provider_not_reconciled():
    cfg = {"providers": {"openai": {"base_url": "https://gateway.example.net/openai",
                                    "admin_api_key": "x"}}}
    report = billing.build_billing_report(cfg, state.InMemoryState(), month="2026-11")
    assert report["providers"]["openai"]["reconciliation_enabled"] is False


# ── finding: a paid call with no usage counts as unpriced and costs something ─

def _budgeted_cfg(**extra):
    return {"providers": {"openai": {"base_url": "https://api.openai.com/v1",
                                     "api_key": "x", "monthly_budget_usd": 1, **extra}}}


def test_paid_call_without_usage_is_charged_conservatively():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    payload = {"model": "gpt-6.2-sol", "messages": [{"role": "user", "content": "x" * 3000}],
               "max_tokens": 1000}
    server._record_usage("openai", "gpt-6.2-sol", usage=None, config=_budgeted_cfg(),
                         request_payload=payload)
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["unpriced_requests"] == 1
    # a priced model: its own rates x1.25, ~750 input tokens + the 1000-token cap
    assert row["conservative_cost"] >= 750 * 2e-6 * 1.25 + 1000 * 10e-6 * 1.25
    assert row["conservative_cost"] < 0.02
    snap = dict(st.usage_rows())
    assert snap["openai/gpt-6.2-sol"]["unpriced_requests"] == 1


def test_stream_precount_is_not_charged():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    server._record_usage("openai", "gpt-6.2-sol", usage=None, config=_budgeted_cfg(),
                         final=False)
    assert st.monthly_spend_rows(billing.current_month_utc()) == {}


def test_free_and_local_calls_without_usage_are_not_charged():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    cfg = {"providers": {
        "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key": "x"},
        "ollama": {"base_url": "http://localhost:11434/v1"},
    }, "believed_free": ["groq/llama-free"]}
    server._record_usage("groq", "llama-free", usage=None, config=cfg)
    server._record_usage("ollama", "llama3", usage=None, config=cfg)
    assert st.monthly_spend_rows(billing.current_month_utc()) == {}


def test_stream_tail_without_usage_is_charged():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    tail = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
    server._record_stream_usage("openai", "gpt-6.2-sol", tail, _budgeted_cfg(),
                                request_payload={"messages": [{"role": "user", "content": "q"}]})
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["unpriced_requests"] == 1 and row["conservative_cost"] > 0


def test_unmetered_estimate_uses_the_model_rates_when_priced():
    cheap = PricingEntry(input=1e-7, output=5e-7)
    pricey = PricingEntry(input=1e-4, output=1e-3)
    payload = {"messages": [{"role": "user", "content": "y" * 400}], "max_tokens": 100}
    c_cheap, toks = billing.estimate_unmetered_cost(payload, cheap)
    c_none, _ = billing.estimate_unmetered_cost(payload, None)
    c_pricey, _ = billing.estimate_unmetered_cost(payload, pricey)
    assert c_cheap < c_none < c_pricey       # model rates, conservative only when unpriced
    prompt = toks - 100
    assert math.isclose(c_cheap, (prompt * 1e-7 + 100 * 5e-7) * 1.25, abs_tol=1e-8)
    # no payload at all: default output allowance, never below the minimum
    c_empty, toks_empty = billing.estimate_unmetered_cost(None, None)
    assert toks_empty == billing.UNMETERED_DEFAULT_COMPLETION_TOKENS
    assert c_empty >= billing.CONSERVATIVE_MIN_PER_CALL_USD


def test_streamed_request_without_usage_chunk_trips_the_budget(monkeypatch, tmp_path):
    cfg = {
        "providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                 "model_filter": ["big"], "monthly_budget_usd": 0.01}},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
                   "stream_include_usage": False},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    chunks = [b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n', b"data: [DONE]\n\n"]
    monkeypatch.setattr(srv.requests, "post", lambda *a, **k: _FakeStream(list(chunks)))
    with srv._model_route_cache_lock:
        srv._model_route_cache["paidco/big"] = ("paidco", "big")
    client = srv.app.test_client()
    body = {"model": "paidco/big", "stream": True,
            "messages": [{"role": "user", "content": "x" * 200}]}
    r1 = client.post("/v1/chat/completions", json=body)
    assert r1.status_code == 200
    r1.get_data()  # drain the stream so its teardown runs
    row = state.get_backend().monthly_spend_rows(billing.current_month_utc())["paidco"]
    assert row["unpriced_requests"] == 1
    # unpriced model: 2 relayed events -> 2*1.25+256 output tokens at $75/M, plus input
    assert 0.01 <= row["conservative_cost"] < 0.03
    r2 = client.post("/v1/chat/completions", json=body)
    assert r2.status_code == 402


def test_passthrough_without_usage_charges_only_token_endpoints():
    from llmproxy import server

    for path in ("chat/completions", "completions", "responses", "messages",
                 "v1/chat/completions", "/responses/"):
        assert server._passthrough_bills_tokens(path), path
    for path in ("moderations", "files", "uploads", "batches", "vector_stores",
                 "assistants", "images/generations", "audio/speech", "embeddings",
                 "fine_tuning/jobs"):
        assert not server._passthrough_bills_tokens(path), path


@pytest.mark.parametrize("path,body", [
    ("/v1/moderations", {"model": "paidco/omni-moderation-latest", "input": "hello"}),
    ("/v1/images/generations", {"model": "paidco/img", "prompt": "a cat"}),
    ("/v1/batches", {"model": "paidco/img", "input_file_id": "f", "endpoint": "x"}),
])
def test_passthrough_free_or_per_item_endpoints_add_no_spend(monkeypatch, tmp_path, path, body):
    cfg = {
        "providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                 "model_filter": ["img", "omni-moderation-latest"],
                                 "monthly_budget_usd": 1.0}},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    monkeypatch.setattr(srv.requests, "post", lambda *a, **k: _FakeResponse(
        {"id": "x", "results": [{"flagged": False}]}))
    with srv._model_route_cache_lock:
        srv._model_route_cache["paidco/img"] = ("paidco", "img")
        srv._model_route_cache["paidco/omni-moderation-latest"] = (
            "paidco", "omni-moderation-latest")
    client = srv.app.test_client()
    for _ in range(5):
        assert client.post(path, json=body).status_code == 200
    rows = state.get_backend().monthly_spend_rows(billing.current_month_utc())
    assert rows.get("paidco", {}).get("conservative_cost", 0) == 0
    usage_rows = dict(state.get_backend().usage_rows())
    assert sum(r["requests"] for r in usage_rows.values()) == 5   # still counted


def test_passthrough_with_usage_is_priced_and_budgeted(monkeypatch, tmp_path):
    cfg = {
        "providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                 "model_filter": ["img"], "monthly_budget_usd": 0.05}},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None, **kw):
        calls.append(url)
        return _FakeResponse({"data": [{"url": "https://img.example/1.png"}],
                              "usage": {"prompt_tokens": 1000, "completion_tokens": 1000,
                                        "total_tokens": 2000}})

    monkeypatch.setattr(srv.requests, "post", fake_post)
    with srv._model_route_cache_lock:
        srv._model_route_cache["paidco/img"] = ("paidco", "img")
    client = srv.app.test_client()
    r1 = client.post("/v1/images/generations", json={"model": "paidco/img", "prompt": "a cat"})
    assert r1.status_code == 200, r1.get_data()
    row = state.get_backend().monthly_spend_rows(billing.current_month_utc())["paidco"]
    assert row["unpriced_requests"] == 1 and row["conservative_cost"] > 0.05
    r2 = client.post("/v1/images/generations", json={"model": "paidco/img", "prompt": "a dog"})
    assert r2.status_code == 402
    assert len(calls) == 1


# ── finding: fusion (panel, judge, synthesizer) respects budgets ──────────────

def test_fusion_upstream_call_refused_when_over_budget(monkeypatch, tmp_path):
    cfg = {
        "providers": {
            "paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                       "model_filter": ["big"], "monthly_budget_usd": 1.0},
            "otherco": {"base_url": "http://other.invalid/v1", "api_key": "k",
                        "model_filter": ["ok"]},
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    state.get_backend().record_monthly_spend(billing.current_month_utc(), "paidco",
                                             computed_cost=5.0)

    def must_not_call(*a, **k):
        raise AssertionError("an over-budget provider must not be called")

    monkeypatch.setattr(srv, "_proxy_request", must_not_call)
    conf = srv.load_config()
    resp, acct = srv._call_with_account_failover(
        "chat/completions", "paidco", conf["providers"]["paidco"],
        {"model": "big", "messages": []}, 10, config=conf,
    )
    assert resp.status_code == 402 and acct is None
    assert srv._over_budget("paidco", conf["providers"]["paidco"], "big", conf) is True
    assert srv._over_budget("otherco", conf["providers"]["otherco"], "ok", conf) is False


def test_fusion_pool_drops_over_budget_candidates(monkeypatch, tmp_path):
    cfg = {
        "providers": {
            "paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                       "model_filter": ["big"], "monthly_budget_usd": 1.0},
            "otherco": {"base_url": "http://other.invalid/v1", "api_key": "k",
                        "model_filter": ["ok"]},
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    state.get_backend().record_monthly_spend(billing.current_month_utc(), "paidco",
                                             computed_cost=5.0)
    conf = srv.load_config()
    pool = [("paidco", conf["providers"]["paidco"], "big"),
            ("otherco", conf["providers"]["otherco"], "ok")]
    monkeypatch.setattr(srv, "_resolve_panel_list", lambda explicit, config: list(pool))
    out = srv._fusion_pool("llmproxy/fusion", conf, {"panel": ["x"]}, {"messages": []}, False)
    assert [c[0] for c in out] == ["otherco"]


# ── finding: Luna and the other override prices, tiers, 1-hour cache writes ──

def test_luna_override_matches_the_official_page():
    e = lookup_pricing("openai", "gpt-6-luna", _pricing())
    assert (e.input, e.cache_read, e.cache_write, e.output) == pytest.approx(
        (0.10e-6, 0.01e-6, 0.125e-6, 0.50e-6))


def test_every_override_cites_an_official_source():
    data = json.loads((ROOT / "llmproxy" / "providers.json").read_text())
    for key, val in data["pricing_overrides"].items():
        host = val["source_url"].split("/")[2]
        assert host in ("developers.openai.com", "platform.claude.com"), key
        assert val["source_date"] == "2026-11-30"


def test_openai_long_context_tier_prices_the_whole_request():
    u = {"prompt_tokens": 300_000, "completion_tokens": 1000, "total_tokens": 301_000}
    cost, src = usage.compute_cost("openai", "gpt-6.2-sol", u, _pricing())
    exp = 300_000 * 4e-6 + 1000 * 15e-6
    assert src == "computed" and math.isclose(cost, exp, rel_tol=1e-9)
    u_short = {"prompt_tokens": 272_000, "completion_tokens": 1000, "total_tokens": 273_000}
    cost_s, _ = usage.compute_cost("openai", "gpt-6.2-sol", u_short, _pricing())
    assert math.isclose(cost_s, 272_000 * 2e-6 + 1000 * 10e-6, rel_tol=1e-9)


def test_haiku_over_100k_uses_the_higher_table_row():
    u = {"prompt_tokens": 150_000, "completion_tokens": 2000, "total_tokens": 152_000,
         "cache_read_input_tokens": 100_000}
    cost, src = usage.compute_cost("anthropic", "claude-haiku-5-5", u, _pricing())
    exp = 50_000 * 0.5e-6 + 100_000 * 0.05e-6 + 2000 * 2.5e-6
    assert src == "computed" and math.isclose(cost, exp, rel_tol=1e-9)


def test_one_hour_cache_writes_priced_at_their_own_rate():
    u = usage.extract_usage({"usage": {
        "prompt_tokens": 2000, "completion_tokens": 100, "total_tokens": 2100,
        "cache_creation_input_tokens": 1000,
        "cache_creation": {"ephemeral_5m_input_tokens": 400, "ephemeral_1h_input_tokens": 600},
    }})
    assert u["cache_creation_1h_tokens"] == 600
    cost, _ = usage.compute_cost("anthropic", "claude-opus-5-5", u, _pricing())
    exp = 1000 * 4e-6 + 400 * 5e-6 + 600 * 8e-6 + 100 * 20e-6
    assert math.isclose(cost, exp, rel_tol=1e-9)
    # raw canonical shape (translated streams) too
    raw = {"prompt_tokens": 2000, "completion_tokens": 100, "total_tokens": 2100,
           "cache_creation_input_tokens": 1000,
           "cache_creation": {"ephemeral_1h_input_tokens": 600}}
    cost_raw, _ = usage.compute_cost("anthropic", "claude-opus-5-5", raw, _pricing())
    assert math.isclose(cost_raw, exp, rel_tol=1e-9)


def test_unknown_one_hour_rate_is_over_estimated_never_under():
    pricing = {"x/m": PricingEntry(input=1e-6, output=2e-6, cache_read=1e-7,
                                   cache_write=1.25e-6)}
    u = {"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000,
         "cache_creation_tokens": 1000, "cache_creation_1h_tokens": 1000}
    cost, _ = usage.compute_cost("x", "m", u, pricing)
    assert math.isclose(cost, 1000 * 2e-6, rel_tol=1e-9)   # 2x input


def test_missing_cache_rates_never_fall_below_input():
    pricing = {"x/m": PricingEntry(input=1e-6, output=2e-6)}
    u = {"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000,
         "cache_read_tokens": 500, "cache_creation_tokens": 500}
    cost, _ = usage.compute_cost("x", "m", u, pricing)
    assert math.isclose(cost, 500 * 1e-6 + 500 * 1.25e-6, rel_tol=1e-9)


def test_scraper_keeps_tier_and_one_hour_fields():
    from scripts.sources.litellm_cost_map import build_pricing_map

    out = build_pricing_map({"claude-x": {
        "litellm_provider": "anthropic", "mode": "chat",
        "input_cost_per_token": 3e-6, "output_cost_per_token": 15e-6,
        "cache_creation_input_token_cost_above_1hr": 6e-6,
        "input_cost_per_token_above_200k_tokens": 6e-6,
        "output_cost_per_token_above_200k_tokens": 22.5e-6,
        "unrelated_field": 1,
    }})
    e = out["anthropic/claude-x"]
    assert e["cache_creation_input_token_cost_above_1hr"] == 6e-6
    assert e["input_cost_per_token_above_200k_tokens"] == 6e-6
    assert "unrelated_field" not in e


# ── finding: reseller ids do not inherit first-party prices ───────────────────

def test_reseller_bare_key_does_not_hit_first_party_price():
    assert lookup_pricing("someresell", "openai/gpt-6.2-sol", _pricing()) is None
    assert lookup_pricing("someresell", "anthropic/claude-opus-5-5", _pricing()) is None
    # the first-party provider itself still resolves either spelling
    assert lookup_pricing("openai", "gpt-6.2-sol", _pricing()) is not None
    assert lookup_pricing("openai", "openai/gpt-6.2-sol", _pricing()) is not None


# ── the reviewer's own probes, inverted to assert the fixed behaviour ────────

def test_probe_anthropic_canonical_cache_math():
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
         "cache_read_input_tokens": 800, "cache_creation_input_tokens": 100}
    cost, src = usage.compute_cost("anthropic", "claude-opus-5-5", u, _pricing())
    exp = 100 * 4e-6 + 800 * 0.2e-6 + 100 * 5e-6 + 100 * 20e-6
    assert src == "computed" and math.isclose(cost, exp, rel_tol=1e-6)


def test_probe_openai_cached_and_reasoning_math():
    u = usage.extract_usage({"usage": {
        "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
        "prompt_tokens_details": {"cached_tokens": 400},
        "completion_tokens_details": {"reasoning_tokens": 300}}})
    cost, src = usage.compute_cost("openai", "gpt-6.2-sol", u, _pricing())
    exp = 600 * 2e-6 + 400 * 0.1e-6 + 500 * 10e-6
    assert src == "computed" and math.isclose(cost, exp, rel_tol=1e-6)


def test_probe_admin_key_not_sent_to_base_url_origin():
    seen: list[str] = []
    cfg = {"base_url": "https://gateway.example.net/v1/acct/gw/openai",
           "admin_api_key": "literal-admin-key-for-test"}
    billing.reconcile_provider_billing("openai", cfg, None, month="2026-11",
                                       http_get=_recording_get(seen))
    assert seen == []


# ── finding: warn fraction only after a budget; env-reference suggestion ──────

def test_admin_api_refuses_warn_fraction_without_budget():
    from llmproxy.admin import _apply_billing_fields

    cfg: dict = {"base_url": "https://x.example/v1"}
    err = _apply_billing_fields(cfg, {"budget_warn_fraction": 0.5}, existing=None)
    assert err and "monthly_budget_usd" in err
    cfg2: dict = {"base_url": "https://x.example/v1"}
    assert _apply_billing_fields(
        cfg2, {"monthly_budget_usd": 10, "budget_warn_fraction": 0.5}, existing=None) is None
    assert cfg2["budget_warn_fraction"] == 0.5
    # clearing the budget clears the fraction without an error
    assert _apply_billing_fields(
        cfg2, {"monthly_budget_usd": None, "budget_warn_fraction": None}, existing=cfg2) is None
    assert "budget_warn_fraction" not in cfg2


def test_admin_page_disables_warn_until_a_budget_is_set():
    html = (ROOT / "llmproxy" / "static" / "admin" / "index.html").read_text()
    assert 'id="tpl-warn" placeholder="0.75" disabled' in html
    assert "function syncWarnField" in html
    assert '${p.monthly_budget_usd != null ? "" : "disabled"}' in html
    assert "${OPENAI_ADMIN_KEY}" in html and "${ANTHROPIC_ADMIN_KEY}" in html
    # the admin-key field is no longer offered just because protocol is anthropic
    assert 'proto === "anthropic" || p.admin_api_key_set' not in html


@pytest.mark.parametrize("name,ref", [("openai", "${OPENAI_ADMIN_KEY}"),
                                      ("anthropic", "${ANTHROPIC_ADMIN_KEY}")])
def test_wizard_suggests_the_env_reference(monkeypatch, capsys, name, ref):
    from llmproxy import setup_wizard

    prompts: list[str] = []

    def fake_getpass(prompt=""):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(setup_wizard.getpass, "getpass", fake_getpass)
    assert setup_wizard._prompt_admin_api_key(name, None) is None
    out = capsys.readouterr().out
    assert ref in out
    assert any(ref in p for p in prompts)


def test_shell_wizard_suggests_the_env_reference():
    text = (ROOT / "scripts" / "add_provider.sh").read_text()
    assert "${OPENAI_ADMIN_KEY}" in text and "${ANTHROPIC_ADMIN_KEY}" in text


def test_readme_documents_the_limits():
    text = (ROOT / "README.md").read_text()
    assert "Budgets are checked before a request starts." in text
    assert "Provider-reported cost is organization-wide." in text
    assert "have the same access as `GET /v1/usage`" in text
    assert "billing.db" in text


# ═══ fix round 2 (codex re-review of a6b0a303) ═══════════════════════════════

# ── finding 1: every completed paid 2xx is charged, even when discarded ──────

def _chat_body(content: str, usage: dict | None = None) -> bytes:
    body = {"id": "x", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}]}
    if usage is not None:
        body["usage"] = usage
    return json.dumps(body).encode()


def _fusion_server(monkeypatch, tmp_path, n=5):
    cfg = {
        "providers": {f"p{i}": {"base_url": f"http://p{i}.invalid/v1", "api_key": "k",
                                "monthly_budget_usd": 100} for i in range(n)},
        "fusion": {"enabled": True, "panel_size": 4, "diversity": "provider"},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
                   "request_timeout": 5, "stream_timeout": 5},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    conf = srv.load_config()
    pool = [(f"p{i}", conf["providers"][f"p{i}"], f"m{i}") for i in range(n)]
    monkeypatch.setattr(srv, "_fusion_pool", lambda *a, **k: list(pool))
    return srv


def _run_fusion(srv):
    payload = {"model": "llmproxy__fusion", "messages": [{"role": "user", "content": "Q?"}]}
    with srv.app.test_request_context():
        return srv._proxy_fusion("chat/completions", "llmproxy__fusion", payload,
                                 srv.load_config(), srv.get_inbound("openai"), False)


def _requests_by_provider() -> dict[str, int]:
    out: dict[str, int] = {}
    for key, snap in state.get_backend().usage_rows():
        out[key.split("/", 1)[0]] = out.get(key.split("/", 1)[0], 0) + snap["requests"]
    return out


def test_fusion_charges_empty_panel_answers(monkeypatch, tmp_path):
    from flask import Response

    srv = _fusion_server(monkeypatch, tmp_path)
    usage_blk = {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000}

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        sys_msg = (payload.get("messages") or [{}])[0].get("content", "")
        if pn == "p0" and "judge" not in sys_msg and "synthesizer" not in sys_msg:
            return Response(_chat_body("", usage_blk), 200, content_type="application/json")
        return Response(_chat_body(f"answer {pn}", usage_blk), 200,
                        content_type="application/json")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    resp = _run_fusion(srv)
    assert resp.status_code == 200
    rep = json.loads(resp.get_data())["llmproxy_fusion"]
    assert {"model": "p0/m0", "reason": "empty response"} in rep["failed_models"]
    rows = state.get_backend().monthly_spend_rows(billing.current_month_utc())
    assert rows["p0"]["unpriced_requests"] >= 1          # the discarded answer was charged
    assert rows["p0"]["conservative_cost"] > 0


def test_fusion_charges_unusable_judge_and_synth_replies(monkeypatch, tmp_path):
    from flask import Response

    srv = _fusion_server(monkeypatch, tmp_path)
    calls: list[str] = []
    usage_blk = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        sys_msg = (payload.get("messages") or [{}])[0].get("content", "")
        if "impartial judge" in sys_msg or "synthesizer" in sys_msg:
            return Response(_chat_body("", usage_blk), 200, content_type="application/json")
        return Response(_chat_body(f"answer {pn}", usage_blk), 200,
                        content_type="application/json")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    resp = _run_fusion(srv)
    assert resp.status_code == 200
    assert json.loads(resp.get_data())["llmproxy_fusion"]["fell_back"] is True
    # every upstream call that returned 2xx (panel, every judge, every synth) is counted
    assert sum(_requests_by_provider().values()) == len(calls)
    assert len(calls) > 4


def test_charge_discarded_skips_error_only_bodies_and_charges_the_rest(monkeypatch, tmp_path):
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    cfg = _budgeted_cfg()
    server._charge_discarded_response("openai", "gpt-6.2-sol",
                                      b'{"error": {"message": "quota"}}', cfg)
    assert st.monthly_spend_rows(billing.current_month_utc()) == {}
    server._charge_discarded_response("openai", "gpt-6.2-sol", _chat_body(""), cfg,
                                      request_payload={"messages": []})
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["unpriced_requests"] == 1 and row["conservative_cost"] > 0


def test_budget_starved_reply_is_charged_before_the_retry(monkeypatch, tmp_path):
    from flask import Response

    cfg = {"providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                    "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    starved = Response(_chat_body("", {"prompt_tokens": 50, "completion_tokens": 500,
                                       "total_tokens": 550}), 200,
                       content_type="application/json")
    good = Response(_chat_body("ok", {"prompt_tokens": 50, "completion_tokens": 5,
                                      "total_tokens": 55}), 200,
                    content_type="application/json")
    monkeypatch.setattr(srv, "_budget_escalation_enabled", lambda: True)
    monkeypatch.setattr(srv, "_budget_bump_max_retries", lambda: 1)
    monkeypatch.setattr(srv, "_is_budget_truncated_empty", lambda body: b'"ok"' not in body)
    monkeypatch.setattr(srv, "_bumped_budget", lambda payload, pn: {**payload, "max_tokens": 9})
    monkeypatch.setattr(srv, "_proxy_request", lambda *a, **k: good)
    with srv.app.test_request_context():
        out = srv._escalate_budget_if_starved(
            "chat/completions", "paidco", cfg["providers"]["paidco"],
            {"model": "big", "messages": [], "max_tokens": 3}, starved, 10, "t")
    assert out is good
    row = state.get_backend().monthly_spend_rows(billing.current_month_utc())["paidco"]
    assert row["unpriced_requests"] == 1        # the starved 550-token reply


# ── finding 2: translated streams keyed by the passthrough label are charged ──

def test_translated_stream_records_spend_under_the_accounting_label(monkeypatch, tmp_path):
    cfg = {"providers": {"antco": {"base_url": "http://ant.invalid/v1", "api_key": "k",
                                   "protocol": "anthropic", "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    upstream = _FakeStream([
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","model":"x",'
        b'"role":"assistant","content":[]}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ])
    with srv.app.test_request_context(json={"messages": [{"role": "user", "content": "hi"}]}):
        resp = srv._translated_stream_response(
            upstream, srv.get_outbound("anthropic"), srv.get_inbound("openai"),
            "antco", "", srv.load_config(), usage_model="passthrough:messages",
        )
        b"".join(resp.response)
    rows = dict(state.get_backend().usage_rows())
    assert rows["antco/passthrough:messages"]["unpriced_requests"] == 1
    spend = state.get_backend().monthly_spend_rows(billing.current_month_utc())["antco"]
    assert spend["conservative_cost"] > 0


def test_proxy_streaming_passes_the_label_to_the_translated_branch():
    src = (ROOT / "llmproxy" / "server.py").read_text()
    assert "request_payload=payload, usage_model=record_model," in src


# ── finding 3: incomplete usage is never priced at $0 ─────────────────────────

def test_total_only_usage_is_unpriced_not_zero():
    u = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 10_000}
    assert usage.compute_cost("openai", "gpt-6.2-sol", u, _pricing()) == (0.0, "unknown")
    assert usage.extract_usage({"usage": {"total_tokens": 10_000}})["total_tokens"] == 10_000


def test_total_only_usage_on_a_paid_call_adds_conservative_spend():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    server._record_usage("openai", "gpt-6.2-sol", config=_budgeted_cfg(),
                         usage=usage.extract_usage({"usage": {"total_tokens": 10_000}}))
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["unpriced_requests"] == 1
    assert row["conservative_cost"] >= 10_000 * billing.CONSERVATIVE_OUTPUT_PER_TOKEN


def test_zero_count_usage_is_treated_as_missing():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    server._record_usage("openai", "gpt-6.2-sol", config=_budgeted_cfg(),
                         usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                         request_payload={"messages": [], "max_tokens": 100})
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["unpriced_requests"] == 1 and row["conservative_cost"] > 0


def test_provider_cost_kept_without_token_counters():
    u = usage.extract_usage({"usage": {"cost": 0.42}})
    assert u is not None and u["cost"] == pytest.approx(0.42)
    assert usage.compute_cost("openai", "gpt-6.2-sol", u, _pricing()) == (pytest.approx(0.42),
                                                                         "provider")


def test_missing_output_count_inferred_from_total():
    u = {"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 3000}
    cost, src = usage.compute_cost("openai", "gpt-6.2-sol", u, _pricing())
    assert src == "computed"
    assert math.isclose(cost, 1000 * 2e-6 + 2000 * 10e-6, rel_tol=1e-9)
    u2 = {"prompt_tokens": 0, "completion_tokens": 500, "total_tokens": 2500}
    cost2, _ = usage.compute_cost("openai", "gpt-6.2-sol", u2, _pricing())
    assert math.isclose(cost2, 2000 * 2e-6 + 500 * 10e-6, rel_tol=1e-9)


# ── finding 4: an unreadable ledger fails closed for budgeted paid providers ──

def _two_provider_cfg():
    return {
        "providers": {
            "budgeted": {"base_url": "http://b.invalid/v1", "api_key": "k",
                         "model_filter": ["m"], "monthly_budget_usd": 100},
            "open": {"base_url": "http://o.invalid/v1", "api_key": "k", "model_filter": ["m"]},
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }


def _seed_two(srv):
    with srv._model_route_cache_lock:
        srv._model_route_cache.update({"budgeted/m": ("budgeted", "m"), "open/m": ("open", "m")})


def test_ledger_open_failure_refuses_budgeted_paid_calls(monkeypatch, tmp_path):
    srv = _setup_app(monkeypatch, tmp_path, _two_provider_cfg())
    state.configure_billing(None)
    state.mark_billing_unavailable("OperationalError: unable to open database file")
    monkeypatch.setattr(state, "_BACKEND", None)
    _seed_two(srv)
    monkeypatch.setattr(srv.requests, "post", lambda *a, **k: _FakeResponse({
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))
    client = srv.app.test_client()
    body = {"messages": [{"role": "user", "content": "hi"}]}
    r1 = client.post("/v1/chat/completions", json={**body, "model": "budgeted/m"})
    assert r1.status_code == 503
    assert r1.get_json()["error"]["code"] == "budget_ledger_unavailable"
    r2 = client.post("/v1/chat/completions", json={**body, "model": "open/m"})
    assert r2.status_code == 200
    rep = client.get("/v1/budget").get_json()
    assert rep["ledger_error"].startswith("OperationalError")
    assert rep["providers"]["budgeted"]["status"] == "unavailable"


def test_ledger_attach_failure_after_probe_fails_closed(monkeypatch, tmp_path):
    state.configure_billing("/proc/llmproxy-does-not-exist/billing.db")
    state.set_backend(None)
    state.get_backend()
    assert state.billing_unavailable_reason()


def test_ledger_read_error_refuses_instead_of_passing(monkeypatch, tmp_path):
    srv = _setup_app(monkeypatch, tmp_path, _two_provider_cfg())

    def boom(month):
        raise RuntimeError("disk I/O error")

    monkeypatch.setattr(state.get_backend(), "billing_snapshot", boom)
    status = srv._check_provider_budget("budgeted", srv.load_config()["providers"]["budgeted"])
    assert status["exceeded"] is True and status["status"] == "unavailable"
    assert srv._check_provider_budget("open", srv.load_config()["providers"]["open"]) is None


def test_one_transient_write_error_does_not_latch(monkeypatch, tmp_path):
    """The reviewer's probe, inverted: a busy write is held, retried, and budgets reopen."""
    import sqlite3

    from llmproxy import server

    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    state.set_backend(st)
    state.configure_billing(tmp_path / "billing.db")
    cfg = _budgeted_cfg(monthly_budget_usd=100)
    pcfg = cfg["providers"]["openai"]
    good = {"prompt_tokens": 100_000, "completion_tokens": 0, "total_tokens": 100_000}
    fail = {"on": True}
    real = state.BillingLedger.record_monthly_spend

    def flaky(self, *a, **k):
        if fail["on"]:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *a, **k)

    real_entry = state.BillingLedger.record_entry

    def flaky_entry(self, entry):
        if fail["on"]:
            raise sqlite3.OperationalError("database is locked")
        return real_entry(self, entry)

    monkeypatch.setattr(state.BillingLedger, "record_monthly_spend", flaky)
    monkeypatch.setattr(state.BillingLedger, "record_entry", flaky_entry)
    server._record_usage("openai", "gpt-6.2-sol", usage=good, config=cfg)   # $0.20, held
    month = billing.current_month_utc()
    assert st.monthly_spend_rows(month)["openai"]["computed_cost"] == pytest.approx(0.2)
    # while the ledger still refuses writes, budgeted calls are refused
    status = server._check_provider_budget("openai", pcfg)
    assert status["status"] == "unavailable" and "database is locked" in status["ledger_error"]
    fail["on"] = False
    # the next budget check flushes the held $0.20 and reopens the budget
    status = server._check_provider_budget("openai", pcfg)
    assert status["status"] == "ok"
    assert server._enforce_provider_budget("openai", pcfg, "gpt-6.2-sol", cfg) is None
    assert st.billing_ledger.monthly_spend_rows(month)["openai"]["computed_cost"] == \
        pytest.approx(0.2)
    assert state.billing_unavailable_reason() is None
    server._record_usage("openai", "gpt-6.2-sol", usage=good, config=cfg)
    assert st.billing_ledger.monthly_spend_rows(month)["openai"]["computed_cost"] == \
        pytest.approx(0.4)                                     # nothing lost, nothing doubled


def _contention_writer(path, threads, writes):
    import threading as _t

    led = state.BillingLedger(path)
    errors = []

    def run():
        for _ in range(writes):
            try:
                led.record_monthly_spend("2026-11", "openai", computed_cost=0.01,
                                         unpriced_requests=1)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    ts = [_t.Thread(target=run) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        raise SystemExit(f"{len(errors)} write errors, first {errors[0]}")


def test_ledger_survives_four_processes_by_eight_threads(tmp_path):
    """The reviewer measured 'database is locked' at 4 x 8 writers with a 5 s timeout."""
    import multiprocessing as mp

    path = str(tmp_path / "billing.db")
    state.BillingLedger(path).close()
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_contention_writer, args=(path, 8, 25)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    row = state.BillingLedger(path).monthly_spend_rows("2026-11")["openai"]
    assert row["unpriced_requests"] == 4 * 8 * 25
    assert row["computed_cost"] == pytest.approx(4 * 8 * 25 * 0.01)


def test_ledger_setup_takes_no_write_lock(tmp_path):
    """Building a backend while another connection holds the write lock must not block."""
    import sqlite3
    import time as _time

    path = tmp_path / "billing.db"
    state.BillingLedger(path).close()
    holder = sqlite3.connect(str(path), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        t0 = _time.monotonic()
        state.BillingLedger(path).close()
        assert _time.monotonic() - t0 < 2.0
    finally:
        holder.execute("ROLLBACK")
        holder.close()


# ── re-review finding 1: proportionate estimate, corrected by the provider ────

def test_unmetered_estimate_is_proportionate_for_priced_models():
    """The reviewer's magnitudes probe: agent request with max_tokens 64000."""
    opus = lookup_pricing("anthropic", "claude-opus-5-5", _pricing())
    luna = lookup_pricing("openai", "gpt-6-luna", _pricing())
    agent = {"messages": [{"role": "user", "content": "x" * 600_000}], "max_tokens": 64000}
    image = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 1_400_000}}]}],
        "max_tokens": 4096}
    real_agent_opus = 200_000 * 4e-6 + 64000 * 20e-6        # $2.08 worst case at list price
    real_agent_luna = 200_000 * 0.1e-6 + 64000 * 0.5e-6     # $0.052
    c_opus, _ = billing.estimate_unmetered_cost(agent, opus)
    c_luna, _ = billing.estimate_unmetered_cost(agent, luna)
    c_img, toks_img = billing.estimate_unmetered_cost(image, luna)
    # nothing measured: the whole max_tokens (the most the provider can bill),
    # at the model's own rates x1.25, never the $15/$75 floor
    assert 0 < c_opus <= 1.25 * real_agent_opus
    assert 0 < c_luna <= 1.25 * real_agent_luna
    assert c_img < 0.01 and toks_img < 4096 + 2 * billing.UNMETERED_MEDIA_TOKENS
    # an interrupted stream is sized by what was streamed, not by max_tokens
    c_stream, toks_stream = billing.estimate_unmetered_cost(agent, opus,
                                                            streamed_output_tokens=200)
    assert toks_stream - billing.estimate_request_input_tokens(agent) == int(200 * 1.25 + 256)
    assert c_stream < c_opus


def _day_epoch(day: str) -> float:
    import datetime as _dt
    return _dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=_dt.UTC).timestamp()


def test_settled_bill_replaces_that_days_estimates():
    """Bill's rule: a settled, covered day's bill replaces the estimates."""
    s = billing.effective_provider_spend(
        {"computed_cost": 1.0, "conservative_cost": 49.0}, {"reported_cost": 5.0},
        local_days={"2026-11-10": {"computed_cost": 1.0, "conservative_cost": 49.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-12"), "days": {"2026-11-10": 5.0}})
    assert s["effective_usd"] == pytest.approx(5.0)
    # priced spend is a floor even on a settled day
    s2 = billing.effective_provider_spend(
        {"computed_cost": 9.0}, {"reported_cost": 5.0},
        local_days={"2026-11-10": {"computed_cost": 9.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-12"), "days": {"2026-11-10": 5.0}})
    assert s2["effective_usd"] == pytest.approx(9.0)


def test_lagging_report_keeps_estimates_until_it_covers_them():
    """Claude's probe: $20 of estimates vs a $0 lagging report stays $20."""
    s = billing.effective_provider_spend(
        {"conservative_cost": 20.0}, {"reported_cost": 0.0},
        local_days={"2026-11-30": {"conservative_cost": 20.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 3600, "days": {}})
    assert s["effective_usd"] == pytest.approx(20.0)
    # codex's probe: a $12 charge the report has not caught up with
    s2 = billing.effective_provider_spend(
        {"conservative_cost": 12.0}, {"reported_cost": 0.0},
        local_days={"2026-11-30": {"conservative_cost": 12.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 7200,
                       "days": {"2026-11-30": 0.0}})
    assert s2["effective_usd"] == pytest.approx(12.0)


def test_charge_in_both_report_and_ledger_is_counted_once():
    """Codex's $12 overlap (was $24) and Claude's in-flight $0.50 (was $1.00)."""
    s = billing.effective_provider_spend(
        {"computed_cost": 12.0}, {"reported_cost": 12.0},
        local_days={"2026-11-30": {"computed_cost": 12.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 600,
                       "days": {"2026-11-30": 12.0}})
    assert s["effective_usd"] == pytest.approx(12.0)
    s2 = billing.effective_provider_spend(
        {"computed_cost": 0.5}, {"reported_cost": 0.5},
        local_days={"2026-11-30": {"computed_cost": 0.5}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 60,
                       "days": {"2026-11-30": 0.5}})
    assert s2["effective_usd"] == pytest.approx(0.5)


def test_legacy_report_without_days_is_a_safe_max():
    """Codex's legacy probe ($5 report + $12 new estimates was $5): now $12."""
    s = billing.effective_provider_spend({"conservative_cost": 12.0}, {"reported_cost": 5.0})
    assert s["effective_usd"] == pytest.approx(12.0)
    # spend recorded before day buckets existed is still counted
    s2 = billing.effective_provider_spend(
        {"computed_cost": 3.0, "conservative_cost": 4.0}, {"reported_cost": 1.0},
        local_days={"2026-11-30": {"computed_cost": 1.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 60,
                       "days": {"2026-11-30": 1.0}})
    assert s2["effective_usd"] == pytest.approx(1.0 + 6.0)


def test_reconcile_stores_per_day_report_with_poll_start(tmp_path, monkeypatch):
    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    st.record_monthly_spend("2026-11", "openai", computed_cost=1.0, conservative_cost=49.0,
                            day="2026-11-10")
    start = _day_epoch("2026-11-12")
    monkeypatch.setattr(billing.time, "time", lambda: start)

    def fake_get(url, headers=None, params=None, timeout=None):
        return _R(payload={"data": [{"start_time": int(_day_epoch("2026-11-10")),
                                     "results": [{"amount": {"value": 5.0}}]}],
                           "has_more": False})

    res = billing.reconcile_provider_billing(
        "openai", {"base_url": "https://api.openai.com/v1", "admin_api_key": "k"}, st,
        month="2026-11", http_get=fake_get)
    assert res["days"] == {"2026-11-10": 5.0}
    rep = st.reported_day_rows("2026-11")["openai"]
    assert rep["fetched_at"] == start and rep["days"] == {"2026-11-10": 5.0}
    status = billing.evaluate_provider_budget("openai", {"monthly_budget_usd": 10}, st,
                                              month="2026-11")
    assert status["spend_usd"] == pytest.approx(5.0) and not status["exceeded"]
    # a failed poll keeps the last good per-day report
    billing.reconcile_provider_billing(
        "openai", {"base_url": "https://api.openai.com/v1", "admin_api_key": "k"}, st,
        month="2026-11", http_get=lambda *a, **k: _R(status=500))
    assert st.reported_day_rows("2026-11")["openai"]["days"] == {"2026-11-10": 5.0}


def test_anthropic_report_days_from_iso_buckets():
    page = {"data": [{"starting_at": "2026-11-03T00:00:00Z",
                      "results": [{"amount": "250", "currency": "USD"}]}],
            "has_more": False}
    res = billing.fetch_anthropic_month_costs(
        "k", month="2026-11", http_get=lambda *a, **k: _R(payload=page))
    assert res["days"] == {"2026-11-03": 2.5}


def test_spend_is_bucketed_by_day_in_the_ledger(tmp_path):
    led = state.BillingLedger(tmp_path / "billing.db")
    led.record_monthly_spend("2026-11", "openai", computed_cost=1.0, day="2026-11-03")
    led.record_monthly_spend("2026-11", "openai", conservative_cost=2.0, day="2026-11-04")
    days = led.daily_spend_rows("2026-11")["openai"]
    assert days["2026-11-03"]["computed_cost"] == pytest.approx(1.0)
    assert days["2026-11-04"]["conservative_cost"] == pytest.approx(2.0)


def test_old_ledger_file_gains_the_sync_column(tmp_path):
    import sqlite3

    path = tmp_path / "billing.db"
    conn = sqlite3.connect(str(path))
    conn.execute("""CREATE TABLE billing_reconcile (month TEXT NOT NULL, provider TEXT NOT NULL,
        reported_cost REAL, currency TEXT NOT NULL DEFAULT 'usd', last_synced_at REAL,
        last_error TEXT, source TEXT NOT NULL DEFAULT '', PRIMARY KEY (month, provider))""")
    conn.commit()
    conn.close()
    led = state.BillingLedger(path)
    led.upsert_billing_reconcile("2026-11", "openai", 3.0, local_at_sync=1.0)
    assert led.billing_reconcile_rows("2026-11")["openai"]["local_at_sync"] == 1.0


# ── low items ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("streaming", [False, True])
def test_fusion_with_every_synth_over_budget_returns_the_panel_answer(monkeypatch, tmp_path,
                                                                     streaming):
    from flask import Response

    srv = _fusion_server(monkeypatch, tmp_path)
    calls: list[str] = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        sys_msg = (payload.get("messages") or [{}])[0].get("content", "")
        calls.append("synth" if "synthesizer" in sys_msg else pn)
        return Response(_chat_body(f"answer {pn}", {"prompt_tokens": 1, "completion_tokens": 1,
                                                    "total_tokens": 2}),
                        200, content_type="application/json")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    # _fusion_pool is stubbed, so _over_budget is only consulted for synthesizers
    monkeypatch.setattr(srv, "_over_budget", lambda *a: True)
    payload = {"model": "llmproxy__fusion", "messages": [{"role": "user", "content": "Q?"}]}
    with srv.app.test_request_context():
        resp = srv._proxy_fusion("chat/completions", "llmproxy__fusion", payload,
                                 srv.load_config(), srv.get_inbound("openai"), streaming)
        data = b"".join(resp.response)
    assert resp.status_code == 200
    assert "synth" not in calls                       # no extra paid synthesizer call
    if streaming:
        assert resp.content_type.startswith("text/event-stream")
        assert b"answer p" in data and data.rstrip().endswith(b"data: [DONE]")
    else:
        body = json.loads(data)
        assert body["choices"][0]["message"]["content"].startswith("answer p")
        assert body["llmproxy_fusion"]["fell_back"] is True


def test_corrupt_ledger_log_says_how_to_recover(tmp_path, monkeypatch, caplog):
    import logging

    from llmproxy import __main__ as m

    (tmp_path / "billing.db").write_bytes(b"this is not a sqlite database" * 200)
    monkeypatch.setattr(m, "get_state_dir", lambda: tmp_path)
    with caplog.at_level(logging.ERROR, logger="llmproxy"):
        assert m._prepare_billing_ledger() is None
    assert "move it aside" in caplog.text
    assert state.billing_unavailable_reason()


def test_readme_says_the_admin_key_is_returned_only_masked():
    text = (ROOT / "README.md").read_text()
    assert "the admin\n  API returns it only masked" in text
    assert "never returned by an endpoint" not in text


# ═══ fix round 4 (codex re-review 2 of 42d351d1) ═════════════════════════════

# ── finding 1: a failed write is durable and visible to every worker ─────────

def _hold_write_lock(path):
    import sqlite3

    holder = sqlite3.connect(str(path), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    return holder


def test_failed_write_is_journaled_and_seen_by_a_sibling_and_after_restart(tmp_path,
                                                                          monkeypatch):
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    worker_a = state.BillingLedger(path)
    holder = _hold_write_lock(path)
    try:
        worker_a.record_monthly_spend("2026-11", "openai", computed_cost=3.0,
                                      unpriced_requests=1)          # database busy
        journal = tmp_path / "billing.db.pending"
        assert journal.exists() and journal.stat().st_size > 0
        # a sibling worker (or a restarted process) counts it while still busy
        worker_b = state.BillingLedger(path)
        assert worker_b.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == \
            pytest.approx(3.0)
        assert worker_a.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == \
            pytest.approx(3.0)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    # writes work again: replayed exactly once, by whichever worker gets there first
    assert worker_b.replay_journal() is None
    assert worker_a.replay_journal() is None
    assert journal.stat().st_size == 0
    restarted = state.BillingLedger(path)
    row = restarted.monthly_spend_rows("2026-11")["openai"]
    assert row["computed_cost"] == pytest.approx(3.0) and row["unpriced_requests"] == 1
    restarted.record_monthly_spend("2026-11", "openai", computed_cost=1.0)
    assert restarted.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == \
        pytest.approx(4.0)


def test_journal_replay_is_idempotent_across_a_crash_before_truncate(tmp_path, monkeypatch):
    """An entry applied but not yet removed from the journal is never applied twice."""
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    holder = _hold_write_lock(path)
    try:
        led.record_monthly_spend("2026-11", "anthropic", computed_cost=2.5)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    journal = tmp_path / "billing.db.pending"
    saved = journal.read_text()
    assert led.replay_journal() is None
    journal.write_text(saved)            # as if the process died before emptying it
    assert state.BillingLedger(path).monthly_spend_rows("2026-11")["anthropic"][
        "computed_cost"] == pytest.approx(2.5)


def test_budget_counts_journaled_spend_from_another_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    other = state.BillingLedger(path)
    holder = _hold_write_lock(path)
    try:
        other.record_monthly_spend(billing.current_month_utc(), "openai", computed_cost=150.0)
        st = state.InMemoryState()
        st.attach_billing_ledger(state.BillingLedger(path))
        status = billing.evaluate_provider_budget("openai", {"monthly_budget_usd": 100}, st)
        assert status["exceeded"] is True and status["spend_usd"] == pytest.approx(150.0)
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_check_attaches_the_ledger_before_reading_the_marker(monkeypatch, tmp_path):
    from llmproxy import server

    state.configure_billing("/proc/llmproxy-does-not-exist/billing.db")
    state.set_backend(None)                      # no backend built yet
    pcfg = {"base_url": "https://api.openai.com/v1", "monthly_budget_usd": 100}
    status = server._check_provider_budget("openai", pcfg)
    assert status["status"] == "unavailable"     # the very first check refuses


# ── finding 2: a response is charged exactly once ─────────────────────────────

def _quota_body_with_usage() -> bytes:
    return json.dumps({"error": {"message": "rate limit exceeded",
                                 "type": "rate_limit_exceeded"},
                       "usage": {"prompt_tokens": 100, "completion_tokens": 100,
                                 "total_tokens": 200}}).encode()


def _two_account_server(monkeypatch, tmp_path, budget):
    cfg = {"providers": {"paidco": {
        "base_url": "http://paid.invalid/v1", "model_filter": ["big"],
        "accounts": [{"key": "k1", "label": "a"}, {"key": "k2", "label": "b"}],
        "monthly_budget_usd": budget}},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    return _setup_app(monkeypatch, tmp_path, cfg)


def _spend_and_requests(provider):
    rows = state.get_backend().monthly_spend_rows(billing.current_month_utc())
    reqs = sum(r["requests"] for k, r in state.get_backend().usage_rows()
               if k.split("/", 1)[0].split("#")[0] == provider)
    return rows.get(provider, {}), reqs


def test_exhausted_failover_response_is_not_charged_twice(monkeypatch, tmp_path):
    from flask import Response

    srv = _two_account_server(monkeypatch, tmp_path, budget=100)
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_quota_body_with_usage(), 200, content_type="application/json")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    conf = srv.load_config()
    resp, acct = srv._call_with_account_failover(
        "chat/completions", "paidco", conf["providers"]["paidco"],
        {"model": "big", "messages": []}, 10, config=conf)
    assert len(calls) == 2 and resp.status_code == 200
    row, reqs = _spend_and_requests("paidco")
    assert row["unpriced_requests"] == 2 and reqs == 2
    # the caller (panel, judge or synth) then discards that same last response
    srv._charge_discarded_response("paidco", "big", resp, conf, account_id=acct)
    srv._charge_response_once("paidco", "big", resp, conf, account_id=acct)
    row2, reqs2 = _spend_and_requests("paidco")
    assert row2["unpriced_requests"] == 2 and reqs2 == 2
    assert row2["conservative_cost"] == pytest.approx(row["conservative_cost"])


# ── finding 3: every further paid attempt re-checks the budget ────────────────

def test_failover_stops_when_a_charge_crosses_the_budget(monkeypatch, tmp_path):
    from flask import Response

    srv = _two_account_server(monkeypatch, tmp_path, budget=0.001)
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_quota_body_with_usage(), 200, content_type="application/json")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    conf = srv.load_config()
    resp, acct = srv._call_with_account_failover(
        "chat/completions", "paidco", conf["providers"]["paidco"],
        {"model": "big", "messages": []}, 10, config=conf)
    assert len(calls) == 1                       # 200 tokens at $15/$75 per M > $0.001
    assert resp.status_code == 402 and acct is None


def test_failover_stops_when_the_charge_cannot_be_saved(monkeypatch, tmp_path):
    from flask import Response

    srv = _two_account_server(monkeypatch, tmp_path, budget=100)
    calls = []

    def fake(endpoint, pn, cfg, payload, timeout, **kw):
        calls.append(pn)
        return Response(_quota_body_with_usage(), 200, content_type="application/json")

    def nowhere(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(srv, "_proxy_request", fake)
    monkeypatch.setattr(state.BillingLedger, "record_monthly_spend", nowhere)
    monkeypatch.setattr(state.BillingLedger, "record_entry", nowhere)
    conf = srv.load_config()
    resp, acct = srv._call_with_account_failover(
        "chat/completions", "paidco", conf["providers"]["paidco"],
        {"model": "big", "messages": []}, 10, config=conf)
    assert len(calls) == 1
    assert resp.status_code == 503 and acct is None


def test_escalation_does_not_retry_past_the_budget(monkeypatch, tmp_path):
    from flask import Response

    cfg = {"providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                    "monthly_budget_usd": 0.01}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    starved = Response(_chat_body("", {"prompt_tokens": 100, "completion_tokens": 1000,
                                       "total_tokens": 1100}), 200,
                       content_type="application/json")
    retried = []
    monkeypatch.setattr(srv, "_budget_escalation_enabled", lambda: True)
    monkeypatch.setattr(srv, "_budget_bump_max_retries", lambda: 2)
    monkeypatch.setattr(srv, "_is_budget_truncated_empty", lambda body: True)
    monkeypatch.setattr(srv, "_bumped_budget", lambda payload, pn: {**payload, "max_tokens": 9})
    monkeypatch.setattr(srv, "_proxy_request", lambda *a, **k: retried.append(1))
    with srv.app.test_request_context():
        out = srv._escalate_budget_if_starved(
            "chat/completions", "paidco", cfg["providers"]["paidco"],
            {"model": "big", "messages": [], "max_tokens": 3}, starved, 10, "t")
    assert out is starved and retried == []       # 1000 tokens at $75/M > $0.01
    # and the starved reply is not charged again by the caller's discard
    before = _spend_and_requests("paidco")[0]["conservative_cost"]
    srv._charge_discarded_response("paidco", "big", out, srv.load_config())
    assert _spend_and_requests("paidco")[0]["conservative_cost"] == pytest.approx(before)


# ── finding 4: a stream closed before its body is read is still accounted ────

class _ClosableStream(_FakeStream):
    def __init__(self, chunks):
        super().__init__(chunks)
        self.closed = False

    def close(self):
        self.closed = True


def test_translated_stream_closed_before_iteration_records_spend(monkeypatch, tmp_path):
    cfg = {"providers": {"antco": {"base_url": "http://ant.invalid/v1", "api_key": "k",
                                   "protocol": "anthropic", "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    upstream = _ClosableStream([b'event: message_stop\ndata: {"type":"message_stop"}\n\n'])
    with srv.app.test_request_context(json={"messages": [{"role": "user", "content": "hi"}]}):
        resp = srv._translated_stream_response(
            upstream, srv.get_outbound("anthropic"), srv.get_inbound("openai"),
            "antco", "", srv.load_config(), usage_model="passthrough:messages",
            request_payload={"messages": [{"role": "user", "content": "hi"}]},
        )
    resp.close()                                      # never iterated
    assert upstream.closed
    rows = dict(state.get_backend().usage_rows())
    assert rows["antco/passthrough:messages"]["unpriced_requests"] == 1
    resp.close()                                      # idempotent
    assert dict(state.get_backend().usage_rows())[
        "antco/passthrough:messages"]["unpriced_requests"] == 1


def test_identity_stream_closed_before_iteration_records_spend(monkeypatch, tmp_path):
    cfg = {"providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                    "model_filter": ["big"], "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    upstream = _ClosableStream([b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'])
    monkeypatch.setattr(srv.requests, "post", lambda *a, **k: upstream)
    payload = {"model": "big", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with srv.app.test_request_context(json=payload):
        resp = srv._proxy_streaming("chat/completions", "paidco",
                                    srv.load_config()["providers"]["paidco"], payload, 10,
                                    config=srv.load_config())
    resp.close()
    assert upstream.closed
    row, reqs = _spend_and_requests("paidco")
    assert row["unpriced_requests"] == 1 and reqs == 1   # pre-count only, charged once


def test_translated_stream_with_usage_does_not_count_the_request_twice(monkeypatch, tmp_path):
    cfg = {"providers": {"antco": {"base_url": "http://ant.invalid/v1", "api_key": "k",
                                   "protocol": "anthropic", "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    upstream = _ClosableStream([
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","model":"x",'
        b'"role":"assistant","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ])
    with srv.app.test_request_context(json={"messages": []}):
        resp = srv._translated_stream_response(
            upstream, srv.get_outbound("anthropic"), srv.get_inbound("openai"),
            "antco", "claude-x", srv.load_config())
        b"".join(resp.response)
    resp.close()
    snap = dict(state.get_backend().usage_rows())["antco/claude-x"]
    assert snap["requests"] == 0          # the opener's pre-count is the only request count
    assert snap["total_tokens"] > 0


# ── codex re-review 3 finding 6: the fallback never undercounts output ────────

def test_unmeasured_output_uses_the_whole_max_tokens():
    """Codex's probe: max_tokens 64000 at $75/M must not be capped at 4,096 tokens."""
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64000}
    cost, toks = billing.estimate_unmetered_cost(payload, None)
    assert toks - billing.estimate_request_input_tokens(payload) == 64000
    assert cost >= 64000 * billing.CONSERVATIVE_OUTPUT_PER_TOKEN   # >= $4.80


def test_body_without_usage_is_sized_by_its_text():
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    body = _chat_body("z" * 30_000)          # ~10,000 output tokens, no usage block
    server._record_usage("openai", "gpt-6.2-sol", usage=None, config=_budgeted_cfg(),
                         request_payload={"messages": [{"role": "user", "content": "q"}]},
                         response_body=body)
    row = st.monthly_spend_rows(billing.current_month_utc())["openai"]
    assert row["conservative_cost"] >= 10_000 * 10e-6 * 1.25       # gpt-6.2-sol output x1.25
    assert billing.estimate_output_tokens_from_body(body) == 10_000


def test_stream_meter_counts_text_not_events():
    from llmproxy import server

    m = server._DeltaMeter()
    big = json.dumps({"choices": [{"delta": {"content": "w" * 9000}}]}).encode()
    tool = json.dumps({"choices": [{"delta": {"tool_calls": [
        {"function": {"name": "f", "arguments": "a" * 2999}}]}}]}).encode()
    stream = b"data: " + big + b"\n\ndata: " + tool + b"\n\ndata: [DONE]\n\n"
    for i in range(0, len(stream), 700):           # split across arbitrary chunk boundaries
        m.feed_bytes(stream[i:i + 700])
    assert m.deltas == 2
    assert m.tokens == (9000 + 1 + 2999) // 3


def test_estimate_uses_the_long_context_tier():
    sol = lookup_pricing("openai", "gpt-6.2-sol", _pricing())
    payload = {"messages": [{"role": "user", "content": "hello world " * 100_000}],
               "max_tokens": 100}
    cost, toks = billing.estimate_unmetered_cost(payload, sol)
    prompt = toks - 100
    assert prompt > 272_000
    assert math.isclose(cost, (prompt * 4e-6 + 100 * 15e-6) * 1.25, rel_tol=1e-6)


# ── Claude re-review 3 LOW 1: a busy write does not block budget reads ────────

def test_budget_reads_are_not_blocked_by_a_busy_flush(tmp_path, monkeypatch):
    import threading as _t
    import time as _time

    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 2.0)
    path = tmp_path / "billing.db"
    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(path))
    st.record_monthly_spend("2026-11", "openai", computed_cost=1.0)
    holder = _hold_write_lock(path)
    try:
        writer = _t.Thread(target=lambda: st.record_monthly_spend(
            "2026-11", "openai", computed_cost=2.0))
        writer.start()
        _time.sleep(0.3)                              # the writer is now waiting on SQLite
        t0 = _time.monotonic()
        rows = st.monthly_spend_rows("2026-11")
        elapsed = _time.monotonic() - t0
        assert elapsed < 0.5
        assert rows["openai"]["computed_cost"] >= 3.0 - 1e-9   # held amount is visible
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        writer.join(10)
    assert st.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(3.0)


# ═══ fix round 5 (Claude re-review 4 of 85da87db) ════════════════════════════

def _journal_one(tmp_path, monkeypatch, amount):
    """A ledger with $1 in SQLite and *amount* journaled while SQLite was busy."""
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    writer = state.BillingLedger(path)
    writer.record_monthly_spend("2026-11", "openai", computed_cost=1.0, day="2026-11-05")
    holder = _hold_write_lock(path)
    try:
        writer.record_monthly_spend("2026-11", "openai", computed_cost=amount, day="2026-11-06")
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert (tmp_path / "billing.db.pending").stat().st_size > 0
    return path, writer


@pytest.mark.parametrize("when", ["after_journal_read", "inside_the_snapshot"])
def test_read_racing_a_sibling_replay_counts_the_entry_once(tmp_path, monkeypatch, when):
    """The reviewer's deterministic probe: true total $51 (the racing read gave $1)."""
    path, sibling = _journal_one(tmp_path, monkeypatch, 50.0)
    reader = state.BillingLedger.__new__(state.BillingLedger)
    reader.path = path
    reader._local = __import__("threading").local()
    reader._journal = path.with_name(path.name + ".pending")
    reader._journal_lock = path.with_name(path.name + ".pending.lock")

    if when == "after_journal_read":
        real = state.BillingLedger._journal_snapshot

        def snap(self, month):
            out = real(self, month)
            assert sibling.replay_journal() is None      # the sibling replays right here
            return out

        monkeypatch.setattr(state.BillingLedger, "_journal_snapshot", snap)
    else:
        real_ids = state.BillingLedger._applied_ids

        def ids(self, wanted):
            if self is reader:
                assert sibling.replay_journal() is None  # replay commits mid-snapshot
            return real_ids(self, wanted)

        monkeypatch.setattr(state.BillingLedger, "_applied_ids", ids)
    month = reader.monthly_spend_rows("2026-11")["openai"]
    assert month["computed_cost"] == pytest.approx(51.0)


def test_daily_read_racing_a_sibling_replay_counts_the_entry_once(tmp_path, monkeypatch):
    path, sibling = _journal_one(tmp_path, monkeypatch, 7.0)
    reader = state.BillingLedger(path)                  # opening replays the first $7
    # journal another $7 so the reader has an unreplayed entry to race on
    holder = _hold_write_lock(path)
    try:
        sibling.record_monthly_spend("2026-11", "openai", computed_cost=7.0, day="2026-11-07")
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    real = state.BillingLedger._journal_snapshot

    def snap(self, month):
        out = real(self, month)
        if self is reader:
            assert sibling.replay_journal() is None
        return out

    monkeypatch.setattr(state.BillingLedger, "_journal_snapshot", snap)
    days = reader.daily_spend_rows("2026-11")["openai"]
    assert days["2026-11-07"]["computed_cost"] == pytest.approx(7.0)
    assert sum(d["computed_cost"] for d in days.values()) == pytest.approx(15.0)


def test_torn_journal_tail_does_not_swallow_the_next_charge(tmp_path, monkeypatch):
    """The reviewer's $13 case: a valid $4 entry, a torn tail, then a $9 charge."""
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    journal = tmp_path / "billing.db.pending"
    journal.write_text(json.dumps({"id": "a" * 32, "month": "2026-11", "day": "2026-11-05",
                                   "provider": "openai", "computed_cost": 4.0}) + "\n"
                       + '{"id": "torn", "mon')            # no trailing newline
    holder = _hold_write_lock(path)
    try:
        led.record_monthly_spend("2026-11", "openai", computed_cost=9.0, day="2026-11-05")
        assert led.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == \
            pytest.approx(13.0)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert led.replay_journal() is None
    assert led.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(13.0)
    assert journal.stat().st_size == 0
    rejected = tmp_path / "billing.db.pending.rejected"
    assert '{"id": "torn", "mon' in rejected.read_text()     # kept for inspection


def test_entry_without_month_does_not_block_the_journal(tmp_path):
    led = state.BillingLedger(tmp_path / "billing.db")
    journal = tmp_path / "billing.db.pending"
    journal.write_text(json.dumps({"id": "p" * 32, "provider": "openai",
                                   "computed_cost": 1.0}) + "\n"
                       + json.dumps({"id": "g" * 32, "month": "2026-11", "day": "2026-11-05",
                                     "provider": "openai", "computed_cost": 3.0}) + "\n")
    assert led.replay_journal() is None
    assert journal.stat().st_size == 0
    assert led.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(3.0)


def test_cycling_stream_finalizer_carries_the_request_payload():
    src = (ROOT / "llmproxy" / "server.py").read_text()
    assert "sent=upstream_payload" in src and "request_payload=sent" in src
    assert "account_id=account_id,\n                    request_payload=upstream_payload," in src


# ═══ fix round 6 (codex re-review 4 of b08cd404) ═════════════════════════════

# ── finding 1: unappliable journal records keep budgeted providers refused ────

def test_bad_amount_record_is_rejected_and_keeps_admission_closed(tmp_path, monkeypatch):
    """Codex's probe: computed_cost "oops" before a valid $12 entry."""
    from llmproxy import server

    path = tmp_path / "billing.db"
    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(path))
    state.set_backend(st)
    month = billing.current_month_utc()
    day = state.utc_day()
    journal = tmp_path / "billing.db.pending"
    journal.write_text(
        json.dumps({"id": "b" * 32, "month": month, "day": day, "provider": "openai",
                    "computed_cost": "oops"}) + "\n"
        + json.dumps({"id": "c" * 32, "month": month, "day": day, "provider": "openai",
                      "computed_cost": 12.0}) + "\n")
    # reads never raise on it, and the valid entry still counts
    assert st.monthly_spend_rows(month)["openai"]["computed_cost"] == pytest.approx(12.0)
    pcfg = {"base_url": "https://api.openai.com/v1", "monthly_budget_usd": 100}
    status = server._check_provider_budget("openai", pcfg)
    assert status["status"] == "unavailable"
    assert "pending.rejected" in status["ledger_error"]
    assert st.billing_ledger.monthly_spend_rows(month)["openai"]["computed_cost"] == \
        pytest.approx(12.0)                                      # applied exactly once
    assert journal.stat().st_size == 0
    rejected = tmp_path / "billing.db.pending.rejected"
    assert '"oops"' in rejected.read_text()
    # still refused on the next check, until an operator removes the file
    assert server._check_provider_budget("openai", pcfg)["status"] == "unavailable"
    rejected.unlink()
    assert server._check_provider_budget("openai", pcfg)["status"] == "ok"


@pytest.mark.parametrize("bad", [
    {"month": "2026-13", "provider": "openai", "computed_cost": 1.0},
    {"month": "2026-11", "provider": "", "computed_cost": 1.0},
    {"month": "2026-11", "provider": "openai", "computed_cost": -1.0},
    {"month": "2026-11", "provider": "openai", "computed_cost": float("nan")},
    {"month": "2026-11", "provider": "openai", "unpriced_requests": 1.5},
    {"month": "2026-11", "day": "2026-12-01", "provider": "openai", "computed_cost": 1.0},
    {"month": "2026-11", "provider": ["x"], "computed_cost": 1.0},
])
def test_every_journal_field_is_validated(bad):
    assert not state._valid_journal_entry({"id": "d" * 32, **bad})
    assert state._valid_journal_entry({"id": "d" * 32, "month": "2026-11", "day": "2026-11-02",
                                       "provider": "openai", "computed_cost": 1.0,
                                       "unpriced_requests": 2})


def test_unreadable_journal_line_refuses_even_before_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    (tmp_path / "billing.db.pending").write_text('{"id": "torn", "mon\n')
    holder = _hold_write_lock(path)                  # replay cannot run yet
    try:
        assert led.unresolved_reason() and "unreadable" in led.unresolved_reason()
    finally:
        holder.execute("ROLLBACK")
        holder.close()


# ── finding 2: no false success while a flush is undecided; bounded waits ─────

def test_second_flush_never_reports_success_during_an_undecided_retry(tmp_path):
    import threading as _t

    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    gate, entered = _t.Event(), _t.Event()

    class Stuck:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def record_monthly_spend(self, *a, **k):
            entered.set()
            gate.wait(5)
            raise OSError("disk full")              # SQLite and journal both failed

    real = st.billing_ledger
    st._billing_ledger = Stuck(real)
    t = _t.Thread(target=lambda: st.record_monthly_spend("2026-11", "openai",
                                                         computed_cost=5.0))
    t.start()
    assert entered.wait(5)
    # a budget check's flush finds the map empty but the first flush undecided
    assert st.flush_pending_spend(wait_s=0.2) is not None
    gate.set()
    t.join(5)
    assert st.ledger_write_error and "disk full" in st.ledger_write_error
    assert st.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(5.0)
    st._billing_ledger = real                     # storage works again
    assert st.flush_pending_spend() is None
    assert real.monthly_spend_rows("2026-11")["openai"]["computed_cost"] == pytest.approx(5.0)


def test_stalled_writer_with_a_nonempty_journal_does_not_block_reads(tmp_path, monkeypatch):
    import threading as _t
    import time as _time

    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 3.0)
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    month = "2026-11"
    (tmp_path / "billing.db.pending").write_text(json.dumps(
        {"id": "e" * 32, "month": month, "day": "2026-11-05", "provider": "openai",
         "computed_cost": 4.0}) + "\n")
    holder = _hold_write_lock(path)
    try:
        replayer = _t.Thread(target=led.replay_journal)   # waits on SQLite for ~3 s
        replayer.start()
        _time.sleep(0.3)
        reader = state.BillingLedger.__new__(state.BillingLedger)
        reader.path, reader._local = path, _t.local()
        reader._journal = path.with_name(path.name + ".pending")
        reader._journal_lock = path.with_name(path.name + ".pending.lock")
        t0 = _time.monotonic()
        rows = reader.monthly_spend_rows(month)
        assert _time.monotonic() - t0 < 0.5
        assert rows["openai"]["computed_cost"] == pytest.approx(4.0)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        replayer.join(10)


def test_budget_check_wait_is_bounded_during_a_stall(tmp_path, monkeypatch):
    import time as _time

    from llmproxy import server

    path = tmp_path / "billing.db"
    st = state.InMemoryState()
    st.attach_billing_ledger(state.BillingLedger(path))
    state.set_backend(st)
    (tmp_path / "billing.db.pending").write_text(json.dumps(
        {"id": "f" * 32, "month": billing.current_month_utc(), "provider": "openai",
         "computed_cost": 1.0}) + "\n")
    holder = _hold_write_lock(path)
    try:
        t0 = _time.monotonic()
        status = server._check_provider_budget(
            "openai", {"base_url": "https://api.openai.com/v1", "monthly_budget_usd": 100})
        assert _time.monotonic() - t0 < 4.0           # not the 30 s busy timeout
        assert status["status"] in ("ok", "unavailable")
    finally:
        holder.execute("ROLLBACK")
        holder.close()


# ── finding 3: explicit coverage; legacy spend; newest poll; one clock ────────

def test_absent_day_is_not_a_zero_bucket():
    """Codex: an empty report plus $12 of estimates dropped to $0 at settle."""
    s = billing.effective_provider_spend(
        {"conservative_cost": 12.0}, {"reported_cost": 0.0},
        local_days={"2026-11-10": {"conservative_cost": 12.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-20"), "days": {}})
    assert s["effective_usd"] == pytest.approx(12.0)
    # an explicit $0 bucket on a settled day is the bill: estimates go, priced stays
    s2 = billing.effective_provider_spend(
        {"computed_cost": 2.0, "conservative_cost": 12.0}, {"reported_cost": 0.0},
        local_days={"2026-11-10": {"computed_cost": 2.0, "conservative_cost": 12.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-20"), "days": {"2026-11-10": 0.0}})
    assert s2["effective_usd"] == pytest.approx(2.0)


def test_legacy_unbucketed_spend_is_not_double_counted():
    """Codex: $12 legacy spend plus the same reported $12 gave $24."""
    s = billing.effective_provider_spend(
        {"computed_cost": 12.0}, {"reported_cost": 12.0}, local_days={},
        reported_days={"fetched_at": _day_epoch("2026-11-20"), "days": {"2026-11-10": 12.0}})
    assert s["effective_usd"] == pytest.approx(12.0)


def test_organization_report_overlaps_local_spend_by_design():
    """Codex: independent $12 local and $15 organization. Documented: the larger counts."""
    s = billing.effective_provider_spend(
        {"computed_cost": 12.0}, {"reported_cost": 15.0},
        local_days={"2026-11-30": {"computed_cost": 12.0}},
        reported_days={"fetched_at": _day_epoch("2026-11-30") + 60,
                       "days": {"2026-11-30": 15.0}})
    assert s["effective_usd"] == pytest.approx(15.0)


def test_bucket_without_results_is_explicit_coverage():
    page = {"data": [{"start_time": int(_day_epoch("2026-11-04")), "results": []}],
            "has_more": False}
    res = billing.fetch_openai_month_costs("k", month="2026-11",
                                           http_get=lambda *a, **k: _R(payload=page))
    assert res["days"] == {"2026-11-04": 0.0}


@pytest.mark.parametrize("use_ledger", [True, False])
def test_an_older_poll_never_replaces_a_newer_report(tmp_path, use_ledger):
    st = state.InMemoryState()
    if use_ledger:
        st.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    st.upsert_reported_days("2026-11", "openai", {"2026-11-04": 9.0}, fetched_at=200.0)
    st.upsert_reported_days("2026-11", "openai", {"2026-11-04": 1.0}, fetched_at=100.0)
    row = st.reported_day_rows("2026-11")["openai"]
    assert row["fetched_at"] == 200.0 and row["days"] == {"2026-11-04": 9.0}


def test_month_and_day_come_from_one_clock_reading(monkeypatch):
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)
    edge = _day_epoch("2026-12-01") - 0.001           # 2026-11-30T23:59:59.999Z
    monkeypatch.setattr(server.time, "time", lambda: edge)
    server._record_usage("openai", "gpt-6.2-sol", config=_budgeted_cfg(),
                         usage={"prompt_tokens": 10, "completion_tokens": 5,
                                "total_tokens": 15})
    assert "openai" in st.monthly_spend_rows("2026-11")
    assert "2026-11-30" in st.daily_spend_rows("2026-11")["openai"]


# ── finding 4: unobserved output is not a measured zero ───────────────────────

def test_stream_closed_before_first_read_uses_max_tokens(monkeypatch, tmp_path):
    cfg = {"providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                    "model_filter": ["big"], "monthly_budget_usd": 100}},
           "sync_believed_free_on_startup": False,
           "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"}}
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    upstream = _ClosableStream([b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'])
    monkeypatch.setattr(srv.requests, "post", lambda *a, **k: upstream)
    payload = {"model": "big", "messages": [{"role": "user", "content": "hi"}],
               "stream": True, "max_tokens": 64000}
    with srv.app.test_request_context(json=payload):
        resp = srv._proxy_streaming("chat/completions", "paidco",
                                    srv.load_config()["providers"]["paidco"], payload, 10,
                                    config=srv.load_config())
    resp.close()
    row, _ = _spend_and_requests("paidco")
    assert row["conservative_cost"] >= 64000 * billing.CONSERVATIVE_OUTPUT_PER_TOKEN  # >= $4.80


def test_meter_distinguishes_unseen_from_zero():
    from llmproxy import server

    m = server._DeltaMeter()
    assert m.tokens is None
    m.feed_bytes(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
    assert m.tokens is None                      # a role-only opener measures nothing
    m.feed_bytes(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
    assert m.tokens == 2                         # a finished, empty reply is a measurement


def test_unknown_body_shape_is_unmeasured():
    assert billing.estimate_output_tokens_from_body({"id": "x", "object": "thing"}) is None
    assert billing.estimate_output_tokens_from_body(b'{"choices": []}') == 0


# ═══ fix round 7 (codex re-review 5 of 34d50b39) ═════════════════════════════

# ── finding 1: journal values bounded without raising; checks under the lock ──

@pytest.mark.parametrize("bad", [
    {"unpriced_tokens": 2**63},                   # codex: SQLite cannot bind it
    {"computed_cost": 10**400},                   # codex: raised inside the validator
    {"computed_cost": 1e12},
    {"unpriced_requests": -1},
])
def test_out_of_range_journal_values_are_rejected_without_raising(bad):
    entry = {"id": "h" * 32, "month": "2026-11", "provider": "openai", **bad}
    assert state._valid_journal_entry(entry) is False


def test_huge_token_count_is_quarantined_not_stuck(tmp_path):
    led = state.BillingLedger(tmp_path / "billing.db")
    journal = tmp_path / "billing.db.pending"
    journal.write_text(
        json.dumps({"id": "i" * 32, "month": "2026-11", "provider": "openai",
                    "unpriced_tokens": 2**63}) + "\n"
        + json.dumps({"id": "j" * 32, "month": "2026-11", "provider": "openai",
                      "computed_cost": 12.0}) + "\n")
    assert led.replay_journal() is None                  # later entries still replay
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(12.0)
    assert led.unresolved_reason() and "rejected" in led.unresolved_reason()


def test_uncertainty_check_never_raises(tmp_path, monkeypatch):
    led = state.BillingLedger(tmp_path / "billing.db")
    (tmp_path / "billing.db.pending").write_text("x\n")

    def boom(self, rejects=None):
        raise RuntimeError("disk error")

    monkeypatch.setattr(state.BillingLedger, "_journal_entries", boom)
    reason = led.unresolved_reason()
    assert reason and "cannot check" in reason


# ── finding 2: compaction never loses spend appended during replay ────────────

def test_charge_appended_during_replay_survives_compaction(tmp_path, monkeypatch):
    path = tmp_path / "billing.db"
    replayer = state.BillingLedger(path)
    sibling = state.BillingLedger(path)
    journal = tmp_path / "billing.db.pending"
    journal.write_text(json.dumps({"id": "k" * 32, "month": "2026-11", "day": "2026-11-05",
                                   "provider": "openai", "computed_cost": 2.0}) + "\n")
    monkeypatch.setattr(state, "BILLING_BUSY_TIMEOUT_S", 0.2)
    real = state._spend_params
    fired = {"n": 0}

    def during_apply(month, provider, amounts):
        if fired["n"] == 0:
            fired["n"] = 1
            # the replayer holds the SQLite write lock right now, so the sibling's
            # charge goes to the journal, after the replayer's snapshot
            import threading as _t
            t = _t.Thread(target=lambda: sibling.record_monthly_spend(
                "2026-11", "openai", computed_cost=3.0, day="2026-11-05"))
            t.start()
            t.join(10)
        return real(month, provider, amounts)

    monkeypatch.setattr(state, "_spend_params", during_apply)
    assert replayer.replay_journal() is None
    monkeypatch.setattr(state, "_spend_params", real)
    assert "3.0" in journal.read_text()                  # kept, not truncated away
    assert replayer.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(5.0)
    assert replayer.replay_journal() is None
    assert replayer.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(5.0)


def test_failed_compaction_leaves_the_journal_intact(tmp_path, monkeypatch):
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    journal = tmp_path / "billing.db.pending"
    line = json.dumps({"id": "l" * 32, "month": "2026-11", "provider": "openai",
                       "computed_cost": 4.0}) + "\n"
    journal.write_text(line)

    def crash(path_, text):
        raise OSError("crash during compaction")

    monkeypatch.setattr(state, "_durable_replace", crash)
    assert led.replay_journal() is not None
    assert journal.read_text() == line                   # never truncated
    # applied once in SQLite, and its id keeps the journal copy from counting twice
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(4.0)


# ── finding 3: success only when nothing at all is held; visible to siblings ──

def test_flush_drains_amounts_added_while_it_runs(tmp_path):
    st = state.InMemoryState()
    real = state.BillingLedger(tmp_path / "billing.db")
    added = {"done": False}

    class Adds:
        def __getattr__(self, name):
            return getattr(real, name)

        def record_monthly_spend(self, *a, **k):
            if not added["done"]:
                added["done"] = True        # another recorder adds during the write
                st._hold_spend("2026-11", "openai", "2026-11-05", {"computed_cost": 7.0})
            return real.record_monthly_spend(*a, **k)

    st._billing_ledger = Adds()
    st._hold_spend("2026-11", "openai", "2026-11-05", {"computed_cost": 1.0})
    assert st.flush_pending_spend() is None
    assert not st._pending_spend
    assert real.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(8.0)


def _write_marker(path, ident: dict, entries: list[dict], name_tail: str) -> object:
    marker = path.with_name(f"{path.name}.unsaved.{name_tail}")
    marker.write_text(json.dumps({**ident, "detail": "test", "entries": entries}) + "\n")
    return marker


def _entry(eid, amount, provider="openai"):
    return {"id": eid, "month": "2026-11", "day": "2026-11-05", "provider": provider,
            "computed_cost": amount, "conservative_cost": 0.0,
            "unpriced_requests": 0, "unpriced_tokens": 0}


def test_live_workers_marker_refuses_everywhere(tmp_path):
    import os

    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    ppid = os.getppid()                        # a process that is certainly running
    ident = {"pid": ppid, "start": state._proc_start(ppid), "boot": state._boot_id()}
    marker = _write_marker(path, ident, [_entry("m" * 32, 6.0)],
                           f"{ppid}-{ident['start']}-abcdef")
    reason = led.unresolved_reason()
    assert reason and "running worker" in reason
    assert marker.exists()                     # a live worker's marker is never taken


def test_crashed_workers_marker_is_recovered_once_and_budgets_reopen(tmp_path):
    import subprocess
    import sys

    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    start = state._proc_start(proc.pid) or "1"
    proc.wait()                                 # the worker is gone
    marker = _write_marker(path, {"pid": proc.pid, "start": start, "boot": state._boot_id()},
                           [_entry("n" * 32, 3.0)], f"{proc.pid}-{start}-abcdef")
    assert led.unresolved_reason() is None      # recovered, not blocking
    assert not marker.exists()
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(3.0)
    # a second copy of the same marker (another worker raced) adds nothing
    _write_marker(path, {"pid": proc.pid, "start": start, "boot": state._boot_id()},
                  [_entry("n" * 32, 3.0)], f"{proc.pid}-{start}-abcdef")
    assert led.unresolved_reason() is None
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(3.0)


def test_pid_reuse_is_detected(tmp_path):
    """A marker naming this pid but another start time is a dead predecessor's."""
    import os

    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    pid = os.getpid()
    marker = _write_marker(path, {"pid": pid, "start": "1", "boot": state._boot_id()},
                           [_entry("o" * 32, 2.0)], f"{pid}-1-oldrun")
    assert led.unresolved_reason() is None
    assert not marker.exists()
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(2.0)
    # and this process's own (new) marker is never confused with it
    led.mark_unsaved([_entry("p" * 32, 1.0)], "held")
    led.clear_unsaved()
    assert not list(tmp_path.glob("billing.db.unsaved.*"))


def test_unreadable_dead_marker_is_charged_conservatively_and_cleared(tmp_path):
    path = tmp_path / "billing.db"
    led = state.BillingLedger(path)
    marker = path.with_name(path.name + ".unsaved.999999999-1-dead")
    marker.write_text('{"pid": 999999999, "entries": [{"provider": "anthropic", "month": "2026-11"')
    assert led.unresolved_reason() is None
    assert not marker.exists()
    rows = led.billing_snapshot("2026-11")["spend"]
    assert rows["anthropic"]["conservative_cost"] == pytest.approx(state.UNREADABLE_MARKER_USD)


def test_unsaved_spend_is_visible_to_a_sibling_worker(tmp_path):
    """Spend no storage took is written into this worker's marker, with ids."""
    path = tmp_path / "billing.db"
    st = state.InMemoryState()
    real = state.BillingLedger(path)

    class Broken:
        def __getattr__(self, name):
            return getattr(real, name)

        def record_monthly_spend(self, *a, **k):
            raise OSError("disk full")

        def record_entry(self, entry):
            raise OSError("disk full")

    st._billing_ledger = Broken()
    st.record_monthly_spend("2026-11", "openai", computed_cost=6.0, day="2026-11-05")
    markers = list(tmp_path.glob("billing.db.unsaved.*"))
    assert len(markers) == 1
    held = json.loads(markers[0].read_text())["entries"]
    assert held[0]["computed_cost"] == pytest.approx(6.0) and held[0]["id"]
    st._billing_ledger = real                         # storage recovers
    assert st.flush_pending_spend() is None
    assert not list(tmp_path.glob("billing.db.unsaved.*"))
    assert real.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(6.0)


# ── finding 4: one snapshot; a stale poll never wins; reports never lower ─────

def test_stale_monthly_report_does_not_replace_a_newer_one(tmp_path):
    led = state.BillingLedger(tmp_path / "billing.db")
    led.upsert_billing_reconcile("2026-11", "openai", 9.0, synced_at=200.0, source="new")
    led.upsert_billing_reconcile("2026-11", "openai", 1.0, synced_at=100.0, source="old")
    row = led.billing_snapshot("2026-11")["reconcile"]["openai"]
    assert row["reported_cost"] == pytest.approx(9.0) and row["last_synced_at"] == 200.0


def test_snapshot_reads_report_timestamp_and_days_together(tmp_path, monkeypatch):
    led = state.BillingLedger(tmp_path / "billing.db")
    led.upsert_reported_days("2026-11", "openai", {"2026-11-04": 1.0}, fetched_at=100.0)
    other = state.BillingLedger(tmp_path / "billing.db")
    # a newer poll lands between the reader's statements: the reader's single
    # snapshot shows either the old report or the new one, never a mix
    orig_query = state.BillingLedger._read_with_journal

    def racing(self, month, query):
        def q(conn):
            conn.execute("SELECT fetched_at FROM reported_meta").fetchall()  # snapshot starts
            other.upsert_reported_days("2026-11", "openai", {"2026-11-04": 5.0},
                                       fetched_at=200.0)
            return query(conn)
        return orig_query(self, month, q)

    monkeypatch.setattr(state.BillingLedger, "_read_with_journal", racing)
    rep = led.billing_snapshot("2026-11")["reported"]["openai"]
    assert (rep["fetched_at"], rep["days"]["2026-11-04"]) == (100.0, 1.0)


# ── finding 5: a heartbeat or partial frame is not a measurement ──────────────

@pytest.mark.parametrize("data", [
    b": keep-alive\n\n",
    b'data: {"choices":[{"delta":{"content":"par',
    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
    b"event: ping\ndata: {}\n\n",
])
def test_transport_bytes_alone_select_the_full_cap_estimate(data):
    from llmproxy import server

    m = server._DeltaMeter()
    m.feed_bytes(data)
    assert m.tokens is None
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64000}
    cost, toks = billing.estimate_unmetered_cost(payload, None,
                                                 streamed_output_tokens=m.tokens)
    assert cost >= 64000 * billing.CONSERVATIVE_OUTPUT_PER_TOKEN



# ═══ fix round 8 (Bill: a settled bill replaces the estimate) ════════════════

def _interrupted(day_estimate=4.80, priced=0.0):
    return ({"computed_cost": priced, "conservative_cost": day_estimate},
            {"2026-11-10": {"computed_cost": priced, "conservative_cost": day_estimate}})


def test_settled_covered_day_bill_replaces_an_interrupted_stream_estimate():
    month_row, days = _interrupted()
    s = billing.effective_provider_spend(
        month_row, {"reported_cost": 0.31}, local_days=days,
        reported_days={"fetched_at": _day_epoch("2026-11-12"), "days": {"2026-11-10": 0.31}})
    assert s["effective_usd"] == pytest.approx(0.31)
    assert s["settled_report_days"] == 1


def test_settled_bill_never_goes_below_priced_spend():
    month_row, days = _interrupted(priced=0.50)
    s = billing.effective_provider_spend(
        month_row, {"reported_cost": 0.31}, local_days=days,
        reported_days={"fetched_at": _day_epoch("2026-11-12"), "days": {"2026-11-10": 0.31}})
    assert s["effective_usd"] == pytest.approx(0.50)


def test_settled_bill_can_correct_an_estimate_upward():
    month_row, days = _interrupted(day_estimate=1.0)
    s = billing.effective_provider_spend(
        month_row, {"reported_cost": 3.0}, local_days=days,
        reported_days={"fetched_at": _day_epoch("2026-11-12"), "days": {"2026-11-10": 3.0}})
    assert s["effective_usd"] == pytest.approx(3.0)


def test_unsettled_covered_day_keeps_the_estimate():
    month_row, days = _interrupted()
    s = billing.effective_provider_spend(
        month_row, {"reported_cost": 0.31}, local_days=days,
        reported_days={"fetched_at": _day_epoch("2026-11-11") + 3600,   # 1 h after day end
                       "days": {"2026-11-10": 0.31}})
    assert s["effective_usd"] == pytest.approx(4.80)


def test_uncovered_day_keeps_the_estimate():
    month_row, days = _interrupted()
    s = billing.effective_provider_spend(
        month_row, {"reported_cost": 0.31}, local_days=days,
        reported_days={"fetched_at": _day_epoch("2026-11-20"), "days": {"2026-11-09": 0.31}})
    assert s["effective_usd"] == pytest.approx(4.80 + 0.31)



# ═══ round 8 (codex re-review 6 of 6d031d80) ═════════════════════════════════

def test_lone_surrogate_strings_are_rejected_and_later_entries_replay(tmp_path):
    led = state.BillingLedger(tmp_path / "billing.db")
    journal = tmp_path / "billing.db.pending"
    journal.write_text(
        '{"id": "q\\ud800", "month": "2026-11", "provider": "openai", "computed_cost": 1.0}\n'
        '{"id": "r1", "month": "2026-11", "provider": "open\\ud800ai", "computed_cost": 1.0}\n'
        + json.dumps(_entry("s" * 32, 12.0)) + "\n")
    assert led.replay_journal() is None
    assert led.billing_snapshot("2026-11")["spend"]["openai"]["computed_cost"] == \
        pytest.approx(12.0)
    assert led.unresolved_reason() and "rejected" in led.unresolved_reason()


@pytest.mark.parametrize("use_ledger", [True, False])
def test_report_generations_are_published_whole(tmp_path, use_ledger):
    st = state.InMemoryState()
    if use_ledger:
        st.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    assert st.publish_report("2026-11", "openai", total=9.0, currency="usd", source="new",
                             days={"2026-11-04": 9.0}, fetched_at=200.0)
    assert not st.publish_report("2026-11", "openai", total=1.0, currency="eur", source="old",
                                 days={"2026-11-04": 1.0}, fetched_at=100.0)
    st.record_reconcile_error("2026-11", "openai", "HTTP 500")
    snap = st.billing_snapshot("2026-11")
    rec, rep = snap["reconcile"]["openai"], snap["reported"]["openai"]
    assert (rec["reported_cost"], rec["currency"], rec["source"]) == (9.0, "usd", "new")
    assert rec["last_error"] == "HTTP 500"
    assert rep["fetched_at"] == 200.0 and rep["days"] == {"2026-11-04": 9.0}


def test_billing_report_budget_uses_the_same_snapshot(monkeypatch):
    st = state.InMemoryState()
    st.record_monthly_spend("2026-11", "openai", computed_cost=8.0, day="2026-11-05")
    real = state.InMemoryState.billing_snapshot
    calls = {"n": 0}

    def drifting(self, month):
        calls["n"] += 1
        snap = real(self, month)
        if calls["n"] > 1:                         # a charge lands between two reads
            snap["spend"]["openai"]["computed_cost"] = 12.0
        return snap

    monkeypatch.setattr(state.InMemoryState, "billing_snapshot", drifting)
    rep = billing.build_billing_report(
        {"providers": {"openai": {"monthly_budget_usd": 10}}}, st, month="2026-11")
    row = rep["providers"]["openai"]
    assert row["effective_usd"] == pytest.approx(8.0)
    assert row["budget"]["percent"] == pytest.approx(80.0) and not row["budget"]["exceeded"]
    assert calls["n"] == 1


def test_completion_event_with_nested_output_is_measured():
    from llmproxy import server

    m = server._DeltaMeter()
    done = {"type": "response.completed", "response": {"output": [
        {"type": "message", "content": [{"type": "output_text", "text": "w" * 3000}]}]}}
    m.feed_bytes(b"data: " + json.dumps(done).encode() + b"\n\n")
    assert m.tokens == 1000


@pytest.mark.parametrize("data", [
    b'data: {"type":"message_stop"}\n\n',
    b"data: [DONE]\n\n",
    b'data: {"type":"response.completed","response":{"output":[]}}\n\n',
])
def test_completion_without_countable_output_keeps_the_full_cap(data):
    from llmproxy import server

    m = server._DeltaMeter()
    m.feed_bytes(data)
    assert m.tokens is None


def test_malformed_event_type_never_breaks_metering():
    from llmproxy import server

    m = server._DeltaMeter()
    m.feed_bytes(b'data: {"type": ["not", "hashable"], "delta": {"text": "hi"}}\n\n')
    m.feed_bytes(b'data: {"choices": "oops"}\n\n')
    m.feed_chunk_safe({"choices": [None, 5, {"delta": {"content": "ok"}}]})
    assert m.tokens is not None


def test_flush_pending_spend_never_raises_on_a_ledger_failure(monkeypatch, tmp_path):
    """The docstring promises "Never raises"; a request path depends on it.

    replay_journal and the marker writes sit outside the per-entry guard, so a
    ledger that raises there would otherwise fail an already-served request.
    """
    from llmproxy import state

    st = state.InMemoryState()

    class BoomLedger:
        def replay_journal(self, busy_ms=None):
            raise RuntimeError("corrupt journal")

        def mark_unsaved(self, entries, error=""):
            raise RuntimeError("cannot mark")

        def clear_unsaved(self):
            raise RuntimeError("cannot clear")

    st.attach_billing_ledger(BoomLedger())
    st.record_monthly_spend("2026-11", "openai", computed_cost=1.0)
    assert st.flush_pending_spend() == "RuntimeError: corrupt journal"

    class BoomMarker:
        def replay_journal(self, busy_ms=None):
            return None

        def mark_unsaved(self, entries, error=""):
            raise RuntimeError("cannot mark")

    st2 = state.InMemoryState()
    st2.attach_billing_ledger(BoomMarker())
    st2._billing_ledger.record_monthly_spend = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("write failed"))
    st2.record_monthly_spend("2026-11", "openai", computed_cost=1.0)
    assert st2.flush_pending_spend() == "RuntimeError: cannot mark"
