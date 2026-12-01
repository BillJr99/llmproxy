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
    # >= 1000 prompt tokens at $15/M plus 1000 output tokens at $75/M
    assert row["conservative_cost"] >= 1000 * 1.5e-5 + 1000 * 7.5e-5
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


def test_unmetered_estimate_uses_the_higher_of_model_and_conservative_rates():
    cheap = PricingEntry(input=1e-7, output=5e-7)
    pricey = PricingEntry(input=1e-4, output=1e-3)
    payload = {"messages": [{"role": "user", "content": "y" * 300}], "max_tokens": 100}
    c_cheap, toks = billing.estimate_unmetered_cost(payload, cheap)
    c_none, _ = billing.estimate_unmetered_cost(payload, None)
    c_pricey, _ = billing.estimate_unmetered_cost(payload, pricey)
    assert c_cheap == c_none
    assert c_pricey > c_none
    assert toks >= 100 + 100
    # no payload at all: default output allowance, never below the minimum
    c_empty, toks_empty = billing.estimate_unmetered_cost(None, None)
    assert toks_empty == billing.UNMETERED_DEFAULT_COMPLETION_TOKENS
    assert c_empty >= billing.CONSERVATIVE_MIN_PER_CALL_USD


def test_streamed_request_without_usage_chunk_trips_the_budget(monkeypatch, tmp_path):
    cfg = {
        "providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                 "model_filter": ["big"], "monthly_budget_usd": 0.05}},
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
    assert row["conservative_cost"] >= 0.05     # 4096 default output tokens at $75/M
    r2 = client.post("/v1/chat/completions", json=body)
    assert r2.status_code == 402


def test_passthrough_records_spend_and_is_budgeted(monkeypatch, tmp_path):
    cfg = {
        "providers": {"paidco": {"base_url": "http://paid.invalid/v1", "api_key": "k",
                                 "model_filter": ["img"], "monthly_budget_usd": 0.10}},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _setup_app(monkeypatch, tmp_path, cfg)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None, **kw):
        calls.append(url)
        return _FakeResponse({"data": [{"url": "https://img.example/1.png"}]})

    monkeypatch.setattr(srv.requests, "post", fake_post)
    with srv._model_route_cache_lock:
        srv._model_route_cache["paidco/img"] = ("paidco", "img")
    client = srv.app.test_client()
    r1 = client.post("/v1/images/generations", json={"model": "paidco/img", "prompt": "a cat"})
    assert r1.status_code == 200, r1.get_data()
    row = state.get_backend().monthly_spend_rows(billing.current_month_utc())["paidco"]
    assert row["unpriced_requests"] == 1 and row["conservative_cost"] > 0.10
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

    monkeypatch.setattr(state.get_backend(), "monthly_spend_rows", boom)
    status = srv._check_provider_budget("budgeted", srv.load_config()["providers"]["budgeted"])
    assert status["exceeded"] is True and status["status"] == "unavailable"
    assert srv._check_provider_budget("open", srv.load_config()["providers"]["open"]) is None


def test_ledger_write_error_marks_budgets_unavailable(monkeypatch, tmp_path):
    from llmproxy import server

    st = state.InMemoryState()
    state.set_backend(st)

    def boom(*a, **k):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(st, "record_monthly_spend", boom)
    server._record_usage("openai", "gpt-6.2-sol", config=_budgeted_cfg(),
                         usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20})
    assert "database is locked" in state.billing_unavailable_reason()
