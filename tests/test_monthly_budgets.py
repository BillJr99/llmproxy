"""Tests for per-provider monthly budgets, persistence, /v1/budget, and HTTP 402 enforcement."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path

import pytest

from llmproxy import billing
from llmproxy.providers import PricingEntry
from llmproxy.state import SqliteState


class _FakeResponse:
    def __init__(self, body: dict, status_code: int = 200):
        self.status_code = status_code
        self.headers = {"Content-Type": "application/json"}
        self.content = json.dumps(body).encode("utf-8")
        import datetime as _dt
        self.elapsed = _dt.timedelta(milliseconds=5)


def _setup_app(monkeypatch, tmp_path: Path, cfg: dict):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("LLMPROXY_CONFIG", str(cfg_path))
    monkeypatch.setenv("LLMPROXY_STATE_DIR", str(tmp_path))

    from llmproxy import config as config_mod
    from llmproxy import state as state_mod
    importlib.reload(config_mod)
    state_mod.configure(str(tmp_path / "shared_state.db"))
    monkeypatch.setattr(state_mod, "_BACKEND", None)

    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    server_mod.app.config["TESTING"] = True
    return server_mod, state_mod


def test_sqlite_monthly_spend_persists_across_reopen_and_usage_reset(tmp_path, monkeypatch):
    db_path = tmp_path / "shared_state.db"
    month = billing.current_month_utc()
    st1 = SqliteState(db_path)
    try:
        st1.record_monthly_spend(
            month, "openai", computed_cost=1.25, conservative_cost=0.10,
            unpriced_requests=1, unpriced_tokens=500,
        )
        st1.record_usage("openai/gpt-5", requests=1, prompt=100, completion=50, total=150, cost=1.25)
        st1.reset_usage()
        # usage_rows cleared by reset_usage, monthly_spend MUST remain intact.
        assert st1.usage_rows() == []
        rows = st1.monthly_spend_rows(month)
        assert rows["openai"]["computed_cost"] == pytest.approx(1.25)
        assert rows["openai"]["conservative_cost"] == pytest.approx(0.10)
        assert rows["openai"]["unpriced_requests"] == 1
        assert rows["openai"]["unpriced_tokens"] == 500
    finally:
        st1.close()

    st2 = SqliteState(db_path)
    try:
        rows2 = st2.monthly_spend_rows(month)
        assert rows2["openai"]["computed_cost"] == pytest.approx(1.25)
        assert rows2["openai"]["conservative_cost"] == pytest.approx(0.10)
    finally:
        st2.close()


def test_budget_enforcement_for_any_provider_free_bypass_and_reset_persistence(
    monkeypatch, tmp_path, caplog,
):
    cfg = {
        "providers": {
            "openai": {
                "base_url": "http://openai.invalid/v1",
                "api_key": "sk-oai",
                "model_filter": ["gpt-5", "free-mini"],
                "monthly_budget_usd": 1.00,
                "budget_warn_fraction": 0.50,
            },
            "custombox": {
                "base_url": "http://custom.invalid/v1",
                "api_key": "sk-cust",
                "model_filter": ["cust-pro"],
                "monthly_budget_usd": 0.50,
            },
            "localbox": {
                "base_url": "http://localhost:11434/v1",
                "model_filter": ["llama3"],
            },
        },
        "believed_free": ["openai/free-mini"],
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "WARNING"},
    }
    srv, state_mod = _setup_app(monkeypatch, tmp_path, cfg)
    try:
        monkeypatch.setattr(srv, "load_pricing_map", lambda: {
            "openai/gpt-5": PricingEntry(input=1e-3, output=1e-3),
            "custombox/cust-pro": PricingEntry(input=1e-3, output=1e-3),
        })
        with srv._budget_alerted_lock:
            srv._budget_alerted.clear()

        def _fake_post(url, headers=None, json=None, timeout=None):
            m = json["model"]
            if m == "gpt-5":
                return _FakeResponse({
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 300, "total_tokens": 600},
                })
            if m == "cust-pro":
                return _FakeResponse({
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 300, "total_tokens": 600},
                })
            return _FakeResponse({
                "choices": [{"message": {"content": "free-ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
            })

        monkeypatch.setattr(srv.requests, "post", _fake_post)
        client = srv.app.test_client()

        with srv._model_route_cache_lock:
            srv._model_route_cache.update({
                "openai/gpt-5": ("openai", "gpt-5"),
                "openai/free-mini": ("openai", "free-mini"),
                "custombox/cust-pro": ("custombox", "cust-pro"),
                "localbox/llama3": ("localbox", "llama3"),
            })

        # Call 1 on openai/gpt-5: $0.60 -> crosses 50% warning threshold, stays below $1.00.
        with caplog.at_level(logging.WARNING, logger="llmproxy.server"):
            r1 = client.post("/v1/chat/completions", json={
                "model": "openai/gpt-5", "messages": [{"role": "user", "content": "hi-1"}],
            })
        assert r1.status_code == 200
        b1 = client.get("/v1/budget").get_json()
        assert b1["providers"]["openai"]["spend_usd"] == pytest.approx(0.6)
        assert b1["providers"]["openai"]["status"] == "warning"
        assert b1["providers"]["openai"]["warning"] is True
        assert b1["providers"]["openai"]["exceeded"] is False
        assert b1["providers"]["openai"]["percent"] == pytest.approx(60.0)
        assert b1["providers"]["localbox"]["status"] == "unlimited"
        assert any("reached" in rec.getMessage() for rec in caplog.records)

        # Call 2 on openai/gpt-5 (distinct prompt to bypass response cache): total $1.20 -> exceeds $1.00 limit.
        r2 = client.post("/v1/chat/completions", json={
            "model": "openai/gpt-5", "messages": [{"role": "user", "content": "hi-2"}],
        })
        assert r2.status_code == 200

        # Call 3 on openai/gpt-5: refused with HTTP 402 OpenAI-style JSON error.
        r3 = client.post("/v1/chat/completions", json={
            "model": "openai/gpt-5", "messages": [{"role": "user", "content": "blocked"}],
        })
        assert r3.status_code == 402
        err3 = r3.get_json()
        assert err3["error"]["type"] == "budget_exceeded"
        assert err3["error"]["code"] == "monthly_budget_exceeded"
        assert err3["error"]["provider"] == "openai"

        # Free model on same provider AND local provider still work cleanly!
        r_free = client.post("/v1/chat/completions", json={
            "model": "openai/free-mini", "messages": [{"role": "user", "content": "hi"}],
        })
        assert r_free.status_code == 200
        r_local = client.post("/v1/chat/completions", json={
            "model": "localbox/llama3", "messages": [{"role": "user", "content": "hi"}],
        })
        assert r_local.status_code == 200

        # Non-OpenAI provider (custombox) also enforces budget independently -> $0.60 > $0.50.
        rc1 = client.post("/v1/chat/completions", json={
            "model": "custombox/cust-pro", "messages": [{"role": "user", "content": "hi"}],
        })
        assert rc1.status_code == 200
        rc2 = client.post("/v1/chat/completions", json={
            "model": "custombox/cust-pro", "messages": [{"role": "user", "content": "blocked"}],
        })
        assert rc2.status_code == 402
        assert rc2.get_json()["error"]["provider"] == "custombox"

        # Resetting usage counters must NOT clear monthly budget spend.
        assert client.post("/v1/usage/reset").status_code == 200
        r4 = client.post("/v1/chat/completions", json={
            "model": "openai/gpt-5", "messages": [{"role": "user", "content": "still blocked"}],
        })
        assert r4.status_code == 402

        # Restart simulation (drop in-process SQLite handle): spend & 402 persist.
        if state_mod._BACKEND is not None:
            state_mod._BACKEND.close()
        state_mod._BACKEND = None
        r5 = client.post("/v1/chat/completions", json={
            "model": "openai/gpt-5", "messages": [{"role": "user", "content": "still blocked"}],
        })
        assert r5.status_code == 402
    finally:
        if state_mod._BACKEND is not None:
            state_mod._BACKEND.close()
        state_mod.configure(None)
        state_mod._BACKEND = None


def test_virtual_cycling_skips_over_budget_and_returns_402_when_all_exhausted(monkeypatch, tmp_path):
    cfg = {
        "providers": {
            "paidprov": {
                "base_url": "http://paid.invalid/v1",
                "api_key": "sk-p",
                "model_filter": ["paid-deep"],
                "monthly_budget_usd": 0.01,
            },
            "backup": {
                "base_url": "http://backup.invalid/v1",
                "api_key": "sk-b",
                "model_filter": ["free-deep"],
            },
        },
        "believed_free": ["backup/free-deep"],
        "model_reasoning": {"paidprov/paid-deep": "deep", "backup/free-deep": "deep"},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv, state_mod = _setup_app(monkeypatch, tmp_path, cfg)
    try:
        # Exceed paidprov budget beforehand.
        state_mod.get_backend().record_monthly_spend(
            billing.current_month_utc(), "paidprov", computed_cost=0.05,
        )
        seen_urls: list[str] = []

        def _fake_post(url, headers=None, json=None, timeout=None):
            seen_urls.append(url)
            return _FakeResponse({
                "choices": [{"message": {"content": "from-backup"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            })

        monkeypatch.setattr(srv.requests, "post", _fake_post)
        client = srv.app.test_client()

        # Cycling picks free-deep directly (paidprov is skipped without hitting upstream).
        resp = client.post("/v1/chat/completions", json={
            "model": "llmproxy/deep", "messages": [{"role": "user", "content": "hi"}],
        })
        assert resp.status_code == 200
        assert all("paid.invalid" not in u for u in seen_urls)

        # Direct cycling helper call with ONLY over-budget candidates -> returns 402!
        r_402 = srv._proxy_cycling_non_streaming(
            "chat/completions",
            "llmproxy/deep",
            [("paidprov", cfg["providers"]["paidprov"], "paid-deep")],
            {"model": "paid-deep", "messages": []},
            timeout=10,
            config=cfg,
        )
        assert r_402.status_code == 402
        assert r_402.get_json()["error"]["code"] == "monthly_budget_exceeded"
    finally:
        if state_mod._BACKEND is not None:
            state_mod._BACKEND.close()
        state_mod.configure(None)
        state_mod._BACKEND = None


def test_unknown_cost_paid_traffic_counts_conservatively_toward_budget(monkeypatch, tmp_path):
    cfg = {
        "providers": {
            "openai": {
                "base_url": "http://openai.invalid/v1",
                "api_key": "sk-oai",
                "model_filter": ["mystery-paid-model"],
                "monthly_budget_usd": 0.05,
            },
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv, state_mod = _setup_app(monkeypatch, tmp_path, cfg)
    try:
        monkeypatch.setattr(srv, "load_pricing_map", lambda: {})
        monkeypatch.setattr(srv.requests, "post", lambda *a, **k: _FakeResponse({
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 1000, "total_tokens": 3000},
        }))
        client = srv.app.test_client()
        with srv._model_route_cache_lock:
            srv._model_route_cache["openai/mystery-paid-model"] = ("openai", "mystery-paid-model")

        # 2000*1.5e-5 + 1000*7.5e-5 = 0.03 + 0.075 = $0.105 conservative > $0.05 limit!
        r1 = client.post("/v1/chat/completions", json={
            "model": "openai/mystery-paid-model", "messages": [{"role": "user", "content": "hi"}],
        })
        assert r1.status_code == 200

        budget = client.get("/v1/budget").get_json()["providers"]["openai"]
        assert budget["conservative_unpriced_usd"] > 0.05
        assert budget["exceeded"] is True

        r2 = client.post("/v1/chat/completions", json={
            "model": "openai/mystery-paid-model", "messages": [{"role": "user", "content": "blocked"}],
        })
        assert r2.status_code == 402
    finally:
        if state_mod._BACKEND is not None:
            state_mod._BACKEND.close()
        state_mod.configure(None)
        state_mod._BACKEND = None
