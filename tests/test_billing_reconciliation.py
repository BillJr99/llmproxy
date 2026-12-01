"""Tests for OpenAI and Anthropic billing reconciliation using recorded JSON fixtures."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from llmproxy import billing

FIXTURES = Path(__file__).parent / "fixtures"


class _MockHTTPResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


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


def test_fetch_openai_month_costs_paginated_usd():
    p1 = json.loads((FIXTURES / "openai_costs_page1.json").read_text())
    p2 = json.loads((FIXTURES / "openai_costs_page2.json").read_text())
    calls: list[tuple[str, dict, dict]] = []

    def _fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, dict(headers or {}), dict(params or {})))
        if params and params.get("page") == "page_oai_2":
            return _MockHTTPResponse(p2)
        return _MockHTTPResponse(p1)

    res = billing.fetch_openai_month_costs(
        "sk-admin-oai-test",
        month="2026-11",
        http_get=_fake_get,
    )
    assert res["reported_usd"] == pytest.approx(18.25)
    assert res["currency"] == "usd"
    assert res["pages"] == 2
    assert res["buckets"] == 2
    assert calls[0][0] == "https://api.openai.com/v1/organization/costs"
    assert calls[0][1]["Authorization"] == "Bearer sk-admin-oai-test"
    assert calls[0][2]["bucket_width"] == "1d"
    assert "page" not in calls[0][2]
    assert calls[1][2]["page"] == "page_oai_2"


def test_fetch_anthropic_month_costs_converts_cents_to_usd():
    p1 = json.loads((FIXTURES / "anthropic_cost_report_page1.json").read_text())
    p2 = json.loads((FIXTURES / "anthropic_cost_report_page2.json").read_text())
    calls: list[tuple[str, dict, dict]] = []

    def _fake_get(url, headers=None, params=None, timeout=None):
        calls.append((url, dict(headers or {}), dict(params or {})))
        if params and params.get("page") == "page_ant_2":
            return _MockHTTPResponse(p2)
        return _MockHTTPResponse(p1)

    res = billing.fetch_anthropic_month_costs(
        "sk-ant-admin-test",
        month="2026-11",
        http_get=_fake_get,
    )
    # 1234.5 + 165.5 + 450 = 1850 cents = $18.50 USD
    assert res["reported_usd"] == pytest.approx(18.50)
    assert res["currency"] == "usd"
    assert res["pages"] == 2
    assert calls[0][0] == "https://api.anthropic.com/v1/organizations/cost_report"
    assert calls[0][1]["x-api-key"] == "sk-ant-admin-test"
    assert calls[0][1]["anthropic-version"] == "2023-06-01"
    assert calls[0][2]["bucket_width"] == "1d"
    assert calls[1][2]["page"] == "page_ant_2"


def test_reconciliation_disabled_without_admin_key_and_budget_uses_higher_reported(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv("TEST_OAI_ADMIN_K", "sk-oai-secret-xyz999")
    monkeypatch.setenv("TEST_ANT_ADMIN_K", "sk-ant-secret-xyz999")
    cfg = {
        "providers": {
            "openai": {
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-oai",
                "admin_api_key": "${TEST_OAI_ADMIN_K}",
                "monthly_budget_usd": 15.0,
            },
            "anthropic": {
                "base_url": "https://api.anthropic.com/v1",
                "api_key": "sk-ant",
                "admin_api_key": "${TEST_ANT_ADMIN_K}",
                "protocol": "anthropic",
                "monthly_budget_usd": 30.0,
            },
            "groq": {
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": "gsk-free",
            },
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv, state_mod = _setup_app(monkeypatch, tmp_path, cfg)
    try:
        oai_p1 = json.loads((FIXTURES / "openai_costs_page1.json").read_text())
        oai_p2 = json.loads((FIXTURES / "openai_costs_page2.json").read_text())
        ant_p1 = json.loads((FIXTURES / "anthropic_cost_report_page1.json").read_text())
        ant_p2 = json.loads((FIXTURES / "anthropic_cost_report_page2.json").read_text())

        def _fake_get(url, headers=None, params=None, timeout=None):
            page = (params or {}).get("page")
            if "organization/costs" in url:
                return _MockHTTPResponse(oai_p2 if page == "page_oai_2" else oai_p1)
            if "organizations/cost_report" in url:
                return _MockHTTPResponse(ant_p2 if page == "page_ant_2" else ant_p1)
            raise AssertionError(f"Unexpected URL: {url}")

        month = billing.current_month_utc()
        st = state_mod.get_backend()
        # Local computed spend on openai is only $1.00, while reconciled OpenAI spend is $18.25 (> $15.00 limit).
        st.record_monthly_spend(month, "openai", computed_cost=1.00)

        results = billing.reconcile_all_providers(cfg, st, month=month, http_get=_fake_get)
        assert set(results.keys()) == {"openai", "anthropic"}
        assert "groq" not in results

        # Budget enforcement uses higher reported_usd ($18.25 >= $15.00) -> 402!
        client = srv.app.test_client()
        r_402 = client.post("/v1/chat/completions", json={
            "model": "openai/gpt-6.2-sol",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert r_402.status_code == 402
        # per-day: the report's settled days ($18.25) plus today's local $1.00,
        # which no report covers yet
        assert r_402.get_json()["error"]["spend_usd"] == pytest.approx(19.25)

        # GET /v1/billing surfaces both computed & reported spend, delta, and zero secrets.
        report = client.get("/v1/billing").get_json()
        assert report["object"] == "llmproxy.billing"
        assert "sk-oai-secret-xyz999" not in json.dumps(report)
        assert "sk-ant-secret-xyz999" not in json.dumps(report)

        oai_b = report["providers"]["openai"]
        assert oai_b["reconciliation_enabled"] is True
        assert oai_b["computed_usd"] == pytest.approx(1.0)
        assert oai_b["reported_usd"] == pytest.approx(18.25)
        assert oai_b["effective_usd"] == pytest.approx(19.25)
        assert oai_b["delta_usd"] == pytest.approx(17.25)
        assert oai_b["last_error"] is None
        assert oai_b["budget"]["exceeded"] is True

        ant_b = report["providers"]["anthropic"]
        assert ant_b["reconciliation_enabled"] is True
        assert ant_b["reported_usd"] == pytest.approx(18.50)
        assert ant_b["budget"]["status"] == "ok"

        groq_b = report["providers"]["groq"]
        assert groq_b["reconciliation_enabled"] is False
        assert groq_b["reported_usd"] is None

        # Failed reconciliation poll sanitizes secret and keeps prior reported_usd.
        def _boom_get(url, headers=None, params=None, timeout=None):
            raise RuntimeError("401 unauthorized with key sk-oai-secret-xyz999")

        err_res = billing.reconcile_provider_billing(
            "openai", cfg["providers"]["openai"], st, month=month, http_get=_boom_get,
        )
        assert "sk-oai-secret-xyz999" not in err_res["error"]
        assert "[REDACTED]" in err_res["error"]
        report2 = client.get("/v1/billing").get_json()
        assert report2["providers"]["openai"]["reported_usd"] == pytest.approx(18.25)
        assert "[REDACTED]" in report2["providers"]["openai"]["last_error"]
        assert "sk-oai-secret-xyz999" not in json.dumps(report2)
    finally:
        if state_mod._BACKEND is not None:
            state_mod._BACKEND.close()
        state_mod.configure(None)
        state_mod._BACKEND = None
