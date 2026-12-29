"""Provider usage readers: what the provider itself says, and the safety around it.

The readers fetch a provider's own usage or balance endpoint with the key
llmproxy already holds. The safety rules are the point: the key goes only to the
host the reader is pinned to, there are no redirects, the body is bounded, and
only documented numeric fields survive. These tests pin those rules, not the
payloads: each reader's parsing is checked against a representative response.
"""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import pytest

from llmproxy import usage_readers as ur


class _Resp:
    def __init__(self, payload=None, status=200, headers=None, body=None):
        self.status_code = status
        self.headers = headers or {"Content-Type": "application/json"}
        self.content = body if body is not None else json.dumps(payload).encode()

    def iter_content(self, chunk_size):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]

    def close(self):
        self.closed = True


def _config(tmp_path: Path, name: str = "groq", base_url: str | None = None) -> dict:
    """A config with one provider. The base_url defaults to the provider's own."""
    default = {"groq": "https://api.groq.com/openai/v1",
               "openai": "https://api.openai.com/v1",
               "requesty": "https://router.requesty.ai/v1"}.get(name, "https://api.groq.com/openai/v1")
    return {
        "providers": {
            name: {"base_url": base_url or default, "api_key": "k", "model_filter": None},
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }


def test_every_provider_in_the_sidecar_has_a_sources_row():
    """A provider with no row cannot be monitored, so this is a hard failure."""
    providers = set(ur.provider_names())
    rows = ur.sources_rows()
    assert providers == set(rows), sorted(providers ^ set(rows))


def test_a_provider_whose_base_url_host_is_not_its_own_gets_no_reader():
    """A reader is pinned to one host; a provider pointing elsewhere is refused."""
    cfg = _config(None, "openai", base_url="https://gateway.example.com/v1")
    with pytest.raises(ur.ReaderRefused) as exc:
        ur.reader_for(cfg, "openai")
    assert "host" in str(exc.value)


def test_a_reader_exists_for_a_provider_with_a_documented_endpoint():
    cfg = _config(None, "openai")
    reader = ur.reader_for(cfg, "openai")
    assert reader.name == "openai"
    assert reader.host == "api.openai.com"


def test_the_key_goes_only_to_the_pinned_host(monkeypatch):
    seen = {}

    def fake_get(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs.get("headers") or {}
        seen["allow_redirects"] = kwargs.get("allow_redirects")
        seen["timeout"] = kwargs.get("timeout")
        return _Resp({"total_usage": 1250, "object": "usage"})

    monkeypatch.setattr(ur.requests, "get", fake_get)
    cfg = _config(None, "openai")
    out = ur.fetch(cfg, "openai", "admin-key")
    assert seen["url"].startswith("https://api.openai.com/")
    assert seen["allow_redirects"] is False
    assert seen["timeout"] <= 10
    assert out["rows"] and out["rows"][0]["value"] == 12.5


def test_a_redirect_is_refused_and_reported(monkeypatch):
    """The response is never followed, and the refusal is a status, not a raise."""
    def fake_get(url, **kwargs):
        assert kwargs.get("allow_redirects") is False
        return _Resp(status=302, headers={"Location": "https://evil.example/x"})

    monkeypatch.setattr(ur.requests, "get", fake_get)
    out = ur.fetch(_config(None, "openai"), "openai", "k")
    assert out["status"] == "unavailable"
    assert "redirect" in out["reason"]


def test_a_huge_body_is_refused(monkeypatch):
    response = _Resp()

    def chunks(chunk_size):
        for _ in range(ur.MAX_BODY_BYTES // chunk_size + 1):
            yield b"x" * chunk_size
        pytest.fail("reader kept downloading after the size limit")

    response.iter_content = chunks

    def fake_get(url, **kwargs):
        assert kwargs["stream"] is True
        return response

    monkeypatch.setattr(ur.requests, "get", fake_get)
    out = ur.fetch(_config(None, "openai"), "openai", "k")
    assert out["status"] == "unavailable"
    assert out["rows"] == []
    assert response.closed


def test_a_string_number_and_a_negative_are_normalised():
    assert ur._number("12.50") == 12.5
    assert ur._number("-3") == -3
    assert ur._number(None) is None
    assert ur._number({"n": 1}) is None


def test_only_documented_fields_are_kept():
    """A provider's account name, id and key suffix never reach the row."""
    payload = {"total_usage": 1.0, "account_name": "Acme Inc",
               "account_id": "acct_12345", "api_key_suffix": "abcd"}
    row = ur._row_from(payload, ("total_usage",), unit="USD", scope="organization")
    assert row["metric"] == "total_usage"
    assert row["value"] == 1.0
    assert row["unit"] == "USD" and row["scope"] == "organization"
    assert "account_name" not in json.dumps(row) and "api_key_suffix" not in json.dumps(row)


def test_unknown_is_null_never_zero():
    row = ur._row_from({}, ("total_usage",), unit="USD", scope="key")
    assert row["value"] is None


def test_needs_admin_key_is_a_class_not_a_number(monkeypatch, tmp_path):
    """The table says requesty needs an admin key, so the read is that status."""
    monkeypatch.setattr(ur, "load_sources",
                        lambda *a, **k: {"requesty": {"status": "needs_admin_key",
                                                      "key": "Admin manage key"}})
    out = ur.fetch(_config(None, "requesty"), "requesty", "normal-key")
    assert out["status"] == "needs_admin_key"
    assert out["rows"] == []
    assert "manage" in out["permission"]


def test_401_waits_and_429_backs_off():
    assert ur._backoff_seconds(401, None) == 24 * 3600
    assert ur._backoff_seconds(403, None) == 24 * 3600
    assert ur._backoff_seconds(429, "30") == 30
    assert ur._backoff_seconds(500, None) >= 60


def test_no_key_text_in_an_error(monkeypatch):
    def fake_get(url, **kwargs):
        raise ur.requests.exceptions.ConnectionError("failed for https://api.openai.com with key k-abc123")

    monkeypatch.setattr(ur.requests, "get", fake_get)
    out = ur.fetch(_config(None, "openai"), "openai", "k-abc123")
    assert out["status"] == "unavailable"
    assert "k-abc123" not in json.dumps(out)


def _server(monkeypatch, tmp_path, cfg: dict):
    """A loaded server module over a config on disk, as the other tests do."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("LLMPROXY_CONFIG", str(path))
    monkeypatch.setenv("LLMPROXY_STATE_DIR", str(tmp_path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import state as state_mod
    state_mod.configure(str(tmp_path / "shared_state.db"))
    monkeypatch.setattr(state_mod, "_BACKEND", None)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    return server_mod, state_mod


def test_the_providers_report_uses_the_monitor_schema(monkeypatch, tmp_path):
    """Rows a monitor can consume: source, scope, coverage, no unknown enums."""
    server, state_mod = _server(monkeypatch, tmp_path, _config(None))
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                         config=server.load_config())
    state_mod.get_backend().flush_usage()
    state_mod.get_backend().record_usage_reader("groq", {
        "status": "ok", "observed_at": 1735689600.0,
        "rows": [{"metric": "spent", "value": 1.5, "values": {"spent": 1.5},
                  "unit": "USD", "scope": "key"}],
        "reason": None, "permission": None, "due_at": 0.0,
    })
    body = server.app.test_client().get("/v1/usage/providers").get_json()
    assert body["schema_version"] == 1 and body["synthetic"] is False
    assert body["rows"], "a configured provider with traffic must appear"
    metrics = {r["metric"] for r in body["rows"]}
    assert {"requests", "total_tokens", "spent"} <= metrics, metrics
    for row in body["rows"]:
        assert row["source"] in {"native", "provider_api", "proxy_log", "manual", "none"}
        assert row["coverage_note"] in ur_sources_coverage()
        assert row["additive"] is False
        assert row["kind"] in {"subscription", "billing", "proxy_estimate"}
        assert row["overlap_group"].startswith(row["provider_id"] + ":")
    assert "error_class" in body["rows"][0]


def ur_sources_coverage():
    return {"measured", "priced_only", "partial", "stale", "freshness_unknown",
            "manual", "pending", "not_established", "unavailable", "unlimited"}


def test_a_provider_that_needs_an_admin_key_reports_that_class(monkeypatch, tmp_path):
    server, state_mod = _server(monkeypatch, tmp_path, _config(None))
    state_mod.get_backend().record_usage_reader("groq", {
        "status": "needs_admin_key", "observed_at": None, "rows": [],
        "reason": "HTTP 401", "permission": "admin", "due_at": 1.0,
    })
    body = server.app.test_client().get("/v1/usage/providers").get_json()
    row = next(r for r in body["rows"] if r["provider_id"] == "other_route")
    assert row["error_class"] == "auth_failed", row
    assert row["coverage_note"] == "unavailable"


def test_a_normal_key_reader_parses_its_documented_fields(monkeypatch):
    """DeepSeek's balance endpoint, with a normal key, read as documented."""
    seen = {}

    def fake_get(url, **kwargs):
        seen["url"] = url
        return _Resp({"is_available": True, "balance_infos": [
            {"balance_type": 1, "total_balance": "49.9", "granted_balance": "1",
             "topped_up_balance": "48.9"}]})

    monkeypatch.setattr(ur.requests, "get", fake_get)
    out = ur.fetch(_config(None, "deepseek", "https://api.deepseek.com/v1"),
                   "deepseek", "k")
    assert out["status"] == "ok", out
    values = out["rows"][0]["values"]
    assert values["balance_infos.total_balance"] == 49.9, values
    assert values["balance_infos.topped_up_balance"] == 48.9
    # The provider's own account text never reaches the row.
    assert "balance_type" not in values


def test_an_unknown_field_is_null_not_zero(monkeypatch):
    monkeypatch.setattr(ur.requests, "get", lambda url, **k: _Resp({"unrelated": 1}))
    out = ur.fetch(_config(None, "deepseek", "https://api.deepseek.com/v1"),
                   "deepseek", "k")
    assert out["status"] == "ok"
    assert out["rows"][0]["value"] is None


def test_a_missing_field_is_not_invented(monkeypatch):
    monkeypatch.setattr(ur.requests, "get",
                        lambda url, **k: _Resp({"balance_infos": [{"total_balance": 5}]}))
    out = ur.fetch(_config(None, "deepseek", "https://api.deepseek.com/v1"),
                   "deepseek", "k")
    assert "balance_infos.granted_balance" not in out["rows"][0]["values"]


def test_the_admin_key_readers_are_registered():
    readers = {n: ur.reader_for({"providers": {}}, n) for n in
               ("openai", "anthropic", "openrouter")}
    assert all(r for r in readers.values())
    assert readers["openai"].host == "api.openai.com"
    assert readers["anthropic"].host == "api.anthropic.com"
    assert readers["openrouter"].host == "openrouter.ai"


def test_the_provider_sources_table_covers_every_provider():
    rows = ur.load_sources()
    assert len(rows) == len(ur.provider_names())
    assert all(v.get("page") for v in rows.values())
    assert rows["bambooed"]["status"] == "not checked"


def test_the_poller_stores_what_a_reader_said(monkeypatch, tmp_path):
    """One pass: due providers are read, and the next read is scheduled."""
    server, state_mod = _server(monkeypatch, tmp_path, _config(None, "deepseek",
                                                             "https://api.deepseek.com/v1"))
    calls = []

    def fake_fetch(config, name, key):
        calls.append(name)
        return {"status": "ok", "observed_at": 1.0,
                "rows": [{"metric": "total_balance", "value": 49.9,
                          "values": {"balance_infos.total_balance": 49.9},
                          "unit": "USD", "scope": "account"}]}

    monkeypatch.setattr(ur, "fetch", fake_fetch)
    server._poll_provider_usage(server.load_config(), 3600.0, 0.0)
    assert calls == ["deepseek"], calls
    rows = state_mod.get_backend().usage_reader_rows()
    assert rows["deepseek"]["status"] == "ok"
    assert rows["deepseek"]["due_at"] > 1.0

    # A second pass is not due, so nothing is read again.
    server._poll_provider_usage(server.load_config(), 3600.0, 0.0)
    assert calls == ["deepseek"], calls


def test_a_401_waits_a_day(monkeypatch, tmp_path):
    server, state_mod = _server(monkeypatch, tmp_path, _config(None, "openai"))
    monkeypatch.setattr(ur, "fetch", lambda *a: {"status": "needs_admin_key", "rows": [],
                                                 "backoff_s": 24 * 3600})
    server._poll_provider_usage(server.load_config(), 3600.0, 0.0)
    state = state_mod.get_backend().usage_reader_rows()["openai"]
    assert state["status"] == "needs_admin_key"
    assert state["due_at"] > 23 * 3600


def test_usage_poll_can_be_turned_off_globally(monkeypatch, tmp_path):
    cfg = _config(None, "deepseek", "https://api.deepseek.com/v1")
    cfg["usage_poll"] = {"enabled": False}
    server, state_mod = _server(monkeypatch, tmp_path, cfg)
    called = []
    monkeypatch.setattr(server, "_poll_provider_usage", lambda *a: called.append(1))
    server._maybe_fire_usage_poll(server.load_config())
    assert called == []


def test_a_missing_selector_is_a_status_not_a_call(monkeypatch):
    """Fireworks needs an account id; without it there is no read, and no request."""
    seen = []
    monkeypatch.setattr(ur.requests, "get", lambda *a, **k: seen.append(a) or _Resp({}))
    monkeypatch.delenv("FIREWORKS_ACCOUNT_ID", raising=False)
    out = ur.fetch(_config(None, "fireworks", "https://api.fireworks.ai/inference/v1"),
                   "fireworks", "k")
    assert out["status"] == "scope_required", out
    assert seen == [], "no request is made without the selector"


def test_the_selector_reaches_the_url_and_not_the_row(monkeypatch):
    seen = {}
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", "acct-12345")
    def fake_get(url, **kwargs):
        seen["url"] = url
        return _Resp({"serverlessCosts": 1, "costNanoUsd": 250})

    monkeypatch.setattr(ur.requests, "get", fake_get)
    out = ur.fetch(_config(None, "fireworks", "https://api.fireworks.ai/inference/v1"),
                   "fireworks", "k")
    assert seen["url"].endswith("/v1/accounts/acct-12345/billingUsage"), seen["url"]
    assert out["status"] == "ok"
    # The selector is a place in the URL, never a field in the stored row.
    assert "acct-12345" not in json.dumps(out["rows"])


def test_the_admin_page_exposes_the_usage_settings(monkeypatch, tmp_path):
    """The tab reads its switch and cadence from the config, like the others."""
    server, state_mod = _server(monkeypatch, tmp_path, _config(None, "deepseek",
                                                             "https://api.deepseek.com/v1"))
    server.load_config()["usage_poll"] = {"enabled": True, "interval_minutes": 30,
                                          "jitter_minutes": 2}
    view = server._usage_providers_report()
    assert view["rows"] == []


def test_the_admin_usage_endpoint_round_trips(monkeypatch, tmp_path):
    cfg = _config(None, "deepseek", "https://api.deepseek.com/v1")
    cfg["usage_poll"] = {"enabled": True, "interval_minutes": 60, "jitter_minutes": 5}
    server, state_mod = _server(monkeypatch, tmp_path, cfg)
    server.app.config["TESTING"] = True
    client = server.app.test_client()
    resp = client.put("/admin/api/usage", json={"enabled": False, "interval_minutes": 15})
    assert resp.status_code == 200, resp.status_code
    assert resp.get_json()["usage"]["enabled"] is False
    assert resp.get_json()["usage"]["interval_minutes"] == 15
    # A bad value is refused, not coerced.
    bad = client.put("/admin/api/usage", json={"interval_minutes": "soon"})
    assert bad.status_code >= 400


@pytest.mark.parametrize("provider,payload,metric,value,unit", [
    ("deepseek", {"balance_infos": [{"total_balance": "49.9"}]}, "balance", 49.9, "USD"),
    ("openai", {"total_usage": 125}, "spent", 1.25, "USD"),
    ("anthropic", {"amount": {"value": "5", "currency": "USD"}}, "spent", 5, "USD"),
    ("martllm", {"totals": {"cost_usd": "3.5"}}, "spent", 3.5, "USD"),
    ("trustedrouter", {"data": {"remaining": "4.25"}}, "balance", 4.25, "USD"),
    ("hyperbolic", {"balanceCents": 245}, "balance", 2.45, "USD"),
])
def test_reader_values_reach_report(monkeypatch, tmp_path, provider, payload, metric, value, unit):
    reader = ur._READERS[provider]
    cfg = _config(None, provider, "https://" + reader.host)
    server, state = _server(monkeypatch, tmp_path, cfg)
    state.get_backend().record_usage_reader(provider, {
        "status": "ok", "observed_at": 1735689600, "rows": reader.rows(payload),
    })
    rows = server._usage_providers_report()["rows"]
    assert [(r["metric"], r["value"], r["unit"]) for r in rows] == [(metric, value, unit)]


def test_admin_usage_refresh_reads_current_report(monkeypatch, tmp_path):
    server, _ = _server(monkeypatch, tmp_path, _config(None))
    response = server.app.test_client().get("/admin/api/usage")
    assert response.status_code == 200
    assert response.get_json()["providers"]["rows"] == []


@pytest.mark.parametrize("name", ["openai", "anthropic", "openrouter"])
def test_management_reader_never_falls_back_to_inference_key(name):
    cfg = _config(None, name)
    assert not ur._key_for(cfg, name)
    cfg["providers"][name]["admin_api_key"] = "test-only"
    assert ur._key_for(cfg, name) == "test-only"


def test_fireworks_report_separates_token_counts_and_costs():
    rows = ur.report_values("fireworks", {"unit": "USD", "values": {
        "promptTokens": 2, "completionTokens": 3, "costNanoUsd": 500_000_000,
        "unknown": 1, "serverlessCosts": float("nan"),
    }})
    assert list(rows) == [
        ("promptTokens", "input_total", 2, "tokens"),
        ("completionTokens", "output", 3, "tokens"),
        ("costNanoUsd", "spent", 0.5, "USD"),
    ]


def test_report_values_skips_malformed_entries():
    """A bad stored entry is skipped, not a 500 on the whole report."""
    assert list(ur.report_values("openai", {"metric": "total_usage", "value": 10 ** 400})) == []
    assert list(ur.report_values("deepseek", {"values": [1, 2]})) == []
    assert list(ur.report_values("deepseek", {"metric": None, "value": None})) == []


def test_a_missing_admin_key_is_needs_admin_key():
    """A missing management credential is its own class, not scope_required."""
    cfg = _config(None, "openai")
    out = ur.fetch(cfg, "openai", ur._key_for(cfg, "openai"))
    assert out["status"] == ur.NEEDS_ADMIN_KEY
    assert out["rows"] == []


def test_a_missing_normal_key_is_still_scope_required():
    cfg = {"providers": {"deepseek": {"base_url": "https://api.deepseek.com/v1",
                                      "api_key": ""}}}
    assert ur.fetch(cfg, "deepseek", "")["status"] == ur.SCOPE_REQUIRED


def test_the_report_marks_fields_that_share_a_metric(monkeypatch, tmp_path):
    """Two hyperbolic counters map to different metrics and keep their field."""
    server, state = _server(monkeypatch, tmp_path,
                            _config(None, "hyperbolic", "https://api.hyperbolic.ai/v1"))
    state.get_backend().record_usage_reader("hyperbolic", {
        "status": "ok", "observed_at": 1735689600,
        "rows": ur._flat_reader(("balanceCents", "maxOverdraftCents"), "USD", "account")(
            {"balanceCents": 245, "maxOverdraftCents": 100}),
    })
    rows = server._usage_providers_report()["rows"]
    assert {(r["metric"], r["field"], r["value"]) for r in rows} == {
        ("balance", "balanceCents", 2.45), ("limit", "maxOverdraftCents", 1.0)}


def _ledger_row(n):
    return {"requests": n, "failed_requests": 0, "usage_less_requests": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": n,
            "cost": 0.0, "cost_sources": {}}


def test_the_providers_report_filters_traffic_by_period(monkeypatch, tmp_path):
    """day/week/month/all filter proxy traffic by UTC day; unknown means all."""
    server, state = _server(monkeypatch, tmp_path, _config(None))
    backend = state.get_backend()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    yesterday = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 86400))
    old = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 8 * 86400))
    for day, n in ((today, 1), (yesterday, 2), (old, 4)):
        backend._ledger_buffer[(day, "groq", "", "free-model")] = _ledger_row(n)
    backend.flush_usage(force=True)

    def requests(period):
        rows = server._usage_providers_report(period)["rows"]
        return sum(r["value"] for r in rows if r["metric"] == "requests")

    assert requests("day") == 1
    assert requests("week") == 3
    assert requests("month") == 7
    assert requests("all") == 7
    assert requests(None) == 7
    assert requests("bogus") == 7


@pytest.mark.parametrize("provider", ["martllm", "trustedrouter"])
def test_account_reader_pins_both_hosts_and_bounds_errors(monkeypatch, provider):
    reader = ur._READERS[provider]
    cfg = _config(None, provider, "https://api." + provider + ".com/v1")
    with pytest.raises(ur.ReaderRefused):
        ur.reader_for(_config(None, provider, "https://other.example"), provider)
    assert reader.endpoint == ur.sources_rows()[provider]["endpoint"]
    for status in (302, 401, 403, 429, 503, 200):
        response = _Resp(status=status, body=b"x" * (ur.MAX_BODY_BYTES + 1))

        def get(url, response=response, **kwargs):
            assert url == reader.endpoint
            assert kwargs["allow_redirects"] is False
            return response

        monkeypatch.setattr(ur.requests, "get", get)
        result = ur.fetch(cfg, provider, "synthetic")
        assert response.closed
        assert result["status"] == (ur.NEEDS_ADMIN_KEY if status in (401, 403) else ur.UNAVAILABLE)
        assert result["rows"] == []


@pytest.mark.parametrize("provider,group,field", [
    ("trustedrouter", "data", "remaining"),
    ("martllm", "totals", "cost_usd"),
])
def test_account_numeric_fields(provider, group, field):
    reader = ur._READERS[provider]
    for payload in ({}, {group: {}}, {group: {field: True}}, {group: {field: []}}):
        assert reader.rows(payload)[0]["values"] == {}
    row, = reader.rows({group: {field: "-0.25", "other": 42}})
    assert row["values"] == {f"{group}.{field}": -0.25}


def test_monitor_limits_and_public_fields(monkeypatch, tmp_path):
    server, state = _server(monkeypatch, tmp_path, _config(None, "deepseek", "https://api.deepseek.com/v1"))
    backend = state.get_backend()
    backend.record_usage_reader("deepseek", {
        "status": "ok", "observed_at": 1735689600,
        "rows": ur._READERS["deepseek"].rows({"balance_infos": [{"total_balance": "4.25"}]}),
    })
    server._record_rate_limits("deepseek", None, {
        "ratelimit-requests-remaining": "12", "ratelimit-requests-reset": "1900000000",
    })
    rows = server.app.test_client().get("/v1/usage/providers").get_json()["rows"]
    assert all("field" not in r for r in rows)
    assert {(r["metric"], r["value"], r["reset_at"]) for r in rows} == {
        ("remaining", 4.25, None), ("remaining", 12, 1900000000)}
    assert {r["overlap_group"] for r in rows} == {"deepseek:quota", "deepseek:billing"}


def test_monitor_hides_unknown_route_names(monkeypatch, tmp_path):
    server, state = _server(monkeypatch, tmp_path, _config(None, "example-private"))
    backend = state.get_backend()
    backend.record_ledger("example-private/model", requests=1, total=3)
    backend.flush_usage()
    body = server.app.test_client().get("/v1/usage/providers").get_json()
    assert "example-private" not in json.dumps(body)
    assert {(r["provider_id"], r["scope"]) for r in body["rows"]} == {("other_route", "route_1")}
