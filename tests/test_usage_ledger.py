"""Durable per-day usage: counts survive a restart and add up across workers.

`/v1/usage` today is in-process only: every restart starts at zero, so a
deployment that restarted yesterday cannot say what it spent last week. These
tests pin the ledger that slice 1 adds: one row per UTC day, provider, account
label and model, written in batches, shared by every worker through the same
SQLite file the billing ledger already uses.
"""

from __future__ import annotations

import importlib
import json
import sqlite3
from pathlib import Path


def _setup(monkeypatch, tmp_path: Path, cfg: dict | None = None):
    cfg = cfg or {
        "providers": {
            "groq": {"base_url": "http://groq.example/v1", "api_key": "k", "model_filter": None},
        },
        "believed_free": ["groq/free-model"],
        "free_limits": {},
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR",
                   "request_timeout": 5, "stream_timeout": 5},
    }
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
    return server_mod, state_mod, tmp_path


def _rows(path: Path, table: str) -> list[dict]:
    conn = sqlite3.connect(str(path))
    try:
        conn.row_factory = sqlite3.Row
        out = [dict(r) for r in conn.execute(f"SELECT * FROM {table}").fetchall()]
    finally:
        conn.close()
    for row in out:
        if "cost_sources" in row:
            row["cost_sources"] = json.loads(row["cost_sources"] or "{}")
    return out


def test_counts_survive_a_restart(monkeypatch, tmp_path):
    """A second backend over the same file sees the first one's counts."""
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                         config=server.load_config())

    # A flush writes the batch; the report still reads the live counters.
    state_mod.get_backend().flush_usage()
    assert state_mod.get_backend().usage_rows(), "the first backend recorded nothing"

    # A new process over the same state file, as a restart or a second worker.
    state_mod._BACKEND = None
    state_mod.configure(str(tmp / "shared_state.db"))
    again = state_mod.get_backend()
    rows = dict(again.usage_rows())
    key = "groq/free-model"
    assert rows[key]["requests"] >= 1
    assert rows[key]["total_tokens"] >= 15


def test_two_backends_add_up(monkeypatch, tmp_path):
    """Two workers on one host count the same request once between them."""
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    db = tmp / "shared_state.db"
    first = state_mod.get_backend()
    second = state_mod.SqliteState(str(db))
    try:
        first.record_usage("groq/free-model", requests=1, prompt=10, completion=5, total=15)
        second.record_usage("groq/free-model", requests=1, prompt=4, completion=1, total=5)
        first.flush_usage()
        second.flush_usage()
        total = sum(r["total_tokens"] for _, r in first.usage_rows())
        assert total == 20
    finally:
        second.close()
        first.close()


def test_daily_rows_are_per_utc_day_provider_account_and_model(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    state_mod.get_backend().record_usage("groq/free-model", requests=1, prompt=1, completion=1, total=2)
    state_mod.get_backend().record_usage("groq#team-a/big-model", requests=2, prompt=2,
                                         completion=2, total=4)
    state_mod.get_backend().flush_usage()

    rows = _rows(tmp / "shared_state.db", "usage_ledger")
    assert len(rows) == 2, rows
    keys = {(r["provider"], r["account"], r["model"]) for r in rows}
    assert keys == {("groq", "", "free-model"), ("groq", "team-a", "big-model")}, keys
    for r in rows:
        assert len(r["day"]) == 10 and r["day"].count("-") == 2, r["day"]
        assert r["requests"] >= 1


def test_cost_source_is_kept_as_a_count(monkeypatch, tmp_path):
    """`cost_sources` is a tally of requests, so the ledger stores the same."""
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    state_mod.get_backend().record_usage(
        "groq/free-model", requests=1, prompt=1, completion=1, total=2,
        cost=0.01, cost_source="computed")
    state_mod.get_backend().flush_usage()
    state_mod.get_backend().record_usage(
        "groq/free-model", requests=1, prompt=1, completion=1, total=2,
        cost=0.02, cost_source="provider")
    state_mod.get_backend().flush_usage()
    row = _rows(tmp / "shared_state.db", "usage_ledger")[0]
    assert row["cost_sources"] == {"computed": 1, "provider": 1}, row["cost_sources"]


def test_failed_and_usage_less_requests_are_counted(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    backend = state_mod.get_backend()
    backend.record_outcome("groq/free-model", False)
    # A request that carried no usage block at all: counted, and marked as such.
    backend.record_usage("groq/free-model", requests=1, unpriced=True)
    backend.flush_usage()
    row = _rows(tmp / "shared_state.db", "usage_ledger")[0]
    assert row["failed_requests"] == 1, row
    assert row["usage_less_requests"] == 1, row


def test_a_full_or_broken_disk_never_fails_a_request(monkeypatch, tmp_path):
    """A ledger that cannot be written is reported, not raised into the reply."""
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    state_mod.get_backend().flush_usage()
    state_mod.mark_billing_unavailable("disk full")
    # The request path records usage and must not raise.
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                         config=server.load_config())
    body = server.app.test_client().get("/v1/usage").get_json()
    assert body["totals"]["requests"] == 1


def test_reset_preserves_the_ledger_and_says_so(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                         config=server.load_config())
    state_mod.get_backend().flush_usage()
    assert _rows(tmp / "shared_state.db", "usage_ledger")

    from llmproxy.admin import enforce_admin_auth  # noqa: F401  (import must exist)
    resp = server.app.test_client().post("/v1/usage/reset")
    assert resp.status_code == 200, resp.status_code
    assert resp.get_json()["ledger_cleared"] is False
    assert resp.get_json()["ok"] is True
    assert _rows(tmp / "shared_state.db", "usage_ledger")[0]["requests"] == 1


def test_rate_limit_headers_keep_only_numbers_and_times(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    server._record_rate_limits(
        "groq", None,
        {"X-RateLimit-Limit": "1000", "X-RateLimit-Remaining": "999",
         "X-RateLimit-Reset": "1735689600", "Retry-After": "30",
         # Provider text, and a header outside the fixed list: neither is kept.
         "X-Provider-Message": "slow down please", "Content-Type": "application/json"},
    )
    limits = state_mod.get_backend().rate_limits("groq")
    assert limits["groq"]["x-ratelimit-limit"] == 1000
    assert limits["groq"]["x-ratelimit-remaining"] == 999
    assert limits["groq"]["x-ratelimit-reset"] == 1735689600
    # Retry-After is a delay, so it is stored as the absolute time it names.
    assert limits["groq"]["retry-after"] > 0
    assert "x-provider-message" not in limits["groq"]
    assert "content-type" not in limits["groq"]


def test_rate_limit_headers_are_per_account(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    backend = state_mod.get_backend()
    backend.record_rate_limits("groq", None, {"x-ratelimit-remaining": 5})
    backend.record_rate_limits("groq", "team-a", {"x-ratelimit-remaining": 50})
    assert backend.rate_limits("groq", None)["groq"]["x-ratelimit-remaining"] == 5
    assert backend.rate_limits("groq", "team-a")["groq"]["x-ratelimit-remaining"] == 50


def test_the_usage_endpoint_reports_the_ledger(monkeypatch, tmp_path):
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                         config=server.load_config())
    state_mod.get_backend().flush_usage()

    body = server.app.test_client().get("/v1/usage?period=day").get_json()
    assert body["ledger_period_days"] == 1
    assert len(body["ledger"]) == 1
    row = body["ledger"][0]
    assert row["provider"] == "groq"
    assert row["model"] == "free-model"
    assert row["total_tokens"] == 15
    assert body["usage_write_error"] is None
    # The live block is still there, unchanged in shape.
    assert body["totals"]["requests"] == 1


def test_no_key_text_reaches_the_ledger(monkeypatch, tmp_path):
    """The ledger stores provider, account label and model only.

    The config's key is a made-up value; if any part of it reaches the database
    the test fails, which is the property that matters: the key is never written
    beside the counts it paid for.
    """
    server, state_mod, tmp = _setup(monkeypatch, tmp_path)
    key = "made-up-key-value"
    cfg = server.load_config()
    cfg["providers"]["groq"]["api_key"] = key
    server._record_usage("groq", "free-model",
                         usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                         config=cfg)
    state_mod.get_backend().flush_usage()

    raw = (tmp / "shared_state.db").read_bytes()
    assert key.encode() not in raw
    for row in state_mod.get_backend().usage_ledger_rows():
        assert key not in json.dumps(row)


def test_retry_counts_failed_batch_once(monkeypatch, tmp_path):
    _, state, _ = _setup(monkeypatch, tmp_path)
    backend = state.get_backend()
    backend.record_ledger("groq/model", requests=1, total=3, cost_sources={"unit": 1})

    def fail(stmts):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "_write", fail)
        backend.flush_usage()
        assert backend.usage_write_error
    backend.record_ledger("groq/model", requests=1, total=2, cost_sources={"unit": 1})
    backend.reset_usage()
    backend.flush_usage()
    row, = backend.usage_ledger_rows()
    assert (row["requests"], row["total_tokens"], row["cost_sources"]) == (2, 5, {"unit": 2})
