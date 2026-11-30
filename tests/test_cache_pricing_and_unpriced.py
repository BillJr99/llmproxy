"""Tests for cache-aware / reasoning token pricing and unpriced traffic alerts."""

from __future__ import annotations

import importlib
import json
import logging

import pytest

from llmproxy.providers import PricingEntry
from llmproxy.state import SqliteState
from llmproxy.usage import compute_cost, extract_usage


def test_compute_cost_cache_reads_writes_and_reasoning():
    pricing = {
        "anthropic/claude-opus-5-5": PricingEntry(
            input=4e-6,
            output=2e-5,
            cache_read=2e-7,
            cache_write=5e-6,
        ),
        "openai/gpt-5-plain": (2e-6, 1e-5),
    }

    # Provider-reported usage.cost still wins first.
    cost, src = compute_cost(
        "anthropic", "claude-opus-5-5",
        {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.42},
        pricing,
    )
    assert (cost, src) == (0.42, "provider")

    # Cache read & cache write priced at their distinct rates, uncached input at base input rate.
    # prompt=1000 includes 600 cache_read + 200 cache_write -> 200 uncached.
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "total_tokens": 1100,
        "cache_read_tokens": 600,
        "cache_creation_tokens": 200,
    }
    cost, src = compute_cost("anthropic", "claude-opus-5-5", usage, pricing)
    expected = 200 * 4e-6 + 600 * 2e-7 + 200 * 5e-6 + 100 * 2e-5
    assert src == "computed"
    assert cost == pytest.approx(expected)

    # OpenAI-style reasoning tokens already included inside completion_tokens: no double count.
    u_openai_reason = extract_usage({
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 300,
            "total_tokens": 800,
            "completion_tokens_details": {"reasoning_tokens": 200},
        },
    })
    assert u_openai_reason["reasoning_tokens"] == 200
    cost, src = compute_cost("openai", "gpt-5-plain", u_openai_reason, pricing)
    assert src == "computed"
    assert cost == pytest.approx(500 * 2e-6 + 300 * 1e-5)

    # Standalone reasoning tokens (total >= prompt + completion + reasoning): billed at output rate.
    u_standalone_reason = {
        "prompt_tokens": 500,
        "completion_tokens": 100,
        "reasoning_tokens": 200,
        "total_tokens": 800,
    }
    cost, src = compute_cost("openai", "gpt-5-plain", u_standalone_reason, pricing)
    assert src == "computed"
    assert cost == pytest.approx(500 * 2e-6 + 300 * 1e-5)

    # Fallback when cache rates are absent: cache reads fall back to base input rate.
    u_fallback = {"prompt_tokens": 1000, "completion_tokens": 50, "cache_read_tokens": 400}
    cost, src = compute_cost("openai", "gpt-5-plain", u_fallback, pricing)
    assert cost == pytest.approx(1000 * 2e-6 + 50 * 1e-5)


def test_unpriced_paid_traffic_surfaces_in_usage_health_and_logs(tmp_path, monkeypatch, caplog):
    cfg = {
        "providers": {
            "openai": {"base_url": "https://api.openai.com/v1", "api_key": "sk-test", "model_filter": None},
            "groq": {"base_url": "https://api.groq.com/openai/v1", "api_key": "gsk-test", "model_filter": None},
            "localbox": {"base_url": "http://localhost:11434/v1", "model_filter": None},
        },
        "believed_free": ["groq/free-model"],
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "WARNING"},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setenv("LLMPROXY_CONFIG", str(cfg_path))
    monkeypatch.setenv("LLMPROXY_STATE_DIR", str(tmp_path))

    from llmproxy import config as config_mod
    from llmproxy import server as server_mod
    importlib.reload(config_mod)
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **kw: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **kw: None)
    server_mod._reset_usage()

    client = server_mod.app.test_client()
    # Initially /health has no warnings key.
    h0 = client.get("/health").get_json()
    assert h0["status"] == "ok"
    assert "warnings" not in h0

    loaded_cfg = server_mod.load_config()
    u_paid = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    u_free = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}

    with caplog.at_level(logging.WARNING, logger="llmproxy.server"):
        # Unpriced paid model called twice -> only ONE warning logged for that model.
        server_mod._record_usage("openai", "gpt-unpriced-z", usage=u_paid, config=loaded_cfg)
        server_mod._record_usage("openai", "gpt-unpriced-z", usage=u_paid, config=loaded_cfg)
        # Believed-free and local models with unknown cost must NOT count as unpriced paid traffic.
        server_mod._record_usage("groq", "free-model", usage=u_free, config=loaded_cfg)
        server_mod._record_usage("localbox", "llama3", usage=u_free, config=loaded_cfg)
        # Priced override model keeps cost_complete cleanly.
        server_mod._record_usage("openai", "gpt-6.2-sol", usage=u_paid, config=loaded_cfg)

    warn_msgs = [r.getMessage() for r in caplog.records if "gpt-unpriced-z" in r.getMessage()]
    assert len(warn_msgs) == 1

    usage_body = client.get("/v1/usage").get_json()
    assert isinstance(usage_body["totals"]["cost"], float)
    assert usage_body["totals"]["unpriced_requests"] == 2
    assert usage_body["totals"]["unpriced_tokens"] == 300
    assert usage_body["totals"]["cost_complete"] is False

    by_model = {m["model"]: m for m in usage_body["models"]}
    assert by_model["openai/gpt-unpriced-z"]["unpriced_requests"] == 2
    assert by_model["openai/gpt-unpriced-z"]["unpriced_tokens"] == 300
    assert by_model["openai/gpt-unpriced-z"]["cost_complete"] is False
    assert isinstance(by_model["openai/gpt-unpriced-z"]["cost"], float)

    assert by_model["openai/gpt-6.2-sol"]["unpriced_requests"] == 0
    assert by_model["openai/gpt-6.2-sol"]["cost_complete"] is True
    assert by_model["openai/gpt-6.2-sol"]["cost"] > 0.0

    assert by_model["groq/free-model"]["unpriced_requests"] == 0
    assert by_model["localbox/llama3"]["unpriced_requests"] == 0

    by_prov = usage_body["by_provider"]
    assert by_prov["openai"]["unpriced_requests"] == 2
    assert by_prov["openai"]["unpriced_tokens"] == 300
    assert by_prov["openai"]["cost_complete"] is False
    assert by_prov["groq"]["cost_complete"] is True

    h1 = client.get("/health").get_json()
    assert h1["status"] == "ok"
    assert "paid traffic with unknown cost" in h1["warnings"]
    assert h1["unpriced_paid_models"] == ["openai/gpt-unpriced-z"]
    assert h1["unpriced_tokens"] == 300


def test_sqlite_state_tracks_unpriced_counters(tmp_path):
    st = SqliteState(tmp_path / "shared_state.db")
    try:
        st.record_usage(
            "openai/gpt-unknown", requests=1, prompt=40, completion=10, total=50,
            cost=0.0, cost_source="unknown", unpriced=True,
        )
        rows = dict(st.usage_rows())
        assert rows["openai/gpt-unknown"]["unpriced_requests"] == 1
        assert rows["openai/gpt-unknown"]["unpriced_tokens"] == 50
    finally:
        st.close()
