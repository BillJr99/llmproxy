"""Tests for per-provider billing config, masking, admin API, and wizard prompts."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from llmproxy import setup_wizard
from llmproxy.config import (
    DEFAULT_BUDGET_WARN_FRACTION,
    provider_admin_api_key,
    provider_budget_warn_fraction,
    provider_monthly_budget,
)


def _make_server(monkeypatch, config_path: Path, config: dict):
    config_path.write_text(json.dumps(config))
    monkeypatch.setenv("LLMPROXY_CONFIG", str(config_path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    from llmproxy import server as server_mod
    importlib.reload(server_mod)
    monkeypatch.setattr(server_mod, "_run_startup_tasks_once", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "_maybe_fire_interval_probes", lambda *a, **k: None)
    server_mod.app.config["TESTING"] = True
    return server_mod


def test_config_accessors_and_env_resolution(monkeypatch):
    monkeypatch.setenv("TEST_OAI_ADMIN", "sk-admin-secret-999")
    cfg = {
        "base_url": "https://api.openai.com/v1",
        "admin_api_key": "${TEST_OAI_ADMIN}",
        "monthly_budget_usd": 100,
    }
    assert provider_admin_api_key(cfg) == "sk-admin-secret-999"
    assert provider_monthly_budget(cfg) == 100.0
    assert provider_budget_warn_fraction(cfg) == DEFAULT_BUDGET_WARN_FRACTION

    assert provider_admin_api_key({"base_url": "http://x/v1"}) == ""
    assert provider_monthly_budget({"monthly_budget_usd": True}) is None
    assert provider_monthly_budget({"monthly_budget_usd": -1}) is None
    assert provider_budget_warn_fraction({"budget_warn_fraction": 0.0}) == 0.75
    assert provider_budget_warn_fraction({"budget_warn_fraction": 1.0}) == 0.75
    assert provider_budget_warn_fraction({"budget_warn_fraction": 0.8}) == 0.8


def test_wizard_edit_provider_budget_omission_and_validation(monkeypatch):
    # 1. Budget skipped -> both fields omitted completely; non-openai does NOT ask admin key.
    inputs = iter(["https://api.groq.com/openai/v1", "", "n", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    secrets_called = []
    monkeypatch.setattr("getpass.getpass", lambda prompt="": (secrets_called.append(prompt), "")[1])
    cfg = setup_wizard._edit_provider("groq")
    assert "monthly_budget_usd" not in cfg
    assert "budget_warn_fraction" not in cfg
    assert "admin_api_key" not in cfg
    assert len(secrets_called) == 1  # Only API key, never Admin API key for groq

    # 2. Budget given, warn skipped -> only monthly_budget_usd stored on custom provider.
    inputs = iter(["https://api.custom.example/v1", "", "n", "50", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    cfg2 = setup_wizard._edit_provider("custombox")
    assert cfg2["monthly_budget_usd"] == 50
    assert "budget_warn_fraction" not in cfg2

    # 3. OpenAI asks admin key; bad budget & bad warn fractions re-prompt until valid.
    inputs = iter([
        "https://api.openai.com/v1",
        "",       # model_filter
        "n",      # local
        "bad", "-5", "100",          # budget retries -> 100
        "nope", "0", "1", "1.2", "0.8",  # warn fraction retries -> 0.8
    ])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    oai_secrets = iter(["sk-test-api", "${OPENAI_ADMIN_KEY}"])
    asked_prompts = []
    monkeypatch.setattr(
        "getpass.getpass",
        lambda prompt="": (asked_prompts.append(prompt), next(oai_secrets))[1],
    )
    cfg3 = setup_wizard._edit_provider("openai")
    assert cfg3["admin_api_key"] == "${OPENAI_ADMIN_KEY}"
    assert cfg3["monthly_budget_usd"] == 100
    assert cfg3["budget_warn_fraction"] == 0.8
    assert any("Admin API key for billing data" in p for p in asked_prompts)


def test_wizard_edit_provider_clears_each_optional_key(monkeypatch):
    """Answering "none" or clearing a key must remove it, not keep the old one.

    Leaving the previous value in place made clearing the admin key, the
    monthly budget, the warn fraction or the explicit local flag a no-op.
    """
    existing = {
        "base_url": "https://api.openai.com/v1",
        "api_key": "sk-old",
        "admin_api_key": "${OPENAI_ADMIN_KEY}",
        "monthly_budget_usd": 50,
        "budget_warn_fraction": 0.5,
        "local": True,
        "model_filter": None,
    }
    inputs = iter([
        "https://api.openai.com/v1",  # base_url
        "",                           # model_filter
        "y",                          # local: answer differs from the URL default, so store it
        "none",                       # budget: remove
    ])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    keys = iter(["sk-new", "none"])   # api key, then admin key cleared
    monkeypatch.setattr("getpass.getpass", lambda _p="": next(keys))

    cfg = setup_wizard._edit_provider("openai", existing)

    assert "admin_api_key" not in cfg
    assert "monthly_budget_usd" not in cfg
    assert "budget_warn_fraction" not in cfg
    assert cfg["local"] is True
    assert cfg["api_key"] == "sk-new"
    assert cfg["base_url"] == "https://api.openai.com/v1"


def test_wizard_edit_provider_drops_a_redundant_local_flag(monkeypatch):
    """An explicit local flag equal to the URL default is dropped, not stored."""
    existing = {
        "base_url": "http://localhost:11434/v1", "api_key": "ollama",
        "local": True, "model_filter": None,
    }
    inputs = iter(["http://localhost:11434/v1", "", "y", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    monkeypatch.setattr("getpass.getpass", lambda _p="": "")

    cfg = setup_wizard._edit_provider("ollama", existing)
    assert "local" not in cfg


def test_wizard_edit_server_keeps_keys_the_prompts_do_not_ask_about(monkeypatch):
    """A server block's other keys survive an edit; a bad port falls back."""
    existing = {
        "host": "127.0.0.1", "port": 8080, "log_level": "INFO",
        "request_timeout": 5, "stream_timeout": 5,
        "auth": {"api_key": "sk-server"}, "cors_origins": ["https://x"],
    }
    # host, port, log level choice, two timeouts.
    inputs = iter(["127.0.0.1", "8081", "1", "7", "9"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    cfg = setup_wizard._edit_server(existing)
    assert cfg["port"] == 8081
    assert cfg["log_level"] == "DEBUG"
    assert cfg["request_timeout"] == 7 and cfg["stream_timeout"] == 9
    assert cfg["auth"] == {"api_key": "sk-server"}
    assert cfg["cors_origins"] == ["https://x"]


def test_wizard_from_template_budget_and_admin_key_rules(monkeypatch):
    # Pick non-OpenAI/Anthropic template (groq) -> asks budget, NOT admin key.
    groq_idx = next(i for i, t in enumerate(setup_wizard.PROVIDER_TEMPLATES) if t["key"] == "groq")
    inputs = iter([str(groq_idx + 1), "groq", "n", "25", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    secrets = []
    monkeypatch.setattr("getpass.getpass", lambda prompt="": (secrets.append(prompt), "gsk-abc")[1])
    key, cfg = setup_wizard._setup_from_template({})
    assert key == "groq"
    assert cfg["monthly_budget_usd"] == 25
    assert "budget_warn_fraction" not in cfg
    assert "admin_api_key" not in cfg
    assert len(secrets) == 1

    # Pick anthropic template -> asks admin key + budget + warn fraction.
    ant_idx = next(i for i, t in enumerate(setup_wizard.PROVIDER_TEMPLATES) if t["key"] == "anthropic")
    inputs = iter([str(ant_idx + 1), "anthropic", "n", "200", "0.6"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    ant_secrets = iter(["ant-api-1", "${ANTHROPIC_ADMIN_KEY}"])
    ant_prompts = []
    monkeypatch.setattr(
        "getpass.getpass",
        lambda prompt="": (ant_prompts.append(prompt), next(ant_secrets))[1],
    )
    key2, cfg2 = setup_wizard._setup_from_template({})
    assert key2 == "anthropic"
    assert cfg2["admin_api_key"] == "${ANTHROPIC_ADMIN_KEY}"
    assert cfg2["monthly_budget_usd"] == 200
    assert cfg2["budget_warn_fraction"] == 0.6
    assert any("Admin API key for billing data" in p for p in ant_prompts)


def test_redact_config_masks_admin_api_key():
    redacted = setup_wizard._redact_config({
        "providers": {
            "openai": {
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-proj-verylongkey1234",
                "admin_api_key": "sk-admin-supersecretkey5678",
            },
        },
    })
    assert "supersecret" not in redacted["providers"]["openai"]["admin_api_key"]
    assert redacted["providers"]["openai"]["admin_api_key"].endswith("5678")


def test_admin_api_and_public_endpoints_billing_fields(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    monkeypatch.setenv("MY_ANTHROPIC_ADMIN", "sk-ant-admin-resolved-secret")
    base_cfg = {
        "providers": {
            "openai": {
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-oai-key",
                "admin_api_key": "sk-admin-literal-secret-9999",
                "monthly_budget_usd": 100,
                "budget_warn_fraction": 0.75,
            },
            "anthropic": {
                "base_url": "https://api.anthropic.com/v1",
                "api_key": "${ANT_KEY}",
                "admin_api_key": "${MY_ANTHROPIC_ADMIN}",
                "protocol": "anthropic",
            },
        },
        "sync_believed_free_on_startup": False,
        "server": {"host": "127.0.0.1", "port": 8080, "log_level": "ERROR"},
    }
    srv = _make_server(monkeypatch, cfg_path, base_cfg)
    client = srv.app.test_client()

    # Masking in /admin/api/providers and /admin/api/config matches api_key rules.
    admin_provs = client.get("/admin/api/providers").get_json()
    assert "literal-secret" not in admin_provs["openai"]["admin_api_key"]
    assert admin_provs["openai"]["admin_api_key_set"] is True
    assert admin_provs["openai"]["admin_api_key_is_env"] is False
    assert admin_provs["anthropic"]["admin_api_key"] == "${MY_ANTHROPIC_ADMIN}"
    assert admin_provs["anthropic"]["admin_api_key_set"] is True
    assert admin_provs["anthropic"]["admin_api_key_is_env"] is True

    admin_cfg = client.get("/admin/api/config").get_json()
    assert "literal-secret" not in json.dumps(admin_cfg)
    assert "resolved-secret" not in json.dumps(admin_cfg)

    # Public /v1/providers and /v1/config NEVER leak admin_api_key.
    pub_provs = client.get("/v1/providers").get_json()
    assert "literal-secret" not in json.dumps(pub_provs)
    assert "resolved-secret" not in json.dumps(pub_provs)
    by_name = {p["name"]: p for p in pub_provs["providers"]}
    assert by_name["openai"]["admin_api_key_set"] is True
    assert by_name["openai"]["monthly_budget_usd"] == 100.0
    assert by_name["anthropic"]["admin_api_key_set"] is True
    assert "monthly_budget_usd" not in by_name["anthropic"]

    pub_cfg = client.get("/v1/config").get_json()
    assert "literal-secret" not in json.dumps(pub_cfg)
    assert "resolved-secret" not in json.dumps(pub_cfg)

    # Custom provider supports budgets; skipped fields omitted from config.json.
    r1 = client.post("/admin/api/providers", json={
        "name": "myprov",
        "base_url": "https://custom.example/v1",
        "api_key": "k-1",
        "monthly_budget_usd": 42,
    })
    assert r1.status_code == 201
    saved = json.loads(cfg_path.read_text())["providers"]["myprov"]
    assert saved["monthly_budget_usd"] == 42
    assert "budget_warn_fraction" not in saved
    assert "admin_api_key" not in saved

    # Invalid warn fraction or negative budget rejected 400.
    for bad in ({"budget_warn_fraction": 0}, {"budget_warn_fraction": 1}, {"budget_warn_fraction": 1.2}):
        r_bad = client.put("/admin/api/providers/myprov", json={
            "base_url": "https://custom.example/v1",
            "monthly_budget_usd": 42,
            **bad,
        })
        assert r_bad.status_code == 400

    r_neg = client.put("/admin/api/providers/myprov", json={
        "base_url": "https://custom.example/v1",
        "monthly_budget_usd": -10,
    })
    assert r_neg.status_code == 400

    # Template creation validates & omits skipped fields too.
    r_tpl = client.post("/admin/api/providers/from-template", json={
        "template_key": "groq",
        "name": "groq-budgeted",
        "api_key": "gsk-test",
        "monthly_budget_usd": 75,
    })
    assert r_tpl.status_code == 201
    saved_tpl = json.loads(cfg_path.read_text())["providers"]["groq-budgeted"]
    assert saved_tpl["monthly_budget_usd"] == 75
    assert "budget_warn_fraction" not in saved_tpl
