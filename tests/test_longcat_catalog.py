import json
from pathlib import Path

from llmproxy import providers, server


def test_longcat_catalog_uses_current_direct_endpoint():
    catalog = providers.load_data()["providers"]
    entry = catalog["longcat"]
    assert entry["base_url"] == "https://api.longcat.chat/openai/v1"
    assert entry.get("example_model_filter") is None
    assert entry["believed_free"] == []
    assert entry["free_limits"] == {}
    assert entry["key_required"] is True
    assert "longcat/LongCat-2.5" in entry["model_reasoning"]
    assert "nous/meituan/longcat-2.5:free" in catalog["nous"]["believed_free"]


def test_conditional_provider_free_routing_fails_closed(monkeypatch):
    monkeypatch.setattr(server, "_normalized_cost_observed", lambda _: set())
    monkeypatch.setattr(server, "_provider_scoped_ids", lambda _: frozenset())
    monkeypatch.setattr(server, "_normalized_believed_free", lambda _: {
        "sambanova/gpt-oss-120b", "sambanova/deprecated",
        "pollinations/openai-fast", "llm7/x:free", "mistral/x:free",
        "longcat/longcat-2.5",
    })

    config = {"providers": {
        "sambanova": {},
        "pollinations": {"free_tier_enabled": False},
    }}

    assert not server._is_model_free("sambanova", "gpt-oss-120b", config)
    assert not server._is_model_free("pollinations", "openai-fast", config)
    config["providers"]["sambanova"]["free_tier_enabled"] = True
    config["providers"]["pollinations"]["free_tier_enabled"] = True
    assert server._is_model_free("sambanova", "gpt-oss-120b", config)
    assert not server._is_model_free("pollinations", "openai-fast", config)
    assert not server._is_model_free("sambanova", "deprecated", config)
    for provider, model in [("llm7", "x:free"), ("mistral", "x:free"),
                            ("longcat", "LongCat-2.5")]:
        assert not server._is_model_free(provider, model, config)


def test_pollinations_uses_keyed_gateway():
    entry = providers.load_data()["providers"]["pollinations"]
    assert entry["base_url"] == "https://gen.pollinations.ai/v1"
    assert entry["models_url"] == "https://gen.pollinations.ai/text/models"
    assert entry["models_id_field"] == "name"
    assert entry["key_required"] is True
    assert "enter.pollinations.ai/keys" in entry["key_hint"]
    assert "example_model_filter" not in entry
    assert entry["believed_free"] == []
    assert entry["model_reasoning"] == {}
    assert entry["free_limits"] == {}


def test_pollinations_stays_paid_despite_free_suffix_and_legacy_opt_in(monkeypatch):
    provider = {"base_url": "https://gen.pollinations.ai/v1", "free_tier_enabled": True}
    config = {"providers": {"pollinations": provider}}
    monkeypatch.setattr(server, "_provider_free_headroom", lambda *_: True)
    assert not server._is_model_free("pollinations", "example:free", config)
    assert server._cost_tier("pollinations", "example:free", provider, config) == server._TIER_PAID


def test_longcat_example_and_standalone_installer_allow_discovery():
    root = Path(__file__).resolve().parents[1]
    example = json.loads((root / "config.example.json").read_text())
    assert example["providers"]["longcat"]["model_filter"] is None
    script = (root / "scripts/add_provider.sh").read_text()
    helper = script.split("<<'PY_EOF'\n", 1)[1].split("\nPY_EOF\n", 1)[0]
    namespace = {"__name__": "installer"}
    exec(helper, namespace)
    assert namespace["BUILTIN"]["longcat"].get("example_model_filter") is None
