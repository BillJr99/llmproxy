from llmproxy import providers, server


def test_junie_entry_is_paid_pool_with_bearer_key():
    entry = providers.load_data()["providers"]["junie"]
    assert entry["base_url"].startswith("https://ingrazzio-cloud-prod.labs.jb.gg/")
    assert entry["key_required"] is True
    assert entry["believed_free"] == []
    assert entry["free_limits"] == {}
    assert "junie" in providers.load_data()["provider_order"]


def test_junie_models_never_route_as_free():
    config = {"providers": {"junie": {"base_url": "https://ingrazzio-cloud-prod.labs.jb.gg/llm/openai/v1"}}}
    for model in ("gpt-5-2025-08-07", "gpt-4.1-mini-2025-04-14", "claude-sonnet-4-5-20250929"):
        assert not server._is_model_free("junie", model, config)
