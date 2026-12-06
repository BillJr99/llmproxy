from llmproxy import providers, server


def test_longcat_catalog_uses_current_direct_endpoint():
    catalog = providers.load_data()["providers"]
    entry = catalog["longcat"]
    assert entry["base_url"] == "https://api.longcat.chat/openai/v1"
    assert entry["example_model_filter"] == ["LongCat-2.5"]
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
    assert server._is_model_free("pollinations", "openai-fast", config)
    assert not server._is_model_free("sambanova", "deprecated", config)
    for provider, model in [("llm7", "x:free"), ("mistral", "x:free"),
                            ("longcat", "LongCat-2.5")]:
        assert not server._is_model_free(provider, model, config)


def test_pollinations_classic_metadata_uses_published_model():
    entry = providers.load_data()["providers"]["pollinations"]
    limits = entry["free_limits"]["pollinations/openai-fast"]
    assert entry["base_url"] == "https://text.pollinations.ai/v1"
    assert entry["models_id_field"] == "name"
    assert entry["example_model_filter"] == ["openai-fast"]
    assert limits["requests_per_day"] == 100
    assert limits["min_request_interval_seconds"] == 45
    assert limits["max_concurrent_requests"] == 1
    assert limits["max_prompt_chars"] == 16000
    assert limits["max_output_tokens"] == 1500
    assert limits["daily_reset_utc"] == "00:00"
