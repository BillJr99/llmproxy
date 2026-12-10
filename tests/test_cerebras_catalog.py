from llmproxy import providers, server


def test_cerebras_is_trial_only_not_a_free_pool():
    entry = providers.load_data()["providers"]["cerebras"]
    assert entry["base_url"] == "https://api.cerebras.ai/v1"
    assert entry["key_required"] is True
    assert entry["believed_free"] == []
    assert entry["free_limits"] == {}
    assert "Free Trial" in entry["_note"]
    assert "30 days" in entry["_note"]
    # Footnote artifacts from the old scraper are gone.
    assert not any(m.endswith("b1") for m in entry["model_reasoning"])


def test_cerebras_models_never_route_as_free():
    config = {"providers": {"cerebras": {"base_url": "https://api.cerebras.ai/v1"}}}
    for model in ("gpt-oss-120b", "qwen-3.8-27b", "llama3.1-8b",
                  "qwen-3-235b-a22b-instruct-2507"):
        assert not server._is_model_free("cerebras", model, config)


def test_retired_github_models_stays_out_of_the_catalog():
    data = providers.load_data()
    assert "github" not in data["providers"]
    assert "github" not in data["provider_order"]
