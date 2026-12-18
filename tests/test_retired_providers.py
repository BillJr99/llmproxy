"""Providers whose service was shut down: not offered, and harmless if kept.

GitHub Models ended on 2026-07-30 (github.blog/changelog/2026-08-09-github-models-is-now-retired)
and the Meta Llama API preview on 2026-07-06 (README, "Retired providers").
"""

import json

import pytest
import requests

from llmproxy import config, providers, server

RETIRED = {
    "github": "https://models.github.ai/inference",
    "meta-llama": "https://api.llama.com/compat/v1",
}


@pytest.mark.parametrize("key,base_url", RETIRED.items())
def test_retired_provider_is_not_offered(key, base_url):
    data = providers.load_data()
    assert key not in data["providers"]
    assert key not in data["provider_order"]
    assert base_url not in json.dumps(data["providers"])


@pytest.mark.parametrize("key,base_url", RETIRED.items())
def test_leftover_config_block_is_harmless(key, base_url, monkeypatch):
    """A config that still names the provider loads, and the others still list."""
    cfg = {"providers": {
        key: {"base_url": base_url, "api_key": "k", "model_filter": None},
        "alive": {"base_url": "https://alive.example/v1", "api_key": "k"},
    }}
    healed, changed, messages = config.heal_config(cfg)
    assert (changed, messages) == (False, [])

    def fake_get(url, **_kwargs):
        resp = requests.Response()
        retired = url.startswith(base_url)
        resp.status_code = 401 if retired else 200
        resp._content = b"{}" if retired else b'{"data": [{"id": "m"}]}'
        return resp

    monkeypatch.setattr(server.requests, "get", fake_get)
    listed = {name: [m["id"] for m in server._fetch_provider_models(name, block, 5)]
              for name, block in healed["providers"].items()}
    assert listed == {key: [], "alive": ["alive__m"]}
