"""Tests for first-party pricing coverage, overrides, aliases, and PR flagging."""

from __future__ import annotations

import json

from llmproxy import github_pr, providers, server
from scripts import update_free_models as ufm
from scripts.sources.litellm_cost_map import build_pricing_map


def test_pricing_overrides_win_over_catalog():
    data = {
        "pricing": {
            "openai/gpt-6.2-sol": {
                "input_cost_per_token": 9.9e-5,
                "output_cost_per_token": 9.9e-4,
                "cache_read_input_token_cost": 9.9e-6,
            },
        },
        "pricing_overrides": {
            "openai/gpt-6.2-sol": {
                "input_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 2.5e-6,
                "output_cost_per_token": 1e-5,
                "source_url": "https://openai.com/api/pricing/",
                "source_date": "2026-11-30",
            },
        },
    }
    detailed = providers.get_detailed_pricing_map(data)
    entry = detailed["openai/gpt-6.2-sol"]
    assert entry.input == 2e-6
    assert entry.cache_read == 1e-7
    assert entry.cache_write == 2.5e-6
    assert entry.output == 1e-5
    assert providers.get_pricing_map(data)["openai/gpt-6.2-sol"] == (2e-6, 1e-5)


def test_lookup_pricing_handles_aliases():
    pricing = providers.get_detailed_pricing_map({
        "pricing": {
            "openai/gpt-4.1": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 8e-6,
            },
            "anthropic/claude-sonnet-4-5": {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 1.5e-5,
                "cache_read_input_token_cost": 3e-7,
                "cache_creation_input_token_cost": 3.75e-6,
            },
        },
        "pricing_overrides": {
            "openai/gpt-6.2-sol": {
                "input_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 2.5e-6,
                "output_cost_per_token": 1e-5,
                "source_url": "https://openai.com/api/pricing/",
                "source_date": "2026-11-30",
            },
        },
    })

    # Exact match
    assert providers.lookup_pricing("openai", "gpt-6.2-sol", pricing).input == 2e-6
    # -latest suffix
    assert providers.lookup_pricing("anthropic", "claude-sonnet-4-5-latest", pricing).cache_read == 3e-7
    # ISO date and compact YYYYMMDD suffixes
    assert providers.lookup_pricing("openai", "gpt-6.2-sol-2026-11-01", pricing).output == 1e-5
    assert providers.lookup_pricing("openai", "gpt-6.2-sol-20261101", pricing).output == 1e-5
    # @YYYYMMDD suffix
    assert providers.lookup_pricing("anthropic", "claude-sonnet-4-5@20261001", pricing).cache_write == 3.75e-6
    # Dot <-> dash swaps combined with date suffixes
    assert providers.lookup_pricing("anthropic", "claude-sonnet-4.5-20260101", pricing).input == 3e-6
    assert providers.lookup_pricing("openai", "gpt-4-1-2025-04-14", pricing).input == 2e-6
    # Unknown model still returns None
    assert providers.lookup_pricing("openai", "gpt-nonexistent-99", pricing) is None


def test_build_pricing_map_handles_dot_prefixed_litellm_keys():
    raw = {
        "anthropic/claude-opus-4-1": {
            "litellm_provider": "anthropic_chat",
            "mode": "chat",
            "input_cost_per_token": 1.5e-5,
            "output_cost_per_token": 7.5e-5,
            "cache_read_input_token_cost": 1.5e-6,
        },
        "gpt-5.1": {
            "litellm_provider": "openai",
            "mode": "responses",
            "input_cost_per_token": 1.25e-6,
            "output_cost_per_token": 1e-5,
        },
    }
    m = build_pricing_map(raw)
    assert "anthropic/claude-opus-4-1" in m
    assert m["anthropic/claude-opus-4-1"]["cache_read_input_token_cost"] == 1.5e-6
    assert "openai/gpt-5.1" in m


def test_providers_pr_flags_unpriced_paid_first_party_models(monkeypatch):
    sidecar = {
        "providers": {
            "openai": {
                "believed_free": [],
                "model_reasoning": {"openai/gpt-6.2-sol": "deep", "openai/gpt-unpriced-x": "standard"},
                "model_capabilities": {},
                "free_limits": {},
            },
            "anthropic": {
                "believed_free": ["anthropic/claude-free-test"],
                "model_reasoning": {
                    "anthropic/claude-opus-5-5-latest": "deep",
                    "anthropic/claude-unpriced-y": "standard",
                    "anthropic/claude-free-test": "exploratory",
                },
                "model_capabilities": {},
                "free_limits": {},
            },
        },
        "pricing_overrides": {
            "openai/gpt-6.2-sol": {
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 1e-5,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 2.5e-6,
                "source_url": "https://openai.com/api/pricing/",
                "source_date": "2026-11-30",
            },
            "anthropic/claude-opus-5-5": {
                "input_cost_per_token": 4e-6,
                "output_cost_per_token": 2e-5,
                "cache_read_input_token_cost": 2e-7,
                "cache_creation_input_token_cost": 5e-6,
                "source_url": "https://platform.claude.com/docs/en/about-claude/pricing",
                "source_date": "2026-11-30",
            },
        },
    }
    unpriced = ufm.find_unpriced_first_party_models(
        sidecar,
        observed_models={"openai": {"openai/gpt-observed-unknown"}},
    )
    assert unpriced == [
        "anthropic/claude-unpriced-y",
        "openai/gpt-observed-unknown",
        "openai/gpt-unpriced-x",
    ]

    # Verify _maybe_open_providers_pr includes the unpriced warning section in PR body.
    captured_pr = {}

    def _fake_pr(**kwargs):
        captured_pr.update(kwargs)
        return "https://github.com/test/repo/pull/1"

    monkeypatch.setattr(github_pr, "create_or_update_pr", _fake_pr)
    monkeypatch.setattr(server, "_promote_sidecar_to_providers", lambda txt, *a, **k: (txt, {"total": 0}))
    server._reset_usage()
    server.get_backend().record_usage(
        "openai/gpt-runtime-unpriced", requests=1, prompt=10, completion=5, total=15,
        cost=0.0, cost_source="unknown",
    )
    cfg = {
        "providers": {},
        "providers_pr": {"enabled": True, "token": "ghp_test", "repo": "o/r"},
    }
    server._maybe_open_providers_pr(cfg, json.dumps(sidecar))
    assert "Paid first-party models with no price" in captured_pr["body"]
    assert "openai/gpt-runtime-unpriced" in captured_pr["body"]
    assert "anthropic/claude-unpriced-y" in captured_pr["body"]
