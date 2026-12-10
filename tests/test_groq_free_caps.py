"""Groq Free plan caps in the bundled catalog.

From 2026-12-14 Groq's Free plan allows at most 10 requests per minute and
100 requests per day per model. Every Groq entry still listed as active is
pinned at or below those caps. Entries for models that are no longer listed
(retired or deprecated) are left as they were and are not checked here.
"""

from __future__ import annotations

from llmproxy import providers

ACTIVE_GROQ_FREE = (
    "groq/canopylabs/orpheus-arabic-saudi",
    "groq/canopylabs/orpheus-v1-english",
    "groq/meta-llama/llama-prompt-guard-2-22m",
    "groq/meta-llama/llama-prompt-guard-2-86m",
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "groq/openai/gpt-oss-safeguard-20b",
    "groq/qwen/qwen3.8-27b",
    "groq/whisper-large-v3",
    "groq/whisper-large-v3-turbo",
)


def _groq():
    return providers.load_data()["providers"]["groq"]


def test_active_groq_free_entries_are_within_free_plan_caps():
    limits = _groq()["free_limits"]
    for model in ACTIVE_GROQ_FREE:
        entry = limits[model]
        assert entry["requests_per_minute"] <= 10, model
        assert entry["requests_per_day"] <= 100, model


def test_active_groq_free_entries_are_believed_free():
    believed = set(_groq()["believed_free"])
    for model in ACTIVE_GROQ_FREE:
        assert model in believed, model


def test_groq_caps_leave_token_limits_unchanged():
    limits = _groq()["free_limits"]
    assert limits["groq/openai/gpt-oss-20b"]["tokens_per_minute"] == 8000
    assert limits["groq/openai/gpt-oss-20b"]["tokens_per_day"] == 200000


def test_gpt_oss_120b_is_free_and_capped():
    # Token limits (8000 per minute, 200000 per day) are Groq's published
    # Free-plan figures for the gpt-oss family as last seen; they are not
    # confirmed for 120b specifically. The request caps are the Dec 2026 notice.
    entry = _groq()["free_limits"]["groq/openai/gpt-oss-120b"]
    assert entry["requests_per_minute"] == 10
    assert entry["requests_per_day"] == 100
    assert entry["tokens_per_minute"] == 8000
    assert entry["tokens_per_day"] == 200000
