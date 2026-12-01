"""LiteLLM cost-map source — cross-provider zero-price detection.

LiteLLM publishes a public model_prices_and_context_window.json on GitHub
containing pricing for ~2,000 model/provider combos. Models with
`input_cost_per_token == 0` and `output_cost_per_token == 0` are free at
the listed provider.

Entries look like::

    "groq/llama-3.1-8b-instant": {
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "litellm_provider": "groq",
        "mode": "chat"
    },
    "openrouter/google/gemini-2.0-flash-exp:free": {
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "litellm_provider": "openrouter",
        ...
    }

We emit one Evidence per `<provider>/<model>` key where the cost is zero,
mapping LiteLLM's `litellm_provider` to our provider keys via PROVIDER_ALIASES.
No auth required; failures fall through to "no evidence".

Confidence is `medium` — LiteLLM is community-maintained and lags upstream
changes by days. It's broader than any single docs scraper, so it's a useful
complement, but not authoritative.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import requests

from llmproxy import USER_AGENT

from .base import Evidence, Source

LITELLM_COST_MAP_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
TIMEOUT = (5, 15)

# LiteLLM uses different provider keys for some providers — map to ours.
# Conservative: anything we can't map is dropped (better to miss than to
# attribute models to the wrong provider).
PROVIDER_ALIASES: dict[str, str] = {
    "groq": "groq",
    "cerebras": "cerebras",
    "openrouter": "openrouter",
    "gemini": "google",
    "google": "google",
    "google_ai_studio": "google",
    "vertex_ai-language-models": "google",
    "mistral": "mistral",
    "codestral": "mistral",
    "cohere": "cohere",
    "cohere_chat": "cohere",
    "deepseek": "deepseek",
    "xai": "xai",
    "ai21": "ai21",
    "sambanova": "sambanova",
    "huggingface": "huggingface",
    "cloudflare": "cloudflare-workers",
    "together_ai": "together",
    "together": "together",
    "fireworks_ai": "fireworks",
    "fireworks_ai-chat-models": "fireworks",
    "fireworks": "fireworks",
    "nvidia_nim": "nvidia",
    "nvidia": "nvidia",
    "ollama": "ollama-cloud",
    "moonshot": "moonshot",
}

# Paid pricing snapshot also covers first-party providers whose direct accounts
# do not offer a zero-cost tier, so usage accounting can price openai/ and
# anthropic/ calls from the bundled catalog.
PRICING_PROVIDER_ALIASES: dict[str, str] = {
    **PROVIDER_ALIASES,
    "openai": "openai",
    "text-completion-openai": "openai",
    "responses": "openai",
    "anthropic": "anthropic",
    "anthropic_chat": "anthropic",
}


class LiteLLMCostMapSource(Source):
    name = "litellm_cost_map"

    def __init__(self, url: str = LITELLM_COST_MAP_URL):
        self.url = url

    def fetch(self) -> list[Evidence]:
        resp = requests.get(self.url, timeout=TIMEOUT,
                            headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        data = resp.json()
        return list(self._parse(data))

    def _parse(self, data: dict) -> Iterable[Evidence]:
        for key, meta in data.items():
            if not isinstance(meta, dict):
                continue
            litellm_provider = meta.get("litellm_provider")
            provider_key = PROVIDER_ALIASES.get(litellm_provider or "")
            if not provider_key:
                continue
            # Skip non-chat models — we only care about LLM chat completions.
            mode = meta.get("mode")
            if mode and mode not in ("chat", "completion", "responses"):
                continue
            input_cost = _to_float(meta.get("input_cost_per_token"))
            output_cost = _to_float(meta.get("output_cost_per_token"))
            is_free = (input_cost == 0.0 and output_cost == 0.0)
            if not is_free:
                continue
            # Extract bare model id — strip "<litellm_provider>/" prefix if present.
            bare = key
            if "/" in key and key.split("/", 1)[0] == litellm_provider:
                bare = key.split("/", 1)[1]
            yield Evidence(
                provider=provider_key,
                model_id=f"{provider_key}/{bare}",
                is_free=True,
                source=self.name,
                confidence="medium",
                url=self.url,
                notes=f"litellm_key={key!r}",
            )


def _to_float(v) -> float:
    if v is None:
        return float("inf")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("inf")


# ---------------------------------------------------------------------------
# Pricing snapshot (per-token USD costs for runtime cost accounting)
# ---------------------------------------------------------------------------
# The same litellm map that flags zero-priced models also carries the actual
# per-token prices for paid ones. We snapshot those into providers.json so the
# proxy can price tokens offline (server.py / usage.py compute_cost), preferring
# a provider-reported usage.cost when present and falling back to this map.


def _finite_nonneg_float(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        val = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


_TIER_KEY_RE = re.compile(
    r"^(?:input_cost_per_token|output_cost_per_token|cache_read_input_token_cost"
    r"|cache_creation_input_token_cost(?:_above_1hr)?)_above_\d+k_tokens$"
)


def build_pricing_map(data: dict) -> dict[str, dict]:
    """Build ``provider/model`` -> per-token pricing dict (including cache rates).

    Keys are lowercased and mapped to llmproxy provider keys via
    PRICING_PROVIDER_ALIASES (which includes first-party ``openai`` and
    ``anthropic`` in addition to free-tier providers). Only chat-style models
    with at least one non-zero price are included (zero cost is already
    captured by believed_free, and omitting it keeps the snapshot compact).
    """
    out: dict[str, dict] = {}
    for key, meta in data.items():
        if not isinstance(meta, dict):
            continue
        litellm_provider = meta.get("litellm_provider")
        provider_key = PRICING_PROVIDER_ALIASES.get(litellm_provider or "")
        if not provider_key:
            continue
        mode = meta.get("mode")
        if mode and mode not in ("chat", "completion", "responses"):
            continue
        input_cost = meta.get("input_cost_per_token")
        output_cost = meta.get("output_cost_per_token")
        in_f = _to_float(input_cost)
        out_f = _to_float(output_cost)
        if in_f == float("inf") and out_f == float("inf"):
            continue
        in_val = 0.0 if in_f == float("inf") else in_f
        out_val = 0.0 if out_f == float("inf") else out_f
        if in_val == 0.0 and out_val == 0.0:
            continue
        bare = key
        if "/" in key and key.split("/", 1)[0] in (litellm_provider, provider_key):
            bare = key.split("/", 1)[1]
        entry: dict[str, float] = {
            "input_cost_per_token": in_val,
            "output_cost_per_token": out_val,
        }
        cache_read = _finite_nonneg_float(meta.get("cache_read_input_token_cost"))
        if cache_read is not None:
            entry["cache_read_input_token_cost"] = cache_read
        cache_write = _finite_nonneg_float(meta.get("cache_creation_input_token_cost"))
        if cache_write is not None:
            entry["cache_creation_input_token_cost"] = cache_write
        # Higher tiers, kept so usage.compute_cost never prices them at the
        # cheaper base rate: 1-hour cache writes and long-context rates
        # (``<rate>_above_<N>k_tokens``, litellm's own naming).
        for extra_key, extra_val in meta.items():
            if extra_key == "cache_creation_input_token_cost_above_1hr" or _TIER_KEY_RE.match(
                str(extra_key)
            ):
                rate = _finite_nonneg_float(extra_val)
                if rate is not None:
                    entry[extra_key] = rate
        out[f"{provider_key}/{bare}".lower()] = entry
    return out


def fetch_pricing_map(url: str = LITELLM_COST_MAP_URL) -> dict[str, dict]:
    """Download the litellm cost map and return the pricing snapshot."""
    resp = requests.get(url, timeout=TIMEOUT,
                        headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return build_pricing_map(resp.json())
