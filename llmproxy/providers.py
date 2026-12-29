"""providers.py — Loader for the providers.json sidecar.

providers.json is the single source of truth for every supported provider:
  * Provider templates (display name, base_url, key/account/gateway requirements)
  * Per-provider believed_free lists
  * Per-provider model_reasoning (exploratory / standard / deep) tags
  * Per-provider free_limits (rpm / rpd / tpm / tpd)

Providers are listed regardless of whether they offer a free tier; the
believed_free / model_reasoning / free_limits fields simply carry the
free-tier metadata for those that do.

Both setup_wizard.py and config.example.json derive from this file. The
scraper at scripts/update_free_models.py keeps the free-tier fields current.
"""

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_PATH = Path(__file__).parent / "providers.json"

# Fields that belong to the provider-template (wizard menu) view.
_TEMPLATE_FIELDS = frozenset({
    "display",
    "base_url",
    "key_required",
    "key_hint",
    "account_id_required",
    "account_id_label",
    "account_id_hint",
    "gateway_id_required",
    "gateway_id_label",
    "gateway_id_hint",
    # Optional model-discovery overrides for providers whose /models endpoint
    # is non-standard (different path, different id field, or mixed tasks).
    "models_url",
    "models_id_field",
    "models_keep_task",
    # Upstream dialect for non-OpenAI-compatible providers (anthropic/gemini).
    "protocol",
    # Protocols a provider can be reached over, offered as a choice when it is
    # added (OpenAI: chat/completions or the Responses API, same key). The
    # first entry is the default; it never lands on the config entry itself,
    # only the protocol picked from it does.
    "protocol_choices",
    # Provider-wide free quota. It is a template field rather than free-tier
    # metadata because it has to reach the config entry to do anything: the
    # loadbalanced virtual reads it off the provider block, not off this file.
    "free_allowance",
    # The curated model list for providers that cannot be discovered (no
    # catalog endpoint) or that publish ids which cannot serve completions.
    # Same reason as free_allowance: it is only worth anything once it lands
    # on the config entry as model_filter.
    "example_model_filter",
    # False keeps the provider out of every virtual model until the operator
    # turns it on (a paid reseller that must be chosen, never defaulted to).
    "expose_to_virtual_models",
    # Ask for the base URL in the wizard, offering base_url as the default, for
    # servers whose address varies by install (Docker Model Runner).
    "url_prompt",
})

# Fields that belong to the free-tier metadata view.
_FREE_INFO_FIELDS = ("believed_free", "model_reasoning", "model_capabilities", "free_limits")

# The reasoning tiers, ordered weakest to strongest. This tuple is the single
# source of truth: routing rank is its index (server._quality_key), and the
# virtual-endpoint name sets are comprehensions over it, so order is load
# bearing and a new tier belongs at the end. server.py and setup_wizard.py
# import it rather than restating it; tests/test_reasoning_levels.py asserts
# that every consumer agrees.
#
# flagship is an OVERLAY on top of the other three rather than a fourth
# exclusive level: a flagship model keeps its own deep/standard tag in
# model_reasoning and additionally appears in the flagship membership set, so
# promoting a model does not empty it out of llmproxy/deep.
REASONING_LEVELS: tuple[str, ...] = ("exploratory", "standard", "deep", "flagship")

# The tier membership is computed, not hand-tagged, so it is not offered in the
# wizard's manual level picker and never inferred from a model name.
OVERLAY_REASONING_LEVELS: frozenset[str] = frozenset({"flagship"})

# Levels a user may set by hand on a model (admin API, wizard, config).
VALID_REASONING_LEVELS = frozenset(REASONING_LEVELS) - OVERLAY_REASONING_LEVELS
FREE_LIMIT_KEYS = ("requests_per_minute", "requests_per_day",
                   "tokens_per_minute", "tokens_per_day")
# Per-token USD prices recorded in the top-level providers.json "pricing" block.
PRICING_KEYS = ("input_cost_per_token", "output_cost_per_token")
OPTIONAL_PRICING_KEYS = (
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
    # 1-hour prompt-cache writes (Anthropic bills them at 2x input; litellm's name).
    "cache_creation_input_token_cost_above_1hr",
)

# Long-context tiers use litellm's naming, ``<rate key>_above_<N>k_tokens``: a
# request whose prompt (cached and uncached input together) is over N thousand
# tokens pays that tier's rates for the whole request. Examples:
# ``input_cost_per_token_above_272k_tokens`` (OpenAI gpt-6.x) and
# ``input_cost_per_token_above_100k_tokens`` (Claude Haiku 5.5).
_TIER_RATE_KEYS = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
    "cache_creation_input_token_cost_above_1hr",
)
_TIER_KEY_RE = re.compile(
    r"^(?P<rate>" + "|".join(sorted(_TIER_RATE_KEYS, key=len, reverse=True))
    + r")_above_(?P<n>\d+)k_tokens$"
)


class PricingTier(NamedTuple):
    """Rates that apply when a request's prompt is over ``threshold`` tokens.

    A rate left as None falls back to the tier's own input rate (never to the
    cheaper base rate), so a partly-specified tier over-estimates rather than
    under-counts.
    """

    threshold: int
    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_write: float | None = None
    cache_write_1h: float | None = None


class PricingEntry(NamedTuple):
    """Per-token USD pricing record supporting prompt cache read/write rates."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    cache_write_1h: float | None = None
    tiers: tuple = ()


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_data(path: Path | None = None) -> dict:
    """Load and return the raw providers.json contents."""
    p = Path(path) if path else DATA_PATH
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _cached_data() -> dict:
    return load_data()


def direct_catalog(base_url: str) -> str | None:
    """Identify restricted public catalogs even under a custom provider name."""
    for key in ("droprouter", "trustedrouter", "martllm"):
        if base_url == _cached_data()["providers"][key]["base_url"]:
            return key
    return None


def direct_catalog_allows(catalog: str, model: dict) -> bool:
    """Require affirmative capability metadata, never a synthesized or bare ID."""
    uid = model.get("id")
    if not isinstance(uid, str) or not uid:
        return False
    supported = model.get("supported_endpoints")
    if isinstance(supported, list) and "/v1/chat/completions" not in supported:
        return False
    if catalog == "droprouter":
        caps = model.get("capabilities")
        endpoints = caps.get("endpoints") if isinstance(caps, dict) else None
        chat = endpoints.get("/v1/chat/completions") if isinstance(endpoints, dict) else None
        return (model.get("type") == "chat" and model.get("status") == "live"
                and isinstance(chat, dict) and chat.get("tools") is True)
    params = model.get("supported_parameters")
    if not isinstance(params, list) or "tools" not in params:
        return False
    if catalog == "trustedrouter":
        meta = model.get("trustedrouter")
        return (isinstance(meta, dict) and meta.get("supports_chat") is True
                and not uid.startswith("trustedrouter/"))
    return (catalog == "martllm" and model.get("available") is True
            and model.get("supports_tools") is True
            and uid in _cached_data()["providers"][catalog]["example_model_filter"])


def get_provider_templates(data: dict | None = None) -> list[dict]:
    """Return the provider templates in display order.

    Shape matches the legacy PROVIDER_TEMPLATES list-of-dicts: each entry has
    a 'key' field plus whichever template fields are present for that provider.
    """
    d = data if data is not None else _cached_data()
    order = d.get("provider_order") or list(d["providers"].keys())
    out: list[dict] = []
    for key in order:
        prov = d["providers"].get(key)
        if prov is None:
            continue
        tmpl = {"key": key}
        for field, val in prov.items():
            if field in _TEMPLATE_FIELDS:
                tmpl[field] = val
        out.append(tmpl)
    return out


def get_provider_free_info(data: dict | None = None) -> dict[str, dict]:
    """Return the per-provider free-tier metadata.

    Shape matches the legacy PROVIDER_FREE_INFO dict: provider_key →
    {believed_free, cost_observed_free_tier, model_reasoning,
     model_capabilities, free_limits}.

    ``cost_observed_free_tier`` is the negative counterpart to
    ``believed_free``: a provider that was seen BILLING for something the
    catalog calls free. It is a per-provider list of qualified ids, exactly
    like ``believed_free``, and most provider blocks omit it.
    """
    d = data if data is not None else _cached_data()
    return {
        key: {
            "believed_free": list(prov.get("believed_free", [])),
            "cost_observed_free_tier": list(prov.get("cost_observed_free_tier", [])),
            "model_reasoning": dict(prov.get("model_reasoning", {})),
            "model_capabilities": {k: list(v) for k, v in prov.get("model_capabilities", {}).items()},
            "free_limits": {k: dict(v) for k, v in prov.get("free_limits", {}).items()},
        }
        for key, prov in d["providers"].items()
    }


def _parse_pricing_entry(val: object) -> PricingEntry | None:
    if not isinstance(val, dict):
        return None
    try:
        in_raw = val.get("input_cost_per_token", 0)
        out_raw = val.get("output_cost_per_token", 0)
        if isinstance(in_raw, bool) or isinstance(out_raw, bool):
            return None
        in_cost = float(in_raw or 0)
        out_cost = float(out_raw or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(in_cost) and math.isfinite(out_cost)) or in_cost < 0 or out_cost < 0:
        return None

    def _opt(key: str) -> float | None:
        raw = val.get(key)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            f = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(f) or f < 0:
            return None
        return f

    tier_rates: dict[int, dict[str, float]] = {}
    for key in val:
        m = _TIER_KEY_RE.match(str(key))
        if not m:
            continue
        rate = _opt(key)
        if rate is None:
            continue
        tier_rates.setdefault(int(m.group("n")) * 1000, {})[m.group("rate")] = rate
    tiers = tuple(
        PricingTier(
            threshold=threshold,
            input=rates.get("input_cost_per_token"),
            output=rates.get("output_cost_per_token"),
            cache_read=rates.get("cache_read_input_token_cost"),
            cache_write=rates.get("cache_creation_input_token_cost"),
            cache_write_1h=rates.get("cache_creation_input_token_cost_above_1hr"),
        )
        for threshold, rates in sorted(tier_rates.items())
    )

    return PricingEntry(
        input=in_cost,
        output=out_cost,
        cache_read=_opt("cache_read_input_token_cost"),
        cache_write=_opt("cache_creation_input_token_cost"),
        cache_write_1h=_opt("cache_creation_input_token_cost_above_1hr"),
        tiers=tiers,
    )


def get_detailed_pricing_map(data: dict | None = None) -> dict[str, PricingEntry]:
    """Return ``provider/model`` (lowercased) -> PricingEntry (input, output, cache rates).

    Combines top-level ``pricing`` (catalog baseline) with ``pricing_overrides``
    (hand-maintained newer models and authoritative overrides). Entries in
    ``pricing_overrides`` always take precedence over ``pricing``.
    """
    d = data if data is not None else _cached_data()
    out: dict[str, PricingEntry] = {}
    for block_name in ("pricing", "pricing_overrides"):
        raw = d.get(block_name)
        if not isinstance(raw, dict):
            continue
        for key, val in raw.items():
            if not isinstance(key, str):
                continue
            entry = _parse_pricing_entry(val)
            if entry is None:
                continue
            out[key.lower()] = entry
    return out


def get_pricing_map(data: dict | None = None) -> dict[str, tuple[float, float]]:
    """Return merged ``pricing`` + ``pricing_overrides`` as model_key -> (input, output).

    Preserves the legacy 2-tuple signature for loadbalanced ranking and older
    callers; overrides in ``pricing_overrides`` win over ``pricing``.
    """
    return {k: (v.input, v.output) for k, v in get_detailed_pricing_map(data).items()}


_PRICING_DATE_SUFFIX_RE = re.compile(r"(?:-\d{4}-\d{2}-\d{2}|[-@]\d{8})$")
_DIGIT_DOT_RE = re.compile(r"(\d)\.(\d)")
_DIGIT_DASH_RE = re.compile(r"(\d)-(\d)")


def _model_alias_candidates(model: str) -> list[str]:
    """Generate normalized alias forms for provider pricing lookup.

    Handles ``-latest`` tags, YYYYMMDD / YYYY-MM-DD date pins, and dot vs dash
    version separators (e.g. ``claude-sonnet-4-5`` <-> ``claude-sonnet-4.5``).
    """
    base = model.strip().lower()
    if not base:
        return []
    seeds: list[str] = [base]
    for _ in range(2):
        cur = seeds[-1]
        if cur.endswith("-latest"):
            stripped = cur[:-len("-latest")]
            if stripped and stripped not in seeds:
                seeds.append(stripped)
            cur = stripped
        no_date = _PRICING_DATE_SUFFIX_RE.sub("", cur)
        if no_date and no_date not in seeds:
            seeds.append(no_date)
    out: list[str] = []
    seen: set[str] = set()
    for s in seeds:
        for variant in (
            s,
            _DIGIT_DOT_RE.sub(r"\1-\2", s),
            _DIGIT_DASH_RE.sub(r"\1.\2", s),
        ):
            if variant and variant not in seen:
                seen.add(variant)
                out.append(variant)
    return out


def _coerce_pricing_value(val: object) -> PricingEntry | None:
    if isinstance(val, PricingEntry):
        return val
    if isinstance(val, tuple) and len(val) >= 2:
        try:
            in_c = float(val[0])
            out_c = float(val[1])
        except (TypeError, ValueError):
            return None
        if len(val) >= 4:
            return PricingEntry(in_c, out_c, val[2], val[3])
        return PricingEntry(in_c, out_c)
    if isinstance(val, dict):
        return _parse_pricing_entry(val)
    return None


# Providers whose ``<provider>/<model>`` pricing keys are first-party list prices.
FIRST_PARTY_PRICING_PROVIDERS = frozenset({"openai", "anthropic"})


def lookup_pricing(provider: str, model: str, pricing: dict | None) -> PricingEntry | None:
    """Resolve pricing for *(provider, model)* with alias fallback.

    Searches provider-scoped keys (``provider/alias``) first, then bare
    model-only keys (``alias``), normalizing ``-latest``, dated suffixes, and
    dot/dash version separators. Returns None when no entry matches.

    The bare-key fallback never lands on another provider's first-party key: a
    reseller route whose model id is ``openai/gpt-6.2-sol`` must not be priced as
    if it were OpenAI's own API (the reseller's price and markup are unknown, so
    it is reported as unpriced and charged conservatively instead).
    """
    if not pricing or not model:
        return None
    prov = (provider or "").strip().lower()
    aliases = _model_alias_candidates(model)
    if prov:
        for alias in aliases:
            val = pricing.get(f"{prov}/{alias}")
            if val is not None:
                entry = _coerce_pricing_value(val)
                if entry is not None:
                    return entry
    for alias in aliases:
        head, sep, _rest = alias.partition("/")
        if sep and head in FIRST_PARTY_PRICING_PROVIDERS and head != prov:
            continue
        val = pricing.get(alias)
        if val is not None:
            entry = _coerce_pricing_value(val)
            if entry is not None:
                return entry
    return None


# ---------------------------------------------------------------------------
# Reasoning-level inference (moved from setup_wizard for reuse)
# ---------------------------------------------------------------------------

_DEEP_KEYWORDS = (
    "qwq", "deepseek-r1", "deepseek-r2", "magistral",
    ":r1", "-r1", "o1-", "o3-", "reasoning",
)

_STANDARD_KEYWORDS = ("large", "medium", "mixtral", "70", "72", "32")


# Namespaces a local runner uses for models it serves itself, as opposed to the
# vendor-prefixed passthroughs a gateway such as OpenWebUI lists
# (openai/gpt-4o). Docker Model Runner names every model this way
# (ai/llama3.2, hf.co/bartowski/..., docker.io/ai/...).
_LOCAL_MODEL_NAMESPACES = ("ai/", "hf.co/", "docker.io/")


def is_local_native_model_id(model_id: str) -> bool:
    """True when a model listed by a local provider is served by that provider.

    Unprefixed ids (Ollama's llama3) always are; a '/' id is only when it
    carries one of the runner namespaces above, since otherwise it is an
    externally namespaced passthrough that is cloud-backed.
    """
    if not model_id:
        return False
    return "/" not in model_id or model_id.lower().startswith(_LOCAL_MODEL_NAMESPACES)


def infer_reasoning_level(model_id: str) -> str:
    """Infer exploratory / standard / deep from a model name.

    Used when a local provider (Ollama, OpenWebUI) reports a model that lacks
    an explicit reasoning tag, and by the scraper when adding newly-discovered
    models to model_reasoning.
    """
    s = model_id.lower()

    if any(p in s for p in _DEEP_KEYWORDS):
        return "deep"

    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", s)
    if m:
        params = float(m.group(1))
        if params >= 100:
            return "deep"
        if params >= 15:
            return "standard"
        return "exploratory"

    if any(p in s for p in _STANDARD_KEYWORDS):
        return "standard"

    return "exploratory"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

# How strongly a learned routing fact is believed, weakest to strongest. The
# sidecar carries one of these beside each fact as ``<fact>_source``, because it
# holds machine-learned and hand-set values together and a refresh must be able
# to tell them apart. Without it the inference pass would overwrite the very
# corrections a user made to fix what inference got wrong.
#
#   inferred  derived from this model's own name
#   family    unanimous across the models sharing its family
#   observed  a provider listing or the OpenRouter catalog said so
#   curated   set by hand, in the admin UI or migrated from a config.json
#
# Order is load bearing: ``fact_rank`` is the index, and a refresh may replace a
# fact of equal or weaker rank and never a stronger one.
FACT_SOURCES: tuple[str, ...] = ("inferred", "family", "observed", "curated")

# What a fact with no recorded provenance counts as. Sidecars written before
# provenance existed carry none, and treating those as the weakest grade would
# let the first refresh overwrite hand-migrated data — exactly the loss this
# field exists to prevent. They are therefore read as "observed".
DEFAULT_FACT_SOURCE = "observed"


def fact_rank(source: str | None) -> int:
    """Rank a provenance grade. Unknown or missing reads as DEFAULT_FACT_SOURCE."""
    if not isinstance(source, str) or source not in FACT_SOURCES:
        source = DEFAULT_FACT_SOURCE
    return FACT_SOURCES.index(source)


# ---------------------------------------------------------------------------
# Family derivation
# ---------------------------------------------------------------------------

# Tokens that mark a size or a tuning rather than a generation, so they end the
# family rather than extending it.
_FAMILY_VERSION_RE = re.compile(r"^[a-z]\d+$")     # "m2", "r1" — a lettered series
_FAMILY_SPLIT_RE = re.compile(r"[-_.]+")

# At most this many leading alphabetic tokens form the base ("gpt"+"oss",
# "command"+"a"), and at most this many numeric tokens form the generation
# ("5"+"3" for glm-5.3). Both caps stop a long descriptive id from collapsing
# into a family of one.
_FAMILY_MAX_BASE_TOKENS = 2
_FAMILY_MAX_VERSION_TOKENS = 2

# Shortest family key allowed to match as a SUBSTRING of another model's key.
# Three, because the shortest families that carry real weight on a live
# deployment are "glm" and "gpt", and excluding them would discard most of what
# substring matching is for. Two would admit fragments that collide by accident.
# An exact family match is never subject to this floor; only the fallback is.
FAMILY_MIN_SUBSTRING_LENGTH = 3


def family_key(model_id: str, *, generation: bool = True) -> str | None:
    """Group a model with its siblings: ``z-ai/glm-5.3-flash`` -> ``glm5``/``glm``.

    Two granularities. With *generation* the key carries the major version, so
    ``llama-2-7b`` and ``llama-4-scout`` land in different families and cannot
    lend each other capabilities they do not share. Without it they share
    ``llama``, which is coarser but covers models whose generation is too sparse
    to say anything on its own.

    Derived from the RAW id, never from ``normalize_model_id``'s output. That
    function strips separators, so ``llama-2-7b`` becomes ``llama27b`` and any
    version read afterwards is a number that was never a version: the family
    would come out ``llama27``. Same hazard as ``infer_reasoning_level``.

    Returns None when the id yields nothing usable to group on.
    """
    if not isinstance(model_id, str):
        return None
    s = model_id.lower().strip().split("/")[-1]
    s = s.split(":", 1)[0]
    tokens = [t for t in _FAMILY_SPLIT_RE.split(s) if t]
    if not tokens:
        return None

    # The first token may already embed its generation ("qwen3"), so peel it.
    head = tokens[0]
    m = re.match(r"^([a-z]+)(\d*)$", head)
    if not m or len(m.group(1)) < 2:
        return None
    base, version = m.group(1), m.group(2)

    base_tokens = 1
    version_tokens = 1 if version else 0
    for tok in tokens[1:]:
        if not version and tok.isalpha() and base_tokens < _FAMILY_MAX_BASE_TOKENS:
            base += tok                       # "gpt"+"oss", "command"+"a"
            base_tokens += 1
            continue
        if tok.isdigit() and version_tokens < _FAMILY_MAX_VERSION_TOKENS:
            version += tok                    # "5"+"3" for glm-5.3
            version_tokens += 1
            continue
        if not version and _FAMILY_VERSION_RE.match(tok):
            version += tok                    # "m2" for minimax-m2.7
            version_tokens += 1
            continue
        break

    if not generation:
        return base or None
    return (base + version) or None


# ---------------------------------------------------------------------------
# Capability derivation
# ---------------------------------------------------------------------------

def capabilities_from_listing(model: dict) -> set[str]:
    """Derive llmproxy capability tags from one provider's model listing entry.

    Reads the two fields OpenAI-compatible gateways actually publish:
    ``supported_parameters`` (tools / reasoning / structured output) and
    ``architecture.input_modalities`` (image -> vision). Both are optional, and
    a bare OpenAI-shaped object carries neither.

    Returns an EMPTY set for an entry that says nothing, which callers must
    treat as "unknown" rather than "incapable" — guessing from the model's name
    would manufacture facts, and the three-valued capability lookup in the
    router depends on absence being distinguishable from denial.

    One implementation shared by the scraper, the route-cache rebuild and the
    routing-metadata refresh, so the three cannot drift apart.
    """
    if not isinstance(model, dict):
        return set()
    supported = model.get("supported_parameters")
    if not isinstance(supported, list):
        supported = []
    arch = model.get("architecture")
    modalities = (arch or {}).get("input_modalities") if isinstance(arch, dict) else None
    if not isinstance(modalities, list):
        modalities = []

    caps: set[str] = set()
    if "tools" in supported:
        caps.add("tools")
    if "reasoning" in supported:
        caps.add("reasoning")
    if "structured_outputs" in supported or "response_format" in supported:
        caps.add("json")
    if "image" in modalities:
        caps.add("vision")
    return caps
