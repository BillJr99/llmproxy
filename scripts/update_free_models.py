#!/usr/bin/env python3
"""update_free_models.py — Scrape provider sources, diff against the sidecar,
and write add/remove updates back into llmproxy/providers.json.

Usage
-----
  python scripts/update_free_models.py --dry-run
  python scripts/update_free_models.py --provider google
  python scripts/update_free_models.py --source openrouter,docs
  python scripts/update_free_models.py --regen-config-only
  python scripts/update_free_models.py --config ~/.config/llmproxy/config.json
  python scripts/update_free_models.py --cost-probe --cost-probe-concurrency 2
  python scripts/update_free_models.py --endpoint-probe

Behavior
--------
* All sources run independently. A source that fails (network error, parse
  error, rate-limit) emits no evidence — it never causes a removal.
* Aggregation: a model is added to believed_free if any high-confidence
  source says is_free=True and no high-confidence source contradicts. A
  model is removed if any high-confidence source says is_free=False, or if
  a successful /v1/models fetch for that provider is missing it AND the
  provider's API key was present (so the fetch is trusted).
* model_reasoning is preserved across runs; new models get reasoning
  inferred via llmproxy.providers.infer_reasoning_level.
* free_limits are merged: scraped limits override stored ones; existing
  limits are kept when no source reports new ones.

Manual review is expected — run with --dry-run first.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import traceback
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

# Allow `python scripts/update_free_models.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from llmproxy.config import (  # noqa: E402
    FLAGSHIP_TIER_DEFAULTS,
    load_cost_probe_state,
    save_cost_probe_state,
    save_update_state,
)
from llmproxy.config import (  # noqa: E402
    load_config as load_user_config,
)
from llmproxy.providers import (  # noqa: E402
    DATA_PATH,
    FREE_LIMIT_KEYS,
    infer_reasoning_level,
    load_data,
)
from scripts.sources import ALL_SOURCES, OPT_IN_SOURCES, Evidence  # noqa: E402
from scripts.sources.cost_probe import CostProbeSource  # noqa: E402
from scripts.sources.endpoint_probe import EndpointProbeSource  # noqa: E402
from scripts.sources.litellm_cost_map import fetch_pricing_map  # noqa: E402

CONFIG_EXAMPLE_PATH = REPO_ROOT / "config.example.json"

# Per-token rates transcribed from a provider's own published pricing, for
# models no live source and no LiteLLM entry covers. The pricing block is
# rebuilt on every run from the baseline plus live-source overrides, so a rate
# hand-added to providers.json would be dropped by the next scrape; pinning it
# here is what makes it survive. Without a rate the loadbalanced virtual cannot
# rank the model in its paid tier at all.
#
# Keep this small and sourced. Each entry needs a provider-qualified lowercase
# key and the two non-negative per-token costs test_pricing_block_shape checks.
# Drop an entry once a live source starts carrying the model.
_PINNED_PRICING: dict[str, dict[str, float]] = {
    # docs.typesafe.ai/models: Jev 1.13 is $0.042/Mtok, charged per input token
    # only ("Output tokens are free"). jev-latest and jev-preview are aliases of
    # jev-1.13.0 today; re-check this when TypeSafe ships a new release.
    "typesafe/jev-1.13.0": {
        "input_cost_per_token": 4.2e-08,
        "output_cost_per_token": 0.0,
    },
    "typesafe/jev-latest": {
        "input_cost_per_token": 4.2e-08,
        "output_cost_per_token": 0.0,
    },
    "typesafe/jev-preview": {
        "input_cost_per_token": 4.2e-08,
        "output_cost_per_token": 0.0,
    },
}

# Placeholder API keys used when regenerating config.example.json. Keeping
# the pattern matches the existing example so a `diff` post-refactor is
# byte-clean.
_PLACEHOLDER_KEYS: dict[str, str] = {
    "openai": "sk-...",
    "google": "AIza...",
    "groq": "gsk_...",
    "cerebras": "csk-...",
    "huggingface": "hf_...",
    "nvidia": "nvapi-...",
    "xai": "xai-...",
    "vercel": "vercel-...",
    "openrouter": "sk-or-...",
    "ollama": "ollama",
    "docker-model-runner": "",
    "magnitude": "",
    "deepseek": "sk-...",
    "opencode-console": "opencode-...",
    "together": "tgp_...",
    "fireworks": "fw_...",
    "xkiro": "sk-xt-...",
    "teamorouter": "sk-teamo-...",
    "tokenharbor": "thk_live_...",
    "tokenrouter": "sk-...",
    "atria-asi": "atr_...",
    "modelscope": "ms-...",
    "agnes-ai": "sk-...",
}


# ---------------------------------------------------------------------------
# ANSI helpers (small subset; avoids importing from setup_wizard for layering)
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_BOLD = "\033[1m"
_DIM = "\033[2m"


def _ok(s: str) -> str: return f"{_GREEN}{s}{_RESET}"
def _err(s: str) -> str: return f"{_RED}{s}{_RESET}"
def _warn(s: str) -> str: return f"{_YELLOW}{s}{_RESET}"
def _h(s: str) -> str: return f"{_BOLD}{_CYAN}{s}{_RESET}"
def _dim(s: str) -> str: return f"{_DIM}{s}{_RESET}"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

# Config key holding qualified ids the proxy observed reporting a cost at runtime
# (see server._persist_cost_observed). Treated as a hard "not free" signal here.
COST_OBSERVED_KEY = "cost_observed_free_tier"


def cost_observed_denylist(cfg: dict | None, config_path: str | None = None) -> set[str]:
    """Lowercased qualified ids the sweep must never put back in believed_free.

    A model that billed a real request while marked free is the one fact the
    sweep cannot rediscover, so it has to be carried forward or every run
    re-adds it.

    Read from the SIDECAR as well as the config. These ids used to live in
    config.json, and reading only there silently emptied the denylist the
    moment the startup migration drained that key — every sweep would then
    happily re-add a model llmproxy had already watched charge money.
    """
    out: set[str] = set()
    if isinstance(cfg, dict):
        raw = cfg.get(COST_OBSERVED_KEY)
        if isinstance(raw, list):
            out |= {x.lower() for x in raw if isinstance(x, str)}
    try:
        from llmproxy.config import load_routing_metadata  # type: ignore

        state = load_routing_metadata(config_path)
        # by_provider stores bare ids, so they take the provider that saw them.
        for provider, info in (state.get("by_provider") or {}).items():
            if not isinstance(info, dict):
                continue
            for mid in info.get(COST_OBSERVED_KEY) or []:
                if isinstance(mid, str):
                    out.add(f"{provider}/{mid}".lower())
        # curated keeps whatever spelling the user used.
        curated = state.get("curated")
        if isinstance(curated, dict):
            for mid in curated.get(COST_OBSERVED_KEY) or []:
                if isinstance(mid, str):
                    out.add(mid.lower())
    except Exception as e:  # noqa: BLE001 — a missing sidecar is not an error
        print(f"[update_free_models:cost_observed_denylist] {e}")
        traceback.print_exc()
    return out


# Absence-based removal is only trusted when the enumerating fetch looks
# plausible. A truncated or degraded catalog response would otherwise wipe a
# provider's whole believed_free list in one sweep, so we require the response
# to be either substantial in its own right or still to cover most of what we
# currently believe is free for that provider.
CATALOG_MIN_MODELS = 50
CATALOG_MIN_RETAINED_FRACTION = 0.5


def catalog_source_names() -> set[str]:
    """Names of registered sources whose absence-of-evidence is meaningful.

    A source qualifies when its class sets ``enumerates_catalog`` (see
    scripts.sources.base.Source). Registry entries that are factories rather
    than classes simply do not carry the attribute and are excluded.
    """
    return {
        name for name, cls in ALL_SOURCES.items()
        if getattr(cls, "enumerates_catalog", False)
    }


def _absence_is_trustworthy(
    provider_key: str,
    current_free: list[str],
    seen: set[str],
    catalog_succeeded: set[str],
) -> bool:
    """Whether a model's absence from the catalog fetch justifies removing it.

    Absence is only meaningful when a catalog-enumerating source ran cleanly for
    this provider AND its response looks whole. A response is taken as whole
    when it either lists a substantial number of models outright, or still
    accounts for most of what we currently believe is free. Anything smaller is
    treated as a degraded fetch and suppresses absence-based removal, so one bad
    response cannot empty believed_free.
    """
    if provider_key not in catalog_succeeded:
        return False
    if not current_free:
        return True  # nothing to remove; the answer is moot
    if len(seen) >= CATALOG_MIN_MODELS:
        return True
    retained = sum(1 for model_id in current_free if model_id in seen)
    if retained >= len(current_free) * CATALOG_MIN_RETAINED_FRACTION:
        return True
    print(_warn(
        f"  ⚠  {provider_key}: catalog fetch returned {len(seen)} model(s) and covers "
        f"only {retained}/{len(current_free)} of believed_free — treating it as a "
        f"partial response and skipping absence-based removal."
    ))
    return False


def aggregate(
    evidence: Iterable[Evidence],
    current_sidecar: dict,
    catalog_succeeded: set[str],
    denylist: set[str] | None = None,
) -> dict:
    """Compute proposed sidecar updates from a flat list of Evidence records.

    Returns a dict per provider:
      {provider_key: {"add": [...], "remove": [...], "limits": {model: dict}}}

    Parameters
    ----------
    evidence
        All evidence records from all sources.
    current_sidecar
        The current providers.json contents.
    catalog_succeeded
        Set of provider_keys for which a catalog-enumerating source ran cleanly
        (see catalog_source_names). Only these providers can produce
        absence-based removals, otherwise a blocked host would cause silent
        deletions.
    """
    # provider_key -> model_id -> list[Evidence]
    by_model: dict[str, dict[str, list[Evidence]]] = defaultdict(lambda: defaultdict(list))
    # provider_key -> set[model_id] observed by any catalog-enumerating source
    catalog_seen: dict[str, set[str]] = defaultdict(set)
    catalog_sources = catalog_source_names()

    for ev in evidence:
        by_model[ev.provider][ev.model_id].append(ev)
        if ev.source in catalog_sources:
            catalog_seen[ev.provider].add(ev.model_id)

    out: dict[str, dict] = {}
    providers = current_sidecar["providers"]
    deny = denylist or set()

    for provider_key, prov_cfg in providers.items():
        current_free: list[str] = list(prov_cfg.get("believed_free", []))
        adds: list[str] = []
        removes: list[str] = []
        limits: dict[str, dict] = {}
        capabilities: dict[str, list[str]] = {}
        pricing: dict[str, dict] = {}

        # Adds — high-confidence positive, no high-confidence negative.
        candidates = set(by_model[provider_key].keys())
        for model_id in candidates:
            evs = by_model[provider_key][model_id]
            high_pos = any(e.confidence == "high" and e.is_free is True for e in evs)
            high_neg = any(e.confidence == "high" and e.is_free is False for e in evs)
            # A cost was observed for this model at runtime — never (re)add it,
            # regardless of what the scrape sources claim.
            if model_id.lower() in deny:
                high_pos = False
            if high_pos and not high_neg and model_id not in current_free:
                adds.append(model_id)
            # Merge limits — prefer the highest-confidence non-empty record.
            for e in sorted(evs, key=lambda x: 0 if x.confidence == "high" else 1):
                if e.limits:
                    limits[model_id] = _normalize_limits(e.limits)
                    break
            # Merge capabilities — prefer the highest-confidence record that has
            # an opinion (capabilities is not None).
            for e in sorted(evs, key=lambda x: 0 if x.confidence == "high" else 1):
                if e.capabilities is not None:
                    # Sorted so the stored list does not depend on the order a
                    # particular source happens to emit its tags in; capability
                    # tags are a set, and a stable order keeps re-scrapes from
                    # reporting a change when nothing actually changed.
                    capabilities[model_id] = sorted(e.capabilities)
                    break
            # Merge pricing — prefer the highest-confidence record with a pricing
            # opinion. These per-source paid prices override the broad litellm
            # baseline; the two are combined in _merge_pricing. A model that is
            # (or is becoming) believed-free is excluded — free cost belongs in
            # believed_free, not the paid pricing block.
            if model_id not in current_free and model_id not in adds:
                for e in sorted(evs, key=lambda x: 0 if x.confidence == "high" else 1):
                    norm = _normalize_pricing(e.pricing)
                    if norm is not None:
                        pricing[model_id] = norm
                        break

        # Removes — high-confidence negative OR absent from a successful
        # catalog fetch (only where a catalog source ran cleanly and its
        # response looks plausible).
        trust_absence = _absence_is_trustworthy(
            provider_key, current_free, catalog_seen[provider_key], catalog_succeeded,
        )
        # Models the provider no longer lists at all. Distinct from a model that
        # merely stopped being free: a withdrawn model's routing metadata is dead
        # weight, so apply_updates prunes it, while a repriced model keeps its
        # tier tag because loadbalanced routing still uses it.
        withdrawn: list[str] = []
        if trust_absence:
            seen = catalog_seen[provider_key]
            tagged = set(current_free)
            tagged.update(prov_cfg.get("model_reasoning", {}) or {})
            tagged.update(prov_cfg.get("model_capabilities", {}) or {})
            withdrawn = [model_id for model_id in tagged if model_id not in seen]
        for model_id in current_free:
            if model_id.lower() in deny:
                removes.append(model_id)  # observed paid at runtime
                continue
            evs = by_model[provider_key].get(model_id, [])
            if any(e.confidence == "high" and e.is_free is False for e in evs):
                removes.append(model_id)
                continue
            if trust_absence:
                # We have a trusted source-of-truth for what exists. If the
                # qualified model id is absent, the model has been withdrawn.
                if model_id not in catalog_seen[provider_key]:
                    removes.append(model_id)

        out[provider_key] = {
            "add": sorted(set(adds)),
            "remove": sorted(set(removes)),
            "withdrawn": sorted(set(withdrawn)),
            "limits": limits,
            "capabilities": capabilities,
            "pricing": pricing,
        }
    return out


def _normalize_limits(raw: dict) -> dict:
    """Force the 4-key shape with int|None values."""
    out = {}
    for k in FREE_LIMIT_KEYS:
        v = raw.get(k)
        if isinstance(v, (int, float)) and v >= 0:
            out[k] = int(v)
        else:
            out[k] = None
    return out


def _normalize_pricing(raw: dict | None) -> dict | None:
    """Validate a per-token pricing record (required input/output + optional cache rates).

    Returns ``{input_cost_per_token, output_cost_per_token}`` (plus optional
    ``cache_read_input_token_cost`` / ``cache_creation_input_token_cost``) with
    non-negative floats, or None when *raw* is missing/malformed or both base
    prices are zero (zero cost belongs in believed_free, not the paid pricing
    block). Bools are rejected (``True`` is an int subclass).
    """
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for k in ("input_cost_per_token", "output_cost_per_token"):
        v = raw.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            out[k] = 0.0
        else:
            out[k] = float(v)
    if out["input_cost_per_token"] == 0.0 and out["output_cost_per_token"] == 0.0:
        return None
    for k in ("cache_read_input_token_cost", "cache_creation_input_token_cost"):
        v = raw.get(k)
        if not isinstance(v, bool) and isinstance(v, (int, float)) and v >= 0:
            out[k] = float(v)
    return out


# ---------------------------------------------------------------------------
# Apply updates to the sidecar dict
# ---------------------------------------------------------------------------

def apply_updates(sidecar: dict, updates: dict) -> bool:
    """Apply updates in-place. Returns True if anything changed.

    Note: the top-level ``pricing`` block is handled separately in
    :func:`_merge_pricing` (combining the litellm baseline with per-source
    overrides), not here — ``change['pricing']`` is consumed there.
    """
    changed = False
    for provider_key, change in updates.items():
        prov = sidecar["providers"].get(provider_key)
        if prov is None:
            continue
        bf: list[str] = list(prov.get("believed_free", []))
        for mid in change["add"]:
            if mid not in bf:
                bf.append(mid)
                changed = True
                # Set a reasoning level if absent.
                mr = prov.setdefault("model_reasoning", {})
                if mid not in mr:
                    # Strip "provider/" prefix before inferring on the bare model id.
                    bare = mid.split("/", 1)[1] if "/" in mid else mid
                    mr[mid] = infer_reasoning_level(bare)
        for mid in change["remove"]:
            if mid in bf:
                bf.remove(mid)
                changed = True
        if bf != prov.get("believed_free", []):
            prov["believed_free"] = sorted(bf, key=str.lower) if change["add"] or change["remove"] else bf

        # Limits — only update if the scraped value differs.
        fl: dict = prov.setdefault("free_limits", {})
        for mid, new in change["limits"].items():
            if mid not in bf:
                continue  # don't store limits for models that aren't free
            old = fl.get(mid)
            if old != new:
                fl[mid] = new
                changed = True

        # Drop limits for models we just removed.
        for mid in change["remove"]:
            if mid in fl:
                del fl[mid]
                changed = True

        # Drop routing metadata for models the provider no longer lists at all.
        # A model that merely stopped being free keeps its tier tag, because
        # loadbalanced routing still ranks it; one that has been withdrawn has
        # nothing left to route to, and its tags would otherwise accumulate in
        # the sidecar forever.
        for mid in change.get("withdrawn", []):
            for block_name in ("model_reasoning", "model_capabilities"):
                block = prov.get(block_name)
                if isinstance(block, dict) and mid in block:
                    del block[mid]
                    changed = True
            if mid in fl:
                del fl[mid]
                changed = True

        # Capabilities — only stored for free models (parallel to free_limits).
        # Avoid creating the key unless we actually store something, so a
        # no-op update never mutates the sidecar.
        mc: dict | None = prov.get("model_capabilities")
        for mid, caps in change.get("capabilities", {}).items():
            if mid not in bf:
                continue
            if caps:
                if mc is None:
                    mc = prov.setdefault("model_capabilities", {})
                if mc.get(mid) != caps:
                    mc[mid] = caps
                    changed = True
            elif mc is not None and mid in mc:
                del mc[mid]
                changed = True
        # Drop capabilities for models we just removed from the free set.
        for mid in change["remove"]:
            if mc is not None and mid in mc:
                del mc[mid]
                changed = True
    return changed


# Per-provider blocks whose key order otherwise follows scrape/insertion order.
# Sorting them on write keeps the serialized sidecar byte-stable across runs, so
# a re-scrape that changes nothing produces no diff (and the optional providers
# PR isn't reopened for cosmetic key-order churn). believed_free is a list; the
# rest are dicts keyed by model id. Top-level `pricing` is already sorted by its
# own merge path.
_SORTED_LIST_KEYS = ("believed_free", "cost_observed_free_tier")
_SORTED_DICT_KEYS = ("free_limits", "model_reasoning", "model_capabilities")
# Blocks mapping model id -> list of tags, where the list is logically a SET and
# so carries no meaning in its order. Sorting the values too means the on-disk
# form does not depend on which source (or which vintage of the scraper) last
# wrote the entry.
_SORTED_DICT_VALUE_KEYS = ("model_capabilities",)


def canonicalize_sidecar(sidecar: dict) -> None:
    """Sort the order-unstable per-provider blocks in place (model id, lowercased).

    Reorders only — never adds or drops anything — so the logical content is
    identical; only the serialization becomes deterministic. That covers key
    order everywhere, plus the tag order inside the set-valued lists named in
    `_SORTED_DICT_VALUE_KEYS`.
    """
    for prov in sidecar.get("providers", {}).values():
        if not isinstance(prov, dict):
            continue
        for key in _SORTED_LIST_KEYS:
            val = prov.get(key)
            if isinstance(val, list):
                prov[key] = sorted(val, key=str.lower)
        for key in _SORTED_DICT_KEYS:
            val = prov.get(key)
            if isinstance(val, dict):
                prov[key] = {k: val[k] for k in sorted(val, key=str.lower)}
        for key in _SORTED_DICT_VALUE_KEYS:
            val = prov.get(key)
            if isinstance(val, dict):
                for mid, tags in val.items():
                    if isinstance(tags, list):
                        # str() guard: a hand-edited sidecar can hold a non-string
                        # tag, and canonicalization must not be what explodes.
                        val[mid] = sorted(tags, key=lambda t: str(t).lower())


def dump_sidecar(sidecar: dict) -> str:
    """Canonicalize *sidecar* and serialize it to the on-disk JSON form."""
    canonicalize_sidecar(sidecar)
    return json.dumps(sidecar, indent=2) + "\n"


# Facts a human corrected while reviewing an automated refresh. The same file is
# what tests/test_providers_data.py enforces, so applying it here is what keeps
# a refresh -- this scraper's, or one a running deployment promotes and PRs --
# from re-proposing a correction CI would only reject after the fact.
REVIEW_OVERRIDES_PATH = DATA_PATH.parent / "review_overrides.json"


def load_review_overrides(path: Path | None = None) -> dict:
    """Return the review-overrides tables, or empty tables if unreadable.

    Never raises: an unreadable file must not stop a refresh, and the CI guard
    still catches whatever slips through.
    """
    empty = {"cost_observations_needing_corroboration": {}, "required_capabilities": {},
             "retired_models": {}, "pinned_fields": {}}
    try:
        data = json.loads(Path(path or REVIEW_OVERRIDES_PATH).read_text())
        if not isinstance(data, dict):
            raise ValueError("review overrides must be a JSON object")
        return {key: data.get(key) if isinstance(data.get(key), dict) else {}
                for key in empty}
    except Exception as e:  # noqa: BLE001 — never break a refresh over this file
        print(f"[update_free_models:load_review_overrides] {e}")
        traceback.print_exc()
        return empty


def apply_review_overrides(sidecar: dict, overrides: dict | None = None) -> dict:
    """Re-apply reviewed corrections to *sidecar* in place.

    * A cost observation still awaiting corroboration is held back from
      ``cost_observed_free_tier`` (the key is dropped once it empties).
    * A required capability tag is unioned back into an existing
      ``model_capabilities`` entry. A missing entry is NOT recreated: the model
      may really be withdrawn, and that is for a reviewer to decide.

    * Retired model IDs are removed from all model metadata, even when a
      stale source still lists them. IDs are provider-qualified.

    * Pinned fields are written back over whatever a source reported. A
      non-empty dict merges per key; anything else (a list, or an empty dict)
      replaces the field. This holds policy facts such as "Cerebras has no
      free pool" and the Groq Free plan caps.

    Returns per-provider reports under ``held_back``, ``restored``,
    ``retired``, and ``pinned``; each is empty when nothing needed correcting.
    """
    if overrides is None:
        overrides = load_review_overrides()
    report: dict = {"held_back": {}, "restored": {}, "retired": {}, "pinned": {}}
    providers = sidecar.get("providers")
    if not isinstance(providers, dict):
        return report

    for pkey, retired in (overrides.get("retired_models") or {}).items():
        entry = providers.get(pkey)
        if not isinstance(entry, dict) or not isinstance(retired, dict):
            continue
        ids = {mid for mid in retired if mid.startswith(f"{pkey}/")}
        removed = set()
        for field in _SORTED_LIST_KEYS:
            values = entry.get(field)
            if isinstance(values, list):
                dropped = ids.intersection(mid for mid in values if isinstance(mid, str))
                if dropped:
                    entry[field] = [mid for mid in values
                                    if not isinstance(mid, str) or mid not in dropped]
                    removed.update(dropped)
        for values in [*(entry.get(field) for field in _SORTED_DICT_KEYS), sidecar.get("pricing")]:
            if isinstance(values, dict):
                for mid in ids.intersection(values):
                    del values[mid]
                    removed.add(mid)
        if removed:
            report["retired"][pkey] = sorted(removed)

    for pkey, held in (overrides.get("cost_observations_needing_corroboration") or {}).items():
        entry = providers.get(pkey)
        if not isinstance(entry, dict) or not isinstance(held, dict):
            continue
        observed = entry.get("cost_observed_free_tier")
        if not isinstance(observed, list):
            continue
        held_ids = {m.lower() for m in held if isinstance(m, str)}
        dropped = [m for m in observed if isinstance(m, str) and m.lower() in held_ids]
        if not dropped:
            continue
        kept = [m for m in observed if m not in dropped]
        if kept:
            entry["cost_observed_free_tier"] = kept
        else:
            del entry["cost_observed_free_tier"]
        report["held_back"][pkey] = sorted(dropped)

    for pkey, required in (overrides.get("required_capabilities") or {}).items():
        entry = providers.get(pkey)
        if not isinstance(entry, dict) or not isinstance(required, dict):
            continue
        caps = entry.get("model_capabilities")
        if not isinstance(caps, dict):
            continue
        for mid, tags in required.items():
            current = caps.get(mid)
            if not isinstance(current, list) or not isinstance(tags, list):
                continue
            missing = sorted(set(tags) - set(current))
            if missing:
                caps[mid] = sorted(set(current) | set(missing))
                report["restored"].setdefault(pkey, {})[mid] = missing

    for pkey, pinned in (overrides.get("pinned_fields") or {}).items():
        entry = providers.get(pkey)
        if not isinstance(entry, dict) or not isinstance(pinned, dict):
            continue
        for field, value in pinned.items():
            if isinstance(value, dict) and value and isinstance(entry.get(field), dict):
                changed = [k for k, v in value.items() if entry[field].get(k) != v]
                entry[field].update(value)
            else:
                changed = [field] if entry.get(field) != value else []
                entry[field] = value
            if changed:
                report["pinned"].setdefault(pkey, {})[field] = sorted(changed)
    return report


def _collect_source_pricing(updates: dict) -> dict[str, dict]:
    """Flatten per-provider live pricing from ``aggregate`` into one block.

    Returns ``<provider>/<model>`` (lowercased) → {input_cost_per_token,
    output_cost_per_token} for every paid model a high-confidence live source
    priced. These override the broad litellm baseline in :func:`_merge_pricing`.
    """
    out: dict[str, dict] = {}
    for change in updates.values():
        for model_id, price in change.get("pricing", {}).items():
            out[model_id.lower()] = price
    return out


FIRST_PARTY_PROVIDERS: tuple[str, ...] = ("openai", "anthropic")


def find_unpriced_first_party_models(
    sidecar: dict,
    observed_models: dict[str, set[str] | list[str]] | None = None,
    first_party: tuple[str, ...] = FIRST_PARTY_PROVIDERS,
) -> list[str]:
    """Return sorted paid first-party ``provider/model`` ids with no pricing match.

    Scans models declared on each first-party provider in *sidecar* (excluding
    ``believed_free``) plus any runtime/discovered *observed_models* and checks
    whether ``pricing`` + ``pricing_overrides`` resolve each model (including
    aliases). Used by both the scraper and the providers-PR job to flag gaps.
    """
    from llmproxy.providers import get_detailed_pricing_map, lookup_pricing

    pricing = get_detailed_pricing_map(sidecar)
    providers = sidecar.get("providers") or {}
    unpriced: set[str] = set()

    for pkey in first_party:
        prov = providers.get(pkey) or {}
        free_set = {m.lower() for m in (prov.get("believed_free") or []) if isinstance(m, str)}
        candidates: set[str] = set()
        for src_key in ("model_reasoning", "model_capabilities", "cost_observed_free_tier"):
            block = prov.get(src_key)
            if isinstance(block, dict):
                candidates.update(block.keys())
            elif isinstance(block, list):
                candidates.update(block)
        if observed_models and pkey in observed_models:
            candidates.update(observed_models[pkey])

        for raw_mid in candidates:
            if not isinstance(raw_mid, str) or not raw_mid.strip():
                continue
            mid = raw_mid.strip()
            bare = mid.split("/", 1)[1] if mid.lower().startswith(f"{pkey.lower()}/") else mid
            qualified = f"{pkey}/{bare}".lower()
            if qualified in free_set or bare.lower() in free_set:
                continue
            if lookup_pricing(pkey, bare, pricing) is None:
                unpriced.add(qualified)

    return sorted(unpriced)


def _merge_pricing(sidecar: dict, updates: dict, litellm_ran: bool) -> bool:
    """Combine the litellm baseline with per-source overrides into sidecar['pricing'].

    The baseline gives breadth (many providers); the high-confidence live sources
    (OpenRouter, Together, …) override individual models. When the litellm map
    could not be fetched this run, the existing block is kept as the baseline so a
    transient outage never wipes pricing. Returns True if the block changed.
    Network/parse failures are non-fatal — stale pricing beats aborting the run.

    Believed-free models are always stripped from the final block. Some providers
    (e.g. Cloudflare) have a paid-tier per-token price in the LiteLLM map even
    though their free plan is quota-limited rather than zero-priced. Keeping those
    entries causes compute_cost() to attribute a cost to every free-tier request,
    which eventually lands the model in cost_observed_free_tier and breaks routing.
    """
    existing = sidecar.get("pricing")
    if not isinstance(existing, dict):
        existing = {}
    baseline = existing
    if litellm_ran:
        try:
            baseline = fetch_pricing_map()
        except Exception as exc:  # noqa: BLE001
            print(_warn(f"  pricing baseline refresh failed: {exc}"))
            baseline = existing
    overrides = _collect_source_pricing(updates)
    # Pinned rates sit between the two: they fill gaps the baseline does not
    # cover, but a live source still wins, because it is fresher and provider-
    # specific where these are hand-transcribed.
    merged = {**baseline, **_PINNED_PRICING, **overrides}
    # Strip any model that is believed_free — their cost accounting belongs in
    # the free-tier path, not the paid pricing block. The updates' `add` list is
    # included: this runs before apply_updates, so a model that *becomes* free in
    # this run would otherwise keep (or gain) a paid price and land in
    # cost_observed_free_tier, the exact outcome the strip exists to prevent.
    free_models: set[str] = set()
    for prov_data in sidecar.get("providers", {}).values():
        free_models.update(m.lower() for m in prov_data.get("believed_free", []))
    for change in updates.values():
        free_models.update(m.lower() for m in change.get("add", []))
    merged = {k: v for k, v in merged.items() if k not in free_models}

    final = dict(sorted(merged.items()))
    if final == existing:
        return False
    sidecar["pricing"] = final
    print(_ok(
        f"  pricing: {len(final)} model(s) "
        f"({len(overrides)} from live source(s))"
    ))
    return True


# ---------------------------------------------------------------------------
# Diff printer
# ---------------------------------------------------------------------------

def print_diff(updates: dict, source_status: dict[str, bool]) -> None:
    print(_h("\n=== Source status ==="))
    for s, ok in source_status.items():
        marker = _ok("OK ") if ok else _err("FAIL")
        print(f"  [{marker}] {s}")
    if not all(source_status.values()):
        print(_warn("  ⚠  Some sources failed. Removals from failed sources have been suppressed."))

    print(_h("\n=== Proposed changes ==="))
    any_change = False
    for provider_key, change in sorted(updates.items()):
        pricing = change.get("pricing", {})
        if not (change["add"] or change["remove"] or change["limits"] or pricing):
            continue
        any_change = True
        print(f"\n  {_h(provider_key)}:")
        for mid in change["add"]:
            print(_ok(f"    + {mid}"))
        for mid in change["remove"]:
            print(_err(f"    - {mid}"))
        for mid, lim in change["limits"].items():
            print(_dim(f"    ~ {mid}  limits: {lim}"))
        for mid, price in pricing.items():
            print(_dim(
                f"    $ {mid}  pricing: in={price['input_cost_per_token']:g} "
                f"out={price['output_cost_per_token']:g}"
            ))
    if not any_change:
        print(_dim("  (no changes)"))


# ---------------------------------------------------------------------------
# config.example.json regenerator
# ---------------------------------------------------------------------------

def regenerate_config_example(sidecar: dict, server_block: dict | None = None,
                              top_note: str | None = None) -> dict:
    """Build the config.example.json contents from the sidecar.

    Provider order, model order, and limit ordering all follow the sidecar's
    provider_order. This is deterministic so the regen is round-tripable.
    """
    order = sidecar.get("provider_order") or list(sidecar["providers"].keys())

    providers_block: dict = {
        # openai is in config.example.json but not in our provider_order;
        # carry it forward as a static example provider with no free entries.
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "api_key": _PLACEHOLDER_KEYS["openai"],
            "model_filter": None,
        }
    }
    # Insert each sidecar provider with its placeholder key.
    for key in order:
        prov = sidecar["providers"][key]
        block: dict = {
            "base_url": prov["base_url"],
            "api_key": _PLACEHOLDER_KEYS.get(key, "..."),
            # Providers that cannot serve a discovery endpoint advertise models
            # from an example_model_filter; everyone else allows all (null). An
            # empty list is kept: it means no model is enabled by default.
            "model_filter": None if prov.get("example_model_filter") is None
            else list(prov["example_model_filter"]),
        }
        # Carry forward optional model-discovery overrides (non-standard /models
        # path, id field, or task filter) so the example documents the working
        # config for providers like Cloudflare Workers AI.
        for field in ("models_url", "models_id_field", "models_keep_task",
                      "protocol", "free_allowance"):
            if prov.get(field):
                block[field] = prov[field]
        if prov.get("expose_to_virtual_models") is False:
            block["expose_to_virtual_models"] = False
        # A provider offering a protocol choice shows its default (the first
        # choice), which is what the wizard writes when Enter is pressed.
        choices = prov.get("protocol_choices") or []
        if not prov.get("protocol") and choices and choices[0] != "openai":
            block["protocol"] = choices[0]
        # A per-provider note (e.g. auth/credential gotchas) surfaces in the
        # example as a leading "_note" key, mirroring the top-level convention.
        if prov.get("_note"):
            block = {"_note": prov["_note"], **block}
        providers_block[key] = block

    note = top_note or (
        "All providers must expose an OpenAI-compatible API "
        "(/models, /chat/completions, Bearer auth). "
        "The provider name 'llmproxy' is reserved and must not be used. "
        "Optional per-provider flag: set \"expose_to_virtual_models\": false to "
        "exclude a provider from all virtual endpoints (llmproxy/free, "
        "llmproxy/deep, llmproxy/tools, etc.) while still allowing direct "
        "calls to its models. "
        "Optional per-provider billing fields: set \"monthly_budget_usd\" "
        "(number >= 0; absent or null means unlimited) and optional "
        "\"budget_warn_fraction\" (0 < fraction < 1, default 0.75) on any "
        "provider; set \"admin_api_key\" (e.g. \"${OPENAI_ADMIN_KEY}\" or "
        "\"${ANTHROPIC_ADMIN_KEY}\", the recommended form) on a provider whose base_url "
        "is https://api.openai.com or https://api.anthropic.com to enable billing "
        "reconciliation; the admin key is only ever sent to those two hosts."
    )


    # The five routing-metadata keys are deliberately NOT emitted here any more.
    # config.json is drained into the sidecar's CURATED layer at startup, which
    # is the strongest layer there is — so shipping providers.json's defaults
    # inside the example would pin them as though a person had set each one by
    # hand, at a precedence no refresh could ever improve. They already reach
    # routing as the defaults layer, read straight from providers.json, which is
    # where they belong and where the providers PR keeps them current.
    return {
        "_note": note,
        "providers": providers_block,

        # Maintenance flags. See the README: probe_cost / autoremove_believed_free
        # → "Verifying free models are actually free"; update_believed_free_on_startup
        # → "Running the updater on startup"; pr_providers_list → "Proposing
        # providers.json changes as a PR from a running deployment".
        # probe_frequency_days throttles the probe to at most once every N days
        # (0 = every run); the last-run timestamp is cached in probe_state.json
        # next to config.json.
        #
        # sync_believed_free_on_startup defaults TRUE: on every boot the server
        # reconciles this config's believed_free / free_limits / model_reasoning /
        # model_capabilities from the bundled providers.json sidecar. This needs no
        # network and works when the sidecar is read-only, so the shipped/merged
        # free-tier data reaches the live config without running the full scrape.
        #
        # update_frequency_days is the cadence of the full network refresh. The
        # server runs it on startup and then whenever this many days have
        # elapsed, so a new free model (including an unsuffixed cloaked one,
        # which is detected by $0 pricing rather than by a ":free" suffix) is
        # picked up, a repriced model loses the free tag, and a model withdrawn
        # upstream is dropped. Lower it to refresh more eagerly; 0 means every
        # time the interval is checked.
        "free_tier": {
            "sync_on_startup": True,
            "update_on_startup": False,
            "update_frequency_days": 7,
            # Read timeout for BOTH probes (endpoint and cost). One setting,
            # because they differ in what they spend, not in how patient to be.
            "probe_timeout_sec": 10,
            "cost_probe": {
                "enabled": False,
                "autoremove": False,
                "frequency_days": 0,
            },
        },
        # usage_poll — ask each configured provider what IT says about usage and
        # balance, with the key llmproxy already holds. One worker polls, one
        # provider at a time, so /v1/usage can show the provider's own figure
        # beside this deployment's counting. Which endpoints exist is read from
        # docs/USAGE_SOURCES.md, which is the one table to update.
        "usage_poll": {
            "_note": "Ask each configured provider what IT says about usage and balance, with the key llmproxy already holds, so /v1/usage can show the provider's own figure beside this deployment's counting. One poll per provider per interval (default 60 minutes, jittered), one worker at a time. Set enabled false to turn it off, or set {\"enabled\": false} on a single provider to skip that one. A provider whose endpoint needs an admin key reports needs_admin_key rather than being called; see docs/USAGE_SOURCES.md.",
            "enabled": True,
            "interval_minutes": 60,
            "jitter_minutes": 5,
        },
        #
        # flagship_tier — the computed top tier (llmproxy/flagship,
        # flagship/free, flagship/local). This block is POLICY only: the
        # membership list itself is deployment-specific (it depends on which
        # providers you configure and what they serve), so it is computed
        # locally and cached in flagship_models.json in the state directory,
        # never committed and never hand-edited here.
        #
        #   enabled                   master switch for the tier
        #   min_flagship_free_models  float the bar down until at least this
        #                             many DISTINCT free models qualify; the
        #                             same model free on several providers
        #                             counts once, though each provider's
        #                             instance is its own routing target
        #   start_percentile          where the bar starts before floating
        #   min_context               spec veto: minimum context window
        #   require_tools             OPT-IN spec veto, off by default:
        #                             restrict membership itself to models that
        #                             can call tools. Off because a request that
        #                             needs tools already cannot select a model
        #                             that lacks them; vetoing here as well made
        #                             the bar float further down the ranking
        #   max_models                optional hard cap (null = uncapped)
        #   pin / exclude             always-in / always-out qualified ids; a
        #                             pin bypasses both the bar and the spec
        #                             veto, which is the only way to admit a
        #                             provider no benchmark covers
        #   sources                   benchmark sources to combine
        #   refresh_frequency_days    how often membership is recomputed
        "flagship_tier": dict(FLAGSHIP_TIER_DEFAULTS),
        "providers_pr": {
            "enabled": False,
            "frequency_days": 0,
            "repo": None,
            "base": "main",
            "branch": "llmproxy-auto/providers",
            "token": None,
        },
        # prompt_caching — opt-in request shaping for providers that cache
        # prompts (see llmproxy/caching.py and the README). A provider entry
        # may carry its own "prompt_caching" (true/false or the same object).
        "prompt_caching": {
            "enabled": True,
            "ttl": "5m",
            "warming": "off",
            "retention": None,
            "inject_markers": "auto",
            "cache_key": True,
            "passthrough": "auto",
        },
        "fusion": {
            "enabled": True,
            "panel": None,
            "panel_size": 4,
            "diversity": "provider",
            "judge_model": None,
            "synthesizer_model": None,
            "allow_paid": True,
            "report": {"metadata": True},
            "forced_capability": "restrict",
        },

        "server": server_block or {
            "_note": "worker_class gevent parks waiting requests as greenlets;"
            " set gthread to go back to one thread per request. threads"
            " bounds concurrency only under gthread.",
            "host": "0.0.0.0",
            "port": 8080,
            "log_level": "INFO",
            "request_timeout": 120,
            "stream_timeout": 300,
            "worker_class": "gevent",
            "threads": 4,
            "store_responses": False,
            "store_responses_for": [],
            "store_responses_max_mb": 64,
            "log_dir": None,
        },
    }


def write_config_example(out: Path = CONFIG_EXAMPLE_PATH) -> None:
    sidecar = load_data()
    cfg = regenerate_config_example(sidecar)
    _atomic_write_text(out, json.dumps(cfg, indent=2) + "\n")


def sidecar_fallback_paths(config_path: str | None) -> tuple[Path, Path] | None:
    """Return (providers.json, config.example.json) paths in the user-config dir.

    These mirror the computed artifacts when the bundled, image-layer copies are
    read-only — a writable location (e.g. the container's /config bind mount) a
    read-only deployment can still review and open a providers PR from. Returns
    None when no user config path is known (nowhere writable to fall back to).
    """
    if not config_path:
        return None
    cfg_dir = Path(config_path).parent
    return cfg_dir / "providers.json", cfg_dir / "config.example.json"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write *text* to *path* via a temp file in the same directory, then rename.

    providers.json is the defaults layer every routing decision reads, and
    ``Path.write_text`` truncates before it writes: a failure partway through
    (a full disk, a filesystem remounted read-only, a container killed
    mid-write) leaves a truncated file that no longer parses. Because
    ``providers._cached_data`` is an ``lru_cache``, which does not memoize
    exceptions, that file raises on every single read from then on, and it
    survives a restart. Renaming into place makes the swap all-or-nothing, and
    matches what config.save_config and config._save_state_file already do for
    the files beside config.json.

    A permission error on the directory raises OSError exactly as the truncating
    write did, so the caller's read-only-image handling is unchanged.
    """
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_sidecar_fallback(sidecar: dict, config_path: str | None) -> None:
    """Deliberately a no-op; kept so existing call sites need no guard.

    This used to mirror the computed providers.json and config.example.json into
    the user's config directory. It no longer does: providers.json is the
    DEFAULTS layer read straight from the repo checkout, and a second copy beside
    config.json would shadow nothing, drift immediately, and invite hand-edits to
    a machine-written file. Learned facts belong in routing_metadata.json, which
    is per-deployment and never committed.
    """
    return


# ---------------------------------------------------------------------------
# User config.json sync  (--config)
# ---------------------------------------------------------------------------

def _sync_user_config(sidecar: dict, config_path: str, *, dry_run: bool) -> int:
    """Deliberately a no-op; kept so existing call sites and flags still work.

    Copying providers.json's free-tier sections into config.json is what froze
    them: it ran once and the data never moved again, which is how a deployment
    ended up routing on capability tags years out of date. The runtime now reads
    providers.json directly as the defaults layer, the refresh keeps
    routing_metadata.json current above it, and config.json holds only what you
    chose to override. Nothing to sync.
    """
    print(_dim(
        "\nConfig sync is no longer needed: providers.json is read directly as "
        "the defaults layer, with routing_metadata.json above it and your "
        "config.json overriding both."
    ))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_source(
    source_name: str,
    *,
    config_path: str | None = None,
    probe_max: int | None = None,
    probe_provider: str | None = None,
    probe_concurrency: int | None = None,
    probe_timeout: int = 10,
) -> tuple[str, bool, list[Evidence], str | None]:
    try:
        if source_name == "cost_probe":
            src = CostProbeSource(config_path=config_path, max_models=probe_max,
                                  provider_filter=probe_provider,
                                  concurrency=probe_concurrency,
                                  timeout=probe_timeout)
        elif source_name == "endpoint_probe":
            src = EndpointProbeSource(config_path=config_path,
                                      timeout=probe_timeout)
        else:
            cls = ALL_SOURCES[source_name]
            src = cls()
        evidence = src.fetch()
    except Exception as exc:  # noqa: BLE001
        return source_name, False, [], str(exc)
    return source_name, True, evidence, None


def _probe_due(last_probe_at: str | None, frequency_days, now: datetime | None = None
               ) -> tuple[bool, float | None]:
    """Decide whether a probe/PR is due to run.

    Returns ``(due, days_since_last)``. The probe is due when:
      * ``frequency_days`` is missing or <= 0 (no throttle — run every time), or
      * there is no usable ``last_probe_at`` timestamp, or
      * at least ``frequency_days`` have elapsed since the last probe.

    ``days_since_last`` is ``None`` when there is no usable prior timestamp.
    """
    try:
        freq = float(frequency_days or 0)
    except (TypeError, ValueError):
        freq = 0.0
    if freq <= 0:
        return True, None
    if not last_probe_at:
        return True, None
    try:
        last = datetime.fromisoformat(last_probe_at)
    except (TypeError, ValueError):
        return True, None
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    days_since = (now - last).total_seconds() / 86400.0
    return days_since >= freq, days_since


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_sources = [s for s in ALL_SOURCES if s not in OPT_IN_SOURCES]
    ap.add_argument("--dry-run", action="store_true",
                    help="Print proposed changes without writing anything.")
    ap.add_argument("--provider",
                    help="Limit updates to a single provider (e.g. 'google').")
    ap.add_argument("--source", default=",".join(default_sources),
                    help="Comma-separated source names (default: all except opt-in probes).")
    ap.add_argument("--cost-probe", action="store_true",
                    help="Actively probe believed_free models for cost (sends real "
                         "requests; requires configured API keys). Also enabled by "
                         "setting free_tier.cost_probe.enabled: true in config.json.")
    ap.add_argument("--cost-probe-max", type=int, metavar="N",
                    help="Cost-probe at most N models (bounds spend).")
    ap.add_argument("--cost-probe-provider", metavar="NAME",
                    help="Only cost-probe models from this provider.")
    ap.add_argument("--cost-probe-concurrency", type=int, metavar="N",
                    help="Max concurrent cost-probe requests per provider (default 3). "
                         "Different providers always run in parallel; this bounds "
                         "in-flight requests to any single provider to avoid "
                         "tripping its rate limit.")
    ap.add_argument("--endpoint-probe", action="store_true",
                    help="Probe each provider's /v1/models endpoint to discover new "
                         ":free-suffixed models. Also enabled by sync_on_startup or "
                         "update_on_startup in config.json.")
    ap.add_argument("--ignore-throttle", action="store_true",
                    help="Run probes even if their frequency setting says it is too "
                         "soon since the last run (bypasses all throttles).")
    ap.add_argument("--regen-config-only", action="store_true",
                    help="Skip scraping; regenerate config.example.json from the current sidecar.")
    ap.add_argument("--sync-config-only", action="store_true",
                    help="Skip scraping; only reconcile the --config user config from the "
                         "current (bundled) providers.json sidecar. No network, and never "
                         "writes the sidecar or config.example.json, so it is safe when the "
                         "sidecar is read-only (installed package / container image layer).")
    ap.add_argument("--config", metavar="PATH",
                    help="Also sync a user config.json's believed_free / free_limits "
                         "(add new + remove no-longer-free) and model_reasoning (add-only) "
                         "from the updated sidecar. Limited to providers configured in that file.")
    args = ap.parse_args(argv)

    # Lightweight, network-free, read-only-safe path: reconcile the live user
    # config from the bundled sidecar without scraping or touching the sidecar /
    # config.example.json. Used by the server's startup sync.
    if args.sync_config_only:
        if not args.config:
            print(_err("--sync-config-only requires --config PATH"))
            return 2
        return _sync_user_config(load_data(), args.config, dry_run=args.dry_run)

    # Read opt-in flags from the user config (cost probe, endpoint probe,
    # autoremove) plus the sweep's shared probe timeout.
    try:
        user_cfg = load_user_config(args.config, force_reload=True)
    except Exception:  # noqa: BLE001 — a missing/broken config must not break scraping
        user_cfg = {}
    free_tier_cfg = user_cfg.get("free_tier", {})
    cost_probe_cfg = free_tier_cfg.get("cost_probe", {})
    cost_probe_enabled = bool(cost_probe_cfg.get("enabled", False)) or args.cost_probe
    autoremove = bool(cost_probe_cfg.get("autoremove", False))
    # One timeout governs both probes; free_tier.endpoint_probe.timeout_sec is
    # the pre-flattening spelling and is migrated by config._normalize_config.
    probe_timeout = int(free_tier_cfg.get("probe_timeout_sec") or 10)
    # The free_tier.endpoint_probe block is gone; this is read ONLY to warn
    # about leftover keys in an old config, never to configure anything.
    legacy_ep_cfg = free_tier_cfg.get("endpoint_probe", {})
    ep_enabled = bool(
        free_tier_cfg.get("sync_on_startup") or free_tier_cfg.get("update_on_startup")
    ) or args.endpoint_probe

    # Throttle the cost probe to at most once every frequency_days. The last-run
    # timestamp lives in cost_probe_state.json (sibling of config.json).
    # --ignore-throttle bypasses this; frequency 0 means "probe every time".
    if cost_probe_enabled and not args.ignore_throttle:
        cp_state = load_cost_probe_state(args.config)
        due, days_since = _probe_due(
            cp_state.get("last_probe_at"), cost_probe_cfg.get("frequency_days", 0)
        )
        if not due:
            freq = cost_probe_cfg.get("frequency_days", 0)
            since = f"{days_since:.1f}" if days_since is not None else "?"
            print(_warn(
                f"  ⚠  cost_probe throttled — last run was {since} day(s) ago, "
                f"frequency_days={freq}. Use --ignore-throttle to override."
            ))
            cost_probe_enabled = False

    # The endpoint probe has no throttle of its own: it only issues GET /models
    # per provider, spends no quota, and can only run as part of a sweep, so the
    # sweep's own update_frequency_days is the only limit it needs. (The cost
    # probe does keep a throttle, because it spends real quota.)
    if legacy_ep_cfg.get("frequency_minutes") is not None:
        print(_warn(
            "  ⚠  free_tier.endpoint_probe.frequency_minutes is obsolete and ignored. "
            "The endpoint probe now runs on every sweep; the sweep's own cadence is "
            "free_tier.update_frequency_days. You can delete the key."
        ))
    if legacy_ep_cfg.get("timeout_sec") is not None and "probe_timeout_sec" not in free_tier_cfg:
        print(_dim(
            "  free_tier.endpoint_probe.timeout_sec has moved to "
            "free_tier.probe_timeout_sec (now shared with the cost probe); "
            "the old spelling is still honoured."
        ))

    if args.regen_config_only:
        write_config_example()
        print(_ok(f"Regenerated {CONFIG_EXAMPLE_PATH}"))
        if args.config:
            return _sync_user_config(load_data(), args.config, dry_run=args.dry_run)
        return 0

    requested = [s.strip() for s in args.source.split(",") if s.strip()]
    if cost_probe_enabled and "cost_probe" not in requested:
        requested.append("cost_probe")
    if ep_enabled and "endpoint_probe" not in requested:
        requested.append("endpoint_probe")
    unknown = [s for s in requested if s not in ALL_SOURCES]
    if unknown:
        print(_err(f"Unknown source(s): {unknown}. Known: {sorted(ALL_SOURCES.keys())}"))
        return 2

    print(_h(f"\nFetching evidence from sources: {requested}"))
    if "cost_probe" in requested:
        print(_warn("  ⚠  cost_probe enabled — sending real requests to believed_free models "
                    "(uses configured API keys / quota)."))
    all_evidence: list[Evidence] = []
    source_status: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=min(5, len(requested))) as ex:
        futures = {
            ex.submit(_run_source, s, config_path=args.config,
                      probe_max=args.cost_probe_max, probe_provider=args.cost_probe_provider,
                      probe_concurrency=args.cost_probe_concurrency,
                      probe_timeout=probe_timeout): s
            for s in requested
        }
        for fut in as_completed(futures):
            name, ok, evs, err = fut.result()
            source_status[name] = ok
            if ok:
                print(_dim(f"  {name}: {len(evs)} evidence record(s)"))
                all_evidence.extend(evs)
            else:
                print(_err(f"  {name}: FAILED — {err}"))

    # Cost-probe-confirmed paid models. When autoremove is off (the default),
    # we report these but do NOT remove them from believed_free.
    cost_probe_paid = {
        (ev.provider, ev.model_id)
        for ev in all_evidence
        if ev.source == "cost_probe" and ev.is_free is False
    }
    if cost_probe_paid:
        print(_h("\n=== cost_probe flagged believed_free models reporting a cost ==="))
        for _provider_name, model_id in sorted(cost_probe_paid):
            print(f"  {_warn('⚠')} {model_id}")
        if autoremove:
            print(_warn("  autoremove_believed_free=true → these will be removed."))
        else:
            print(_dim("  autoremove_believed_free=false → flagged only (not removed). "
                       "Set it true in config.json to auto-remove."))
        if not autoremove:
            all_evidence = [
                ev for ev in all_evidence
                if not (ev.source == "cost_probe" and ev.is_free is False)
            ]

    # Providers for which a catalog-enumerating source (a /v1/models listing, or
    # OpenRouter's full price catalog) produced evidence. For those we trust
    # presence as ground truth, so a model that has vanished upstream can leave
    # believed_free instead of lingering forever.
    _catalog_sources = catalog_source_names()
    catalog_succeeded = {
        ev.provider for ev in all_evidence if ev.source in _catalog_sources
    }

    sidecar = load_data()
    updates = aggregate(all_evidence, sidecar, catalog_succeeded,
                        denylist=cost_observed_denylist(user_cfg, args.config))

    # Provider filter
    if args.provider:
        updates = {k: v for k, v in updates.items() if k == args.provider}
        if not updates:
            print(_err(f"Unknown provider: {args.provider}"))
            return 2

    print_diff(updates, source_status)

    # Refresh the per-token pricing block: litellm baseline (when its map ran
    # cleanly) combined with the per-source paid prices merged in `updates`. Used
    # by the proxy to cost tokens offline and to rank the loadbalanced paid tier.
    litellm_ran = bool(source_status.get("litellm_cost_map")) and not args.provider
    pricing_changed = _merge_pricing(sidecar, updates, litellm_ran)

    observed_first_party: dict[str, set[str]] = {}
    for ev in all_evidence:
        if ev.provider in FIRST_PARTY_PROVIDERS and not ev.is_free:
            observed_first_party.setdefault(ev.provider, set()).add(ev.model_id)
    unpriced_first_party = find_unpriced_first_party_models(sidecar, observed_first_party)
    if unpriced_first_party:
        print(_warn("\n=== Paid first-party models with no price ==="))
        for qid in unpriced_first_party:
            print(_warn(f"  ? {qid}"))

    if args.dry_run:
        # Reflect the would-be sidecar state in the user-config diff without
        # writing anything to the sidecar.
        if args.config:
            target = copy.deepcopy(sidecar)
            apply_updates(target, updates)
            apply_review_overrides(target)
            _sync_user_config(target, args.config, dry_run=True)
        print(_dim("\n(dry run — no files written)"))
        return 0

    changed = apply_updates(sidecar, updates) or pricing_changed
    overrides = apply_review_overrides(sidecar)
    if any(overrides.values()):
        print(_dim(f"Review overrides applied: {overrides}"))
        changed = True
    if changed:
        try:
            _atomic_write_text(DATA_PATH, dump_sidecar(sidecar))
            print(_ok(f"\nUpdated {DATA_PATH}"))
            write_config_example()
            print(_ok(f"Regenerated {CONFIG_EXAMPLE_PATH}"))
        except OSError as e:
            # In a container the bundled sidecar (and config.example.json) live on
            # a read-only image layer, so the scrape result can't be persisted
            # there — that's expected and ephemeral. Don't abort: the user-config
            # sync and the probe-throttle timestamp below still need to run.
            print(_warn(
                f"\nCould not persist {DATA_PATH} ({e}); continuing without "
                "writing the sidecar (expected on a read-only image)."
            ))
            # Mirror the computed artifacts to the (writable) user-config dir so a
            # read-only deployment can still review them and open a providers PR
            # (pr_providers_list) from the running container.
            _write_sidecar_fallback(sidecar, args.config)
    else:
        print(_dim("\nNo changes to apply."))

    # Record when each probe last ran so frequency settings can throttle the
    # next invocation. Done after (and independent of) the sidecar write so a
    # read-only providers.json can't prevent the throttle from advancing.
    now_iso = datetime.now(UTC).isoformat()
    if "cost_probe" in requested:
        save_cost_probe_state({"last_probe_at": now_iso}, args.config)
    # A completed scrape is a completed refresh, whichever sources ran, so the
    # server's update_frequency_days throttle advances from here.
    save_update_state({"last_update_at": now_iso}, args.config)

    # Sync the user config even when the sidecar was unchanged — a stale config
    # should still be reconciled against the current sidecar.
    if args.config:
        return _sync_user_config(sidecar, args.config, dry_run=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
