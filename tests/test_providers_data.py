"""Structural invariants for llmproxy/providers.json.

These guard against bad scraper writes — any time a check fails, either the
scraper wrote nonsense or a hand-edit drifted from the schema. The intent
is to make these properties unmissable in CI.
"""

from __future__ import annotations

import re

import pytest

from llmproxy.providers import FREE_LIMIT_KEYS, VALID_REASONING_LEVELS, load_data
from scripts.update_free_models import (
    REVIEW_OVERRIDES_PATH,
    apply_review_overrides,
    load_review_overrides,
)

SIDE = load_data()
_OVERRIDES = load_review_overrides()

_RETIRED_CLOUDFLARE = (
    "cloudflare-workers/@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    "cloudflare-workers/@cf/qwen/qwen3-30b-a3b-fp8",
)
_FIREWORKS_DISTILL = "fireworks/accounts/fireworks/models/deepseek-r1-distill-qwen-32b"


@pytest.mark.parametrize("mid", _RETIRED_CLOUDFLARE)
def test_retired_cloudflare_model_is_absent_from_catalog(mid):
    provider = SIDE["providers"]["cloudflare-workers"]
    for field in ("believed_free", "cost_observed_free_tier", "model_reasoning",
                  "model_capabilities", "free_limits"):
        assert mid not in provider.get(field, ()), field
    assert mid not in SIDE["pricing"]


def test_review_overrides_remove_stale_retired_cloudflare_models():
    active = "cloudflare-workers/@cf/meta/llama-3.1-8b-instruct"
    retired = _RETIRED_CLOUDFLARE
    provider = {
        "believed_free": [active, *retired],
        "cost_observed_free_tier": [active, *retired],
        "model_reasoning": dict.fromkeys((active, *retired), "standard"),
        "model_capabilities": dict.fromkeys((active, *retired), ["tools"]),
        "free_limits": dict.fromkeys((active, *retired), {"requests_per_day": 50}),
    }
    pricing = {"input_cost_per_token": 1e-7, "output_cost_per_token": 2e-7}
    sidecar = {
        "providers": {"cloudflare-workers": provider},
        "pricing": dict.fromkeys((*retired, _FIREWORKS_DISTILL), pricing),
    }

    report = apply_review_overrides(sidecar)

    assert report["retired"] == {"cloudflare-workers": list(retired)}
    assert all(list(field) == [active] for field in provider.values())
    assert sidecar["pricing"] == {_FIREWORKS_DISTILL: pricing}
    assert not any(apply_review_overrides(sidecar).values())


def test_top_level_keys():
    assert "providers" in SIDE
    assert "provider_order" in SIDE


def test_provider_order_is_permutation_of_providers():
    assert set(SIDE["provider_order"]) == set(SIDE["providers"].keys())
    assert len(SIDE["provider_order"]) == len(SIDE["providers"])


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_every_believed_free_id_is_prefixed_by_its_provider(pkey):
    prov = SIDE["providers"][pkey]
    for mid in prov.get("believed_free", []):
        assert mid.startswith(f"{pkey}/"), (
            f"{pkey}.believed_free entry {mid!r} should start with {pkey!r}/"
        )


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_every_cost_observed_id_is_prefixed_by_its_provider(pkey):
    """Same invariant as believed_free, and for the same reason: the key is the
    negative counterpart to it, and the defaults layer records both as
    provider-scoped so a bare id cannot leak the claim onto another provider
    that happens to serve the same upstream name."""
    prov = SIDE["providers"][pkey]
    for mid in prov.get("cost_observed_free_tier", []):
        assert mid.startswith(f"{pkey}/"), (
            f"{pkey}.cost_observed_free_tier entry {mid!r} should start with {pkey!r}/"
        )


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_cost_observed_is_a_list_of_strings(pkey):
    """GUARD: promotion writes a sorted list; a hand edit must not turn it into
    a dict or sneak a non-string in."""
    raw = SIDE["providers"][pkey].get("cost_observed_free_tier", [])
    assert isinstance(raw, list)
    assert all(isinstance(mid, str) for mid in raw)


# OpenRouter is special: free models are detected at runtime via the ":free"
# id suffix, so they never appear in believed_free even though free_limits and
# model_reasoning entries do exist for them.
_FREE_LIMITS_CAN_EXCEED_BELIEVED_FREE = frozenset({"openrouter"})


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_free_limits_keys_subset_of_believed_free(pkey):
    if pkey in _FREE_LIMITS_CAN_EXCEED_BELIEVED_FREE:
        return  # known exception
    prov = SIDE["providers"][pkey]
    bf = set(prov.get("believed_free", []))
    fl_keys = set(prov.get("free_limits", {}).keys())
    orphans = fl_keys - bf
    assert not orphans, f"{pkey} has free_limits entries not in believed_free: {orphans}"


def test_openrouter_free_limits_match_suffix_pattern():
    """For the openrouter exception, every free_limits/model_reasoning
    entry must use the ':free' suffix convention so runtime detection works."""
    prov = SIDE["providers"]["openrouter"]
    for mid in prov.get("free_limits", {}):
        assert mid.endswith(":free"), f"openrouter limits entry without :free suffix: {mid}"


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_free_limits_have_canonical_shape(pkey):
    prov = SIDE["providers"][pkey]
    for mid, lim in prov.get("free_limits", {}).items():
        assert set(lim.keys()) == set(FREE_LIMIT_KEYS), (
            f"{pkey}.{mid} free_limits keys {set(lim.keys())} != expected {set(FREE_LIMIT_KEYS)}"
        )
        for k, v in lim.items():
            assert v is None or isinstance(v, int), (
                f"{pkey}.{mid}.{k} must be int|null, got {type(v).__name__}={v!r}"
            )


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_reasoning_values_are_valid(pkey):
    prov = SIDE["providers"][pkey]
    for mid, level in prov.get("model_reasoning", {}).items():
        assert level in VALID_REASONING_LEVELS, (
            f"{pkey}.{mid} reasoning {level!r} not in {VALID_REASONING_LEVELS}"
        )


def test_pricing_block_shape():
    """The top-level pricing block: '<provider>/<model>' -> non-negative
    per-token costs (required input/output, optional cache read/creation).
    Guards the loadbalanced paid-tier ranking and runtime cost accounting."""
    pricing = SIDE.get("pricing", {})
    assert isinstance(pricing, dict)
    required = {"input_cost_per_token", "output_cost_per_token"}
    allowed = required | {"cache_read_input_token_cost", "cache_creation_input_token_cost",
                          "cache_creation_input_token_cost_above_1hr"}
    tier_re = re.compile(
        r"^(?:input_cost_per_token|output_cost_per_token|cache_read_input_token_cost"
        r"|cache_creation_input_token_cost(?:_above_1hr)?)_above_\d+k_tokens$"
    )
    for key, val in pricing.items():
        assert isinstance(key, str) and "/" in key, f"bad pricing key {key!r}"
        assert key == key.lower(), f"pricing key not lowercased: {key!r}"
        assert required.issubset(val.keys()), f"{key} pricing missing required keys: {set(val.keys())}"
        unexpected = {k for k in val if k not in allowed and not tier_re.match(k)}
        assert not unexpected, f"{key} pricing keys {unexpected} unexpected"
        for k, v in val.items():
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0, (
                f"{key}.{k} must be a non-negative number, got {v!r}"
            )


def test_pricing_overrides_block_shape():
    """Hand-maintained pricing_overrides carry explicit cache-aware rates plus
    source_url and source_date, and cover recent flagship first-party models."""
    overrides = SIDE.get("pricing_overrides", {})
    assert isinstance(overrides, dict)
    expected_models = {
        "openai/gpt-6.2-sol",
        "openai/gpt-6-astra",
        "openai/gpt-6-luna",
        "anthropic/claude-opus-5-5",
        "anthropic/claude-opus-5",
        "anthropic/claude-haiku-5-5",
        "anthropic/claude-sonnet-5-5",
    }
    assert expected_models.issubset(overrides.keys())
    price_fields = (
        "input_cost_per_token",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost",
        "output_cost_per_token",
    )
    for key, val in overrides.items():
        assert isinstance(key, str) and "/" in key and key == key.lower()
        assert isinstance(val, dict)
        for field in price_fields:
            assert field in val, f"{key} override missing {field}"
            v = val[field]
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
        assert isinstance(val.get("source_url"), str) and val["source_url"].startswith("https://")
        assert isinstance(val.get("source_date"), str) and len(val["source_date"]) == 10


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_free_allowance_has_canonical_shape(pkey):
    """When a provider declares a provider-wide free_allowance it must use the
    same 4-key int|null shape as free_limits."""
    prov = SIDE["providers"][pkey]
    allowance = prov.get("free_allowance")
    if allowance is None:
        return
    assert set(allowance.keys()) == set(FREE_LIMIT_KEYS), (
        f"{pkey}.free_allowance keys {set(allowance.keys())} != {set(FREE_LIMIT_KEYS)}"
    )
    for k, v in allowance.items():
        assert v is None or (isinstance(v, int) and not isinstance(v, bool)), (
            f"{pkey}.free_allowance.{k} must be int|null, got {type(v).__name__}={v!r}"
        )


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_template_required_fields(pkey):
    prov = SIDE["providers"][pkey]
    assert "display" in prov, f"{pkey} missing 'display'"
    assert "base_url" in prov, f"{pkey} missing 'base_url'"
    # If account_id_required is True, the URL must contain the {account_id} placeholder.
    if prov.get("account_id_required"):
        assert "{account_id}" in prov["base_url"]
    if prov.get("gateway_id_required"):
        assert "{gateway_id}" in prov["base_url"]


# ---------------------------------------------------------------------------
# Review overrides
# ---------------------------------------------------------------------------
# Facts a human corrected while reviewing an automated providers.json refresh,
# and the reason each was corrected.
#
# The providers PR promotes a running deployment's routing metadata wholesale
# (server._promote_sidecar_to_providers) and drops provenance on the way in:
# the curated/observed/family/inferred grading lives only in that deployment's
# routing_metadata.json, never in this file. So once a refresh is merged there
# is nothing left in the repo saying which facts were guesses, and a later
# refresh re-proposing a rejected one looks identical to a new observation.
# These tables are that missing record. A refresh that reasserts a reviewed
# correction now fails CI here, with the reason, instead of quietly undoing it.
#
# The tables live in llmproxy/review_overrides.json. To retire an entry, delete
# it there and say why in the commit message. The scraper and the deployment PR
# flow apply the same file (scripts.update_free_models.apply_review_overrides),
# so a deployment that re-proposes a held fact has it held back and listed in
# the PR body rather than failing CI here. Clearing the fact in that
# deployment's routing_metadata.json (admin UI -> routing metadata) is still the
# way to stop it being proposed at all.

# Cost observations a review found unproven, and the evidence that would settle
# each one.
#
# These are deliberately NOT permanent vetoes. A later refresh may well be
# right, and the cost of wrongly keeping a model free is one billed request --
# against the cost of wrongly marking it paid, which is irreversible downstream
# (cost_observed_free_tier is checked before every other free-ness signal,
# unions across routing layers rather than overriding, and doubles as the
# scraper's permanent denylist, so no deployment can un-observe it by hand).
# The asymmetry is why the burden of proof sits here. The test fails to force
# the check, not to forbid the fact.
#
# THE DISCRIMINATOR. usage.compute_cost returns (cost, source), and
# server._record_usage now gates on it: only source="provider" reaches
# _flag_paid_free and is persisted. A "computed" cost on a free model is logged
# as "has an estimated cost" and nothing else. An entry recorded before that
# gate existed may still be computed, so a re-proposal is still worth checking.
#
#   source="provider"  upstream reported usage.cost directly. A real charge
#                      against the account. CORROBORATED -- retire the entry
#                      below, note the evidence in the commit, and let the
#                      observation merge.
#   source="computed"  priced from the litellm cost map by multiplying token
#                      counts by catalog rates. That is a published rate for the
#                      model, not a bill to this account, and it is what a
#                      free-tier key returns whenever the catalog lists a price.
#                      FALSE ALARM -- keep the entry and clear the fact in the
#                      proposing deployment.
#   source="unknown"   no cost signal at all; returns 0.0 and cannot reach here.
#
# TO INVESTIGATE A RE-PROPOSAL, on the deployment that opened the PR:
#   grep "believed_free model .* reported a cost" <llmproxy log>
# The warning line ends in `source=<...>`. Check the account's billing page for
# the same period as a second signal. If both say a real charge, the entry below
# is wrong and should go.
# Entries live in llmproxy/review_overrides.json, which the refresh and the
# deployment PR flow also apply (scripts.update_free_models.apply_review_overrides),
# so a re-proposal is held back before it reaches a PR and this test is the
# backstop rather than the first line.
#
# groq (PR #148, 2026-09). Proposed by a deployment whose Groq key is on the free
# tier, where Groq serves both models at no charge. Groq does not report
# usage.cost, and both models are in the litellm cost map, so every call prices
# as source="computed" -- the false-alarm signature exactly. Not re-checked
# against a billing statement, so this is unproven rather than disproven:
# corroborate per above before accepting a re-proposal.
_COST_OBSERVATIONS_NEEDING_CORROBORATION: dict[str, dict[str, str]] = \
    _OVERRIDES["cost_observations_needing_corroboration"]


def test_review_overrides_file_is_loaded():
    """GUARD: an unreadable overrides file degrades to empty tables at runtime,
    which would turn the checks below into silent no-ops.

    Compared against the raw file rather than asserted non-empty: retiring the
    last entry of a table is a legitimate review outcome (xkiro's two Qwen
    models, withdrawn 2026-11), and must not read as a load failure."""
    import json as _json
    raw = _json.loads(REVIEW_OVERRIDES_PATH.read_text())
    for table in ("cost_observations_needing_corroboration",
                  "required_capabilities", "retired_models", "pinned_fields"):
        assert table in raw, f"review_overrides.json lost its {table!r} table"
        assert _OVERRIDES[table] == raw[table]
    assert any(raw[t] for t in raw if not t.startswith("_")), \
        "every review table is empty; was the file truncated?"


@pytest.mark.parametrize("pkey", sorted(_COST_OBSERVATIONS_NEEDING_CORROBORATION))
def test_uncorroborated_cost_observations_are_not_merged(pkey):
    """A re-proposed cost observation must be investigated, not merged on repeat.

    Failing here does not mean the refresh is wrong. It means this model was
    flagged once on evidence that could not distinguish a real bill from a
    catalog price, and the same ambiguity has to be resolved before the fact
    lands in a file every deployment inherits.
    """
    observed = set(SIDE["providers"][pkey].get("cost_observed_free_tier", []))
    for mid, why in _COST_OBSERVATIONS_NEEDING_CORROBORATION[pkey].items():
        assert mid not in observed, (
            f"{mid!r} is back in {pkey}.cost_observed_free_tier. It was reviewed "
            f"once and found unproven: {why}. Before merging, check the "
            f"`source=` on the deployment's `believed_free model ... reported a "
            f"cost` warning. If source=provider, this is a real charge -- retire "
            f"the entry in _COST_OBSERVATIONS_NEEDING_CORROBORATION and say so in "
            f"the commit. If source=computed, it is the same false alarm -- drop "
            f"it from the diff and clear the fact in that deployment's "
            f"routing_metadata.json, or the next auto-PR carries it again."
        )


# Capability tags a refresh dropped that review restored, and how to check a
# repeat. Same posture as above -- a later refresh may be right, and the failure
# is there to force the check.
#
# The stakes are much lower here, which is why the evidence bar is lower too:
# model_capabilities unions across routing layers, so a tag missing from this
# file is only a weakened default and any provider listing that publishes it
# restores the behaviour at runtime. Nothing is irreversible.
#
# TO INVESTIGATE A REPEAT: fetch the provider's own catalog
# (GET <base_url>/models) and read what it publishes for the model, or send it a
# one-image request and see whether it answers or 400s. A provider that has
# genuinely dropped a modality is evidence; inference from the model id is not,
# and inference is what dropped these.
# Entries live in llmproxy/review_overrides.json (see above).
#
# xkiro (PR #148, 2026-09; both RETIRED 2026-11, see below). Inference stripped `vision` from two models that are
# vision-capable by name -- "-vl-" is Qwen's vision-language line, "-omni-" its
# multimodal one -- while leaving the tag on their own siblings, which is the
# tell that this was a naming heuristic misfiring rather than a catalog change.
_REQUIRED_CAPABILITIES: dict[str, dict[str, set[str]]] = {
    pkey: {mid: set(tags) for mid, tags in models.items()}
    for pkey, models in _OVERRIDES["required_capabilities"].items()
}


@pytest.mark.parametrize("pkey", sorted(_REQUIRED_CAPABILITIES))
def test_restored_capability_tags_are_not_dropped_again(pkey):
    """A re-dropped tag must be checked against the provider, not the model id.

    Failing here does not mean the refresh is wrong -- a provider really can
    withdraw a modality. It means a tag that inference got wrong once has gone
    again, and the catalog should say so before this file does.
    """
    caps = SIDE["providers"][pkey].get("model_capabilities", {})
    for mid, required in _REQUIRED_CAPABILITIES[pkey].items():
        assert mid in caps, (
            f"{pkey}.model_capabilities lost its entry for {mid!r} entirely. If "
            f"the provider has withdrawn the model, retire it from "
            f"_REQUIRED_CAPABILITIES and say so in the commit."
        )
        missing = required - set(caps[mid])
        assert not missing, (
            f"{mid!r} has lost {sorted(missing)} again (see _REQUIRED_CAPABILITIES). "
            f"Check the provider's own catalog before accepting it: if the listing "
            f"no longer publishes the modality, retire the entry and note the "
            f"evidence. If it still does, this is the naming heuristic misfiring "
            f"a second time -- restore the tag in the diff."
        )


# ---------------------------------------------------------------------------
# model_capabilities shape
# ---------------------------------------------------------------------------
# GUARD: this field carries the bulk of what an automated refresh writes and
# had no structural coverage at all until PR #148 grew it 36x in one diff.
# server._model_capabilities drops malformed entries silently at runtime, so
# without these the only symptom of a bad write is a routing decision that
# quietly stops happening.

@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_model_capabilities_shape(pkey):
    raw = SIDE["providers"][pkey].get("model_capabilities", {})
    assert isinstance(raw, dict), f"{pkey}.model_capabilities must be a dict"
    for mid, tags in raw.items():
        assert mid.startswith(f"{pkey}/"), (
            f"{pkey}.model_capabilities key {mid!r} should start with {pkey!r}/ "
            f"-- the defaults layer records ids provider-scoped, so an unqualified "
            f"key matches no lookup and the tags never reach a routing decision."
        )
        assert isinstance(tags, list), f"{mid}: capabilities must be a list"
        assert all(isinstance(t, str) for t in tags), f"{mid}: tags must be strings"
        assert len(set(tags)) == len(tags), f"{mid}: duplicate capability tags"


def test_model_capability_tags_are_known():
    """Tags must be ones the router actually detects.

    server._CAPABILITIES is the source of truth rather than a literal restated
    here, for the same reason REASONING_LEVELS is imported rather than copied.
    Imported inside the test because llmproxy.server pulls in Flask and the rest
    of this module is a pure data check.
    """
    from llmproxy.server import _CAPABILITIES

    valid = set(_CAPABILITIES)
    for prov in SIDE["providers"].values():
        for mid, tags in (prov.get("model_capabilities") or {}).items():
            unknown = set(tags) - valid
            assert not unknown, (
                f"{mid!r} carries unknown capability tag(s) {sorted(unknown)}; "
                f"known tags are {sorted(valid)}. Unknown tags are dropped "
                f"silently at runtime, so this would be invisible in production."
            )


@pytest.mark.parametrize("pkey", list(SIDE["providers"].keys()))
def test_every_model_reasoning_id_is_prefixed_by_its_provider(pkey):
    """The prefix invariant believed_free and cost_observed_free_tier already
    have, applied to the tier map for the same reason."""
    for mid in SIDE["providers"][pkey].get("model_reasoning", {}):
        assert mid.startswith(f"{pkey}/"), (
            f"{pkey}.model_reasoning key {mid!r} should start with {pkey!r}/"
        )


def test_pinned_fields_undo_a_source_that_lists_cerebras_and_groq_caps_as_free():
    """A refresh must not reintroduce Cerebras as a free pool or Groq caps above
    the Free plan (tests/test_cerebras_catalog.py, tests/test_groq_free_caps.py)."""
    groq_22m = "groq/meta-llama/llama-prompt-guard-2-22m"
    sidecar = {"providers": {
        "cerebras": {"believed_free": ["cerebras/llama3.1-8b"],
                     "free_limits": {"cerebras/llama3.1-8b": {"requests_per_minute": 30}}},
        "groq": {"free_limits": {groq_22m: {"requests_per_minute": 30, "requests_per_day": 14400,
                                            "tokens_per_minute": 15000, "tokens_per_day": 500000},
                                 "groq/other": {"requests_per_minute": 5}}},
    }}

    report = apply_review_overrides(sidecar)

    assert sidecar["providers"]["cerebras"] == {"believed_free": [], "free_limits": {}}
    limits = sidecar["providers"]["groq"]["free_limits"]
    assert limits[groq_22m]["requests_per_minute"] == 10
    assert limits[groq_22m]["requests_per_day"] == 100
    assert limits["groq/other"] == {"requests_per_minute": 5}
    assert report["pinned"]["cerebras"] and report["pinned"]["groq"]
    assert not any(apply_review_overrides(sidecar).values())
