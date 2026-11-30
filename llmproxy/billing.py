"""Per-provider monthly budget tracking and enforcement helpers."""

from __future__ import annotations

import datetime
import time

from .config import (
    DEFAULT_BUDGET_WARN_FRACTION,
    provider_budget_warn_fraction,
    provider_monthly_budget,
)

# Conservative fallback rates ($15/1M input, $75/1M output) used to guard budgets
# against unpriced paid models so unknown-cost traffic cannot bypass spend caps.
CONSERVATIVE_INPUT_PER_TOKEN: float = 1.5e-5
CONSERVATIVE_OUTPUT_PER_TOKEN: float = 7.5e-5
CONSERVATIVE_MIN_PER_CALL_USD: float = 0.001


def current_month_utc(now: float | None = None) -> str:
    """Return the current UTC calendar month string ``YYYY-MM``."""
    ts = time.time() if now is None else float(now)
    return datetime.datetime.fromtimestamp(ts, datetime.UTC).strftime("%Y-%m")


def estimate_conservative_cost(usage: dict | None) -> float:
    """Estimate conservative upper-bound USD cost for an unpriced paid call."""
    if not isinstance(usage, dict):
        return CONSERVATIVE_MIN_PER_CALL_USD
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    completion = max(0, int(usage.get("completion_tokens") or 0))
    total = max(0, int(usage.get("total_tokens") or 0))
    if prompt == 0 and completion == 0 and total > 0:
        completion = total
    if prompt == 0 and completion == 0:
        return CONSERVATIVE_MIN_PER_CALL_USD
    est = prompt * CONSERVATIVE_INPUT_PER_TOKEN + completion * CONSERVATIVE_OUTPUT_PER_TOKEN
    return round(max(est, CONSERVATIVE_MIN_PER_CALL_USD), 8)


def effective_provider_spend(
    month_row: dict | None,
    reconcile_row: dict | None,
) -> dict:
    """Combine local computed + conservative unpriced spend with provider-reported spend."""
    mr = month_row or {}
    rr = reconcile_row or {}
    computed = float(mr.get("computed_cost") or 0.0)
    conservative = float(mr.get("conservative_cost") or 0.0)
    local_usd = round(computed + conservative, 10)
    raw_rep = rr.get("reported_cost")
    reported_usd = round(float(raw_rep), 10) if raw_rep is not None else None
    effective_usd = (
        round(max(local_usd, reported_usd), 10)
        if reported_usd is not None
        else local_usd
    )
    return {
        "computed_usd": round(computed, 6),
        "conservative_unpriced_usd": round(conservative, 6),
        "local_usd": round(local_usd, 6),
        "reported_usd": round(reported_usd, 6) if reported_usd is not None else None,
        "effective_usd": round(effective_usd, 6),
        "unpriced_requests": int(mr.get("unpriced_requests") or 0),
        "unpriced_tokens": int(mr.get("unpriced_tokens") or 0),
    }


def evaluate_provider_budget(
    provider_name: str,
    provider_cfg: dict | None,
    state,
    *,
    month: str | None = None,
) -> dict:
    """Return budget status, utilization percentage, and warning/exceeded flags."""
    m = month or current_month_utc()
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    limit = provider_monthly_budget(cfg)
    warn_fraction = provider_budget_warn_fraction(cfg)
    spend_rows = state.monthly_spend_rows(m) if state is not None else {}
    reconcile_rows = state.billing_reconcile_rows(m) if state is not None else {}
    spend = effective_provider_spend(spend_rows.get(provider_name), reconcile_rows.get(provider_name))
    eff = spend["effective_usd"]

    if limit is None:
        status = "unlimited"
        percent = None
        warning = False
        exceeded = False
    elif limit == 0.0:
        exceeded = True
        warning = False
        status = "exceeded"
        percent = 100.0 if eff >= 0 else 0.0
    else:
        percent = round((eff / limit) * 100.0, 2)
        exceeded = eff >= limit
        warning = (not exceeded) and (eff >= limit * warn_fraction)
        status = "exceeded" if exceeded else ("warning" if warning else "ok")

    return {
        "provider": provider_name,
        "month": m,
        "spend_usd": eff,
        "computed_usd": spend["computed_usd"],
        "conservative_unpriced_usd": spend["conservative_unpriced_usd"],
        "reported_usd": spend["reported_usd"],
        "unpriced_requests": spend["unpriced_requests"],
        "unpriced_tokens": spend["unpriced_tokens"],
        "limit_usd": round(limit, 6) if limit is not None else None,
        "warn_fraction": warn_fraction if limit is not None else DEFAULT_BUDGET_WARN_FRACTION,
        "percent": percent,
        "status": status,
        "warning": warning,
        "exceeded": exceeded,
    }


def budget_exceeded_error_body(status: dict) -> dict:
    """Return an OpenAI-style JSON error payload for HTTP 402 budget refusal."""
    prov = status.get("provider", "unknown")
    limit = status.get("limit_usd")
    spend = status.get("spend_usd", 0.0)
    month = status.get("month", "")
    msg = (
        f"Provider '{prov}' has reached its monthly budget limit of "
        f"${limit:.2f} USD for {month} (current spend: ${spend:.4f} USD)."
    )
    return {
        "error": {
            "message": msg,
            "type": "budget_exceeded",
            "param": None,
            "code": "monthly_budget_exceeded",
            "provider": prov,
            "month": month,
            "spend_usd": spend,
            "limit_usd": limit,
        },
    }


def build_budget_report(
    config: dict,
    state,
    *,
    month: str | None = None,
) -> dict:
    """Build the JSON payload for GET /v1/budget across all configured providers."""
    m = month or current_month_utc()
    providers_cfg = config.get("providers") or {}
    spend_rows = state.monthly_spend_rows(m) if state is not None else {}
    names = sorted(set(providers_cfg.keys()) | set(spend_rows.keys()))
    providers = {
        name: evaluate_provider_budget(
            name,
            providers_cfg.get(name) if isinstance(providers_cfg.get(name), dict) else {},
            state,
            month=m,
        )
        for name in names
    }
    return {
        "object": "llmproxy.budget",
        "month": m,
        "providers": providers,
    }
