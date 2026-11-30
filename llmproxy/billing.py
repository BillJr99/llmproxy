"""Per-provider monthly budget tracking, enforcement, and billing reconciliation."""

from __future__ import annotations

import datetime
import time
import urllib.parse
from decimal import Decimal

import requests

from .config import (
    DEFAULT_BUDGET_WARN_FRACTION,
    provider_admin_api_key,
    provider_base_url,
    provider_budget_warn_fraction,
    provider_monthly_budget,
)
from .dialects.anthropic import ANTHROPIC_VERSION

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


def month_time_bounds_utc(month: str) -> tuple[int, int, str, str]:
    """Return ``(start_epoch, end_epoch, start_iso, end_iso)`` for ``YYYY-MM`` UTC."""
    year_s, month_s = month.split("-", 1)
    year = int(year_s)
    mon = int(month_s)
    start_dt = datetime.datetime(year, mon, 1, 0, 0, 0, tzinfo=datetime.UTC)
    if mon == 12:
        end_dt = datetime.datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
    else:
        end_dt = datetime.datetime(year, mon + 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
    return (
        int(start_dt.timestamp()),
        int(end_dt.timestamp()),
        start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _api_origin(base_url: str, default_origin: str) -> str:
    parsed = urllib.parse.urlsplit((base_url or "").strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return default_origin


def _billing_kind(provider_name: str, provider_cfg: dict | None) -> str | None:
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    pname = (provider_name or "").strip().lower()
    if pname in ("openai", "anthropic"):
        return pname
    proto = str(cfg.get("protocol") or "").strip().lower()
    if proto == "anthropic":
        return "anthropic"
    url = (provider_base_url(cfg) or "").lower()
    if "anthropic.com" in url:
        return "anthropic"
    if "api.openai.com" in url:
        return "openai"
    return None


def _sanitize_error(exc: Exception, secrets: tuple[str, ...]) -> str:
    msg = str(exc) or type(exc).__name__
    for s in secrets:
        if s:
            msg = msg.replace(s, "[REDACTED]")
    if len(msg) > 240:
        msg = msg[:237] + "..."
    return f"{type(exc).__name__}: {msg}"


def fetch_openai_month_costs(
    admin_api_key: str,
    *,
    base_url: str = "https://api.openai.com",
    month: str | None = None,
    http_get=requests.get,
    timeout: int = 20,
) -> dict:
    """Query OpenAI ``GET /v1/organization/costs`` with pagination and sum USD spend."""
    m = month or current_month_utc()
    start_ts, end_ts, _, _ = month_time_bounds_utc(m)
    origin = _api_origin(base_url, "https://api.openai.com")
    url = f"{origin}/v1/organization/costs"
    headers = {"Authorization": f"Bearer {admin_api_key}"}

    total = Decimal("0")
    currency = "usd"
    buckets = 0
    pages = 0
    page: str | None = None

    for _ in range(50):
        params: dict = {
            "start_time": start_ts,
            "end_time": end_ts,
            "bucket_width": "1d",
            "limit": 31,
        }
        if page:
            params["page"] = page
        resp = http_get(url, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        pages += 1
        for bucket in payload.get("data") or []:
            buckets += 1
            for res in bucket.get("results") or []:
                amt = res.get("amount") or {}
                if amt.get("value") is not None:
                    total += Decimal(str(amt["value"]))
                if amt.get("currency"):
                    currency = str(amt["currency"]).lower()
        if payload.get("has_more") and payload.get("next_page"):
            page = str(payload["next_page"])
        else:
            break

    return {
        "reported_usd": float(total.quantize(Decimal("0.00000001"))),
        "currency": currency,
        "source": "openai:/v1/organization/costs",
        "buckets": buckets,
        "pages": pages,
    }


def fetch_anthropic_month_costs(
    admin_api_key: str,
    *,
    base_url: str = "https://api.anthropic.com",
    month: str | None = None,
    http_get=requests.get,
    timeout: int = 20,
) -> dict:
    """Query Anthropic ``GET /v1/organizations/cost_report`` (amounts in USD cents)."""
    m = month or current_month_utc()
    _, _, start_iso, end_iso = month_time_bounds_utc(m)
    origin = _api_origin(base_url, "https://api.anthropic.com")
    url = f"{origin}/v1/organizations/cost_report"
    headers = {
        "x-api-key": admin_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
    }

    total = Decimal("0")
    currency = "usd"
    buckets = 0
    pages = 0
    page: str | None = None

    for _ in range(50):
        params: dict = {
            "starting_at": start_iso,
            "ending_at": end_iso,
            "bucket_width": "1d",
            "limit": 31,
        }
        if page:
            params["page"] = page
        resp = http_get(url, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        pages += 1
        for bucket in payload.get("data") or []:
            buckets += 1
            for res in bucket.get("results") or []:
                if res.get("amount") is not None:
                    # Anthropic reports cost_report amounts as decimal strings in USD cents.
                    total += Decimal(str(res["amount"])) / Decimal("100")
                if res.get("currency"):
                    currency = str(res["currency"]).lower()
        if payload.get("has_more") and payload.get("next_page"):
            page = str(payload["next_page"])
        else:
            break

    return {
        "reported_usd": float(total.quantize(Decimal("0.00000001"))),
        "currency": currency,
        "source": "anthropic:/v1/organizations/cost_report",
        "buckets": buckets,
        "pages": pages,
    }


def reconcile_provider_billing(
    provider_name: str,
    provider_cfg: dict | None,
    state,
    *,
    month: str | None = None,
    http_get=requests.get,
    timeout: int = 20,
) -> dict | None:
    """Poll billing API for *provider_name* if admin_api_key is set and persist result."""
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    admin_key = provider_admin_api_key(cfg)
    if not admin_key:
        return None
    kind = _billing_kind(provider_name, cfg)
    if kind is None:
        return None

    m = month or current_month_utc()
    base = provider_base_url(cfg)
    source = (
        "openai:/v1/organization/costs"
        if kind == "openai"
        else "anthropic:/v1/organizations/cost_report"
    )
    try:
        if kind == "openai":
            res = fetch_openai_month_costs(
                admin_key, base_url=base, month=m, http_get=http_get, timeout=timeout,
            )
        else:
            res = fetch_anthropic_month_costs(
                admin_key, base_url=base, month=m, http_get=http_get, timeout=timeout,
            )
        if state is not None:
            state.upsert_billing_reconcile(
                m,
                provider_name,
                res["reported_usd"],
                currency=res["currency"],
                error=None,
                source=res["source"],
            )
        return res
    except Exception as exc:  # noqa: BLE001 - reconcile must never raise out of pollers
        safe_err = _sanitize_error(exc, (admin_key, provider_admin_api_key(cfg)))
        if state is not None:
            state.upsert_billing_reconcile(
                m,
                provider_name,
                None,
                error=safe_err,
                source=source,
            )
        return {"error": safe_err, "source": source}


def reconcile_all_providers(
    config: dict,
    state,
    *,
    month: str | None = None,
    http_get=requests.get,
    timeout: int = 20,
) -> dict[str, dict]:
    """Reconcile billing for all providers configured with an admin_api_key."""
    m = month or current_month_utc()
    results: dict[str, dict] = {}
    for name, pcfg in (config.get("providers") or {}).items():
        if not isinstance(pcfg, dict) or not provider_admin_api_key(pcfg):
            continue
        res = reconcile_provider_billing(
            name, pcfg, state, month=m, http_get=http_get, timeout=timeout,
        )
        if res is not None:
            results[name] = res
    return results


def build_billing_report(
    config: dict,
    state,
    *,
    month: str | None = None,
) -> dict:
    """Build the JSON payload for GET /v1/billing without ever exposing admin keys."""
    m = month or current_month_utc()
    providers_cfg = config.get("providers") or {}
    spend_rows = state.monthly_spend_rows(m) if state is not None else {}
    rec_rows = state.billing_reconcile_rows(m) if state is not None else {}
    names = sorted(set(providers_cfg.keys()) | set(spend_rows.keys()) | set(rec_rows.keys()))

    providers: dict[str, dict] = {}
    for name in names:
        cfg = providers_cfg.get(name) if isinstance(providers_cfg.get(name), dict) else {}
        s_row = spend_rows.get(name)
        r_row = rec_rows.get(name) or {}
        combined = effective_provider_spend(s_row, r_row)
        budget = evaluate_provider_budget(name, cfg, state, month=m)
        reported = combined["reported_usd"]
        computed = combined["computed_usd"]
        delta = round(reported - computed, 6) if reported is not None else None
        providers[name] = {
            "provider": name,
            "reconciliation_enabled": bool(provider_admin_api_key(cfg) and _billing_kind(name, cfg)),
            "computed_usd": computed,
            "conservative_unpriced_usd": combined["conservative_unpriced_usd"],
            "reported_usd": reported,
            "effective_usd": combined["effective_usd"],
            "delta_usd": delta,
            "unpriced_requests": combined["unpriced_requests"],
            "unpriced_tokens": combined["unpriced_tokens"],
            "last_synced_at": r_row.get("last_synced_at"),
            "last_error": r_row.get("last_error"),
            "source": r_row.get("source") or None,
            "budget": {
                "limit_usd": budget["limit_usd"],
                "warn_fraction": budget["warn_fraction"],
                "percent": budget["percent"],
                "status": budget["status"],
                "exceeded": budget["exceeded"],
            },
        }
    return {
        "object": "llmproxy.billing",
        "month": m,
        "providers": providers,
    }

