"""Per-provider monthly budget tracking, enforcement, and billing reconciliation."""

from __future__ import annotations

import contextlib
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


# A paid response that carried no usage block at all (a stream the client
# interrupted before the final usage chunk, an upstream that ignores
# stream_options, a passthrough endpoint) still cost money. The estimate below
# is meant to be conservative but proportionate, because it stays in the
# month's spend until a provider billing report replaces it:
#
# * input: the request's text at four characters a token, with each inline
#   image or other base64 payload counted as ``UNMETERED_MEDIA_TOKENS`` rather
#   than by its encoded size;
# * output: what was actually relayed (the text and tool-call arguments of the
#   streamed deltas or of the response body, at three characters a token, and
#   at least one token per delta) plus ``UNMETERED_STREAM_MARGIN`` and
#   ``UNMETERED_STREAM_MIN_EXTRA`` for unseen tokens, capped by the request's
#   output cap; when nothing could be measured, the request's output cap in
#   full, else ``UNMETERED_DEFAULT_COMPLETION_TOKENS``;
# * rates: the model's own list rates (at its long-context tier when the input
#   is that large) times ``UNMETERED_PRICE_FACTOR`` when the model is priced;
#   the conservative $15 / $75 per million only when it is not.
#
# So for a priced model the estimate is at most 1.25x the list price of a call
# with that input and the measured (or capped) output.
UNMETERED_DEFAULT_COMPLETION_TOKENS: int = 4096
UNMETERED_MEDIA_TOKENS: int = 1600
UNMETERED_PRICE_FACTOR: float = 1.25
UNMETERED_STREAM_MARGIN: float = 0.25
UNMETERED_STREAM_MIN_EXTRA: int = 256
_CHARS_PER_TOKEN_ESTIMATE: int = 4
_BASE64_RUN_MIN = 2048


def _requested_output_cap(payload: dict) -> int | None:
    for key in ("max_completion_tokens", "max_output_tokens", "max_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _looks_like_media(text: str) -> bool:
    if text.startswith("data:") and ";base64," in text[:200]:
        return True
    if len(text) < _BASE64_RUN_MIN:
        return False
    sample = text[:4096]
    return " " not in sample and all(c.isalnum() or c in "+/=\n" for c in sample)


def _strip_media(obj, media: list) -> object:
    """Copy *obj* with inline media replaced by a marker, counting each one."""
    if isinstance(obj, dict):
        return {k: _strip_media(v, media) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_media(v, media) for v in obj]
    if isinstance(obj, str) and _looks_like_media(obj):
        media.append(1)
        return ""
    return obj


def estimate_request_input_tokens(payload: dict | None) -> int:
    """Input tokens a request is likely to be billed for, media counted per item."""
    import json as _json

    if not isinstance(payload, dict) or not payload:
        return 0
    media: list = []
    stripped = _strip_media(
        {k: v for k, v in payload.items()
         if k not in ("max_tokens", "max_completion_tokens", "max_output_tokens", "stream",
                      "stream_options", "temperature", "top_p")},
        media,
    )
    try:
        size = len(_json.dumps(stripped, separators=(",", ":"), default=str))
    except (TypeError, ValueError):
        size = 0
    return size // _CHARS_PER_TOKEN_ESTIMATE + 1 + len(media) * UNMETERED_MEDIA_TOKENS


_OUTPUT_CHARS_PER_TOKEN = 3  # fewer than the usual ~4: over-estimates output a little


def _choice_text_len(choice: dict) -> int:
    """Characters of generated text and tool arguments in one choice or delta."""
    n = 0
    for part_key in ("message", "delta"):
        part = choice.get(part_key)
        if not isinstance(part, dict):
            continue
        for k in ("content", "reasoning_content", "reasoning", "refusal"):
            v = part.get(k)
            if isinstance(v, str):
                n += len(v)
            elif isinstance(v, list):
                n += sum(len(x.get("text") or "") for x in v if isinstance(x, dict))
        for call in part.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict):
                n += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    text = choice.get("text")
    if isinstance(text, str):
        n += len(text)
    return n


def output_tokens_from_chars(chars: int, deltas: int = 0) -> int:
    """Output tokens for *chars* of generated text, at least one per delta."""
    return max(int(deltas), -(-int(chars) // _OUTPUT_CHARS_PER_TOKEN))


def estimate_output_tokens_from_body(body) -> int | None:
    """Output tokens a finished response body holds, or None if it cannot be read.

    Reads OpenAI-shaped chat/completion bodies (``choices``), Responses
    (``output``) and Anthropic messages (``content``); anything else that is
    text is sized by its length.
    """
    import json as _json

    if body is None:
        return None
    obj = body
    if isinstance(body, (bytes, bytearray, str)):
        try:
            obj = _json.loads(body)
        except (TypeError, ValueError):
            try:
                text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else body
            except UnicodeDecodeError:
                return None
            return output_tokens_from_chars(len(text))
    if not isinstance(obj, dict):
        return None
    if not any(isinstance(obj.get(k), list) for k in ("choices", "output", "content")):
        return None  # not a shape we can read: unmeasured, not a measured zero
    chars = 0
    for ch in obj.get("choices") or []:
        if isinstance(ch, dict):
            chars += _choice_text_len(ch)
    for item in obj.get("output") or []:
        if isinstance(item, dict):
            for c in item.get("content") or []:
                if isinstance(c, dict) and isinstance(c.get("text"), str):
                    chars += len(c["text"])
            if isinstance(item.get("arguments"), str):
                chars += len(item["arguments"])
    for c in obj.get("content") or []:
        if isinstance(c, dict):
            if isinstance(c.get("text"), str):
                chars += len(c["text"])
            if c.get("input") is not None:
                chars += len(_json.dumps(c["input"]))
    return output_tokens_from_chars(chars)


def estimate_unmetered_cost(
    payload: dict | None,
    pricing_entry=None,
    *,
    streamed_output_tokens: int | None = None,
) -> tuple[float, int]:
    """Estimate ``(usd, estimated_tokens)`` for a paid call that reported no usage.

    See the comment above for the bound. *streamed_output_tokens* is the number
    of output deltas llmproxy relayed before the stream ended (None when it is
    not known, e.g. a non-streaming body without usage).
    """
    prompt_tokens = estimate_request_input_tokens(payload)
    cap = _requested_output_cap(payload) if isinstance(payload, dict) else None
    if streamed_output_tokens is not None and streamed_output_tokens >= 0:
        completion_tokens = int(
            streamed_output_tokens * (1 + UNMETERED_STREAM_MARGIN) + UNMETERED_STREAM_MIN_EXTRA
        )
        if cap is not None:
            completion_tokens = min(completion_tokens, cap)
    else:
        # Nothing measured: assume the caller's own output cap was used in
        # full (the most the provider can bill), else the default allowance.
        completion_tokens = cap or UNMETERED_DEFAULT_COMPLETION_TOKENS
    in_rate = out_rate = None
    if pricing_entry is not None:
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            from .usage import _rates_for_prompt
            tier_in, tier_out, _r, _w, _w1h = _rates_for_prompt(pricing_entry, prompt_tokens)
            in_rate = float(tier_in or 0.0) * UNMETERED_PRICE_FACTOR
            out_rate = float(tier_out or 0.0) * UNMETERED_PRICE_FACTOR
    if in_rate is None or out_rate is None or (in_rate == 0 and out_rate == 0):
        est = (prompt_tokens * CONSERVATIVE_INPUT_PER_TOKEN
               + completion_tokens * CONSERVATIVE_OUTPUT_PER_TOKEN)
        est = max(est, CONSERVATIVE_MIN_PER_CALL_USD)
    else:
        est = prompt_tokens * in_rate + completion_tokens * out_rate
    return round(est, 8), prompt_tokens + completion_tokens


# A provider's cost report lags its usage by hours, so a covered day counts as
# billed only once this long after it ended, measured from when the poll
# started. Before that, local spend for the day (estimates included) is kept
# whenever it is higher than the report.
REPORT_SETTLE_S: float = 24 * 3600


def _day_end_epoch(day: str) -> float:
    d = datetime.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=datetime.UTC)
    return (d + datetime.timedelta(days=1)).timestamp()


def effective_provider_spend(
    month_row: dict | None,
    reconcile_row: dict | None,
    *,
    local_days: dict | None = None,
    reported_days: dict | None = None,
) -> dict:
    """Month-to-date spend for budgets, from local accounting and the provider's report.

    Without a provider report, spend is llmproxy's own: computed cost plus the
    conservative estimates for unpriced and usage-less calls.

    With a day-by-day report (*reported_days*: ``{"fetched_at": epoch,
    "days": {"YYYY-MM-DD": usd}}``, one poll's snapshot) spend is combined per
    UTC day, the unit both providers report in. A day counts as covered only
    when the report has an explicit bucket for it; a day it omits is unknown
    and keeps local spend (estimates included). Per covered day:

    * settled (the poll started ``REPORT_SETTLE_S`` after the day ended): the
      settled bill replaces llmproxy's estimates for that day, up or down,
      with spend priced from real usage as a floor: ``max(reported, priced)``;
    * not settled yet: ``max(reported, local)``, estimates included, so a
      report still catching up never lowers the balance.

    The report is organization-wide and cannot be split by caller, so on a
    covered day it is treated as overlapping llmproxy's own spend (the larger
    figure counts, never the sum). It can under-count other organization
    traffic the report has not caught up with; that traffic is outside what
    llmproxy routes and is covered by the provider's own console limits.

    Local spend recorded without a day (rows from before day buckets) has no
    coverage boundary, so when there is any the whole local month is a floor.
    A report with no day breakdown (an older stored row) is only used as
    ``max(reported, local)``.
    """
    mr = month_row or {}
    rr = reconcile_row or {}
    computed = float(mr.get("computed_cost") or 0.0)
    conservative = float(mr.get("conservative_cost") or 0.0)
    local_usd = round(computed + conservative, 10)
    raw_rep = rr.get("reported_cost")
    reported_usd = round(float(raw_rep), 10) if raw_rep is not None else None
    days_used = None
    if reported_days and isinstance(reported_days.get("days"), dict):
        fetched_at = float(reported_days.get("fetched_at") or 0.0)
        rep_days = {d: float(v or 0.0) for d, v in reported_days["days"].items()}
        loc_days = local_days or {}
        total = 0.0
        bucketed_local = 0.0
        settled_n = 0
        for day in sorted(set(rep_days) | set(loc_days)):
            loc = loc_days.get(day) or {}
            d_comp = float(loc.get("computed_cost") or 0.0)
            d_cons = float(loc.get("conservative_cost") or 0.0)
            bucketed_local += d_comp + d_cons
            if day not in rep_days:
                total += d_comp + d_cons
                continue
            try:
                settled = fetched_at >= _day_end_epoch(day) + REPORT_SETTLE_S
            except ValueError:
                settled = False
            if settled:
                # The settled bill replaces the estimates; priced spend is a floor.
                settled_n += 1
                total += max(rep_days[day], d_comp)
            else:
                total += max(rep_days[day], d_comp + d_cons)
        unbucketed = local_usd - bucketed_local
        floor = local_usd if unbucketed > 1e-9 else computed
        effective_usd = round(max(total, floor), 10)
        days_used = settled_n
    elif reported_usd is not None:
        effective_usd = round(max(local_usd, reported_usd), 10)
    else:
        effective_usd = local_usd
    return {
        "computed_usd": round(computed, 6),
        "conservative_unpriced_usd": round(conservative, 6),
        "local_usd": round(local_usd, 6),
        "reported_usd": round(reported_usd, 6) if reported_usd is not None else None,
        "settled_report_days": days_used,
        "effective_usd": round(effective_usd, 6),
        "unpriced_requests": int(mr.get("unpriced_requests") or 0),
        "unpriced_tokens": int(mr.get("unpriced_tokens") or 0),
    }


def _snapshot(state, month: str) -> dict:
    """All billing rows for *month* from one consistent read, when the store can."""
    if state is None:
        return {"spend": {}, "daily": {}, "reconcile": {}, "reported": {}}
    snap = getattr(state, "billing_snapshot", None)
    if callable(snap):
        return snap(month)
    return {"spend": state.monthly_spend_rows(month),
            "daily": {}, "reconcile": state.billing_reconcile_rows(month), "reported": {}}


def _spend_for(snap: dict, provider_name: str) -> dict:
    return effective_provider_spend(
        snap["spend"].get(provider_name), snap["reconcile"].get(provider_name),
        local_days=snap["daily"].get(provider_name) or {},
        reported_days=snap["reported"].get(provider_name),
    )


def evaluate_provider_budget(
    provider_name: str,
    provider_cfg: dict | None,
    state,
    *,
    month: str | None = None,
) -> dict:
    """Return budget status, utilization percentage, and warning/exceeded flags."""
    m = month or current_month_utc()
    return _budget_status(provider_name, provider_cfg, m,
                          _spend_for(_snapshot(state, m), provider_name))


def _budget_status(provider_name: str, provider_cfg: dict | None, m: str, spend: dict) -> dict:
    """Budget status from an already computed spend (one snapshot, one figure)."""
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    limit = provider_monthly_budget(cfg)
    warn_fraction = provider_budget_warn_fraction(cfg)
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


def ledger_unavailable_status(
    provider_name: str,
    provider_cfg: dict | None,
    reason: str,
    *,
    month: str | None = None,
) -> dict:
    """Budget status for a budgeted provider whose spend cannot be read: refused."""
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    limit = provider_monthly_budget(cfg)
    return {
        "provider": provider_name,
        "month": month or current_month_utc(),
        "spend_usd": None,
        "computed_usd": None,
        "conservative_unpriced_usd": None,
        "reported_usd": None,
        "unpriced_requests": None,
        "unpriced_tokens": None,
        "limit_usd": round(limit, 6) if limit is not None else None,
        "warn_fraction": provider_budget_warn_fraction(cfg),
        "percent": None,
        "status": "unavailable",
        "warning": False,
        "exceeded": True,
        "ledger_error": reason,
    }


def budget_refusal_status_code(status: dict) -> int:
    """402 for a spent budget, 503 when the balance cannot be read at all."""
    return 503 if status.get("status") == "unavailable" else 402


def budget_exceeded_error_body(status: dict) -> dict:
    """Return an OpenAI-style JSON error payload for a budget refusal."""
    prov = status.get("provider", "unknown")
    if status.get("status") == "unavailable":
        return {
            "error": {
                "message": (
                    f"Provider '{prov}' has a monthly budget, but llmproxy cannot read its "
                    "month-to-date spend (billing ledger unavailable), so paid calls to it "
                    "are refused rather than starting again from $0."
                ),
                "type": "budget_unavailable",
                "param": None,
                "code": "budget_ledger_unavailable",
                "provider": prov,
                "month": status.get("month", ""),
                "limit_usd": status.get("limit_usd"),
            },
        }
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


# The organization admin key can manage a whole provider organization, so it
# only ever goes to the provider's own billing API. These origins are pinned:
# they are never derived from a provider's base_url (which may name a gateway,
# relay or reseller), and redirects are never followed with the key attached.
OPENAI_BILLING_ORIGIN = "https://api.openai.com"
ANTHROPIC_BILLING_ORIGIN = "https://api.anthropic.com"
_FIRST_PARTY_HOSTS = {
    "api.openai.com": "openai",
    "api.anthropic.com": "anthropic",
}


def _get_no_redirects(url, headers=None, params=None, timeout=None):
    """``requests.get`` that never follows a redirect with credentials attached."""
    return requests.get(
        url, headers=headers, params=params, timeout=timeout, allow_redirects=False,
    )


def _check_response(resp) -> None:
    status = getattr(resp, "status_code", 200)
    if isinstance(status, int) and 300 <= status < 400:
        raise RuntimeError(f"billing API answered HTTP {status} (redirect refused)")
    resp.raise_for_status()


def _billing_kind(provider_name: str, provider_cfg: dict | None) -> str | None:
    """Which first-party billing API this provider's admin key belongs to, if any.

    Decided by the provider's actual host, never by its name or protocol alone:
    a provider called ``openai`` whose ``base_url`` points at a gateway, or an
    Anthropic-compatible third party, gets no reconciliation (and so never sees
    the admin key). A provider with no base_url at all falls back to an exact
    name match, since llmproxy then talks to the first-party default host.
    """
    cfg = provider_cfg if isinstance(provider_cfg, dict) else {}
    raw_url = (provider_base_url(cfg) or "").strip()
    if raw_url:
        parsed = urllib.parse.urlsplit(raw_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() != "https":
            return None
        return _FIRST_PARTY_HOSTS.get(host)
    pname = (provider_name or "").strip().lower()
    return pname if pname in ("openai", "anthropic") else None


def _bucket_day(start) -> str | None:
    """UTC day (``YYYY-MM-DD``) of a cost bucket's start (epoch seconds or ISO-8601)."""
    try:
        if isinstance(start, (int, float)) and not isinstance(start, bool):
            return datetime.datetime.fromtimestamp(float(start), datetime.UTC).strftime("%Y-%m-%d")
        if isinstance(start, str) and start:
            ts = datetime.datetime.fromisoformat(start.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=datetime.UTC)
            return ts.astimezone(datetime.UTC).strftime("%Y-%m-%d")
    except (ValueError, OverflowError, OSError):
        return None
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
    month: str | None = None,
    http_get=_get_no_redirects,
    timeout: int = 20,
) -> dict:
    """Query OpenAI ``GET /v1/organization/costs`` with pagination and sum USD spend.

    Always sent to the pinned first-party origin; see ``OPENAI_BILLING_ORIGIN``.
    """
    m = month or current_month_utc()
    start_ts, end_ts, _, _ = month_time_bounds_utc(m)
    url = f"{OPENAI_BILLING_ORIGIN}/v1/organization/costs"
    headers = {"Authorization": f"Bearer {admin_api_key}"}

    total = Decimal("0")
    days: dict[str, Decimal] = {}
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
        _check_response(resp)
        payload = resp.json() or {}
        pages += 1
        for bucket in payload.get("data") or []:
            buckets += 1
            day = _bucket_day(bucket.get("start_time"))
            if day:
                # The bucket itself is the coverage: a day the report lists
                # with no results is an explicit $0, a day it omits is unknown.
                days.setdefault(day, Decimal("0"))
            for res in bucket.get("results") or []:
                amt = res.get("amount") or {}
                if amt.get("value") is not None:
                    total += Decimal(str(amt["value"]))
                    if day:
                        days[day] = days.get(day, Decimal("0")) + Decimal(str(amt["value"]))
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
        "days": {d: float(v.quantize(Decimal("0.00000001"))) for d, v in days.items()},
    }


def fetch_anthropic_month_costs(
    admin_api_key: str,
    *,
    month: str | None = None,
    http_get=_get_no_redirects,
    timeout: int = 20,
) -> dict:
    """Query Anthropic ``GET /v1/organizations/cost_report`` (amounts in USD cents).

    Always sent to the pinned first-party origin; see ``ANTHROPIC_BILLING_ORIGIN``.
    """
    m = month or current_month_utc()
    _, _, start_iso, end_iso = month_time_bounds_utc(m)
    url = f"{ANTHROPIC_BILLING_ORIGIN}/v1/organizations/cost_report"
    headers = {
        "x-api-key": admin_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
    }

    total = Decimal("0")
    days: dict[str, Decimal] = {}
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
        _check_response(resp)
        payload = resp.json() or {}
        pages += 1
        for bucket in payload.get("data") or []:
            buckets += 1
            day = _bucket_day(bucket.get("starting_at"))
            if day:
                days.setdefault(day, Decimal("0"))
            for res in bucket.get("results") or []:
                if res.get("amount") is not None:
                    # Anthropic reports cost_report amounts as decimal strings in USD cents.
                    amount = Decimal(str(res["amount"])) / Decimal("100")
                    total += amount
                    if day:
                        days[day] = days.get(day, Decimal("0")) + amount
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
        "days": {d: float(v.quantize(Decimal("0.00000001"))) for d, v in days.items()},
    }


def reconcile_provider_billing(
    provider_name: str,
    provider_cfg: dict | None,
    state,
    *,
    month: str | None = None,
    http_get=_get_no_redirects,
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
    # The report can include nothing after the moment the poll starts; that
    # moment, not the response time, decides which days count as settled.
    poll_started = time.time()
    source = (
        "openai:/v1/organization/costs"
        if kind == "openai"
        else "anthropic:/v1/organizations/cost_report"
    )
    try:
        if kind == "openai":
            res = fetch_openai_month_costs(
                admin_key, month=m, http_get=http_get, timeout=timeout,
            )
        else:
            res = fetch_anthropic_month_costs(
                admin_key, month=m, http_get=http_get, timeout=timeout,
            )
        if state is not None:
            publish = getattr(state, "publish_report", None)
            if callable(publish):
                # The month total and the per-day buckets as one generation.
                publish(m, provider_name, total=res["reported_usd"], currency=res["currency"],
                        source=res["source"], days=res.get("days") or {},
                        fetched_at=poll_started)
            else:
                state.upsert_billing_reconcile(
                    m, provider_name, res["reported_usd"], currency=res["currency"],
                    synced_at=poll_started, error=None, source=res["source"])
        return res
    except Exception as exc:  # noqa: BLE001 - reconcile must never raise out of pollers
        safe_err = _sanitize_error(exc, (admin_key, provider_admin_api_key(cfg)))
        if state is not None:
            note = getattr(state, "record_reconcile_error", None)
            if callable(note):
                # Only the diagnostic changes; the last published report stays.
                note(m, provider_name, safe_err, source=source)
            else:
                state.upsert_billing_reconcile(m, provider_name, None, error=safe_err,
                                               source=source)
        return {"error": safe_err, "source": source}


def reconcile_all_providers(
    config: dict,
    state,
    *,
    month: str | None = None,
    http_get=_get_no_redirects,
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
    snap = _snapshot(state, m)
    spend_rows, rec_rows = snap["spend"], snap["reconcile"]
    names = sorted(set(providers_cfg.keys()) | set(spend_rows.keys()) | set(rec_rows.keys()))

    providers: dict[str, dict] = {}
    for name in names:
        cfg = providers_cfg.get(name) if isinstance(providers_cfg.get(name), dict) else {}
        r_row = rec_rows.get(name) or {}
        combined = _spend_for(snap, name)
        # The displayed spend and the budget status come from the same figure.
        budget = _budget_status(name, cfg, m, combined)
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
            "settled_report_days": combined["settled_report_days"],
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

