"""usage_readers.py — what each provider itself says about usage and balance.

`/v1/usage` counts what llmproxy served. This module asks the provider what it
bills, which is a different number: the provider's own figure is the one a bill
is made from. Each reader is one small pure function (a request description plus
a response parser); `fetch` is the one shared fetcher that enforces the safety
rules.

**The safety rules are the contract, and the tests pin them.**

* The key goes only to the host the reader is pinned to. A provider whose
  `base_url` points somewhere else gets no reader at all, because the key would
  otherwise travel to a host this code did not choose.
* HTTPS only, no redirects, a 10 s timeout, a bounded body, GET (or a documented
  read-only POST). Nothing that costs money or consumes quota.
* Only documented numeric fields survive, with a unit and a scope. A provider's
  account name, id, key suffix and raw text never reach a row.
* Unknown is null, never zero: a provider that does not report a figure is
  different from one that reports zero.
* A failure is a class (`needs_admin_key`, `scope_required`, `unavailable`,
  `invalid_data`, `stale`), never a number.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.parse

import requests

logger = logging.getLogger("llmproxy")

MAX_BODY_BYTES = 256 * 1024
TIMEOUT_S = 10
POLL_INTERVAL_S = 60 * 60
POLL_JITTER_S = 5 * 60
RETRYABLE_BACKOFF_S = 60.0
AUTH_BACKOFF_S = 24 * 3600

# The error classes a caller can branch on. Kept as strings so the report, the
# database row and the log all read the same.
NEEDS_ADMIN_KEY = "needs_admin_key"
SCOPE_REQUIRED = "scope_required"
UNAVAILABLE = "unavailable"
INVALID_DATA = "invalid_data"
STALE = "stale"


class ReaderRefused(Exception):
    """No reader for this provider: its host is not the one the reader is pinned to."""


# ---------------------------------------------------------------------------
# The sources table
# ---------------------------------------------------------------------------

# One row per provider, from the official page named in `page`. `endpoint` is
# None when the provider documents no read endpoint. `key` is the kind of
# credential the endpoint needs, `fields` the documented field names.
_SOURCES: dict[str, dict] = {}


def load_sources(path=None) -> dict:
    """Parse `usage-sources.md` (a Markdown table) into the reader table.

    The file is the artifact a person can read and check; the code reads it
    rather than carrying a second copy of the same facts.
    """
    global _SOURCES
    if _SOURCES:
        return _SOURCES
    import pathlib

    here = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parent.parent / "docs" / "USAGE_SOURCES.md"
    if not here.exists():
        _SOURCES = {}
        return _SOURCES
    for line in here.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| provider"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 10:
            continue
        name = cells[0]
        endpoint, key, fields, unit, scope, reset, page, _date, status = cells[1:10]
        _SOURCES[name] = {
            "endpoint": None if endpoint in ("", "none documented", "not checked") else endpoint,
            "key": key,
            "fields": [f.strip() for f in fields.split(",") if f.strip()],
            "unit": unit,
            "scope": scope,
            "reset": reset,
            "page": page,
            "status": status,
        }
    return _SOURCES


def sources_rows() -> dict:
    return dict(load_sources())


def provider_names() -> set:
    """Every provider key in the sidecar, which is the list that must be covered."""
    from .providers import load_data

    data = load_data() or {}
    providers = data.get("providers") or {}
    return set(providers)


# ---------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------

def _host_of(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").lower()


def _number(value):
    """A documented numeric field as a float, or None. Never a string, never zero-by-default."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _row_from(payload: dict, fields, *, unit: str, scope: str) -> dict:
    """The documented numeric fields, and nothing else from the response."""
    out = {}
    for field in fields:
        value = _number(payload.get(field))
        if value is not None:
            out[field] = value
    return {
        "metric": ",".join(sorted(out)) if out else (fields[0] if fields else ""),
        "value": out.get(fields[0]) if fields else None,
        "values": out,
        "unit": unit,
        "scope": scope,
    }


class Reader:
    """One provider's request description and response parser."""

    def __init__(self, name: str, host: str, endpoint: str, *, key_header: str = "Authorization",
                 key_prefix: str = "Bearer ", fields=(), unit: str = "unknown",
                 scope: str = "unknown", parse=None, permission: str = ""):
        self.name = name
        self.host = host
        self.endpoint = endpoint
        self.key_header = key_header
        self.key_prefix = key_prefix
        self.fields = tuple(fields)
        self.unit = unit
        self.scope = scope
        self._parse = parse
        self.permission = permission

    def headers(self, key: str) -> dict:
        return {self.key_header: f"{self.key_prefix}{key}", "Accept": "application/json"}

    def rows(self, payload) -> list:
        if self._parse is not None:
            return self._parse(payload)
        if not isinstance(payload, dict):
            raise ValueError("response is not an object")
        return [_row_from(payload, self.fields, unit=self.unit, scope=self.scope)]


# --- the individual readers -------------------------------------------------

def _openai_usage(payload) -> list:
    """OpenAI's cost report: `total_usage` is in cents of a dollar."""
    if not isinstance(payload, dict):
        raise ValueError("not an object")
    return [{
        "metric": "total_usage",
        "value": _number(payload.get("total_usage")) / 100.0
        if _number(payload.get("total_usage")) is not None else None,
        "unit": "USD",
        "scope": "organization",
    }]


def _anthropic_usage(payload) -> list:
    """Anthropic's usage and cost report: `amount.value` is in USD with a currency."""
    if not isinstance(payload, dict):
        raise ValueError("not an object")
    amount = payload.get("amount") if isinstance(payload.get("amount"), dict) else {}
    value = _number(amount.get("value"))
    return [{
        "metric": "amount.value",
        "value": value,
        "unit": amount.get("currency", "USD").lower(),
        "scope": "organization",
    }]


def _openrouter_credits(payload) -> list:
    """OpenRouter's `GET /api/v1/credits`: data.credit_total and data.usage."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise ValueError("no data object")
    return [{
        "metric": "credit_total,usage",
        "value": _number(data.get("usage")),
        "values": {"credit_total": _number(data.get("credit_total")),
                   "usage": _number(data.get("usage"))},
        "unit": "USD",
        "scope": "key",
    }]


def _nested(payload, fields):
    """Read dotted field paths (``balances.usd``, ``wallet.balance_usd``).

    A path that lands on a list takes the first element that has the rest of it,
    which is how DeepSeek's ``balance_infos`` array is documented.
    """
    out = {}
    for field in fields:
        node = payload
        for part in field.split("."):
            if isinstance(node, list):
                node = next((x for x in node if isinstance(x, dict) and part in x), None)
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        value = _number(node)
        if value is not None:
            out[field] = value
    return out


def _flat_reader(fields, unit, scope):
    """A parser for a flat JSON object with dotted or plain numeric fields."""
    def parse(payload):
        if not isinstance(payload, dict):
            raise ValueError("not an object")
        values = _nested(payload, fields)
        return [{
            "metric": ",".join(sorted(values)) if values else (fields[0] if fields else ""),
            "value": values.get(fields[0]) if fields else None,
            "values": values,
            "unit": unit,
            "scope": scope,
        }]
    return parse


# Providers whose normal key is enough, and whose endpoint is a documented read.
# Each entry pins the host from the sidecar's own base_url, so a provider
# repointed at another host is refused rather than sent the key.
_NORMAL_KEY_READERS = {
    "martllm": ("api.martllm.com", "/v1/analytics?days=30",
                ("totals.cost_usd", "totals.prompt_tokens", "totals.completion_tokens", "totals.requests"),
                "USD", "account"),
    "bai": ("api.b.ai", "/v1/balance", ("personal_balance", "team_balance",
                                         "member_quota_limit", "member_quota_used"), "credits", "account"),
    "cheaper-inference": ("api.cheaperinference.com", "/v1/usage/requests",
                          ("tokens", "billed_cost_usd"), "USD", "account"),
    "deepinfra": ("api.deepinfra.com", "/v1/me/rate_limit",
                  ("rate_limit", "tpm_rate_limit"), "requests", "key"),
    "deepseek": ("api.deepseek.com", "/user/balance",
                 ("balance_infos.total_balance", "balance_infos.granted_balance",
                  "balance_infos.topped_up_balance"), "USD", "account"),
    "hopscotch": ("api.hopscotchlabs.ai", "/v1/balance",
                  ("available_balance", "settled_balance", "outstanding_reservations"),
                  "USD", "workspace"),
    "hyperbolic": ("api.hyperbolic.ai", "/v2/customer/balance",
                   ("balanceCents", "maxOverdraftCents"), "USD", "account"),
    "novita": ("api.novita.ai", "/openapi/v1/billing/balance/detail",
               ("availableBalance", "cashBalance", "creditLimit"), "USD", "account"),
    "ollama": ("ollama.com", "/api/balance",
               ("included.balance_usd", "included.allowance_usd",
                "purchased.balance_usd"), "USD", "account"),
    "ollama-cloud": ("ollama.com", "/api/balance",
                     ("included.balance_usd", "included.allowance_usd",
                      "purchased.balance_usd"), "USD", "account"),
    "pollinations": ("gen.pollinations.ai", "/account/balance",
                     ("balance", "usage"), "credits", "account"),
    "teamorouter": ("teamorouter.com", "/v1/billing/balance",
                    ("balance.value",), "USD", "account"),
    "tokenharbor": ("tokenharbor.ai", "/api/cli/free-tier",
                    ("plan_used_pct", "used_pct"), "percent", "account"),
    "typesafe": ("api.typesafe.ai", "/v1/systemone",
                 ("usage.input_tokens", "usage.output_tokens"), "tokens", "key"),
    "venice": ("api.venice.ai", "/api/v1/billing/balance",
               ("canConsume", "balances.usd", "balances.earnedCredits"), "credits", "key"),
    "vercel": ("ai-gateway.vercel.sh", "/v1/credits",
               ("balance", "token_pass.remaining", "total_used"), "USD", "organization"),
    "xkiro": ("api.xkiro.com", "/v1/usage",
              ("wallet.balance_usd", "free_tokens.remaining"), "USD", "account"),
    "minimax": ("api.minimax.io", "/backend/account/token_plan/remains_percent",
                ("current_interval_used_percent", "current_weekly_used_percent"),
                "percent", "key"),
    "opencode-console": ("opencode.ai", "/inference/go/v1/usage",
                         ("usage.rolling.percent", "usage.weekly.percent",
                          "usage.monthly.percent"), "percent", "key"),
    # Fireworks needs the account id, which is a separate variable, so its
    # reader takes the id rather than a bare key; registered below with it.
}

# Readers whose endpoint needs more than the key: a named variable from the
# sidecar's own provider entry, read at run time.
_EXTRA_KEY_READERS = {
    "fireworks": ("api.fireworks.ai", "/v1/accounts/{account_id}/billingUsage",
                  ("serverlessCosts", "promptTokens", "completionTokens", "costNanoUsd"),
                  "USD", "account", "FIREWORKS_ACCOUNT_ID"),
}


def _register_normal_key_readers() -> None:
    """Add the normal-key readers to the table, once."""
    for name, (host, path, fields, unit, scope) in _NORMAL_KEY_READERS.items():
        _READERS[name] = Reader(
            name, host, f"https://{host}{path}", fields=fields, unit=unit, scope=scope,
            parse=_flat_reader(fields, unit, scope),
        )
    for name, (host, path, fields, unit, scope, _var) in _EXTRA_KEY_READERS.items():
        _READERS[name] = Reader(
            name, host, f"https://{host}{path}", fields=fields, unit=unit, scope=scope,
            parse=_flat_reader(fields, unit, scope),
        )


_READERS: dict[str, Reader] = {
    # TrustedRouter serves workspace credits only on its management host.
    "trustedrouter": Reader(
        "trustedrouter", "api.trustedrouter.com", "https://trustedrouter.com/v1/credits/summary",
        fields=("data.remaining",), unit="USD", scope="account",
        parse=_flat_reader(("data.remaining",), "USD", "account")),
    "openai": Reader(
        "openai", "api.openai.com", "https://api.openai.com/v1/organization/usage/completions",
        fields=("total_usage",), unit="USD", scope="organization",
        parse=_openai_usage, permission="organization usage read (Admin API key)"),
    "anthropic": Reader(
        "anthropic", "api.anthropic.com",
        "https://api.anthropic.com/v1/organization/usage/report/messages",
        fields=("amount.value",), unit="USD", scope="organization",
        parse=_anthropic_usage, permission="Organization Usage and Cost API (admin key)"),
    "openrouter": Reader(
        "openrouter", "openrouter.ai", "https://openrouter.ai/api/v1/credits",
        fields=("credit_total", "usage"), unit="USD", scope="key",
        parse=_openrouter_credits, permission="Account credits read (management key)"),
}

_register_normal_key_readers()


# Only the reader's declared fields may cross into the monitor schema.
# Keep the original field to distinguish balances and windows with the same metric.
_METRICS = {
    "balance": "personal_balance team_balance balance_infos.total_balance balance_infos.granted_balance "
               "balance_infos.topped_up_balance available_balance settled_balance balanceCents "
               "availableBalance cashBalance included.balance_usd purchased.balance_usd balance.value "
               "balances.usd wallet.balance_usd data.remaining",
    "requests": "totals.requests",
    "spent": "totals.cost_usd total_usage amount.value billed_cost_usd serverlessCosts costNanoUsd",
    "used": "member_quota_used usage outstanding_reservations total_used",
    "limit": "member_quota_limit rate_limit tpm_rate_limit maxOverdraftCents creditLimit included.allowance_usd",
    "remaining": "token_pass.remaining free_tokens.remaining",
    "used_percent": "plan_used_pct used_pct current_interval_used_percent current_weekly_used_percent "
                    "usage.rolling.percent usage.weekly.percent usage.monthly.percent",
    "total_tokens": "tokens",
    "input_total": "totals.prompt_tokens usage.input_tokens promptTokens",
    "output": "totals.completion_tokens usage.output_tokens completionTokens",
    "credits": "balances.earnedCredits credit_total",
}
_FIELD_METRIC = {field: metric for metric, fields in _METRICS.items() for field in fields.split()}


def report_values(provider: str, entry: dict):
    """Translate saved single-value and multi-value reader responses."""
    reader = _READERS.get(provider)
    values = entry.get("values")
    if not isinstance(values, dict):
        metric = entry.get("metric")
        values = {metric: entry.get("value")} if isinstance(metric, str) else {}
    for field, value in values.items():
        if not isinstance(field, str) or (reader and field not in reader.fields):
            continue
        if type(value) not in (int, float):
            continue
        try:
            if not math.isfinite(value):
                continue
        except (OverflowError, TypeError):
            # A huge integer or an unexpected numeric type must not take down
            # the whole report; the row is simply not reported.
            continue
        metric = _FIELD_METRIC.get(field, field)
        unit = entry.get("unit") or "unspecified"
        if field in ("balanceCents", "maxOverdraftCents"):
            value /= 100
        elif field == "costNanoUsd":
            value /= 1_000_000_000
        if metric in ("input_total", "output", "total_tokens") or field in (
                "free_tokens.remaining", "token_pass.remaining", "tpm_rate_limit"):
            unit = "tokens"
        elif field == "totals.requests":
            unit = "requests"
        elif field == "balances.usd":
            unit = "USD"
        elif unit in ("usd", "eur", "cny"):
            unit = unit.upper()
        yield field, metric, value, unit


def reader_for(config: dict, provider_name: str) -> Reader | None:
    """The reader for *provider_name*, or None when there is none to use.

    Raises ReaderRefused when the provider's `base_url` host is not the host the
    reader is pinned to: the key must never travel to a host this code did not
    pick. That is the one hard refusal; everything else is a reported status.
    """
    reader = _READERS.get(provider_name)
    if reader is None:
        return None
    providers = (config or {}).get("providers") or {}
    cfg = providers.get(provider_name)
    base = (cfg or {}).get("base_url") or ""
    host = _host_of(base)
    # A host with a path prefix (a gateway) still identifies the host; only a
    # different host is refused. No base_url means llmproxy talks to the
    # first-party default, which is what the reader is pinned to.
    if host and host != reader.host:
        raise ReaderRefused(
            f"{provider_name}: base_url host {host} is not the reader host {reader.host}"
        )
    return reader


# Readers whose endpoint authenticates with the provider's admin or management
# key rather than the inference key. A missing credential is needs_admin_key,
# not scope_required, so a monitor tells the operator which key to set.
_ADMIN_KEY_READERS = frozenset({"openai", "anthropic", "openrouter"})


def _key_for(config: dict, provider_name: str) -> str:
    """Never substitute an inference key for a management credential."""
    from .config import provider_admin_api_key, provider_api_key

    providers = (config or {}).get("providers") or {}
    provider = providers.get(provider_name) or {}
    if provider_name in _ADMIN_KEY_READERS:
        key = provider_admin_api_key(provider)
        return key if isinstance(key, str) and not key.startswith("${") else ""
    return provider_api_key(provider)


def _extra_for(config: dict, provider_name: str) -> dict:
    """The named variables an endpoint needs besides the key, read at run time.

    Fireworks' billing endpoint takes an account id, which is a selector and not
    a credential: it comes from ``FIREWORKS_ACCOUNT_ID`` and is never stored.
    """
    import os

    reader = _READERS.get(provider_name)
    spec = _EXTRA_KEY_READERS.get(provider_name)
    if reader is None or spec is None:
        return {}
    var = spec[5]
    value = os.environ.get(var)
    return {var: value} if value else {}


def _backoff_seconds(status: int, retry_after) -> float:
    if status in (401, 403):
        return AUTH_BACKOFF_S
    if status == 429:
        seconds = _number(retry_after)
        if seconds is not None and seconds > 0:
            return float(seconds)
    return RETRYABLE_BACKOFF_S


def fetch(config: dict, provider_name: str, key: str) -> dict:
    """One read, or a reported status. Never raises."""
    reader = reader_for(config, provider_name)
    if reader is None:
        row = load_sources().get(provider_name) or {}
        if row.get("status") == "needs_admin_key":
            return {"status": NEEDS_ADMIN_KEY, "rows": [],
                    "permission": row.get("key") or "admin key"}
        return {"status": UNAVAILABLE, "rows": [], "reason": "no reader for this provider"}
    if not key:
        if provider_name in _ADMIN_KEY_READERS:
            return {"status": NEEDS_ADMIN_KEY, "rows": [],
                    "permission": reader.permission}
        return {"status": SCOPE_REQUIRED, "rows": [], "reason": "no key configured"}
    extra = _extra_for(config, provider_name)
    url = reader.endpoint
    for name, value in extra.items():
        # The placeholder is the variable's own name in lower case with the
        # provider prefix dropped (FIREWORKS_ACCOUNT_ID -> {account_id}).
        placeholder = name.lower()
        if placeholder.startswith(provider_name + "_"):
            placeholder = placeholder[len(provider_name) + 1:]
        url = url.replace("{" + placeholder + "}", str(value))
    if "{" in url:
        # A placeholder with no value: the read cannot be made, and that is a
        # reported status rather than a call to a URL that would 404.
        return {"status": SCOPE_REQUIRED, "rows": [],
                "reason": "the endpoint needs a selector that is not set"}
    try:
        resp = requests.get(
            url, headers=reader.headers(key), timeout=TIMEOUT_S,
            allow_redirects=False, stream=True,
        )
        try:
            return _read_response(resp, reader, provider_name, key)
        finally:
            resp.close()
    except Exception as exc:  # noqa: BLE001 -- every failure is a reported status
        return {"status": UNAVAILABLE, "rows": [], "reason": _sanitize(str(exc), key)}


def _read_response(resp, reader, provider_name, key):
    status = getattr(resp, "status_code", 0)
    if 300 <= status < 400:
        return {"status": UNAVAILABLE, "rows": [],
                "reason": f"redirect refused (HTTP {status})", "backoff_s": RETRYABLE_BACKOFF_S}
    if status in (401, 403):
        return {"status": NEEDS_ADMIN_KEY, "rows": [],
                "permission": reader.permission, "backoff_s": AUTH_BACKOFF_S}
    if status == 429 or status >= 500:
        retry = resp.headers.get("Retry-After")
        return {"status": UNAVAILABLE, "rows": [], "reason": f"HTTP {status}",
                "backoff_s": _backoff_seconds(status, retry)}
    if status != 200:
        return {"status": UNAVAILABLE, "rows": [], "reason": f"HTTP {status}"}
    body = bytearray()
    for chunk in resp.iter_content(chunk_size=16384):
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            return {"status": UNAVAILABLE, "rows": [], "reason": "body too large"}
        body.extend(chunk)
    try:
        payload = json.loads(body)
    except ValueError:
        return {"status": INVALID_DATA, "rows": [], "reason": "response is not JSON"}
    try:
        rows = reader.rows(payload)
    except Exception as exc:  # noqa: BLE001 -- a parser's failure is a reported status
        return {"status": INVALID_DATA, "rows": [], "reason": _sanitize(str(exc), key)}
    return {
        "status": "ok",
        "rows": rows,
        "provider": provider_name,
        "observed_at": time.time(),
    }


def _sanitize(text: str, key: str) -> str:
    """The key never appears in an error, and the text is bounded."""
    if key:
        text = text.replace(key, "[REDACTED]")
    if len(text) > 240:
        text = text[:237] + "..."
    return text
