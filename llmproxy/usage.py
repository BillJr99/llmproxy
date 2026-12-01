"""usage.py — token + cost accounting primitives for llmproxy.

This module holds the *pure* (web-framework-free) pieces of usage tracking so
they can be unit-tested in isolation and reused by the offline scraper probe
(scripts/sources/cost_probe.py):

  * ``ModelUsage`` — a thread-safe per-model counter that tracks both requests
    (sliding 60s window + per-day) and tokens (same windows) plus lifetime
    totals and an accumulated dollar cost.
  * ``extract_usage`` / ``parse_stream_usage`` — pull the OpenAI ``usage`` block
    out of a non-streaming body or the final SSE chunk of a stream.
  * ``load_pricing_map`` / ``compute_cost`` — price a request in USD, preferring
    the provider-reported ``usage.cost`` (OpenRouter / Vercel) and otherwise
    computing it from the per-token ``pricing`` block bundled in providers.json.

Accounting is in-memory and per-process — consistent with the existing
request-count load balancer in server.py. It resets on restart.
"""

from __future__ import annotations

import collections
import datetime
import json
import math
import threading
import time

from . import providers as _providers

# ---------------------------------------------------------------------------
# Per-model usage counter
# ---------------------------------------------------------------------------

# How many recent attempts the health window keeps per model/account. Small
# enough that a provider which has recovered stops being punished quickly, large
# enough that a single failure cannot swing the success rate on its own.
HEALTH_WINDOW = 20


_default_tz: datetime.tzinfo | None = None


def set_default_timezone(tz: datetime.tzinfo | None) -> None:
    """Pin the zone the daily windows roll in. None means the process's local zone.

    Set once at startup from ``server.usage_timezone``. It exists so every
    accounting path agrees on where the day boundary is: two components
    resolving "today" independently can straddle a boundary and split a day's
    counter in half, which reads as a quota reset that never happened.
    """
    global _default_tz
    _default_tz = tz


def day_key(tz: datetime.tzinfo | None = None) -> str:
    """The calendar date an observation belongs to, e.g. ``'2026-09-21'``.

    A date rather than a timestamp, deliberately. The daily windows used to
    track a float ``_day_start`` (local midnight) and roll when
    ``now >= _day_start + 86400`` — which is not next local midnight on a day
    that gains or loses an hour to DST. A 23-hour day rolled an hour late, so
    the first hour of the new day was metered against the old one; a 25-hour day
    rolled an hour early. The window then re-aligned, because ``_day_start`` was
    re-derived from the calendar at the moment of rollover — so the error was
    bounded to one boundary, twice a year, rather than accumulating.

    Bounded is not harmless: an hour of a new day charged against yesterday's
    ``free_limits`` allowance can exhaust a quota that the provider has in fact
    already reset, and it does so at a boundary nobody is watching.

    Comparing calendar dates has no such failure mode. A day rolls when the date
    changes, whatever the offset did in between, and it needs no arithmetic that
    assumes every day is 86400 seconds long.
    """
    return datetime.datetime.now(tz if tz is not None else _default_tz).date().isoformat()


class ModelUsage:
    """Thread-safe request + token + cost accounting for one upstream model.

    The request-count behavior is a superset of the original counter: calling
    ``record(requests=1)`` with no token arguments reproduces the old sliding
    60-second / per-day request windows exactly. Token windows mirror the
    request windows so the load balancer can honor tokens_per_minute /
    tokens_per_day the same way it honors requests_per_minute / _per_day.
    """

    __slots__ = (
        "_lock",
        "_minute_ts", "_day_count", "_day_key",            # request windows
        "_minute_tokens", "_day_tokens",                    # token windows
        "_lifetime_requests", "_lifetime_prompt",
        "_lifetime_completion", "_lifetime_total",
        "_lifetime_cost", "_cost_sources",
        "_lifetime_cache_read", "_lifetime_cache_creation",
        "_unpriced_requests", "_unpriced_tokens",
        "_outcomes", "_latencies",                          # health windows
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._minute_ts: collections.deque = collections.deque()
        self._day_count: int = 0
        self._day_key: str = day_key()
        self._minute_tokens: collections.deque = collections.deque()  # (mono_ts, tokens)
        self._day_tokens: int = 0
        self._lifetime_requests: int = 0
        self._lifetime_prompt: int = 0
        self._lifetime_completion: int = 0
        self._lifetime_total: int = 0
        self._lifetime_cost: float = 0.0
        self._cost_sources: dict[str, int] = {}
        self._lifetime_cache_read: int = 0
        self._lifetime_cache_creation: int = 0
        self._unpriced_requests: int = 0
        self._unpriced_tokens: int = 0
        # Rolling health windows, bounded so a long-lived process cannot grow
        # them without limit. Deliberately separate from the quota windows: quota
        # is time-based (what a provider will still let me send), health is
        # attempt-based (whether the last N attempts actually worked).
        self._outcomes: collections.deque = collections.deque(maxlen=HEALTH_WINDOW)
        self._latencies: collections.deque = collections.deque(maxlen=HEALTH_WINDOW)

    def record(
        self,
        *,
        requests: int = 0,
        prompt: int = 0,
        completion: int = 0,
        total: int = 0,
        cost: float = 0.0,
        cost_source: str | None = None,
        cache_read: int = 0,
        cache_creation: int = 0,
        unpriced: bool = False,
    ) -> None:
        """Accumulate one observation.

        Requests and tokens are recorded independently so the streaming path can
        count the request up front (for load balancing) and add the token totals
        later, once the final SSE chunk has been parsed.
        """
        now_mono = time.monotonic()
        with self._lock:
            today = day_key()
            if today != self._day_key:
                self._day_key = today
                self._day_count = 0
                self._day_tokens = 0
            if requests:
                self._day_count += requests
                self._lifetime_requests += requests
                for _ in range(requests):
                    self._minute_ts.append(now_mono)
            if total or prompt or completion:
                self._minute_tokens.append((now_mono, total))
                self._day_tokens += total
                self._lifetime_prompt += prompt
                self._lifetime_completion += completion
                self._lifetime_total += total
            if cost:
                self._lifetime_cost += cost
            self._lifetime_cache_read += cache_read or 0
            self._lifetime_cache_creation += cache_creation or 0
            if cost_source:
                self._cost_sources[cost_source] = self._cost_sources.get(cost_source, 0) + 1
            if unpriced:
                self._unpriced_requests += 1
                self._unpriced_tokens += total or (prompt + completion)

    def record_outcome(self, ok: bool, latency_ms: float | None = None) -> None:
        """Record whether one upstream attempt succeeded, and how long it took.

        Kept separate from ``record`` because the two answer different questions
        and are called at different times: ``record`` meters quota against a
        provider's published limits, while this meters whether the provider is
        actually working. A streaming request counts its outcome when the stream
        is committed, long before its token totals are known.

        Only failures *the upstream is responsible for* should reach here — see
        ``server._is_upstream_failure``. Counting a client disconnect would let
        one cancelled stream cascade into a provider-wide demotion.
        """
        with self._lock:
            self._outcomes.append(bool(ok))
            if latency_ms is not None and latency_ms >= 0:
                self._latencies.append(float(latency_ms))

    def health_snapshot(self) -> tuple[float, float, int]:
        """Return (success_rate, avg_latency_ms, samples) over the health window.

        ``success_rate`` is 1.0 and ``avg_latency_ms`` 0.0 when nothing has been
        recorded, so an unused candidate reads as healthy rather than as failing.
        Callers must still gate on ``samples`` before trusting the rate — see
        ``server._health_score``.
        """
        with self._lock:
            samples = len(self._outcomes)
            if not samples:
                return 1.0, 0.0, 0
            rate = sum(1 for ok in self._outcomes if ok) / samples
            avg_latency = (sum(self._latencies) / len(self._latencies)) if self._latencies else 0.0
            return rate, avg_latency, samples

    def snapshot(self) -> tuple[int, int]:
        """Return (requests_last_60s, requests_today), pruning stale entries."""
        now_mono = time.monotonic()
        with self._lock:
            if day_key() != self._day_key:
                return 0, 0
            cutoff = now_mono - 60.0
            while self._minute_ts and self._minute_ts[0] < cutoff:
                self._minute_ts.popleft()
            return len(self._minute_ts), self._day_count

    def token_snapshot(self) -> tuple[int, int]:
        """Return (tokens_last_60s, tokens_today), pruning stale entries."""
        now_mono = time.monotonic()
        with self._lock:
            if day_key() != self._day_key:
                return 0, 0
            cutoff = now_mono - 60.0
            while self._minute_tokens and self._minute_tokens[0][0] < cutoff:
                self._minute_tokens.popleft()
            tokens_min = sum(t for _, t in self._minute_tokens)
            return tokens_min, self._day_tokens

    def cost_snapshot(self) -> dict:
        """Return lifetime totals for the usage report."""
        with self._lock:
            return {
                "requests": self._lifetime_requests,
                "prompt_tokens": self._lifetime_prompt,
                "completion_tokens": self._lifetime_completion,
                "total_tokens": self._lifetime_total,
                "cost": round(self._lifetime_cost, 8),
                "cost_sources": dict(self._cost_sources),
                "cache_read_tokens": self._lifetime_cache_read,
                "cache_creation_tokens": self._lifetime_cache_creation,
                "unpriced_requests": self._unpriced_requests,
                "unpriced_tokens": self._unpriced_tokens,
            }


# ---------------------------------------------------------------------------
# usage-block extraction
# ---------------------------------------------------------------------------


def _coerce_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _finite_cost(value) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except OverflowError:
        return None
    return cost if math.isfinite(cost) else None


def _coerce_cost(usage: dict) -> float | None:
    """Return a provider-reported USD cost when present, else None.

    OpenRouter returns ``usage.cost``; some gateways nest it under
    ``usage.cost_details.upstream_inference_cost`` or report ``total_cost``.
    """
    for key in ("cost", "total_cost"):
        cost = _finite_cost(usage.get(key))
        if cost is not None:
            return cost
    details = usage.get("cost_details")
    if isinstance(details, dict):
        for key in ("upstream_inference_cost", "total_cost"):
            cost = _finite_cost(details.get(key))
            if cost is not None:
                return cost
    return None


def _extract_reasoning_tokens(usage: dict) -> int:
    """Return non-negative reasoning token count from OpenAI/Anthropic/Gemini usage shapes."""
    direct = _coerce_int(usage.get("reasoning_tokens"))
    if direct > 0:
        return direct
    for details_key in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(details_key)
        if isinstance(details, dict):
            n = _coerce_int(details.get("reasoning_tokens"))
            if n > 0:
                return n
    return 0


def extract_usage(body) -> dict | None:
    """Parse an OpenAI ``usage`` object from a response body.

    *body* may be raw bytes/str (a JSON response) or an already-decoded dict.
    Returns a normalized dict with ``prompt_tokens`` / ``completion_tokens`` /
    ``total_tokens`` (ints) and, when the provider reported it, a float
    ``cost``. Returns ``None`` for any shape that does not carry usage — this is
    deliberately defensive so a malformed upstream body never raises.
    """
    if body is None:
        return None
    obj = body
    if isinstance(obj, (bytes, bytearray, str)):
        try:
            obj = json.loads(obj)
        except (ValueError, TypeError):
            return None
    if not isinstance(obj, dict):
        return None
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt = _coerce_int(usage.get("prompt_tokens"))
    completion = _coerce_int(usage.get("completion_tokens"))
    reasoning = _extract_reasoning_tokens(usage)
    total = _coerce_int(usage.get("total_tokens")) or (prompt + completion)
    cost = _coerce_cost(usage)
    if not (prompt or completion or total or reasoning) and cost is None:
        # An empty/zero usage block carries no information. A provider-reported
        # cost does, even with no token counters, so it is kept on its own.
        return None
    out = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
    if cost is not None:
        out["cost"] = cost
    from .caching import cache_counters
    read, written = cache_counters(usage)
    if read:
        out["cache_read_tokens"] = read
    if written:
        out["cache_creation_tokens"] = written
        breakdown = usage.get("cache_creation")
        if isinstance(breakdown, dict):
            one_hour = _coerce_int(breakdown.get("ephemeral_1h_input_tokens"))
            if one_hour:
                out["cache_creation_1h_tokens"] = one_hour
    if reasoning > 0:
        out["reasoning_tokens"] = reasoning
    return out


def parse_stream_usage(tail: bytes | str) -> dict | None:
    """Scan the tail of an SSE byte stream for a chunk carrying ``usage``.

    OpenAI-style streams emit the usage block in the final ``data:`` event
    (before ``data: [DONE]``) when ``stream_options.include_usage`` is set.
    We scan ``data:`` lines from the end and return the first that yields a
    usage object.
    """
    if not tail:
        return None
    if isinstance(tail, (bytes, bytearray)):
        try:
            text = bytes(tail).decode("utf-8", errors="ignore")
        except Exception:
            return None
    else:
        text = tail
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if not data or data == "[DONE]":
            continue
        usage = extract_usage(data)
        if usage is not None:
            return usage
    return None


# ---------------------------------------------------------------------------
# pricing map + cost computation
# ---------------------------------------------------------------------------

_pricing_cache: dict[str, tuple[float, float]] | None = None
_detailed_pricing_cache: dict[str, _providers.PricingEntry] | None = None
_pricing_cache_ts: float = 0.0
_detailed_pricing_cache_ts: float = 0.0
_pricing_lock = threading.Lock()
_PRICING_TTL = 300.0


def load_pricing_map(data: dict | None = None, *, force: bool = False) -> dict[str, tuple[float, float]]:
    """Return ``provider/model`` (lowercased) -> (input_cost, output_cost) per token.

    Built from the top-level ``pricing`` and ``pricing_overrides`` blocks of
    providers.json. Cached in-process for a short TTL so the hot request path
    never re-reads the file. Pass *data* to bypass the file (used by tests);
    pass ``force=True`` to refresh the cache.
    """
    global _pricing_cache, _pricing_cache_ts
    if data is not None:
        return _providers.get_pricing_map(data)
    now = time.monotonic()
    with _pricing_lock:
        if not force and _pricing_cache is not None and (now - _pricing_cache_ts) < _PRICING_TTL:
            return _pricing_cache
        try:
            _pricing_cache = _providers.get_pricing_map(_providers.load_data())
        except Exception:
            _pricing_cache = {} if _pricing_cache is None else _pricing_cache
        _pricing_cache_ts = now
        return _pricing_cache


def load_detailed_pricing_map(
    data: dict | None = None, *, force: bool = False
) -> dict[str, _providers.PricingEntry]:
    """Return ``provider/model`` (lowercased) -> PricingEntry with cache rates."""
    global _detailed_pricing_cache, _detailed_pricing_cache_ts
    if data is not None:
        return _providers.get_detailed_pricing_map(data)
    now = time.monotonic()
    with _pricing_lock:
        if (
            not force
            and _detailed_pricing_cache is not None
            and (now - _detailed_pricing_cache_ts) < _PRICING_TTL
        ):
            return _detailed_pricing_cache
        try:
            _detailed_pricing_cache = _providers.get_detailed_pricing_map(
                _providers.load_data()
            )
        except Exception:
            _detailed_pricing_cache = (
                {} if _detailed_pricing_cache is None else _detailed_pricing_cache
            )
        _detailed_pricing_cache_ts = now
        return _detailed_pricing_cache


def _cache_write_1h_tokens(usage: dict) -> int:
    """Tokens written to the 1-hour prompt cache, from any usage shape we keep."""
    direct = _coerce_int(usage.get("cache_creation_1h_tokens"))
    if direct:
        return direct
    breakdown = usage.get("cache_creation")
    if isinstance(breakdown, dict):
        return _coerce_int(breakdown.get("ephemeral_1h_input_tokens"))
    return 0


def _rates_for_prompt(entry, prompt_tokens: int) -> tuple[float, float, float, float, float]:
    """``(input, output, cache_read, cache_write_5m, cache_write_1h)`` for this request.

    Picks the highest long-context tier whose threshold the prompt is over (both
    OpenAI and Anthropic price the whole request at the tier). Missing rates
    never fall back to something cheaper: a cache read rate the entry does not
    give is charged at the input rate, a cache write rate at 1.25x input, and a
    1-hour cache write with no published rate at max(5-minute write, 2x input),
    Anthropic's documented multiplier.
    """
    in_rate = entry.input
    out_rate = entry.output
    read_rate = entry.cache_read
    write_rate = entry.cache_write
    write_1h_rate = getattr(entry, "cache_write_1h", None)
    for tier in getattr(entry, "tiers", ()) or ():
        if prompt_tokens > tier.threshold:
            tier_in = tier.input if tier.input is not None else in_rate
            in_rate = tier_in
            out_rate = tier.output if tier.output is not None else out_rate
            read_rate = tier.cache_read if tier.cache_read is not None else tier_in
            write_rate = tier.cache_write if tier.cache_write is not None else None
            write_1h_rate = tier.cache_write_1h if tier.cache_write_1h is not None else None
    if read_rate is None:
        read_rate = in_rate
    if write_rate is None:
        write_rate = in_rate * 1.25  # the 5-minute write multiplier both providers use
    if write_1h_rate is None:
        write_1h_rate = max(write_rate, 2.0 * in_rate)
    return in_rate, out_rate, read_rate, write_rate, write_1h_rate


def compute_cost(
    provider: str,
    model: str,
    usage: dict | None,
    pricing: dict | None,
) -> tuple[float, str]:
    """Return (cost_usd, source).

    Preference order:
      1. ``provider`` - the upstream reported ``usage.cost`` directly.
      2. ``computed`` - priced from *pricing* (uncached input, cache read,
         cache write, and output + reasoning tokens).
      3. ``unknown`` - no cost signal available; returns (0.0, "unknown").
    """
    if not usage:
        return 0.0, "unknown"
    reported = _finite_cost(usage.get("cost"))
    if reported is not None:
        return reported, "provider"
    if pricing:
        entry = _providers.lookup_pricing(provider, model, pricing)
        if entry is not None:
            prompt = max(0, _coerce_int(usage.get("prompt_tokens")))
            completion = max(0, _coerce_int(usage.get("completion_tokens")))
            total = max(0, _coerce_int(usage.get("total_tokens")))
            cache_read = max(0, _coerce_int(usage.get("cache_read_tokens")))
            cache_write = max(0, _coerce_int(usage.get("cache_creation_tokens")))
            if not (cache_read or cache_write):
                from .caching import cache_counters
                cr, cw = cache_counters(usage)
                cache_read = max(0, cr)
                cache_write = max(0, cw)
            reasoning_seen = _extract_reasoning_tokens(usage)
            if prompt == 0 and completion == 0 and reasoning_seen == 0:
                # No split at all (zero counters, or only a total): pricing it
                # as input, or as nothing, would under-count. Report it as
                # unknown so the caller charges the conservative estimate.
                return 0.0, "unknown"
            if completion == 0 and reasoning_seen == 0 and total > prompt:
                # Output count missing but the total says there was output.
                completion = total - prompt
            elif prompt == 0 and total > completion + reasoning_seen:
                # Input count missing but the total says there was input.
                prompt = total - completion - reasoning_seen
            uncached_in = max(0, prompt - cache_read - cache_write)
            write_1h = min(cache_write, max(0, _cache_write_1h_tokens(usage)))
            write_5m = cache_write - write_1h
            in_rate, out_rate, read_rate, write_rate, write_1h_rate = _rates_for_prompt(
                entry, prompt,
            )
            reasoning = _extract_reasoning_tokens(usage)
            if reasoning > 0:
                if completion == 0:
                    billable_out = reasoning
                elif total >= prompt + completion + reasoning:
                    # Standalone reasoning bucket not yet counted in completion_tokens.
                    billable_out = completion + reasoning
                else:
                    # OpenAI-style: completion_tokens already includes reasoning_tokens.
                    billable_out = max(completion, reasoning)
            else:
                billable_out = completion
            try:
                cost = (
                    uncached_in * in_rate
                    + cache_read * read_rate
                    + write_5m * write_rate
                    + write_1h * write_1h_rate
                    + billable_out * out_rate
                )
            except OverflowError:
                return 0.0, "unknown"
            finite_cost = _finite_cost(cost)
            if finite_cost is not None:
                return finite_cost, "computed"
    return 0.0, "unknown"
