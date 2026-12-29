"""Mutable routing state, behind one interface.

Every piece of state the routing layer accumulates at runtime — quota counters,
health windows, saturation cooldowns, learned capability gaps, oversize
watermarks, conversation affinity pins, the failure ring — used to live as a
module-level dict in ``server.py`` with its own ``threading.Lock``. Ten globals,
eight locks, no single place to look.

That works while there is one process. It is also the reason ``server.workers``
defaults to 1: none of it is shared, so a second worker counts free-tier quotas a
second time and never sees the first worker's cooldowns.

This module puts all of it behind one interface so the storage can change without
the ~80 call sites changing. Today there is one implementation, ``InMemoryState``,
which holds exactly the same dicts under exactly the same locks and is therefore
bit-identical to what came before. A cross-process implementation slots in beside
it without touching ``server.py`` again.

**The accessors in server.py keep their names and signatures.** They keep their
policy too — key construction, config reads, the log lines — and delegate only
storage. That split is deliberate: it keeps this module free of config and
logging dependencies, which is what makes it testable in isolation and what will
let a second implementation be checked against this one for identical behaviour.

**Clocks do not cross the interface.** Callers pass a TTL (``cooldown_s``), never
an expiry, and read back a decided answer (``is_saturated``), never a timestamp.
``InMemoryState`` uses ``time.monotonic()`` internally, so it stays immune to
system clock jumps; an implementation shared between processes has to store wall
clock instead, because that is the only clock two processes agree on. Neither
fact is visible from outside.
"""

from __future__ import annotations

import contextlib
import datetime
import logging
import math
import re
import threading
import time
from collections import deque
from typing import NamedTuple, Protocol, runtime_checkable

from .usage import ModelUsage

_AMOUNT_KEYS = ("computed_cost", "conservative_cost", "unpriced_requests", "unpriced_tokens")


def _zero_amounts() -> dict:
    return {"computed_cost": 0.0, "conservative_cost": 0.0,
            "unpriced_requests": 0, "unpriced_tokens": 0}


def _add_amounts(row: dict, amounts: dict) -> None:
    for k in _AMOUNT_KEYS:
        row[k] = (row.get(k) or 0) + (amounts.get(k) or 0)


@contextlib.contextmanager
def _bounded_wait(ledger, busy_ms: int | None):
    """Temporarily shorten this thread's SQLite busy timeout on *ledger*."""
    conn = None
    if busy_ms is not None:
        with contextlib.suppress(Exception):
            conn = ledger._conn()
            conn.execute(f"PRAGMA busy_timeout={int(busy_ms)}")
    try:
        yield
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.execute(f"PRAGMA busy_timeout={int(BILLING_BUSY_TIMEOUT_S * 1000)}")


def _bucket_day_for(month: str, day: str | None) -> str | None:
    """The day bucket for spend in *month*: the given day, else today, if in that month.

    A day outside the month (a caller that named a month but no day, near a
    month boundary) gets no day bucket; that spend still counts in the month
    total, where reconciliation treats it as uncovered.
    """
    day = day or utc_day()
    return day if isinstance(day, str) and day.startswith(month + "-") else None


def _split_usage_key(key: str) -> tuple[str, str, str]:
    """(provider, account label, model) from a usage key; account "" when unscoped.

    The same grammar ``server._usage_key`` writes: ``provider/model`` or
    ``provider#account/model``. Kept here so the ledger can be keyed without
    importing the server.
    """
    provider_part, _, model = key.partition("/")
    provider, sep, account = provider_part.partition("#")
    return provider, (account if sep else ""), model


def _group_days(daily: dict, month: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for (day, prov), amt in daily.items():
        if day.startswith(month):
            out.setdefault(prov, {})[day] = dict(amt)
    return out


def utc_day(ts: float | None = None) -> str:
    """The UTC calendar day ``YYYY-MM-DD`` of *ts* (default now)."""
    t = time.time() if ts is None else float(ts)
    return datetime.datetime.fromtimestamp(t, datetime.UTC).strftime("%Y-%m-%d")


# The ledger keeps this many UTC days. The persisted prune in ``flush_usage``
# and the buffer prune below use this one number, so a buffered row and a
# stored row are always kept or dropped together.
_LEDGER_RETENTION_DAYS = 400


def ledger_cutoff_day() -> str:
    """The oldest UTC day the ledger keeps, as ``YYYY-MM-DD``.

    The same expression the persisted flush deletes with. ISO day strings
    compare in calendar order, so a buffer row with ``day <`` this value is
    exactly a row the stored prune would have removed.
    """
    return (datetime.datetime.now(datetime.UTC).date()
            - datetime.timedelta(days=_LEDGER_RETENTION_DAYS)).isoformat()

# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

class UsageRow(NamedTuple):
    """Everything the ordering passes need about one metered credential.

    A NamedTuple rather than a frozen dataclass, for a measured reason: the
    ordering passes build one of these per candidate, and a frozen dataclass
    constructs through object.__setattr__ per field where a tuple subclass is
    built in C. On a thousand-candidate pool that difference was enough to make
    the single-worker path slower than the direct dict access it replaced --
    which is exactly what this interface promised not to do. See
    scripts/bench_state.py.
    """

    req_min: int = 0
    req_day: int = 0
    tok_min: int = 0
    tok_day: int = 0
    success_rate: float = 1.0
    avg_latency_ms: float = 0.0
    health_samples: int = 0


# An untried candidate: healthy-looking but unsampled, which is what callers
# gate on. A success_rate of 1.0 over zero samples means "no evidence", not
# "proven good".
EMPTY_ROW = UsageRow()


class StateSnapshot(Protocol):
    """One request's view of the state the ordering passes read.

    This exists for one reason. The three ordering passes call the accessors
    once per candidate -- roughly a thousand reads on a large free pool, against
    about four writes -- and with in-process dicts those are lookups. Against a
    database they would be a thousand queries, so the reads are taken in bulk,
    once, and every accessor reads from the result.

    The in-process backend returns a live view rather than a copy, so it keeps
    paying exactly what it paid before: a dict lookup and one attribute hop.
    """

    def row(self, key: str) -> UsageRow: ...
    def is_saturated(self, key: str) -> bool: ...


class _LiveSnapshot:
    """A view straight onto the in-process dicts. No copying, no extra locking.

    Rows are memoized for the life of the snapshot, which is one request. The
    ordering passes ask for requests, tokens and health for the same candidate
    in succession, so without this each of those built its own row and the
    default single-worker path would pay MORE than it did before the interface
    existed -- measurably so on a large pool (see scripts/bench_state.py). Any
    write drops the whole snapshot, so a memo cannot go stale within a request.
    """

    __slots__ = ("_backend", "_rows")

    def __init__(self, backend) -> None:
        self._backend = backend
        self._rows: dict[str, UsageRow] = {}

    def row(self, key: str) -> UsageRow:
        row = self._rows.get(key)
        if row is None:
            row = self._backend.usage_row(key)
            self._rows[key] = row
        return row

    def is_saturated(self, key: str) -> bool:
        return self._backend.is_saturated(key)


class _MaterializedSnapshot:
    """A point-in-time copy, for a backend where each read costs a query."""

    __slots__ = ("_rows", "_saturated")

    def __init__(self, rows: dict, saturated: frozenset) -> None:
        self._rows = rows
        self._saturated = saturated

    def row(self, key: str) -> UsageRow:
        return self._rows.get(key, EMPTY_ROW)

    def is_saturated(self, key: str) -> bool:
        return key in self._saturated


@runtime_checkable
class SharedState(Protocol):
    """Storage for everything the routing layer learns while running.

    Implementations own *storage* semantics — a watermark keeps the minimum, a
    capability gap is a set union, a cooldown expires — and nothing else. They do
    not read config, log, or construct keys.
    """

    kind: str

    # — usage, tokens and health (one metered credential per key) —
    def record_usage(self, key: str, *, requests: int = 0, prompt: int = 0,
                     completion: int = 0, total: int = 0, cost: float = 0.0,
                     cost_source: str | None = None, cache_read: int = 0,
                     cache_creation: int = 0, unpriced: bool = False) -> None: ...
    def record_outcome(self, key: str, ok: bool,
                       latency_ms: float | None = None) -> None: ...
    def usage_snapshot(self, key: str) -> tuple[int, int]: ...
    def token_snapshot(self, key: str) -> tuple[int, int]: ...
    def health_snapshot(self, key: str) -> tuple[float, float, int]: ...
    def usage_row(self, key: str) -> UsageRow: ...
    def snapshot(self) -> StateSnapshot: ...
    def usage_rows(self) -> list[tuple[str, dict]]: ...
    def reset_usage(self) -> str: ...
    @property
    def usage_since(self) -> str: ...

    # — the durable per-day usage ledger —
    def record_ledger(self, key: str, *, requests: int = 0, failed: int = 0,
                      usage_less: int = 0, prompt: int = 0, completion: int = 0,
                      total: int = 0, cost: float = 0.0,
                      cost_sources: dict | None = None) -> None: ...
    def flush_usage(self, *, force: bool = False) -> None: ...
    def usage_ledger_rows(self, since_day: str | None = None) -> list[dict]: ...
    @property
    def usage_write_error(self) -> str | None: ...
    def record_rate_limits(self, provider: str, account_id: str | None,
                           headers: dict) -> None: ...
    def rate_limits(self, provider: str | None = None,
                    account_id: str | None = None) -> dict: ...
    def record_usage_reader(self, provider: str, state: dict) -> None: ...
    def usage_reader_rows(self) -> dict: ...

    # -- believed-free models observed reporting a cost --
    def flag_paid_free(self, key: str, cost: float, source: str) -> bool: ...
    def paid_free_flags(self) -> dict[str, dict]: ...

    # -- monthly budget spend & billing reconciliation --
    def record_monthly_spend(
        self, month: str, provider: str, *,
        computed_cost: float = 0.0, conservative_cost: float = 0.0,
        unpriced_requests: int = 0, unpriced_tokens: int = 0,
    ) -> None: ...
    def monthly_spend_rows(self, month: str) -> dict[str, dict]: ...
    def upsert_billing_reconcile(
        self, month: str, provider: str, reported_cost: float | None, *,
        currency: str = "usd", synced_at: float | None = None,
        error: str | None = None, source: str = "",
        local_at_sync: float | None = None,
    ) -> None: ...
    def billing_reconcile_rows(self, month: str) -> dict[str, dict]: ...

    # — saturation cooldowns —
    def mark_saturated(self, key: str, cooldown_s: float) -> None: ...
    def is_saturated(self, key: str) -> bool: ...
    def reset_saturation(self) -> None: ...

    # — oversize watermarks —
    def record_oversize(self, key: str, size_bytes: int) -> None: ...
    def is_oversize(self, key: str, size_bytes: int) -> bool: ...
    def has_oversize(self) -> bool: ...
    def clear_oversize_at(self, key: str, size_bytes: int) -> bool: ...
    def reset_oversize(self) -> None: ...

    # — learned capability gaps —
    def record_capability_gap(self, key: str, cap: str) -> bool: ...
    def capability_gaps(self, key: str) -> set[str]: ...
    def reset_capability_gaps(self) -> None: ...

    # — conversation affinity pins —
    def record_affinity(self, akey: str, provider: str, model: str) -> None: ...
    def affinity_target(self, akey: str) -> tuple[str, str] | None: ...
    def affinity_count(self) -> int: ...
    def reset_affinity(self) -> None: ...

    # — Responses conversation store (previous_response_id) —
    def store_response(self, response_id: str, messages: list[dict]) -> bool: ...
    def load_response(self, response_id: str) -> list[dict] | None: ...
    def delete_response(self, response_id: str) -> bool: ...
    def clear_responses(self) -> None: ...

    # — diagnostics —
    def diagnostics(self) -> dict: ...

    # — derived-cache invalidation —
    def bump_cache_epoch(self) -> None: ...
    def cache_epoch(self) -> int: ...

    # — cross-process single-flight —
    def acquire_lease(self, job: str, ttl_s: float) -> str | None: ...
    def renew_lease(self, job: str, token: str, ttl_s: float) -> bool: ...
    def release_lease(self, job: str, token: str) -> None: ...
    def leases(self) -> list[dict]: ...

    # — failure ring —
    def record_failure(self, record: dict) -> None: ...
    def failure_records(self, since_ts: float | None = None) -> list[dict]: ...
    def reset_failures(self) -> None: ...


# ---------------------------------------------------------------------------
# Bounds, carried here with the storage they bound
# ---------------------------------------------------------------------------

# The longest a cooldown may last. Also the clamp a shared backend applies on
# READ: a backward system-clock jump would otherwise leave an absolute deadline
# far in the future, cooling a healthy candidate indefinitely. Clamping bounds
# that to one window, and a forward jump only ends a cooldown early — which is
# the safe direction, since the next 429 re-establishes it.
MAX_SATURATION_COOLDOWN_S: float = 3600.0

AFFINITY_PIN_MAX: int = 2048
AFFINITY_PIN_TTL_S: float = 6 * 60 * 60
# The Responses API keeps conversation state server-side, so a client may send
# only its newest turn and reference the rest by id. This is the one place
# llmproxy holds conversation data, and it stays modest about it.
MAX_STORED_RESPONSES: int = 256
# Entries a client has not followed up on for this long are dropped on the
# next save or read, beside the count cap.
STORE_UNUSED_TTL_S: int = 2 * 3600
# Fallback whole-store cap in MB when the config carries no usable value.
STORE_MAX_MB_DEFAULT: int = 64


def _parse_store_settings(server_cfg: dict) -> tuple[bool, tuple[str, ...], int]:
    """Strictly parse the conversation-store settings.

    Returns ``(enabled, client_prefixes, max_bytes)``. Raises ValueError
    naming the bad setting, so startup can refuse it clearly.
    """
    raw_enabled = server_cfg.get("store_responses", False)
    if not isinstance(raw_enabled, bool):
        raise ValueError(
            f"server.store_responses must be true or false, got {raw_enabled!r}.")
    raw_for = server_cfg.get("store_responses_for", [])
    if raw_for is None:
        raw_for = []
    if not isinstance(raw_for, list) or not all(isinstance(v, str) for v in raw_for):
        raise ValueError(
            "server.store_responses_for must be a list of client names, "
            f"got {raw_for!r}.")
    raw_mb = server_cfg.get("store_responses_max_mb", STORE_MAX_MB_DEFAULT)
    try:
        max_mb = int(raw_mb)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "server.store_responses_max_mb must be a positive number of "
            f"megabytes, got {raw_mb!r}.") from e
    if max_mb <= 0:
        raise ValueError(
            "server.store_responses_max_mb must be a positive number of "
            f"megabytes, got {raw_mb!r}.")
    return raw_enabled, tuple(v.lower() for v in raw_for), max_mb * 1024 * 1024


def validate_store_settings(server_cfg: dict) -> None:
    """Fail a bad store setting loudly at startup. See _parse_store_settings."""
    _parse_store_settings(server_cfg)


def store_limits(server_cfg: dict | None = None) -> tuple[bool, tuple[str, ...], int]:
    """Coerced store settings; defaults on bad values.

    With a config block given (the request path, which already holds it),
    that block is used. Without one, the current config file is read.
    Startup validation reports bad values and refuses to boot; a config that
    changes under a running server falls back to the defaults here instead
    of failing requests.
    """
    if server_cfg is None:
        try:
            from .config import load_config
            server_cfg = load_config().get("server", {})
        except Exception:  # noqa: BLE001 -- no config, no store
            server_cfg = {}
    try:
        return _parse_store_settings(server_cfg if isinstance(server_cfg, dict) else {})
    except ValueError:
        return False, (), STORE_MAX_MB_DEFAULT * 1024 * 1024


def store_client_allowed(user_agent: str | None, prefixes: tuple[str, ...]) -> bool:
    """Whether a client may keep transcripts while storing is off by default.

    Matches the start of the User-Agent before "/", case-insensitive.
    """
    if not prefixes:
        return False
    name = (user_agent or "").split("/", 1)[0].strip().lower()
    return any(name.startswith(p) for p in prefixes if p)

FAILURE_LOG_MAX: int = 250
FAILURE_LOG_TTL_S: float = 6 * 60 * 60


# ---------------------------------------------------------------------------
# In-process implementation
# ---------------------------------------------------------------------------

class _StoredTranscript(NamedTuple):
    """One kept conversation: compressed bytes plus its timestamps.

    ``size`` is the compressed length, which is what the size cap measures.
    """

    data: bytes
    stored_at: float
    last_used: float

    @property
    def size(self) -> int:
        return len(self.data)

class InMemoryState:
    """Today's behaviour: the same dicts, under the same locks, in one object.

    Every method below is the body that used to sit in ``server.py``, moved
    verbatim. The per-registry locks are kept separate rather than merged into
    one: they guard unrelated maps touched at very different rates, and a single
    lock would serialise the health window against the failure ring for no
    reason.
    """

    kind = "memory"

    def __init__(self) -> None:
        self._usage: dict[str, ModelUsage] = {}
        self._usage_lock = threading.Lock()
        self._usage_since: str = datetime.datetime.now(datetime.UTC).isoformat()

        # Usage rows not yet written to the ledger, keyed by the same tuple as
        # the ledger's primary key. A batch so the request path costs one dict
        # update per call and the disk write happens on a timer instead.
        self._ledger_buffer: dict[tuple, dict] = {}
        self._ledger_buffer_lock = threading.Lock()
        self._ledger_last_flush: float = 0.0
        self._usage_write_error: str | None = None
        # The UTC day the buffer was last pruned on. Pruning rescans the whole
        # buffer, so it runs when the day changes rather than on every tick.
        self._ledger_pruned_day: str | None = None
        self._ledger_cutoff = ""
        self._rate_limits: dict[tuple[str, str], dict] = {}
        self._rate_limit_lock = threading.Lock()
        self._reader_state: dict[str, dict] = {}
        self._reader_state_lock = threading.Lock()

        self._paid_free: dict[str, dict] = {}
        self._paid_free_lock = threading.Lock()

        self._monthly_spend: dict[tuple[str, str], dict] = {}
        self._billing_reconcile: dict[tuple[str, str], dict] = {}
        self._billing_lock = threading.Lock()
        # A durable ledger for month-to-date spend, attached by get_backend()
        # whatever the worker count, so budgets survive a restart. None keeps
        # the rows in this process only (tests, or an unwritable state dir).
        self._billing_ledger: BillingLedger | None = None
        # Spend the ledger could not take yet (a busy or failing write). It is
        # added to every read, retried on every write and on every budget
        # check, and cleared as soon as one flush succeeds.
        # Held spend entries, each {"id", "month", "provider", "day", amounts...,
        # "marked"}: an entry that has been written into an unsaved marker is
        # applied by id from then on, so the worker's own retry and a sibling's
        # recovery of a crashed worker's marker can never both count it.
        self._pending_spend: list[dict] = []
        self._inflight_spend: list[list[dict]] = []
        self._ledger_write_error: str | None = None
        # One flush at a time: the error is cleared only by a flush that holds
        # this lock and has made every held amount durable, so a second flush
        # can never report success while the first one's retry is undecided.
        self._flush_lock = threading.Lock()
        # Day buckets and per-day provider reports, for the in-memory case.
        self._daily_spend: dict[tuple[str, str], dict] = {}
        self._reported_days: dict[tuple[str, str], dict] = {}

        # key -> monotonic expiry
        self._saturation: dict[str, float] = {}
        self._saturation_lock = threading.Lock()

        # provider/model -> smallest body observed being refused, in bytes
        self._oversize: dict[str, int] = {}
        self._oversize_lock = threading.Lock()

        self._capability_gaps: dict[str, set[str]] = {}
        self._capability_gap_lock = threading.Lock()

        # affinity key -> ((provider, model), monotonic last-seen)
        self._affinity: dict[str, tuple[tuple[str, str], float]] = {}
        self._affinity_lock = threading.Lock()

        self._failures: deque = deque(maxlen=FAILURE_LOG_MAX)
        self._failure_lock = threading.Lock()

        # job -> (holder token, monotonic expiry)
        self._leases: dict[str, tuple[str, float]] = {}
        self._lease_lock = threading.Lock()

        self._cache_epoch = 0
        self._cache_epoch_lock = threading.Lock()

        from collections import OrderedDict
        self._responses: OrderedDict[str, _StoredTranscript] = OrderedDict()
        self._response_lock = threading.Lock()

    # — usage —————————————————————————————————————————————————————————————

    def _tracker(self, key: str) -> ModelUsage:
        with self._usage_lock:
            tracker = self._usage.get(key)
            if tracker is None:
                tracker = ModelUsage()
                self._usage[key] = tracker
        return tracker

    def record_usage(self, key: str, *, requests: int = 0, prompt: int = 0,
                     completion: int = 0, total: int = 0, cost: float = 0.0,
                     cost_source: str | None = None, cache_read: int = 0,
                     cache_creation: int = 0, unpriced: bool = False) -> None:
        self._tracker(key).record(
            requests=requests, prompt=prompt, completion=completion,
            total=total, cost=cost, cost_source=cost_source,
            cache_read=cache_read, cache_creation=cache_creation,
            unpriced=unpriced,
        )
        sources = {cost_source: 1} if cost_source else {}
        self.record_ledger(key, requests=requests, prompt=prompt, completion=completion,
                           total=total, cost=cost, cost_sources=sources,
                           usage_less=1 if unpriced else 0)

    def record_outcome(self, key: str, ok: bool,
                       latency_ms: float | None = None) -> None:
        self._tracker(key).record_outcome(ok, latency_ms)
        if not ok:
            self.record_ledger(key, failed=1)

    def usage_snapshot(self, key: str) -> tuple[int, int]:
        with self._usage_lock:
            tracker = self._usage.get(key)
        return tracker.snapshot() if tracker else (0, 0)

    def token_snapshot(self, key: str) -> tuple[int, int]:
        with self._usage_lock:
            tracker = self._usage.get(key)
        return tracker.token_snapshot() if tracker else (0, 0)

    def health_snapshot(self, key: str) -> tuple[float, float, int]:
        """(success_rate, avg_latency_ms, samples); an unseen key reads healthy.

        1.0 over zero samples means untried, not proven good — callers gate on
        the sample count before trusting the rate.
        """
        with self._usage_lock:
            tracker = self._usage.get(key)
        return tracker.health_snapshot() if tracker else (1.0, 0.0, 0)

    def usage_row(self, key: str) -> UsageRow:
        """One candidate's counters and health, in the shape ordering wants."""
        with self._usage_lock:
            tracker = self._usage.get(key)
        if tracker is None:
            return EMPTY_ROW
        req_min, req_day = tracker.snapshot()
        tok_min, tok_day = tracker.token_snapshot()
        rate, latency, samples = tracker.health_snapshot()
        return UsageRow(req_min, req_day, tok_min, tok_day, rate, latency, samples)

    def snapshot(self) -> StateSnapshot:
        return _LiveSnapshot(self)

    def usage_rows(self) -> list[tuple[str, dict]]:
        """One flattened row per metered key, for the usage report.

        Flattened rather than handing back trackers, so the report never depends
        on how a given implementation stores this.
        """
        with self._usage_lock:
            items = list(self._usage.items())
        rows: list[tuple[str, dict]] = []
        for key, tracker in items:
            row = dict(tracker.cost_snapshot())
            tok_min, tok_day = tracker.token_snapshot()
            rate, latency, samples = tracker.health_snapshot()
            row.update({
                "tokens_last_60s": tok_min,
                "tokens_today": tok_day,
                "success_rate": rate,
                "avg_latency_ms": latency,
                "health_samples": samples,
            })
            rows.append((key, row))
        return rows

    def reset_usage(self) -> str:
        """Clear the counters and return the new ``since`` stamp."""
        with self._usage_lock:
            self._usage.clear()
        with self._paid_free_lock:
            self._paid_free.clear()
        # Through the accessor, not the dict: a subclass that stores cooldowns
        # elsewhere must have them cleared too, and reaching past its override
        # is how a reset silently half-works.
        self.reset_saturation()
        self._usage_since = datetime.datetime.now(datetime.UTC).isoformat()
        return self._usage_since

    @property
    def usage_since(self) -> str:
        return self._usage_since

    # — the durable per-day usage ledger —————————————————————————————————————

    def record_ledger(self, key: str, *, requests: int = 0, failed: int = 0,
                      usage_less: int = 0, prompt: int = 0, completion: int = 0,
                      total: int = 0, cost: float = 0.0,
                      cost_sources: dict | None = None) -> None:
        """Add one observation to today's row, in memory.

        The request path only updates a dict here; ``flush_usage`` is what
        writes, on its own timer, so a request never waits on the disk. A
        backend with no ledger (a state dir that cannot be
        written) keeps the buffer and reports through the same accessors.
        """
        provider, account, model = _split_usage_key(key)
        day = utc_day()
        bucket = {
            "requests": int(requests or 0),
            "failed_requests": int(failed or 0),
            "usage_less_requests": int(usage_less or 0),
            "prompt_tokens": int(prompt or 0),
            "completion_tokens": int(completion or 0),
            "total_tokens": int(total or 0),
            "cost": float(cost or 0.0),
            "cost_sources": dict(cost_sources or {}),
        }
        with self._ledger_buffer_lock:
            if day >= self._ledger_cutoff:
                self._merge_observation(self._ledger_buffer, (day, provider, account, model), bucket)

    @staticmethod
    def _merge_observation(rows, key, bucket):
        """Combine observations while holding the buffer lock."""
        row = rows.get(key)
        if row is None:
            rows[key] = bucket
            return
        for field in ("requests", "failed_requests", "usage_less_requests",
                      "prompt_tokens", "completion_tokens", "total_tokens"):
            row[field] += bucket[field]
        row["cost"] += bucket["cost"]
        for source, n in bucket["cost_sources"].items():
            row["cost_sources"][source] = row["cost_sources"].get(source, 0) + n

    def _prune_ledger_buffer(self) -> None:
        """Drop buffered rows older than the persisted retention cutoff.

        The buffer is the only copy a backend with no writable store has, and
        it is where a failed write's rows go back to, so it must honour the
        same 400-day cutoff as the table or it grows without bound. Rows inside
        retention are never touched. The rescan runs only when the UTC day
        changes, so a normal 5 s tick costs one string compare.
        """
        with self._ledger_buffer_lock:
            today = utc_day()
            if self._ledger_pruned_day == today:
                return
            cutoff = ledger_cutoff_day()
            stale = [key for key in self._ledger_buffer if key[0] < cutoff]
            for key in stale:
                del self._ledger_buffer[key]
            self._ledger_pruned_day = today
            self._ledger_cutoff = cutoff

    def flush_usage(self, *, force: bool = False) -> None:
        """Write the buffered rows into ``usage_ledger``, then prune old days.

        The write is one transaction for the whole batch: a request already
        paid for its reply, so the flush happens here, off the request path.
        Every failure is caught -- a full disk must show up in
        ``usage_write_error``, never in the reply -- and the rows stay
        buffered so the next flush can take them.
        """
        store = self._billing_ledger
        self._prune_ledger_buffer()
        if store is None and self.kind == "memory":
            return
        self._ledger_last_flush = time.time()
        with self._ledger_buffer_lock:
            batch = list(self._ledger_buffer.items())
            self._ledger_buffer.clear()
        if not batch:
            return
        try:
            stmts = []
            for (day, provider, account, model), r in batch:
                stmts.append((
                    "INSERT INTO usage_ledger(day, provider, account, model, requests, "
                    "  failed_requests, usage_less_requests, prompt_tokens, "
                    "  completion_tokens, total_tokens, cost, cost_sources) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(day, provider, account, model) DO UPDATE SET "
                    "  requests=requests+excluded.requests, "
                    "  failed_requests=failed_requests+excluded.failed_requests, "
                    "  usage_less_requests=usage_less_requests+excluded.usage_less_requests, "
                    "  prompt_tokens=prompt_tokens+excluded.prompt_tokens, "
                    "  completion_tokens=completion_tokens+excluded.completion_tokens, "
                    "  total_tokens=total_tokens+excluded.total_tokens, "
                    "  cost=cost+excluded.cost",
                    (day, provider, account, model, r["requests"], r["failed_requests"],
                     r["usage_less_requests"], r["prompt_tokens"], r["completion_tokens"],
                     r["total_tokens"], round(r["cost"], 10), "{}"),
                ))
                # The cost sources are a small open-ended map, so they are merged
                # one source at a time: the row's own value is the accumulator, and
                # a row can carry several sources at once.
                for source, n in r["cost_sources"].items():
                    stmts.append((
                        "UPDATE usage_ledger SET cost_sources = json_set("
                        "  CASE WHEN json_valid(cost_sources) THEN cost_sources ELSE '{}' END, "
                        "  '$.' || ?, COALESCE(json_extract(cost_sources, '$.' || ?), 0) + ?) "
                        "WHERE day=? AND provider=? AND account=? AND model=?",
                        (source, source, int(n), day, provider, account, model),
                    ))
            stmts.append(("DELETE FROM usage_ledger WHERE day < ?", (ledger_cutoff_day(),)))
            if store is not None:
                store._write_many(stmts)
            else:
                self._write(stmts)
            self._usage_write_error = None
        except Exception as exc:  # noqa: BLE001 -- a write failure is reported, not raised
            self._usage_write_error = f"{type(exc).__name__}: {exc}"
            # Both writers (BillingLedger._write_many and SharedState._write)
            # wrap the batch in one BEGIN IMMEDIATE ... COMMIT and roll back on
            # error, so a failed flush commits nothing: merging the batch back
            # cannot double-count a row the table already holds. Rows older
            # than the retention cutoff are dropped rather than merged, because
            # the table's own prune would have removed them on a successful
            # flush; keeping them would only grow the buffer without bound.
            with self._ledger_buffer_lock:
                cutoff = max(self._ledger_cutoff, ledger_cutoff_day())
                for key, bucket in batch:
                    if key[0] >= cutoff:
                        self._merge_observation(self._ledger_buffer, key, bucket)

    def usage_ledger_rows(self, since_day: str | None = None) -> list[dict]:
        """Read the ledger back, oldest day first."""
        import json as _json

        store = self._billing_ledger
        if store is None and self.kind == "memory":
            return self._buffered_usage(since_day)
        conn = (store or self)._conn()
        sql = ("SELECT day, provider, account, model, requests, failed_requests, "
               "usage_less_requests, prompt_tokens, completion_tokens, total_tokens, "
               "cost, cost_sources FROM usage_ledger")
        params: tuple = ()
        if since_day is not None:
            sql += " WHERE day >= ?"
            params = (since_day,)
        sql += " ORDER BY day, provider, account, model"
        out = []
        for r in conn.execute(sql, params).fetchall():
            row = dict(r)
            try:
                row["cost_sources"] = _json.loads(row["cost_sources"] or "{}")
            except (TypeError, ValueError):
                row["cost_sources"] = {}
            out.append(row)
        return out

    def _buffered_usage(self, since_day: str | None = None) -> list[dict]:
        """Every buffered row, oldest day first, for the report and the tests."""
        with self._ledger_buffer_lock:
            rows = [dict(r, cost_sources=dict(r["cost_sources"]), day=day, provider=prov, account=acct, model=model)
                    for (day, prov, acct, model), r in self._ledger_buffer.items()]
        rows.sort(key=lambda r: (r["day"], r["provider"], r["account"], r["model"]))
        if since_day is not None:
            rows = [r for r in rows if r["day"] >= since_day]
        return rows

    @property
    def usage_write_error(self) -> str | None:
        return self._usage_write_error

    # — rate-limit headers the providers report ——————————————————————————————

    def record_rate_limits(self, provider: str, account_id: str | None,
                           headers: dict) -> None:
        """Keep the newest limit / remaining / reset, per provider and account.

        ``account_id`` None (the single-credential form) is stored under ``""``,
        the same label the usage key uses.
        """
        with self._rate_limit_lock:
            entry = self._rate_limits.setdefault((provider, account_id or ""), {})
            entry.update(headers)
            entry["observed_at"] = time.time()

    def rate_limits(self, provider: str | None = None,
                    account_id: str | None = None) -> dict:
        with self._rate_limit_lock:
            if provider is None:
                return {f"{prov}#{acct or ''}": dict(v)
                        for (prov, acct), v in self._rate_limits.items()}
            return {str(provider): dict(self._rate_limits.get((provider, account_id or ""), {}))}

    # — what the providers themselves last reported ——————————————————————————

    def record_usage_reader(self, provider: str, state: dict) -> None:
        with self._reader_state_lock:
            self._reader_state[provider] = dict(state)

    def usage_reader_rows(self) -> dict:
        with self._reader_state_lock:
            return {k: dict(v) for k, v in self._reader_state.items()}

    # — believed-free models that reported a cost ——————————————————————————

    def flag_paid_free(self, key: str, cost: float, source: str) -> bool:
        """True only on the FIRST observation, so the caller persists it once."""
        with self._paid_free_lock:
            entry = self._paid_free.get(key)
            if entry is None:
                self._paid_free[key] = {
                    "observed_cost": round(cost, 8),
                    "cost_source": source,
                    "samples": 1,
                }
                return True
            entry["samples"] += 1
            entry["observed_cost"] = round(max(entry["observed_cost"], cost), 8)
            return False

    def paid_free_flags(self) -> dict[str, dict]:
        with self._paid_free_lock:
            return {k: dict(v) for k, v in self._paid_free.items()}

    # -- monthly budget spend & billing reconciliation --

    def attach_billing_ledger(self, ledger: BillingLedger | None) -> None:
        """Route monthly spend and reconcile rows through a durable ledger."""
        self._billing_ledger = ledger

    @property
    def billing_ledger(self) -> BillingLedger | None:
        return self._billing_ledger

    def record_monthly_spend(
        self,
        month: str,
        provider: str,
        *,
        computed_cost: float = 0.0,
        conservative_cost: float = 0.0,
        unpriced_requests: int = 0,
        unpriced_tokens: int = 0,
        day: str | None = None,
    ) -> None:
        day = _bucket_day_for(month, day)
        amounts = {
            "computed_cost": max(0.0, float(computed_cost)),
            "conservative_cost": max(0.0, float(conservative_cost)),
            "unpriced_requests": max(0, int(unpriced_requests)),
            "unpriced_tokens": max(0, int(unpriced_tokens)),
        }
        if self._billing_ledger is not None:
            self._hold_spend(month, provider, day, amounts)
            self.flush_pending_spend()
            return
        now = time.time()
        with self._billing_lock:
            row = self._monthly_spend.setdefault((month, provider), {
                **_zero_amounts(), "updated_at": now,
            })
            _add_amounts(row, amounts)
            row["computed_cost"] = round(row["computed_cost"], 10)
            row["conservative_cost"] = round(row["conservative_cost"], 10)
            row["updated_at"] = now
            if day is not None:
                _add_amounts(self._daily_spend.setdefault((day, provider), _zero_amounts()),
                             amounts)

    def flush_pending_spend(self, *, busy_ms: int | None = None,
                            wait_s: float | None = None) -> str | None:
        """Write held spend to the ledger; return why it is not all durable yet.

        Never raises. The held amounts are taken out under the billing lock and
        written without it, so a write waiting on a busy database never blocks
        budget reads in this worker; while in flight they stay visible to reads
        (a read may briefly count one twice, never miss it). A failed amount
        goes back to the pending map, so nothing is lost or written twice.

        Flushes are serialized. A budget check passes *wait_s* and *busy_ms* so
        it waits about a second for a flush already running and for a busy
        database, then reports the spend as not yet durable (and refuses)
        instead of stalling the request for the full busy timeout.
        """
        ledger = self._billing_ledger
        if ledger is None:
            return None
        if not self._flush_lock.acquire(timeout=-1 if wait_s is None else wait_s):
            return self._ledger_write_error or "a spend write is still in progress"
        try:
            # The contract above is "Never raises", and a caller on the request
            # path relies on it: an exception here would fail a request that had
            # already been served. The journal replay and the marker writes are
            # the two calls with no per-entry guard around them, so they get one
            # and their failure is folded into the returned reason.
            try:
                replay = getattr(ledger, "replay_journal", None)
                if callable(replay):
                    replay(busy_ms=busy_ms)  # journaled spend is durable and counted already
            except Exception as exc:  # noqa: BLE001 -- a flush must never raise
                return f"{type(exc).__name__}: {exc}"
            error = None
            # Drain everything held, including amounts other recorders add
            # while this flush runs (bounded rounds): success means nothing is
            # held at all, never just "this batch was saved".
            for _round in range(8):
                with self._billing_lock:
                    if not self._pending_spend:
                        break
                    batch = self._pending_spend
                    self._pending_spend = []
                    self._inflight_spend.append(batch)
                failed: list[dict] = []
                with _bounded_wait(ledger, busy_ms):
                    for entry in batch:
                        if error is not None:
                            failed.append(entry)
                            continue
                        try:
                            if entry.get("marked"):
                                ledger.record_entry(entry)  # by id: never twice
                            else:
                                ledger.record_monthly_spend(
                                    entry["month"], entry["provider"], day=entry.get("day"),
                                    **{k: entry[k] for k in _AMOUNT_KEYS})
                        except Exception as exc:  # noqa: BLE001 -- held and retried, never lost
                            error = f"{type(exc).__name__}: {exc}"
                            failed.append(entry)
                with self._billing_lock:
                    self._inflight_spend.remove(batch)
                    self._pending_spend = failed + self._pending_spend
                if error is not None:
                    break
            with self._billing_lock:
                held = bool(self._pending_spend)
                if error is None and held:
                    error = "spend is still being added faster than it can be saved"
                self._ledger_write_error = error if held else None
                if held:
                    for entry in self._pending_spend:
                        entry["marked"] = True
                    entries = [dict(e) for e in self._pending_spend]
            # Neither SQLite nor the journal took it: record the held entries in
            # a marker every worker can see (and recover if this worker dies),
            # and remove it once everything is saved.
            try:
                if held:
                    mark = getattr(ledger, "mark_unsaved", None)
                    if callable(mark):
                        mark(entries, error or "")
                else:
                    clear = getattr(ledger, "clear_unsaved", None)
                    if callable(clear):
                        clear()
            except Exception as exc:  # noqa: BLE001 -- a flush must never raise
                return f"{type(exc).__name__}: {exc}"
            return self._ledger_write_error
        finally:
            self._flush_lock.release()

    def _hold_spend(self, month: str, provider: str, day: str | None, amounts: dict) -> None:
        import uuid

        entry = {"id": uuid.uuid4().hex, "month": month, "provider": provider, "day": day,
                 **{k: amounts.get(k, 0) for k in _AMOUNT_KEYS}, "marked": False}
        with self._billing_lock:
            self._pending_spend.append(entry)

    @property
    def ledger_write_error(self) -> str | None:
        return self._ledger_write_error

    def _held_amounts(self) -> list[tuple[tuple[str, str, str], dict]]:
        with self._billing_lock:
            entries = list(self._pending_spend)
            for batch in self._inflight_spend:
                entries.extend(batch)
            return [((e["month"], e["provider"], e.get("day")),
                     {k: e[k] for k in _AMOUNT_KEYS}) for e in entries]

    def monthly_spend_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            held = self._held_amounts()  # before the ledger read: may overlap, never miss
            rows = self._billing_ledger.monthly_spend_rows(month)
            for (m, prov, _day), amt in held:
                if m == month:
                    _add_amounts(rows.setdefault(prov, {**_zero_amounts(),
                                                        "updated_at": time.time()}), amt)
            return rows
        with self._billing_lock:
            return {
                prov: dict(row)
                for (m, prov), row in self._monthly_spend.items()
                if m == month
            }

    def daily_spend_rows(self, month: str) -> dict[str, dict]:
        """``{provider: {day: amounts}}`` for the days of *month*."""
        if self._billing_ledger is not None:
            held = self._held_amounts()
            rows = self._billing_ledger.daily_spend_rows(month)
            for (_m, prov, day), amt in held:
                if day and day.startswith(month):
                    _add_amounts(rows.setdefault(prov, {}).setdefault(day, _zero_amounts()),
                                 amt)
            return rows
        with self._billing_lock:
            out: dict[str, dict] = {}
            for (day, prov), amt in self._daily_spend.items():
                if day.startswith(month):
                    out.setdefault(prov, {})[day] = dict(amt)
            return out

    def billing_snapshot(self, month: str) -> dict:
        """Month totals, day buckets, reconcile row and day report, read together."""
        if self._billing_ledger is not None:
            held = self._held_amounts()  # before the ledger read: may overlap, never miss
            snap = self._billing_ledger.billing_snapshot(month)
            for (m, prov, day), amt in held:
                if m != month:
                    continue
                _add_amounts(snap["spend"].setdefault(prov, {**_zero_amounts(),
                                                             "updated_at": time.time()}), amt)
                if day and day.startswith(month):
                    _add_amounts(snap["daily"].setdefault(prov, {}).setdefault(
                        day, _zero_amounts()), amt)
            return snap
        with self._billing_lock:
            return {
                "spend": {p: dict(r) for (m, p), r in self._monthly_spend.items() if m == month},
                "daily": _group_days(self._daily_spend, month),
                "reconcile": {p: dict(r) for (m, p), r in self._billing_reconcile.items()
                              if m == month},
                "reported": {p: {"fetched_at": v["fetched_at"], "days": dict(v["days"])}
                             for (m, p), v in self._reported_days.items() if m == month},
            }

    def publish_report(self, month: str, provider: str, *, total: float, currency: str,
                       source: str, days: dict, fetched_at: float) -> bool:
        if self._billing_ledger is not None:
            return self._billing_ledger.publish_report(
                month, provider, total=total, currency=currency, source=source,
                days=days, fetched_at=fetched_at)
        with self._billing_lock:
            prev = self._reported_days.get((month, provider))
            if prev is not None and prev["fetched_at"] > float(fetched_at):
                return False
            self._reported_days[(month, provider)] = {
                "fetched_at": float(fetched_at),
                "days": {d: float(v) for d, v in (days or {}).items()}}
            self._billing_reconcile[(month, provider)] = {
                "reported_cost": round(float(total), 10), "currency": currency,
                "last_synced_at": float(fetched_at), "last_error": None, "source": source,
                "local_at_sync": None}
            return True

    def record_reconcile_error(self, month: str, provider: str, error: str,
                               *, source: str = "") -> None:
        if self._billing_ledger is not None:
            self._billing_ledger.record_reconcile_error(month, provider, error, source=source)
            return
        with self._billing_lock:
            row = self._billing_reconcile.setdefault((month, provider), {
                "reported_cost": None, "currency": "usd", "last_synced_at": None,
                "last_error": None, "source": source, "local_at_sync": None})
            row["last_error"] = error

    def upsert_reported_days(self, month: str, provider: str, days: dict,
                             *, fetched_at: float) -> None:
        """Store a provider report's per-day totals, replacing the previous poll's."""
        if self._billing_ledger is not None:
            self._billing_ledger.upsert_reported_days(month, provider, days,
                                                      fetched_at=fetched_at)
            return
        with self._billing_lock:
            prev = self._reported_days.get((month, provider))
            if prev is not None and prev["fetched_at"] > float(fetched_at):
                return  # an older poll finishing late never replaces a newer report
            self._reported_days[(month, provider)] = {
                "fetched_at": float(fetched_at),
                "days": {d: float(v) for d, v in (days or {}).items()},
            }

    def reported_day_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return self._billing_ledger.reported_day_rows(month)
        with self._billing_lock:
            return {prov: {"fetched_at": v["fetched_at"], "days": dict(v["days"])}
                    for (m, prov), v in self._reported_days.items() if m == month}

    def upsert_billing_reconcile(
        self,
        month: str,
        provider: str,
        reported_cost: float | None,
        *,
        currency: str = "usd",
        synced_at: float | None = None,
        error: str | None = None,
        source: str = "",
        local_at_sync: float | None = None,
    ) -> None:
        if self._billing_ledger is not None:
            self._billing_ledger.upsert_billing_reconcile(
                month, provider, reported_cost, currency=currency,
                synced_at=synced_at, error=error, source=source,
                local_at_sync=local_at_sync,
            )
            return
        now = time.time() if synced_at is None else float(synced_at)
        with self._billing_lock:
            existing = self._billing_reconcile.get((month, provider), {})
            kept_cost = (
                round(float(reported_cost), 10)
                if reported_cost is not None
                else existing.get("reported_cost")
            )
            self._billing_reconcile[(month, provider)] = {
                "reported_cost": kept_cost,
                "currency": currency,
                "last_synced_at": now,
                "last_error": error,
                "source": source or existing.get("source", ""),
                "local_at_sync": (
                    float(local_at_sync) if reported_cost is not None and local_at_sync is not None
                    else existing.get("local_at_sync")
                ),
            }

    def billing_reconcile_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return self._billing_ledger.billing_reconcile_rows(month)
        with self._billing_lock:
            return {
                prov: dict(row)
                for (m, prov), row in self._billing_reconcile.items()
                if m == month
            }

    # — saturation ————————————————————————————————————————————————————————

    def mark_saturated(self, key: str, cooldown_s: float) -> None:
        if cooldown_s <= 0:
            return
        with self._saturation_lock:
            self._saturation[key] = time.monotonic() + cooldown_s

    def is_saturated(self, key: str) -> bool:
        """True while *key* is still cooling; lazily evicts expired entries."""
        now = time.monotonic()
        with self._saturation_lock:
            expiry = self._saturation.get(key)
            if expiry is None:
                return False
            if expiry <= now:
                del self._saturation[key]
                return False
            return True

    def reset_saturation(self) -> None:
        with self._saturation_lock:
            self._saturation.clear()

    # — oversize watermarks ————————————————————————————————————————————————

    def record_oversize(self, key: str, size_bytes: int) -> None:
        """Keep the MINIMUM, so a smaller rejection tightens the watermark and a
        larger one never loosens it: the limit can only be bounded from above by
        what has actually been observed being refused."""
        if size_bytes <= 0:
            return
        with self._oversize_lock:
            prev = self._oversize.get(key)
            if prev is None or size_bytes < prev:
                self._oversize[key] = size_bytes

    def is_oversize(self, key: str, size_bytes: int) -> bool:
        if size_bytes <= 0:
            return False
        with self._oversize_lock:
            limit = self._oversize.get(key)
        return limit is not None and size_bytes >= limit

    def has_oversize(self) -> bool:
        """Whether any watermark is held at all.

        Lets the demotion pass return before serializing a payload to measure
        it, which is the common case: nothing has 413'd yet.
        """
        with self._oversize_lock:
            return bool(self._oversize)

    def clear_oversize_at(self, key: str, size_bytes: int) -> bool:
        """Forget the watermark if a request at least that large just succeeded.

        Only a success AT or above the watermark is evidence; a smaller one says
        nothing about the limit. Returns whether anything was cleared, so the
        caller logs once.
        """
        if size_bytes <= 0:
            return False
        with self._oversize_lock:
            limit = self._oversize.get(key)
            if limit is not None and size_bytes >= limit:
                del self._oversize[key]
                return True
        return False

    def reset_oversize(self) -> None:
        with self._oversize_lock:
            self._oversize.clear()

    # — learned capability gaps ————————————————————————————————————————————

    def record_capability_gap(self, key: str, cap: str) -> bool:
        """Returns True only when newly learned, so the caller warns once."""
        if not cap:
            return False
        with self._capability_gap_lock:
            known = self._capability_gaps.setdefault(key, set())
            if cap in known:
                return False
            known.add(cap)
            return True

    def capability_gaps(self, key: str) -> set[str]:
        with self._capability_gap_lock:
            return set(self._capability_gaps.get(key, ()))

    def reset_capability_gaps(self) -> None:
        with self._capability_gap_lock:
            self._capability_gaps.clear()

    # — affinity pins —————————————————————————————————————————————————————

    def _prune_affinity_locked(self) -> None:
        """Expired first, then oldest, until back inside the cap.

        The cap matters more than the TTL: an unbounded map keyed by conversation
        is a slow leak on a long-lived process.
        """
        cutoff = time.monotonic() - AFFINITY_PIN_TTL_S
        for key in [k for k, (_t, seen) in self._affinity.items() if seen < cutoff]:
            self._affinity.pop(key, None)
        if len(self._affinity) <= AFFINITY_PIN_MAX:
            return
        overflow = len(self._affinity) - AFFINITY_PIN_MAX
        for key, _ in sorted(self._affinity.items(), key=lambda kv: kv[1][1])[:overflow]:
            self._affinity.pop(key, None)

    def record_affinity(self, akey: str, provider: str, model: str) -> None:
        with self._affinity_lock:
            self._affinity[akey] = ((provider, model), time.monotonic())
            self._prune_affinity_locked()

    def affinity_target(self, akey: str) -> tuple[str, str] | None:
        with self._affinity_lock:
            entry = self._affinity.get(akey)
            if not entry:
                return None
            target, seen = entry
            if seen < time.monotonic() - AFFINITY_PIN_TTL_S:
                self._affinity.pop(akey, None)
                return None
            return target

    def affinity_count(self) -> int:
        """How many pins are held. Exposed so the cap can be asserted on."""
        with self._affinity_lock:
            return len(self._affinity)

    def reset_affinity(self) -> None:
        with self._affinity_lock:
            self._affinity.clear()

    # — Responses conversation store ——————————————————————————————————————

    def store_response(self, response_id: str, messages: list[dict]) -> bool:
        """Save a transcript, enforcing every cap. Returns whether it is kept.

        Transcripts are kept as compressed bytes and measured that way, so the
        size cap tracks what memory really holds. A single transcript over the
        whole-store cap is not kept. Eviction is oldest-first by last use,
        beside the count cap and the unused-expiry.
        """
        if not response_id:
            return False
        import json
        import zlib

        _, _, max_bytes = store_limits()
        raw = json.dumps(messages, ensure_ascii=False).encode("utf-8")
        data = zlib.compress(raw, 1)
        if len(data) > max_bytes:
            return False
        now = time.time()
        with self._response_lock:
            self._responses[response_id] = _StoredTranscript(data, now, now)
            self._responses.move_to_end(response_id)
            self._prune_responses_locked(now, max_bytes)
            return response_id in self._responses

    def _prune_responses_locked(self, now: float, max_bytes: int) -> None:
        while len(self._responses) > MAX_STORED_RESPONSES:
            self._responses.popitem(last=False)
        stale = [k for k, v in self._responses.items() if now - v.last_used > STORE_UNUSED_TTL_S]
        for k in stale:
            self._responses.pop(k, None)
        while sum(v.size for v in self._responses.values()) > max_bytes and self._responses:
            self._responses.popitem(last=False)

    def load_response(self, response_id: str) -> list[dict] | None:
        import json
        import zlib

        with self._response_lock:
            found = self._responses.get(response_id)
            if found is None:
                return None
            if time.time() - found.last_used > STORE_UNUSED_TTL_S:
                self._responses.pop(response_id, None)
                return None
            self._responses[response_id] = _StoredTranscript(
                found.data, found.stored_at, time.time())
            self._responses.move_to_end(response_id)
            try:
                return json.loads(zlib.decompress(found.data).decode("utf-8"))
            except zlib.error:
                # A row saved before compression went in as plain JSON text;
                # damaged bytes fall through to the plain parse and then to
                # None below instead of raising a 500.
                try:
                    return json.loads(bytes(found.data).decode("utf-8"))
                except (ValueError, TypeError):
                    return None
            except (ValueError, TypeError):
                return None

    def delete_response(self, response_id: str) -> bool:
        with self._response_lock:
            return self._responses.pop(response_id, None) is not None

    def clear_responses(self) -> None:
        with self._response_lock:
            self._responses.clear()

    # — diagnostics ———————————————————————————————————————————————————————

    def diagnostics(self) -> dict:
        """What an operator needs to answer "is sharing actually on?".

        The question is not rhetorical: a deployment that meant to run several
        workers and quietly fell back to one has no other symptom, because
        everything still works.
        """
        with self._usage_lock:
            metered = len(self._usage)
        with self._saturation_lock:
            cooling = len(self._saturation)
        with self._response_lock:
            conversations = len(self._responses)
        return {
            "backend": self.kind,
            "shared": False,
            "metered_keys": metered,
            "cooling_keys": cooling,
            "stored_conversations": conversations,
            "affinity_pins": self.affinity_count(),
            "capability_gap_keys": len(self._capability_gaps),
            "failures_held": len(self.failure_records()),
            "leases": self.leases(),
            "cache_epoch": self.cache_epoch(),
            "usage_since": self.usage_since,
        }

    # — derived-cache invalidation ————————————————————————————————————————

    def bump_cache_epoch(self) -> None:
        """Signal that caches derived from config or routing data are stale.

        Needed because background jobs run on ONE worker now. Before leases,
        every worker ran the refresh and invalidated its own copy; now the other
        workers never see the invalidation and would serve a stale model list
        until their TTL lapsed. A counter each worker reads costs a dict lookup
        and an int compare.
        """
        with self._cache_epoch_lock:
            self._cache_epoch += 1

    def cache_epoch(self) -> int:
        with self._cache_epoch_lock:
            return self._cache_epoch

    # — single-flight leases ——————————————————————————————————————————————

    def acquire_lease(self, job: str, ttl_s: float) -> str | None:
        """Claim *job*, or None if someone already holds it.

        Replaces a plain "is it running" boolean, and is strictly better than
        one even in a single process: a worker that dies without releasing
        leaves a flag set forever, whereas a lease lapses. The job can then run
        again instead of never running again.
        """
        import uuid

        now = time.monotonic()
        token = uuid.uuid4().hex
        with self._lease_lock:
            held = self._leases.get(job)
            if held is not None and held[1] > now:
                return None
            self._leases[job] = (token, now + ttl_s)
            return token

    def renew_lease(self, job: str, token: str, ttl_s: float) -> bool:
        """Extend a lease this holder still owns. For jobs that outrun their TTL."""
        with self._lease_lock:
            held = self._leases.get(job)
            if held is None or held[0] != token:
                return False
            self._leases[job] = (token, time.monotonic() + ttl_s)
            return True

    def release_lease(self, job: str, token: str) -> None:
        """Release, but only if still the holder.

        Holder-scoped so a job that overran its TTL and was taken over cannot
        release the new holder's lease on its way out.
        """
        with self._lease_lock:
            held = self._leases.get(job)
            if held is not None and held[0] == token:
                del self._leases[job]

    def leases(self) -> list[dict]:
        now = time.monotonic()
        with self._lease_lock:
            return [
                {"job": job, "holder": tok, "expires_in": round(exp - now, 1)}
                for job, (tok, exp) in sorted(self._leases.items())
                if exp > now
            ]

    # — failure ring ——————————————————————————————————————————————————————

    def record_failure(self, record: dict) -> None:
        with self._failure_lock:
            self._failures.append(record)

    def failure_records(self, since_ts: float | None = None) -> list[dict]:
        """Recent failures, newest first, pruned of anything past the TTL."""
        cutoff = time.time() - FAILURE_LOG_TTL_S
        with self._failure_lock:
            rows = [r for r in self._failures if r.get("ts", 0) >= cutoff]
            if len(rows) != len(self._failures):
                self._failures.clear()
                self._failures.extend(rows)
        if since_ts is not None:
            rows = [r for r in rows if r.get("ts", 0) >= since_ts]
        return list(reversed(rows))

    def reset_failures(self) -> None:
        with self._failure_lock:
            self._failures.clear()


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

_BACKEND: SharedState | None = None
_BACKEND_LOCK = threading.Lock()

# Set once in the gunicorn master, before it forks, and inherited by every
# worker. A path here means "share state through this file"; None means each
# process keeps its own, which is the default and what a single worker wants.
_SHARED_DB_PATH: str | None = None


def configure(db_path: str | None) -> None:
    """Choose what workers build. Called in the master, before forking.

    Deliberately not read from config here: this module has no business
    importing the config layer, and the decision belongs to the one place that
    already knows the worker count.
    """
    global _SHARED_DB_PATH
    _SHARED_DB_PATH = str(db_path) if db_path else None


def shared_db_path() -> str | None:
    return _SHARED_DB_PATH


def get_backend() -> SharedState:
    """The backend this process routes through, built on first use."""
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    with _BACKEND_LOCK:
        if _BACKEND is None:
            backend = (SqliteState(_SHARED_DB_PATH) if _SHARED_DB_PATH
                       else InMemoryState())
            if _BILLING_DB_PATH:
                try:
                    try:
                        ledger = BillingLedger(_BILLING_DB_PATH)
                    except Exception:  # noqa: BLE001 -- one retry for a transient lock
                        time.sleep(0.2)
                        ledger = BillingLedger(_BILLING_DB_PATH)
                    backend.attach_billing_ledger(ledger)
                except Exception as exc:  # noqa: BLE001 -- fail closed, never reset spend
                    import logging
                    mark_billing_unavailable(f"{type(exc).__name__}: {exc}")
                    logging.getLogger("llmproxy").error(
                        "billing ledger %s could not be opened (%s: %s); paid calls "
                        "to providers with a monthly budget are refused until it can be",
                        _BILLING_DB_PATH, type(exc).__name__, exc,
                    )
            _BACKEND = backend
    return _BACKEND


def probe_shared_store(db_path) -> str | None:
    """Open the shared store for real; return None on success, else the reason.

    A real open, not a permission check: an unwritable directory, a filesystem
    without the mmap WAL needs, and a full disk all fail here and all fail
    differently, and the caller needs to say which in a message an operator can
    act on.
    """
    try:
        backend = SqliteState(db_path)
    except Exception as exc:  # noqa: BLE001 — every failure is a fallback, not a crash
        return f"{type(exc).__name__}: {exc}"
    try:
        backend.truncate()
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    finally:
        backend.close()
    return None


def set_backend(backend: SharedState | None) -> None:
    """Install a backend, or None to rebuild on next use. For tests and startup."""
    global _BACKEND
    with _BACKEND_LOCK:
        _BACKEND = backend


def reset_for_worker() -> None:
    """Drop the backend instance inherited across a fork, keeping the choice.

    The configured path survives -- every worker should build the same kind of
    backend -- but the object does not, so a connection can never be shared
    across a fork(), which is the classic way to corrupt one.

    Called from gunicorn's ``post_worker_init``. Nothing here holds a file
    descriptor today, so this is currently a formality — but it is the hook that
    makes it structurally impossible for a future connection-backed
    implementation to be shared across a ``fork()``, which is the classic way to
    corrupt one.
    """
    set_backend(None)


# ---------------------------------------------------------------------------
# Cross-process implementation
# ---------------------------------------------------------------------------

_SCHEMA_VERSION = 10

# The tables this backend owns so far. Everything not listed here still falls
# through to the in-process storage inherited from InMemoryState, which is
# correct-but-per-worker; see the class docstring.
_DDL = """
CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS usage_second (
  key      TEXT    NOT NULL,
  sec      INTEGER NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  tokens   INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (key, sec)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS ix_usage_second_sec ON usage_second(sec);

CREATE TABLE IF NOT EXISTS usage_day (
  key      TEXT NOT NULL,
  day_key  TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  tokens   INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (key, day_key)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS usage_model (
  key                 TEXT PRIMARY KEY,
  lifetime_requests   INTEGER NOT NULL DEFAULT 0,
  lifetime_prompt     INTEGER NOT NULL DEFAULT 0,
  lifetime_completion INTEGER NOT NULL DEFAULT 0,
  lifetime_total      INTEGER NOT NULL DEFAULT 0,
  lifetime_cost       REAL    NOT NULL DEFAULT 0.0,
  cost_sources        TEXT    NOT NULL DEFAULT '{}',
  lifetime_cache_read     INTEGER NOT NULL DEFAULT 0,
  lifetime_cache_creation INTEGER NOT NULL DEFAULT 0,
  unpriced_requests       INTEGER NOT NULL DEFAULT 0,
  unpriced_tokens         INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS outcome (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  key        TEXT NOT NULL,
  ok         INTEGER NOT NULL,
  latency_ms REAL,
  worker     TEXT NOT NULL,
  ts         REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_outcome_key ON outcome(key, id DESC);

CREATE TABLE IF NOT EXISTS paid_free (
  key    TEXT PRIMARY KEY,
  cost   REAL NOT NULL,
  source TEXT NOT NULL,
  n      INTEGER NOT NULL DEFAULT 1
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS capability_gap (
  key TEXT NOT NULL,
  cap TEXT NOT NULL,
  PRIMARY KEY (key, cap)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS saturation (
  key        TEXT PRIMARY KEY,
  expires_at REAL NOT NULL
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS ix_saturation_exp ON saturation(expires_at);

CREATE TABLE IF NOT EXISTS oversize (
  key       TEXT PRIMARY KEY,
  min_bytes INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS affinity_pin (
  akey     TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  model    TEXT NOT NULL,
  seen_at  REAL NOT NULL
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS ix_affinity_seen ON affinity_pin(seen_at);

CREATE TABLE IF NOT EXISTS response (
  response_id TEXT PRIMARY KEY,
  messages    TEXT NOT NULL,
  last_used   REAL NOT NULL
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS ix_response_used ON response(last_used);

CREATE TABLE IF NOT EXISTS failure (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  ts      REAL NOT NULL,
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_failure_ts ON failure(ts);

CREATE TABLE IF NOT EXISTS lease (
  job         TEXT PRIMARY KEY,
  holder      TEXT NOT NULL,
  acquired_at REAL NOT NULL,
  expires_at  REAL NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS monthly_spend (
  month             TEXT NOT NULL,
  provider          TEXT NOT NULL,
  computed_cost     REAL NOT NULL DEFAULT 0.0,
  conservative_cost REAL NOT NULL DEFAULT 0.0,
  unpriced_requests INTEGER NOT NULL DEFAULT 0,
  unpriced_tokens   INTEGER NOT NULL DEFAULT 0,
  updated_at        REAL NOT NULL,
  PRIMARY KEY (month, provider)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS billing_reconcile (
  month          TEXT NOT NULL,
  provider       TEXT NOT NULL,
  reported_cost  REAL,
  currency       TEXT NOT NULL DEFAULT 'usd',
  last_synced_at REAL,
  last_error     TEXT,
  source         TEXT NOT NULL DEFAULT '',
  local_at_sync  REAL,
  PRIMARY KEY (month, provider)
) WITHOUT ROWID;

-- What each provider's own usage endpoint last said: a status, a reason, the
-- documented rows and when the next read is due. One row per provider, so a
-- 401 waits its day and a 429 waits the provider's own reset.
CREATE TABLE IF NOT EXISTS usage_reader (
  provider   TEXT PRIMARY KEY,
  status     TEXT NOT NULL DEFAULT '',
  reason     TEXT NOT NULL DEFAULT '',
  permission TEXT NOT NULL DEFAULT '',
  rows       TEXT NOT NULL DEFAULT '[]',
  observed_at REAL NOT NULL DEFAULT 0,
  due_at     REAL NOT NULL DEFAULT 0
) WITHOUT ROWID;
"""

_USAGE_DDL = """
-- One row per UTC day, provider, account label and model: what was served, so
-- /v1/usage can be answered across a restart. No key material, no provider
-- text: the provider name and the account label are the same identifiers the
-- usage report already publishes.
CREATE TABLE IF NOT EXISTS usage_ledger (
  day               TEXT NOT NULL,
  provider          TEXT NOT NULL,
  account           TEXT NOT NULL DEFAULT '',
  model             TEXT NOT NULL,
  requests          INTEGER NOT NULL DEFAULT 0,
  failed_requests   INTEGER NOT NULL DEFAULT 0,
  usage_less_requests INTEGER NOT NULL DEFAULT 0,
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  total_tokens      INTEGER NOT NULL DEFAULT 0,
  cost              REAL    NOT NULL DEFAULT 0.0,
  cost_sources      TEXT    NOT NULL DEFAULT '{}',
  PRIMARY KEY (day, provider, account, model)
) WITHOUT ROWID;
"""
_DDL_STATEMENTS = [_USAGE_DDL] + [st.strip() for st in _DDL.split(";") if st.strip()]

_PRUNE_INTERVAL_S = 60.0


class SqliteState(InMemoryState):
    """State shared between the worker processes of one host.

    Subclasses ``InMemoryState`` deliberately. Each table added here overrides
    one group of accessors; everything not yet overridden keeps the in-process
    behaviour it inherits. That makes every intermediate state coherent — some
    facts shared, the rest per-worker, none of it broken — rather than requiring
    the whole surface to land at once.

    **One host only.** WAL needs its ``-shm`` mmap region, which does not work
    across machines, and ``server.workers`` is a per-host setting anyway. A
    state directory on a network filesystem is caught at init and reported
    rather than corrupting quietly.

    **Wall clock, not monotonic.** ``time.monotonic()`` has no shared epoch
    across processes, so deadlines are stored as absolute unix time. That trades
    immunity to clock jumps for the ability to be read by another process; the
    read-side clamp on ``MAX_SATURATION_COOLDOWN_S`` bounds what a backward jump
    can cost. Callers see none of this: they still pass a TTL and read a bool.

    **Writers always ``BEGIN IMMEDIATE``.** A deferred transaction that reads
    and then writes can deadlock two writers into ``SQLITE_BUSY`` that
    ``busy_timeout`` will not resolve, because neither can proceed without the
    other yielding.
    """

    kind = "sqlite"

    def __init__(self, path, *, worker: str | None = None) -> None:
        super().__init__()
        import os
        import pathlib
        import socket

        self.path = pathlib.Path(path)
        self.worker = worker or f"{socket.gethostname()}:{os.getpid()}"
        self._local = threading.local()
        self._last_prune = 0.0
        self._init_schema()

    # — connection handling ————————————————————————————————————————————————

    def _conn(self):
        """This thread's connection. gthread runs several threads per worker."""
        import sqlite3

        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.path), timeout=5.0, isolation_level=None,
                check_same_thread=False,
            )
            conn.execute("PRAGMA journal_mode=WAL")
            # NORMAL, not FULL: a worker crash loses nothing (WAL is durable
            # against process death); only host power loss can lose the last
            # commits, and every byte here is regenerable operational telemetry.
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        """Create the schema, or raise so the caller can fall back.

        Racing workers are serialised by SQLite itself, so N of them running
        this concurrently is safe. A schema from an older version is dropped
        rather than migrated: this store is truncated on every boot anyway, so
        there is nothing in it worth migrating.
        """
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            have_meta = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if have_meta:
                row = conn.execute(
                    "SELECT v FROM meta WHERE k='schema_version'").fetchone()
                if row is None or int(row["v"]) != _SCHEMA_VERSION:
                    for table in ("usage_second", "usage_day", "usage_model",
                                  "outcome", "paid_free", "capability_gap",
                                  "saturation", "oversize", "affinity_pin",
                                  "lease", "response", "failure", "usage_ledger",
                                  "usage_reader", "meta"):
                        conn.execute(f"DROP TABLE IF EXISTS {table}")
            # Statement by statement, not executescript(): that issues its own
            # COMMIT first, which would silently end the transaction this
            # function is relying on.
            for stmt in _DDL_STATEMENTS:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO meta(k, v) VALUES('schema_version', ?) "
                "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                (str(_SCHEMA_VERSION),),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def truncate(self) -> None:
        """Empty every table. Run once by the master before it forks.

        Restart semantics must match the in-process backend's: counters and
        cooldowns do not survive a restart, and a file-backed store would
        silently make them. It also clears state left by a worker that was
        killed rather than shut down.
        """
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            for table in ("usage_second", "usage_day", "usage_model", "outcome",
                          "paid_free", "capability_gap", "saturation", "oversize",
                          "affinity_pin", "lease", "response", "failure", "usage_reader"):
                conn.execute(f"DELETE FROM {table}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    # — opportunistic pruning ——————————————————————————————————————————————

    def _maybe_prune(self, conn) -> None:
        """Drop what has expired, at most once a minute, inside the caller's
        transaction. A background thread for this would be a thread to supervise
        and to shut down cleanly, for work that any write can carry."""
        now = time.time()
        if now - self._last_prune < _PRUNE_INTERVAL_S:
            return
        self._last_prune = now
        conn.execute("DELETE FROM saturation WHERE expires_at < ?", (now,))
        conn.execute("DELETE FROM affinity_pin WHERE seen_at < ?",
                     (now - AFFINITY_PIN_TTL_S,))
        conn.execute(
            "DELETE FROM affinity_pin WHERE akey IN ("
            "  SELECT akey FROM affinity_pin ORDER BY seen_at DESC LIMIT -1 OFFSET ?)",
            (AFFINITY_PIN_MAX,),
        )
        # Long after expiry, so a lapsed lease stays visible on the diagnostics
        # endpoint for a while: "who ran this last, and when" is the question
        # being asked when a scheduled job did not happen.
        conn.execute("DELETE FROM lease WHERE expires_at < ?", (now - 3600,))
        # Two minutes of second-buckets, for a sixty-second window: enough slack
        # that a read straddling the boundary never sees a hole.
        conn.execute("DELETE FROM usage_second WHERE sec < ?", (int(now) - 120,))
        conn.execute("DELETE FROM failure WHERE ts < ?", (now - FAILURE_LOG_TTL_S,))
        from .usage import day_key
        conn.execute("DELETE FROM usage_day WHERE day_key < ?", (day_key(),))

    def _write(self, statements) -> int:
        """Run statements in one BEGIN IMMEDIATE; returns the last changes()."""
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            changed = 0
            for sql, params in statements:
                cur = conn.execute(sql, params)
                changed = cur.rowcount
            self._maybe_prune(conn)
            conn.execute("COMMIT")
            return changed
        except Exception:
            conn.execute("ROLLBACK")
            raise

    # — capability gaps (monotone union, no clock) ——————————————————————————

    def record_capability_gap(self, key: str, cap: str) -> bool:
        if not cap:
            return False
        return self._write([(
            "INSERT INTO capability_gap(key, cap) VALUES(?, ?) "
            "ON CONFLICT(key, cap) DO NOTHING", (key, cap),
        )]) > 0

    def capability_gaps(self, key: str) -> set[str]:
        rows = self._conn().execute(
            "SELECT cap FROM capability_gap WHERE key = ?", (key,)).fetchall()
        return {r["cap"] for r in rows}

    def reset_capability_gaps(self) -> None:
        self._write([("DELETE FROM capability_gap", ())])

    # — saturation (absolute deadlines, clamped on read) ————————————————————

    def mark_saturated(self, key: str, cooldown_s: float) -> None:
        if cooldown_s <= 0:
            return
        # MAX on conflict, so a longer Retry-After wins rather than whichever
        # worker happened to write last.
        self._write([(
            "INSERT INTO saturation(key, expires_at) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET expires_at=MAX(expires_at, excluded.expires_at)",
            (key, time.time() + cooldown_s),
        )])

    def is_saturated(self, key: str) -> bool:
        now = time.time()
        row = self._conn().execute(
            "SELECT 1 FROM saturation WHERE key = ? AND expires_at > ? AND expires_at <= ?",
            (key, now, now + MAX_SATURATION_COOLDOWN_S),
        ).fetchone()
        return row is not None

    def reset_saturation(self) -> None:
        self._write([("DELETE FROM saturation", ())])

    # — oversize watermarks (no clock) ——————————————————————————————————————

    def record_oversize(self, key: str, size_bytes: int) -> None:
        if size_bytes <= 0:
            return
        self._write([(
            "INSERT INTO oversize(key, min_bytes) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET min_bytes=MIN(min_bytes, excluded.min_bytes)",
            (key, size_bytes),
        )])

    def is_oversize(self, key: str, size_bytes: int) -> bool:
        if size_bytes <= 0:
            return False
        row = self._conn().execute(
            "SELECT 1 FROM oversize WHERE key = ? AND min_bytes <= ?",
            (key, size_bytes),
        ).fetchone()
        return row is not None

    def has_oversize(self) -> bool:
        return self._conn().execute(
            "SELECT 1 FROM oversize LIMIT 1").fetchone() is not None

    def clear_oversize_at(self, key: str, size_bytes: int) -> bool:
        if size_bytes <= 0:
            return False
        return self._write([(
            "DELETE FROM oversize WHERE key = ? AND min_bytes <= ?",
            (key, size_bytes),
        )]) > 0

    def reset_oversize(self) -> None:
        self._write([("DELETE FROM oversize", ())])

    # — affinity pins ——————————————————————————————————————————————————————

    def record_affinity(self, akey: str, provider: str, model: str) -> None:
        # The cap is enforced in the same transaction rather than left to the
        # pruner: it is what bounds growth, and a bound that can be exceeded for
        # a minute at a time is not one. The TTL stays opportunistic, since
        # affinity_target already filters expired pins on read.
        self._write([
            (
                "INSERT INTO affinity_pin(akey, provider, model, seen_at) "
                "VALUES(?, ?, ?, ?) "
                "ON CONFLICT(akey) DO UPDATE SET provider=excluded.provider, "
                "model=excluded.model, seen_at=excluded.seen_at",
                (akey, provider, model, time.time()),
            ),
            (
                "DELETE FROM affinity_pin WHERE akey IN ("
                "  SELECT akey FROM affinity_pin ORDER BY seen_at DESC "
                "  LIMIT -1 OFFSET ?)",
                (AFFINITY_PIN_MAX,),
            ),
        ])

    def affinity_target(self, akey: str) -> tuple[str, str] | None:
        row = self._conn().execute(
            "SELECT provider, model FROM affinity_pin WHERE akey = ? AND seen_at >= ?",
            (akey, time.time() - AFFINITY_PIN_TTL_S),
        ).fetchone()
        return (row["provider"], row["model"]) if row else None

    def affinity_count(self) -> int:
        return self._conn().execute(
            "SELECT COUNT(*) AS n FROM affinity_pin").fetchone()["n"]

    def reset_affinity(self) -> None:
        self._write([("DELETE FROM affinity_pin", ())])

    # — single-flight leases ——————————————————————————————————————————————

    def acquire_lease(self, job: str, ttl_s: float) -> str | None:
        """Claim *job* across every worker on this host, atomically.

        SQLite rather than an flock, for three reasons. An flock is released
        when a process dies but NOT when it hangs, so a worker stuck in a
        twenty-minute scrape would hold it forever and the job could never run
        again; a lease expires. The bug being fixed is also not really a mutex
        bug -- the due-check reads a timestamp written at the END of a job that
        takes minutes, so the "due" window is minutes wide and every worker
        passes its own in-process flag -- and making the check-and-claim atomic
        is a compare-and-set, which this is. And a lease is visible to an
        operator asking why a job did not run, where an flock is not.
        """
        import uuid

        now = time.time()
        token = uuid.uuid4().hex
        claimed = self._write([(
            "INSERT INTO lease(job, holder, acquired_at, expires_at) "
            "VALUES(?, ?, ?, ?) "
            "ON CONFLICT(job) DO UPDATE SET holder=excluded.holder, "
            "acquired_at=excluded.acquired_at, expires_at=excluded.expires_at "
            "WHERE lease.expires_at < excluded.acquired_at",
            (job, token, now, now + ttl_s),
        )])
        return token if claimed else None

    def renew_lease(self, job: str, token: str, ttl_s: float) -> bool:
        return self._write([(
            "UPDATE lease SET expires_at = ? WHERE job = ? AND holder = ?",
            (time.time() + ttl_s, job, token),
        )]) > 0

    def release_lease(self, job: str, token: str) -> None:
        self._write([(
            "DELETE FROM lease WHERE job = ? AND holder = ?", (job, token),
        )])

    def leases(self) -> list[dict]:
        now = time.time()
        rows = self._conn().execute(
            "SELECT job, holder, acquired_at, expires_at FROM lease "
            "WHERE expires_at > ? ORDER BY job", (now,),
        ).fetchall()
        return [
            {
                "job": r["job"],
                "holder": r["holder"],
                "expires_in": round(r["expires_at"] - now, 1),
                "held_for": round(now - r["acquired_at"], 1),
            }
            for r in rows
        ]

    # — derived-cache invalidation ————————————————————————————————————————

    def bump_cache_epoch(self) -> None:
        self._write([(
            "INSERT INTO meta(k, v) VALUES('cache_epoch', '1') "
            "ON CONFLICT(k) DO UPDATE SET v = CAST(CAST(meta.v AS INTEGER) + 1 AS TEXT)",
            (),
        )])

    def cache_epoch(self) -> int:
        row = self._conn().execute(
            "SELECT v FROM meta WHERE k = 'cache_epoch'").fetchone()
        try:
            return int(row["v"]) if row else 0
        except (TypeError, ValueError):
            return 0

    # — Responses conversation store ——————————————————————————————————————

    def store_response(self, response_id: str, messages: list[dict]) -> bool:
        """Save a transcript where every worker can find it.

        This is the one piece of state whose absence is a hard error rather than
        a degradation: a client that sends previous_response_id and lands on a
        worker without it gets a 400, roughly (N-1)/N of the time. Everything
        else here merely routes worse when it is not shared.

        Transcripts are kept as compressed bytes and measured that way. Every
        cap is enforced on save, oldest-first by last use: the count cap, the
        unused-expiry, and the whole-store size cap. A single transcript over
        the size cap is not kept. Returns whether it is kept.
        """
        if not response_id:
            return False
        import json
        import zlib

        _, _, max_bytes = store_limits()
        data = zlib.compress(json.dumps(messages, ensure_ascii=False).encode("utf-8"), 1)
        if len(data) > max_bytes:
            return False
        now = time.time()
        self._write([
            (
                "INSERT INTO response(response_id, messages, last_used) "
                "VALUES(?, ?, ?) "
                "ON CONFLICT(response_id) DO UPDATE SET messages=excluded.messages, "
                "last_used=excluded.last_used",
                (response_id, data, now),
            ),
            (
                "DELETE FROM response WHERE last_used < ?",
                (now - STORE_UNUSED_TTL_S,),
            ),
            (
                "DELETE FROM response WHERE response_id IN ("
                "  SELECT response_id FROM response ORDER BY last_used DESC "
                "  LIMIT -1 OFFSET ?)",
                (MAX_STORED_RESPONSES,),
            ),
        ])
        self._write([
            (
                "DELETE FROM response WHERE response_id IN ("
                "  SELECT response_id FROM ("
                "    SELECT response_id, SUM(LENGTH(messages)) OVER ("
                "      ORDER BY last_used DESC) AS running "
                "    FROM response) WHERE running > ?)",
                (max_bytes,),
            ),
        ])
        row = self._conn().execute(
            "SELECT 1 FROM response WHERE response_id = ?", (response_id,),
        ).fetchone()
        return row is not None

    def load_response(self, response_id: str) -> list[dict] | None:
        import json
        import zlib

        row = self._conn().execute(
            "SELECT messages, last_used FROM response WHERE response_id = ?",
            (response_id,),
        ).fetchone()
        if row is None:
            return None
        if time.time() - row["last_used"] > STORE_UNUSED_TTL_S:
            try:
                self._write([(
                    "DELETE FROM response WHERE response_id = ?",
                    (response_id,),
                )])
            except Exception:  # noqa: BLE001 — a stale row is not worth failing a read
                pass
            return None
        # An LRU touch on every read would make every read a write transaction.
        # Refreshing only once a minute keeps the eviction order accurate to far
        # finer than a 256-entry cap needs.
        if time.time() - row["last_used"] > 60:
            try:
                self._write([(
                    "UPDATE response SET last_used = ? WHERE response_id = ?",
                    (time.time(), response_id),
                )])
            except Exception:  # noqa: BLE001 — a stale LRU stamp is not worth failing a read
                pass
        blob = row["messages"]
        if isinstance(blob, str):
            blob = blob.encode("utf-8")
        try:
            try:
                return json.loads(zlib.decompress(bytes(blob)).decode("utf-8"))
            except (ValueError, TypeError, zlib.error):
                # Rows written before compression went in as plain JSON text;
                # damaged bytes fail this parse too and fall to None below
                # instead of raising a 500.
                return json.loads(bytes(blob).decode("utf-8"))
        except (ValueError, TypeError):
            return None

    def delete_response(self, response_id: str) -> bool:
        return self._write([(
            "DELETE FROM response WHERE response_id = ?", (response_id,),
        )]) > 0

    def clear_responses(self) -> None:
        self._write([("DELETE FROM response", ())])

    # — usage, tokens and health ——————————————————————————————————————————

    def record_usage(self, key: str, *, requests: int = 0, prompt: int = 0,
                     completion: int = 0, total: int = 0, cost: float = 0.0,
                     cost_source: str | None = None, cache_read: int = 0,
                     cache_creation: int = 0, unpriced: bool = False) -> None:
        import json

        from .usage import day_key

        now = time.time()
        stmts = []
        if requests or total:
            # Second-granularity buckets rather than one row per request: the
            # minute window is a SUM over the last sixty, so bucketing keeps the
            # row count bounded by rate rather than by volume. The cost is that
            # the window is accurate to a second, not a microsecond.
            stmts.append((
                "INSERT INTO usage_second(key, sec, requests, tokens) VALUES(?,?,?,?) "
                "ON CONFLICT(key, sec) DO UPDATE SET "
                "requests=requests+excluded.requests, tokens=tokens+excluded.tokens",
                (key, int(now), requests, total),
            ))
            stmts.append((
                "INSERT INTO usage_day(key, day_key, requests, tokens) VALUES(?,?,?,?) "
                "ON CONFLICT(key, day_key) DO UPDATE SET "
                "requests=requests+excluded.requests, tokens=tokens+excluded.tokens",
                (key, day_key(), requests, total),
            ))
        unpriced_req = 1 if unpriced else 0
        unpriced_tok = (total or (prompt + completion)) if unpriced else 0
        stmts.append((
            "INSERT INTO usage_model(key, lifetime_requests, lifetime_prompt, "
            "  lifetime_completion, lifetime_total, lifetime_cost, cost_sources, "
            "  lifetime_cache_read, lifetime_cache_creation, "
            "  unpriced_requests, unpriced_tokens) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "  lifetime_requests=lifetime_requests+excluded.lifetime_requests, "
            "  lifetime_prompt=lifetime_prompt+excluded.lifetime_prompt, "
            "  lifetime_completion=lifetime_completion+excluded.lifetime_completion, "
            "  lifetime_total=lifetime_total+excluded.lifetime_total, "
            "  lifetime_cost=lifetime_cost+excluded.lifetime_cost, "
            "  lifetime_cache_read=lifetime_cache_read+excluded.lifetime_cache_read, "
            "  lifetime_cache_creation=lifetime_cache_creation+excluded.lifetime_cache_creation, "
            "  unpriced_requests=unpriced_requests+excluded.unpriced_requests, "
            "  unpriced_tokens=unpriced_tokens+excluded.unpriced_tokens",
            (key, requests, prompt, completion, total, cost, json.dumps({}),
             cache_read or 0, cache_creation or 0, unpriced_req, unpriced_tok),
        ))
        if cost_source:
            # Kept as JSON because it is a small open-ended map read only by the
            # report; a table would buy a join for something never queried.
            stmts.append((
                "UPDATE usage_model SET cost_sources = json_set("
                "  CASE WHEN json_valid(cost_sources) THEN cost_sources ELSE '{}' END, "
                "  '$.' || ?, "
                "  COALESCE(json_extract(cost_sources, '$.' || ?), 0) + 1) "
                "WHERE key = ?",
                (cost_source, cost_source, key),
            ))
        self._write(stmts)
        # The per-day ledger is buffered rather than written here: a request
        # already paid for its reply, and the flush is on its own timer.
        self.record_ledger(
            key, requests=requests, prompt=prompt, completion=completion,
            total=total, cost=cost, cost_sources=({cost_source: 1} if cost_source else {}),
            usage_less=1 if unpriced else 0,
        )

    def record_outcome(self, key: str, ok: bool,
                       latency_ms: float | None = None) -> None:
        """Append to this key's ring of recent attempts, then trim it to size.

        A ring of rows rather than a counter, so the window stays what it has
        always been: the last HEALTH_WINDOW *attempts*, not the last N minutes.
        Time-bucketed counters would be cheaper but would change what health
        means -- at low request rates a broken provider would never accumulate
        enough samples inside the window to be demoted at all.

        Because SQLite serialises writers, the autoincrement id IS the true
        global attempt order, so the surviving rows are exactly the deque a
        single process would have held. Each row carries the worker that wrote
        it, which costs nothing here and lets the report break health down by
        worker.
        """
        from .usage import HEALTH_WINDOW

        self._write([
            (
                "INSERT INTO outcome(key, ok, latency_ms, worker, ts) VALUES(?,?,?,?,?)",
                (key, 1 if ok else 0, latency_ms, self.worker, time.time()),
            ),
            (
                "DELETE FROM outcome WHERE key = ? AND id <= ("
                "  SELECT MIN(id) FROM (SELECT id FROM outcome WHERE key = ? "
                "                       ORDER BY id DESC LIMIT ?)) - 1",
                (key, key, HEALTH_WINDOW),
            ),
        ])
        if not ok:
            self.record_ledger(key, failed=1)

    def _usage_row_from(self, key: str) -> UsageRow:
        from .usage import day_key

        conn = self._conn()
        now = time.time()
        minute = conn.execute(
            "SELECT COALESCE(SUM(requests),0) AS r, COALESCE(SUM(tokens),0) AS t "
            "FROM usage_second WHERE key = ? AND sec > ?",
            (key, int(now) - 60),
        ).fetchone()
        day = conn.execute(
            "SELECT requests, tokens FROM usage_day WHERE key = ? AND day_key = ?",
            (key, day_key()),
        ).fetchone()
        health = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(ok),0) AS ok, "
            "       AVG(latency_ms) AS lat FROM outcome WHERE key = ?",
            (key,),
        ).fetchone()
        samples = health["n"] or 0
        return UsageRow(
            req_min=minute["r"] or 0,
            req_day=(day["requests"] if day else 0),
            tok_min=minute["t"] or 0,
            tok_day=(day["tokens"] if day else 0),
            success_rate=(health["ok"] / samples) if samples else 1.0,
            avg_latency_ms=(health["lat"] or 0.0),
            health_samples=samples,
        )

    def usage_row(self, key: str) -> UsageRow:
        return self._usage_row_from(key)

    def usage_snapshot(self, key: str) -> tuple[int, int]:
        row = self._usage_row_from(key)
        return row.req_min, row.req_day

    def token_snapshot(self, key: str) -> tuple[int, int]:
        row = self._usage_row_from(key)
        return row.tok_min, row.tok_day

    def health_snapshot(self, key: str) -> tuple[float, float, int]:
        row = self._usage_row_from(key)
        return row.success_rate, row.avg_latency_ms, row.health_samples

    def snapshot(self) -> StateSnapshot:
        """Take the whole read set in a handful of queries.

        This is the method the ordering passes exist to make cheap. Per-key
        queries would be a thousand round trips on a large pool; this is five,
        reused by every accessor for the life of one request.
        """
        from .usage import day_key

        conn = self._conn()
        now = time.time()
        rows: dict[str, dict] = {}

        def _slot(key):
            return rows.setdefault(key, {
                "req_min": 0, "req_day": 0, "tok_min": 0, "tok_day": 0,
                "ok": 0, "n": 0, "lat_sum": 0.0, "lat_n": 0,
            })

        for r in conn.execute(
            "SELECT key, SUM(requests) AS r, SUM(tokens) AS t FROM usage_second "
            "WHERE sec > ? GROUP BY key", (int(now) - 60,),
        ):
            slot = _slot(r["key"])
            slot["req_min"] = r["r"] or 0
            slot["tok_min"] = r["t"] or 0

        for r in conn.execute(
            "SELECT key, requests, tokens FROM usage_day WHERE day_key = ?",
            (day_key(),),
        ):
            slot = _slot(r["key"])
            slot["req_day"] = r["requests"]
            slot["tok_day"] = r["tokens"]

        for r in conn.execute(
            "SELECT key, COUNT(*) AS n, SUM(ok) AS ok, "
            "       SUM(COALESCE(latency_ms, 0)) AS lat_sum, "
            "       SUM(CASE WHEN latency_ms IS NULL THEN 0 ELSE 1 END) AS lat_n "
            "FROM outcome GROUP BY key",
        ):
            slot = _slot(r["key"])
            slot["n"] = r["n"] or 0
            slot["ok"] = r["ok"] or 0
            slot["lat_sum"] = r["lat_sum"] or 0.0
            slot["lat_n"] = r["lat_n"] or 0

        materialized = {
            key: UsageRow(
                req_min=v["req_min"], req_day=v["req_day"],
                tok_min=v["tok_min"], tok_day=v["tok_day"],
                success_rate=(v["ok"] / v["n"]) if v["n"] else 1.0,
                avg_latency_ms=(v["lat_sum"] / v["lat_n"]) if v["lat_n"] else 0.0,
                health_samples=v["n"],
            )
            for key, v in rows.items()
        }
        saturated = frozenset(
            r["key"] for r in conn.execute(
                "SELECT key FROM saturation WHERE expires_at > ? AND expires_at <= ?",
                (now, now + MAX_SATURATION_COOLDOWN_S),
            )
        )
        return _MaterializedSnapshot(materialized, saturated)

    def usage_rows(self) -> list[tuple[str, dict]]:
        import json

        conn = self._conn()
        out: list[tuple[str, dict]] = []
        for r in conn.execute(
            "SELECT key, lifetime_requests, lifetime_prompt, lifetime_completion, "
            "       lifetime_total, lifetime_cost, cost_sources, "
            "       lifetime_cache_read, lifetime_cache_creation, "
            "       unpriced_requests, unpriced_tokens FROM usage_model",
        ).fetchall():
            row = self._usage_row_from(r["key"])
            try:
                sources = json.loads(r["cost_sources"])
            except (TypeError, ValueError):
                sources = {}
            out.append((r["key"], {
                "requests": r["lifetime_requests"],
                "prompt_tokens": r["lifetime_prompt"],
                "completion_tokens": r["lifetime_completion"],
                "total_tokens": r["lifetime_total"],
                "cost": round(r["lifetime_cost"], 8),
                "cost_sources": sources,
                "cache_read_tokens": r["lifetime_cache_read"],
                "cache_creation_tokens": r["lifetime_cache_creation"],
                "unpriced_requests": r["unpriced_requests"],
                "unpriced_tokens": r["unpriced_tokens"],
                "tokens_last_60s": row.tok_min,
                "tokens_today": row.tok_day,
                "success_rate": row.success_rate,
                "avg_latency_ms": row.avg_latency_ms,
                "health_samples": row.health_samples,
            }))
        return out

    def health_by_worker(self, key: str) -> list[dict]:
        """Which worker saw what, over the same ring routing reads.

        Routing needs one merged number; an operator asking why a model looks
        unhealthy often wants to know whether it is one worker or all of them —
        an uneven account binding and a genuinely failing upstream look the same
        from the merged rate.
        """
        rows = self._conn().execute(
            "SELECT worker, COUNT(*) AS n, SUM(ok) AS ok, AVG(latency_ms) AS lat "
            "FROM outcome WHERE key = ? GROUP BY worker ORDER BY worker", (key,),
        ).fetchall()
        return [
            {
                "worker": r["worker"],
                "samples": r["n"],
                "success_rate": (r["ok"] or 0) / r["n"] if r["n"] else 1.0,
                "avg_latency_ms": round(r["lat"] or 0.0, 1),
            }
            for r in rows
        ]

    def record_usage_reader(self, provider: str, state: dict) -> None:
        import json as _json

        rows = state.get("rows") or []
        self._write([(
            "INSERT INTO usage_reader(provider, status, reason, permission, rows, "
            "  observed_at, due_at) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(provider) DO UPDATE SET status=excluded.status, "
            "  reason=excluded.reason, permission=excluded.permission, "
            "  rows=excluded.rows, observed_at=excluded.observed_at, "
            "  due_at=excluded.due_at",
            (provider, str(state.get("status") or ""), str(state.get("reason") or ""),
             str(state.get("permission") or ""), _json.dumps(rows),
             float(state.get("observed_at") or 0.0), float(state.get("due_at") or 0.0)),
        )])

    def usage_reader_rows(self) -> dict:
        import json as _json

        out = {}
        for r in self._conn().execute(
            "SELECT provider, status, reason, permission, rows, observed_at, due_at "
            "FROM usage_reader ORDER BY provider"
        ).fetchall():
            try:
                rows = _json.loads(r["rows"] or "[]")
            except (TypeError, ValueError):
                rows = []
            out[r["provider"]] = {
                "status": r["status"], "reason": r["reason"], "permission": r["permission"],
                "rows": rows, "observed_at": r["observed_at"], "due_at": r["due_at"],
            }
        return out

    def reset_usage(self) -> str:
        import datetime

        self._write([
            ("DELETE FROM usage_second", ()),
            ("DELETE FROM usage_day", ()),
            ("DELETE FROM usage_model", ()),
            ("DELETE FROM outcome", ()),
            ("DELETE FROM paid_free", ()),
            ("DELETE FROM saturation", ()),
        ])
        stamp = datetime.datetime.now(datetime.UTC).isoformat()
        self._write([(
            "INSERT INTO meta(k, v) VALUES('usage_since', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (stamp,),
        )])
        return stamp

    @property
    def usage_since(self) -> str:
        """Shared, so worker B does not report its own boot time after A reset."""
        row = self._conn().execute(
            "SELECT v FROM meta WHERE k = 'usage_since'").fetchone()
        return row["v"] if row else self._usage_since

    def flag_paid_free(self, key: str, cost: float, source: str) -> bool:
        claimed = self._write([(
            "INSERT INTO paid_free(key, cost, source, n) VALUES(?, ?, ?, 1) "
            "ON CONFLICT(key) DO UPDATE SET n = n + 1, "
            "cost = MAX(cost, excluded.cost)",
            (key, round(cost, 8), source),
        )])
        if not claimed:
            return False
        row = self._conn().execute(
            "SELECT n FROM paid_free WHERE key = ?", (key,)).fetchone()
        # True only for the FIRST observation, so the caller persists it once
        # across the whole deployment rather than once per worker.
        return bool(row and row["n"] == 1)

    def paid_free_flags(self) -> dict[str, dict]:
        return {
            r["key"]: {
                "observed_cost": r["cost"],
                "cost_source": r["source"],
                "samples": r["n"],
            }
            for r in self._conn().execute(
                "SELECT key, cost, source, n FROM paid_free").fetchall()
        }

    # -- monthly budget spend & billing reconciliation --

    def _ledger(self) -> BillingLedger:
        """The attached durable ledger, else one over this store's own tables."""
        if self._billing_ledger is not None:
            return self._billing_ledger
        own = getattr(self, "_own_ledger", None)
        if own is None:
            own = _BoundBillingLedger(self)
            self._own_ledger = own
        return own

    # With the durable ledger attached (the normal case) the inherited methods
    # apply, including the pending-write retry; these tables are the fallback.

    def record_monthly_spend(self, month: str, provider: str, **kw) -> None:
        if self._billing_ledger is not None:
            return super().record_monthly_spend(month, provider, **kw)
        self._ledger().record_monthly_spend(month, provider, **kw)

    def monthly_spend_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return super().monthly_spend_rows(month)
        return self._ledger().monthly_spend_rows(month)

    def upsert_billing_reconcile(self, month: str, provider: str,
                                 reported_cost: float | None, **kw) -> None:
        if self._billing_ledger is not None:
            return super().upsert_billing_reconcile(month, provider, reported_cost, **kw)
        self._ledger().upsert_billing_reconcile(month, provider, reported_cost, **kw)

    def billing_reconcile_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return super().billing_reconcile_rows(month)
        return self._ledger().billing_reconcile_rows(month)

    def daily_spend_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return super().daily_spend_rows(month)
        return self._ledger().daily_spend_rows(month)

    def upsert_reported_days(self, month: str, provider: str, days: dict,
                             *, fetched_at: float) -> None:
        if self._billing_ledger is not None:
            return super().upsert_reported_days(month, provider, days, fetched_at=fetched_at)
        self._ledger().upsert_reported_days(month, provider, days, fetched_at=fetched_at)

    def reported_day_rows(self, month: str) -> dict[str, dict]:
        if self._billing_ledger is not None:
            return super().reported_day_rows(month)
        return self._ledger().reported_day_rows(month)

    def billing_snapshot(self, month: str) -> dict:
        if self._billing_ledger is not None:
            return super().billing_snapshot(month)
        return self._ledger().billing_snapshot(month)

    def publish_report(self, month: str, provider: str, **kw) -> bool:
        if self._billing_ledger is not None:
            return super().publish_report(month, provider, **kw)
        return self._ledger().publish_report(month, provider, **kw)

    def record_reconcile_error(self, month: str, provider: str, error: str, **kw) -> None:
        if self._billing_ledger is not None:
            return super().record_reconcile_error(month, provider, error, **kw)
        self._ledger().record_reconcile_error(month, provider, error, **kw)

    # — diagnostics ———————————————————————————————————————————————————————

    def diagnostics(self) -> dict:
        conn = self._conn()

        def _count(table: str) -> int:
            try:
                return conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
            except Exception:  # noqa: BLE001 — a diagnostic must not raise
                return -1

        try:
            page_count = conn.execute("PRAGMA page_count").fetchone()[0]
            page_size = conn.execute("PRAGMA page_size").fetchone()[0]
            size_bytes = page_count * page_size
            journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        except Exception:  # noqa: BLE001
            size_bytes, journal = -1, "unknown"

        from .usage import day_key

        return {
            "backend": self.kind,
            "shared": True,
            "path": str(self.path),
            "journal_mode": journal,
            "size_bytes": size_bytes,
            "schema_version": _SCHEMA_VERSION,
            "worker": self.worker,
            "day_key": day_key(),
            "metered_keys": _count("usage_model"),
            "cooling_keys": _count("saturation"),
            "stored_conversations": _count("response"),
            "affinity_pins": _count("affinity_pin"),
            "capability_gap_keys": _count("capability_gap"),
            "failures_held": _count("failure"),
            "outcome_rows": _count("outcome"),
            "leases": self.leases(),
            "cache_epoch": self.cache_epoch(),
            "usage_since": self.usage_since,
        }

    # — failure ring ——————————————————————————————————————————————————————

    def record_failure(self, record: dict) -> None:
        """Append, then trim to the cap.

        The cap becomes 250 for the whole deployment rather than 250 per
        worker. That is a change, and on balance a fix: the report finally
        means "the last 250 failures" rather than "the last 250 this worker
        happened to serve", which was never the question anyone was asking.
        """
        import json

        self._write([
            (
                "INSERT INTO failure(ts, payload) VALUES(?, ?)",
                (record.get("ts", time.time()), json.dumps(record)),
            ),
            (
                "DELETE FROM failure WHERE id <= "
                "(SELECT MIN(id) FROM (SELECT id FROM failure ORDER BY id DESC "
                "                      LIMIT ?)) - 1",
                (FAILURE_LOG_MAX,),
            ),
        ])

    def failure_records(self, since_ts: float | None = None) -> list[dict]:
        import json

        cutoff = time.time() - FAILURE_LOG_TTL_S
        if since_ts is not None:
            cutoff = max(cutoff, since_ts)
        rows = self._conn().execute(
            "SELECT payload FROM failure WHERE ts >= ? ORDER BY id DESC", (cutoff,),
        ).fetchall()
        out = []
        for r in rows:
            try:
                out.append(json.loads(r["payload"]))
            except (TypeError, ValueError):
                continue
        return out

    def reset_failures(self) -> None:
        self._write([("DELETE FROM failure", ())])


# ---------------------------------------------------------------------------
# Durable billing ledger (month-to-date spend and reconcile rows)
# ---------------------------------------------------------------------------
#
# Everything else in this module is operational telemetry that is meant to
# reset on boot. Month-to-date spend is not: a budget that forgets what was
# spent every time the container restarts is no budget at all. So these two
# tables live in their own small SQLite file, opened whatever the worker count
# (one worker included), and never truncated.

_BILLING_DDL = [
    _USAGE_DDL,
    """CREATE TABLE IF NOT EXISTS daily_spend (
  day               TEXT NOT NULL,
  provider          TEXT NOT NULL,
  computed_cost     REAL NOT NULL DEFAULT 0.0,
  conservative_cost REAL NOT NULL DEFAULT 0.0,
  unpriced_requests INTEGER NOT NULL DEFAULT 0,
  unpriced_tokens   INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, provider)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS reported_day (
  month    TEXT NOT NULL,
  provider TEXT NOT NULL,
  day      TEXT NOT NULL,
  amount   REAL NOT NULL,
  PRIMARY KEY (month, provider, day)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS reported_meta (
  month      TEXT NOT NULL,
  provider   TEXT NOT NULL,
  fetched_at REAL NOT NULL,
  PRIMARY KEY (month, provider)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS pending_applied (
  id TEXT PRIMARY KEY
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS monthly_spend (
  month             TEXT NOT NULL,
  provider          TEXT NOT NULL,
  computed_cost     REAL NOT NULL DEFAULT 0.0,
  conservative_cost REAL NOT NULL DEFAULT 0.0,
  unpriced_requests INTEGER NOT NULL DEFAULT 0,
  unpriced_tokens   INTEGER NOT NULL DEFAULT 0,
  updated_at        REAL NOT NULL,
  PRIMARY KEY (month, provider)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS billing_reconcile (
  month          TEXT NOT NULL,
  provider       TEXT NOT NULL,
  reported_cost  REAL,
  currency       TEXT NOT NULL DEFAULT 'usd',
  last_synced_at REAL,
  last_error     TEXT,
  source         TEXT NOT NULL DEFAULT '',
  local_at_sync  REAL,
  PRIMARY KEY (month, provider)
) WITHOUT ROWID""",
]


class BillingLedger:
    """Month-to-date spend and provider-reported cost, persisted in SQLite.

    One connection per thread (gthread runs several threads per worker), WAL
    so several workers can share the file, and ``BEGIN IMMEDIATE`` on every
    write so two workers adding spend at once serialise instead of losing an
    update.
    """

    kind = "billing-sqlite"

    def __init__(self, path) -> None:
        import pathlib

        self.path = pathlib.Path(path)
        self._local = threading.local()
        # Spend that SQLite could not take is appended here (fsync'd) and
        # replayed exactly once; readers in every worker add what is still
        # unreplayed, so a busy database never loses or hides a charge.
        self._journal = self.path.with_name(self.path.name + ".pending")
        self._journal_lock = self.path.with_name(self.path.name + ".pending.lock")
        # Autocommit DDL: CREATE TABLE IF NOT EXISTS needs no explicit
        # transaction, and taking the write lock here made every worker that
        # starts during traffic queue behind live spend writes.
        _ensure_billing_schema(self._conn())
        # Startup (or a sibling worker's open) applies anything left behind,
        # including spend held by workers that crashed.
        self.replay_journal()
        with contextlib.suppress(Exception):
            self.recover_dead_markers()

    def _conn(self):
        import sqlite3

        conn = getattr(self._local, "conn", None)
        if conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.path), timeout=BILLING_BUSY_TIMEOUT_S, isolation_level=None,
                check_same_thread=False,
            )
            conn.execute("PRAGMA journal_mode=WAL")
            # NORMAL with WAL is durable across a process crash (only host power
            # loss can drop the last commits) and keeps each write short, so
            # concurrent writers do not queue into the busy timeout.
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(f"PRAGMA busy_timeout={int(BILLING_BUSY_TIMEOUT_S * 1000)}")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def _write(self, sql: str, params: tuple) -> None:
        self._write_many([(sql, params)])

    def _write_many(self, statements) -> None:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            for sql, params in statements:
                conn.execute(sql, params)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # -- pending-spend journal --

    @contextlib.contextmanager
    def _journal_locked(self):
        import fcntl

        self._journal_lock.parent.mkdir(parents=True, exist_ok=True)
        with open(self._journal_lock, "a") as lk:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk.fileno(), fcntl.LOCK_UN)

    def _journal_append(self, month: str, provider: str, amounts: dict, day: str) -> None:
        import uuid

        self._journal_append_entry({"id": uuid.uuid4().hex, "month": month, "day": day,
                                    "provider": provider, **amounts})

    def _journal_append_entry(self, entry: dict) -> None:
        import json
        import os

        line = json.dumps(entry) + "\n"
        with self._journal_locked(), open(self._journal, "a+b") as fh:
            # A torn earlier append (ENOSPC, a crash mid-write) leaves no
            # trailing newline; start this entry on its own line so it can
            # never be glued onto the fragment and lost with it.
            fh.seek(0, os.SEEK_END)
            if fh.tell() > 0:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    line = "\n" + line
            fh.write(line.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())

    def _journal_entries(self, rejects: list | None = None) -> list[dict]:
        """Parsed journal entries; lines that are not usable go to *rejects*."""
        import json

        if self._journal is None or not self._journal.exists():
            return []
        out = []
        for raw in self._journal.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                entry = None  # a line torn by a crash or a full disk mid-append
            if _valid_journal_entry(entry):
                out.append(entry)
            elif rejects is not None:
                rejects.append(raw)
        return out

    def _applied_ids(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            found.update(r[0] for r in self._conn().execute(
                f"SELECT id FROM pending_applied WHERE id IN ({marks})", chunk).fetchall())
        return found

    @property
    def rejected_path(self):
        if self._journal is None:
            return None
        return self._journal.with_name(self._journal.name + ".rejected")

    def unresolved_reason(self) -> str | None:
        """Why budgeted spend cannot be fully known from the ledger, or None.

        Checked under the journal lock (the same lock replay holds while it
        moves records to the ``.rejected`` file), so a record in transit is
        always seen in one place or the other. Never raises: an error while
        checking is itself a reason to refuse.

        * ``billing.db.pending.rejected``: records that could not be applied,
          spend of unknown size, until an operator checks and removes it;
        * an unreadable line still in the journal;
        * ``billing.db.unsaved.<pid>``: a worker holds spend that neither SQLite
          nor the journal could take; it removes its own marker once the spend
          is saved, and a marker left by a worker that died stays until an
          operator removes it.
        """
        if self._journal is None:
            return None
        try:
            live = self.recover_dead_markers()  # outside the lock: it may journal
            own = self._marker_path().name
            live = [m for m in live if m != own]  # this worker's own state is checked apart
            with self._journal_locked():
                rej = self.rejected_path
                if rej.exists() and rej.stat().st_size > 0:
                    return (f"unresolved spend records in {rej}: check them, record their "
                            "spend if real, then remove the file to reopen budgeted providers")
                if self._journal.exists() and self._journal.stat().st_size > 0:
                    rejects: list[str] = []
                    self._journal_entries(rejects)
                    if rejects:
                        return f"unreadable spend records in {self._journal}"
                if live:
                    return (f"unsaved spend held by a running worker ({live[0]}); it clears "
                            "when that worker saves it (a worker that stops is recovered "
                            "automatically)")
        except Exception as exc:  # noqa: BLE001 -- cannot check: refuse
            return f"cannot check the spend journal: {type(exc).__name__}: {exc}"
        return None

    def _marker_path(self):
        return self.path.with_name(f"{self.path.name}.unsaved.{_instance_id()}")

    def mark_unsaved(self, entries: list[dict], detail: str = "") -> None:
        """Record this worker's unsaved spend entries where every worker sees them.

        The marker (``billing.db.unsaved.<pid>-<start>-<random>``) holds the
        entries themselves, with ids, and the worker's identity (pid, process
        start time, boot id). Live workers' markers refuse budgeted providers
        everywhere; a dead worker's marker is recovered by any other worker
        (``recover_dead_markers``). Written atomically; best effort: if the
        shared directory cannot take it, this worker still refuses itself.
        """
        import json

        if self._journal is None:
            return
        body = json.dumps({**_process_identity(), "detail": detail,
                           "entries": [{k: e.get(k) for k in _ENTRY_KEYS} for e in entries]})
        try:
            _durable_replace(self._marker_path(), body + "\n")
        except OSError as exc:
            logging.getLogger("llmproxy").error(
                "[budget] could not write the unsaved-spend marker %s: %s",
                self._marker_path(), exc)

    def clear_unsaved(self) -> None:
        """Remove this worker instance's own marker (never another instance's)."""
        if self._journal is None:
            return
        with contextlib.suppress(OSError):
            self._marker_path().unlink()

    def record_entry(self, entry: dict) -> None:
        """Apply one id-tagged spend entry exactly once: SQLite, else the journal."""
        if not _valid_journal_entry(entry):
            raise ValueError("invalid spend entry")
        try:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("INSERT OR IGNORE INTO pending_applied(id) VALUES(?)",
                                   (entry["id"],))
                if cur.rowcount == 1:
                    conn.execute(_SPEND_UPSERT_SQL, _spend_params(
                        entry["month"], entry["provider"], entry))
                    if entry.get("day"):
                        conn.execute(_DAILY_UPSERT_SQL, _daily_params(
                            entry["day"], entry["provider"], entry))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        except Exception:
            if self._journal is None:
                raise
            self._journal_append_entry({k: entry.get(k) for k in _ENTRY_KEYS})

    def recover_dead_markers(self) -> list[str]:
        """Apply and remove the markers of workers that are no longer running.

        A marker whose pid is gone, or whose pid now belongs to a different
        process (another start time or boot), was left by a crashed worker.
        Its entries are applied once by id (to SQLite or the journal), then the
        marker is removed and the event logged, so a crash never blocks budgets.
        A dead worker's marker that cannot be read is charged a conservative
        ``UNREADABLE_MARKER_USD`` per provider named in it, then removed.
        Returns the names of markers that are still live (they keep refusing).
        """
        import json
        import re as _re

        if self._journal is None:
            return []
        log = logging.getLogger("llmproxy")
        live: list[str] = []
        own = self._marker_path().name
        for marker in sorted(self.path.parent.glob(self.path.name + ".unsaved.*")):
            if marker.name == own:
                live.append(marker.name)
                continue
            try:
                raw = marker.read_text(encoding="utf-8", errors="replace")
            except FileNotFoundError:
                continue  # another worker recovered it first
            except OSError:
                live.append(marker.name)
                continue
            try:
                data = json.loads(raw)
                entries = data["entries"]
                if not isinstance(entries, list):
                    raise ValueError("entries")
            except (ValueError, KeyError, TypeError):
                data, entries = None, None
            ident = data if isinstance(data, dict) else _identity_from_name(marker.name)
            if _process_alive(ident):
                live.append(marker.name)
                continue
            try:
                if entries is not None:
                    for e in entries:
                        if _valid_journal_entry(e):
                            self.record_entry(e)
                        else:
                            _durable_append(self.rejected_path, json.dumps(e) + "\n")
                    log.warning("[budget] recovered %d unsaved spend entr(ies) left by a "
                                "worker that is no longer running (%s)", len(entries),
                                marker.name)
                else:
                    providers = sorted(set(_re.findall(
                        r'"provider":\s*"([^"\\]{1,200})"', raw)))
                    month = _month_from_raw(raw) or utc_day()[:7]
                    for prov in providers or ["__unreadable_marker__"]:
                        self.record_entry({
                            "id": f"unreadable-{marker.name[-40:]}-{prov}"[:64],
                            "month": month, "day": None, "provider": prov,
                            "computed_cost": 0.0,
                            "conservative_cost": UNREADABLE_MARKER_USD,
                            "unpriced_requests": 1, "unpriced_tokens": 0})
                    log.error("[budget] unreadable unsaved-spend marker %s from a worker that "
                              "is no longer running: charged a conservative $%.2f to %s and "
                              "removed it", marker.name, UNREADABLE_MARKER_USD,
                              ", ".join(providers) or "no named provider")
                with contextlib.suppress(FileNotFoundError):
                    marker.unlink()
            except Exception as exc:  # noqa: BLE001 -- cannot recover yet: keep refusing
                log.error("[budget] could not recover %s yet: %s", marker.name, exc)
                live.append(marker.name)
        return live

    def replay_journal(self, busy_ms: int | None = None) -> str | None:
        """Apply journaled spend to SQLite exactly once; return an error if any.

        The journal is read under its file lock, but the SQLite writes happen
        without it (a writer waiting on a busy database must not block budget
        reads, which need the same lock). Each entry is applied in its own
        transaction with its id in ``pending_applied``, so a crash or a racing
        worker can never apply it twice. The journal is then compacted under
        the lock: applied entries leave it, entries that arrived meanwhile stay,
        and records that cannot be applied move to the ``.rejected`` file, which
        keeps budgeted providers refused until an operator clears it.
        *busy_ms* bounds how long each write waits on a busy database.
        """
        if self._journal is None:
            return None
        try:
            if not self._journal.exists() or self._journal.stat().st_size == 0:
                return None
            with self._journal_locked():
                entries = self._journal_entries()
            conn = self._conn()
            if busy_ms is not None:
                conn.execute(f"PRAGMA busy_timeout={int(busy_ms)}")
            try:
                for entry in entries:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        cur = conn.execute(
                            "INSERT OR IGNORE INTO pending_applied(id) VALUES(?)", (entry["id"],))
                        if cur.rowcount == 1:
                            conn.execute(_SPEND_UPSERT_SQL, _spend_params(
                                entry["month"], entry["provider"], entry))
                            if entry.get("day"):
                                conn.execute(_DAILY_UPSERT_SQL, _daily_params(
                                    entry["day"], entry["provider"], entry))
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
            finally:
                if busy_ms is not None:
                    conn.execute(
                        f"PRAGMA busy_timeout={int(BILLING_BUSY_TIMEOUT_S * 1000)}")
            with self._journal_locked():
                rejects: list[str] = []
                current = self._journal_entries(rejects)
                applied = self._applied_ids([e["id"] for e in current]) if current else set()
                keep = [e for e in current if e["id"] not in applied]
                if rejects:
                    # Durable in the archive before it leaves the journal.
                    _durable_append(self.rejected_path, "\n".join(rejects) + "\n")
                    logging.getLogger("llmproxy").error(
                        "[budget] %d spend journal record(s) could not be applied and were "
                        "moved to %s; budgeted providers are refused until they are checked "
                        "and that file is removed", len(rejects), self.rejected_path)
                import json as _json
                # Never truncate the live journal: write exactly the entries
                # still unapplied (including any appended since the snapshot)
                # to a new file, fsync it, then atomically rename it over the
                # journal. A crash at any point leaves the old or the new file,
                # never a short one. Appenders hold the same lock, so none is
                # mid-write here.
                _durable_replace(self._journal,
                                 "".join(_json.dumps(e) + "\n" for e in keep))
        except Exception as exc:  # noqa: BLE001 -- entries stay journaled and counted
            return f"{type(exc).__name__}: {exc}"
        return None

    def _journal_snapshot(self, month: str) -> list[dict]:
        if self._journal is None:
            return []
        try:
            if not self._journal.exists() or self._journal.stat().st_size == 0:
                return []
        except OSError:
            pass
        with self._journal_locked():
            return [e for e in self._journal_entries() if e.get("month") == month]

    def _read_with_journal(self, month: str, query):
        """Run *query(conn)* and find unreplayed journal entries, consistently.

        The journal is read first; then the totals and the applied ids are
        read in one SQLite read transaction (one snapshot). An entry a sibling
        replays before that snapshot is in the totals and in the applied set;
        one replayed after it is in neither and is added from the journal. So
        every journaled amount is counted exactly once, never missed.
        """
        entries = self._journal_snapshot(month)
        conn = self._conn()
        conn.execute("BEGIN")
        try:
            result = query(conn)
            applied = self._applied_ids([e["id"] for e in entries]) if entries else set()
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return result, [e for e in entries if e["id"] not in applied]

    def record_monthly_spend(
        self,
        month: str,
        provider: str,
        *,
        computed_cost: float = 0.0,
        conservative_cost: float = 0.0,
        unpriced_requests: int = 0,
        unpriced_tokens: int = 0,
        day: str | None = None,
    ) -> None:
        """Add spend durably: to SQLite, else to the fsync'd journal.

        The month total and the UTC day bucket are written in one transaction.
        Raises only when neither SQLite nor the journal can take it (the caller
        then holds the amount in memory and refuses budgeted calls until it is
        saved).
        """
        day = _bucket_day_for(month, day)
        amounts = {
            "computed_cost": max(0.0, float(computed_cost)),
            "conservative_cost": max(0.0, float(conservative_cost)),
            "unpriced_requests": max(0, int(unpriced_requests)),
            "unpriced_tokens": max(0, int(unpriced_tokens)),
        }
        if self._journal is not None:
            self.replay_journal()
        try:
            stmts = [(_SPEND_UPSERT_SQL, _spend_params(month, provider, amounts))]
            if day is not None:
                stmts.append((_DAILY_UPSERT_SQL, _daily_params(day, provider, amounts)))
            self._write_many(stmts)
        except Exception:
            if self._journal is None:
                raise
            self._journal_append(month, provider, amounts, day)

    def monthly_spend_rows(self, month: str) -> dict[str, dict]:
        rows, unreplayed = self._read_with_journal(month, lambda conn: conn.execute(
            "SELECT provider, computed_cost, conservative_cost, "
            "unpriced_requests, unpriced_tokens, updated_at "
            "FROM monthly_spend WHERE month = ?",
            (month,),
        ).fetchall())
        out = {
            r["provider"]: {
                "computed_cost": r["computed_cost"],
                "conservative_cost": r["conservative_cost"],
                "unpriced_requests": r["unpriced_requests"],
                "unpriced_tokens": r["unpriced_tokens"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        }
        for e in unreplayed:
            row = out.setdefault(e["provider"], {
                "computed_cost": 0.0, "conservative_cost": 0.0,
                "unpriced_requests": 0, "unpriced_tokens": 0, "updated_at": time.time(),
            })
            for k in ("computed_cost", "conservative_cost", "unpriced_requests",
                      "unpriced_tokens"):
                row[k] = (row.get(k) or 0) + (e.get(k) or 0)
        return out

    def daily_spend_rows(self, month: str) -> dict[str, dict]:
        rows, unreplayed = self._read_with_journal(month, lambda conn: conn.execute(
            "SELECT day, provider, computed_cost, conservative_cost, unpriced_requests, "
            "unpriced_tokens FROM daily_spend WHERE day LIKE ?", (f"{month}-%",),
        ).fetchall())
        out: dict[str, dict] = {}
        for r in rows:
            out.setdefault(r["provider"], {})[r["day"]] = {k: r[k] for k in _AMOUNT_KEYS}
        for e in unreplayed:
            if e.get("day"):
                _add_amounts(out.setdefault(e["provider"], {}).setdefault(
                    e["day"], _zero_amounts()), e)
        return out

    def upsert_reported_days(self, month: str, provider: str, days: dict,
                             *, fetched_at: float) -> None:
        # One transaction, and only if this poll started after the stored one:
        # a slow older poll must never overwrite a newer report.
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT fetched_at FROM reported_meta WHERE month = ? AND provider = ?",
                (month, provider)).fetchone()
            if row is not None and float(row[0]) > float(fetched_at):
                conn.execute("ROLLBACK")
                return
            conn.execute("DELETE FROM reported_day WHERE month = ? AND provider = ?",
                         (month, provider))
            conn.execute(
                "INSERT INTO reported_meta(month, provider, fetched_at) VALUES(?, ?, ?) "
                "ON CONFLICT(month, provider) DO UPDATE SET fetched_at = excluded.fetched_at",
                (month, provider, float(fetched_at)))
            for day, amount in (days or {}).items():
                conn.execute("INSERT INTO reported_day(month, provider, day, amount) "
                             "VALUES(?, ?, ?, ?)", (month, provider, day, float(amount)))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def reported_day_rows(self, month: str) -> dict[str, dict]:
        return self.billing_snapshot(month)["reported"]

    def billing_snapshot(self, month: str) -> dict:
        """Every billing table for *month*, read in one SQLite snapshot.

        Month totals, day buckets, the reconcile row and the per-day report
        (its timestamp and its amounts) all come from the same read
        transaction, plus the journal entries not yet replayed, so a
        concurrent poll or replay can never be half-seen.
        """
        def query(conn):
            return (
                conn.execute(
                    "SELECT provider, computed_cost, conservative_cost, unpriced_requests, "
                    "unpriced_tokens, updated_at FROM monthly_spend WHERE month = ?",
                    (month,)).fetchall(),
                conn.execute(
                    "SELECT day, provider, computed_cost, conservative_cost, unpriced_requests, "
                    "unpriced_tokens FROM daily_spend WHERE day LIKE ?",
                    (f"{month}-%",)).fetchall(),
                conn.execute(
                    "SELECT provider, reported_cost, currency, last_synced_at, last_error, "
                    "source, local_at_sync FROM billing_reconcile WHERE month = ?",
                    (month,)).fetchall(),
                conn.execute("SELECT provider, fetched_at FROM reported_meta WHERE month = ?",
                             (month,)).fetchall(),
                conn.execute("SELECT provider, day, amount FROM reported_day WHERE month = ?",
                             (month,)).fetchall(),
            )

        (spend_r, daily_r, rec_r, meta_r, day_r), unreplayed = self._read_with_journal(
            month, query)
        spend = {r["provider"]: {**{k: r[k] for k in _AMOUNT_KEYS},
                                 "updated_at": r["updated_at"]} for r in spend_r}
        daily: dict[str, dict] = {}
        for r in daily_r:
            daily.setdefault(r["provider"], {})[r["day"]] = {k: r[k] for k in _AMOUNT_KEYS}
        for e in unreplayed:
            _add_amounts(spend.setdefault(e["provider"], {**_zero_amounts(),
                                                          "updated_at": time.time()}), e)
            if e.get("day"):
                _add_amounts(daily.setdefault(e["provider"], {}).setdefault(
                    e["day"], _zero_amounts()), e)
        reconcile = {r["provider"]: {k: r[k] for k in (
            "reported_cost", "currency", "last_synced_at", "last_error", "source",
            "local_at_sync")} for r in rec_r}
        reported: dict[str, dict] = {}
        for r in meta_r:
            reported[r["provider"]] = {"fetched_at": r["fetched_at"], "days": {}}
        for r in day_r:
            reported.setdefault(r["provider"], {"fetched_at": 0.0, "days": {}})["days"][
                r["day"]] = r["amount"]
        return {"spend": spend, "daily": daily, "reconcile": reconcile, "reported": reported}

    def publish_report(self, month: str, provider: str, *, total: float, currency: str,
                       source: str, days: dict, fetched_at: float) -> bool:
        """Store one poll's report (month total and per-day buckets) as one generation.

        A single transaction, applied only if this poll started after the stored
        one, so readers see either the whole previous report or the whole new
        one, and a slow older poll never overwrites a newer report. Returns
        whether it was stored.
        """
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT fetched_at FROM reported_meta WHERE month = ? AND provider = ?",
                (month, provider)).fetchone()
            if row is not None and float(row[0]) > float(fetched_at):
                conn.execute("ROLLBACK")
                return False
            conn.execute(
                "INSERT INTO billing_reconcile(month, provider, reported_cost, currency, "
                "last_synced_at, last_error, source) VALUES(?, ?, ?, ?, ?, NULL, ?) "
                "ON CONFLICT(month, provider) DO UPDATE SET reported_cost = "
                "excluded.reported_cost, currency = excluded.currency, last_synced_at = "
                "excluded.last_synced_at, last_error = NULL, source = excluded.source",
                (month, provider, round(float(total), 10), currency, float(fetched_at), source))
            conn.execute("DELETE FROM reported_day WHERE month = ? AND provider = ?",
                         (month, provider))
            conn.execute(
                "INSERT INTO reported_meta(month, provider, fetched_at) VALUES(?, ?, ?) "
                "ON CONFLICT(month, provider) DO UPDATE SET fetched_at = excluded.fetched_at",
                (month, provider, float(fetched_at)))
            for day, amount in (days or {}).items():
                conn.execute("INSERT INTO reported_day(month, provider, day, amount) "
                             "VALUES(?, ?, ?, ?)", (month, provider, day, float(amount)))
            conn.execute("COMMIT")
            return True
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def record_reconcile_error(self, month: str, provider: str, error: str,
                               *, source: str = "") -> None:
        """Note a failed poll without touching the last published report."""
        self._write(
            "INSERT INTO billing_reconcile(month, provider, reported_cost, currency, "
            "last_synced_at, last_error, source) VALUES(?, ?, NULL, 'usd', NULL, ?, ?) "
            "ON CONFLICT(month, provider) DO UPDATE SET last_error = excluded.last_error",
            (month, provider, error, source))

    def upsert_billing_reconcile(
        self,
        month: str,
        provider: str,
        reported_cost: float | None,
        *,
        currency: str = "usd",
        synced_at: float | None = None,
        error: str | None = None,
        source: str = "",
        local_at_sync: float | None = None,
    ) -> None:
        now = time.time() if synced_at is None else float(synced_at)
        rep = round(float(reported_cost), 10) if reported_cost is not None else None
        at_sync = (round(float(local_at_sync), 10)
                   if rep is not None and local_at_sync is not None else None)
        self._write(
            "INSERT INTO billing_reconcile("
            "  month, provider, reported_cost, currency, last_synced_at, last_error, source,"
            "  local_at_sync"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(month, provider) DO UPDATE SET "
            # A result from a poll that started before the stored one (a slow,
            # older poll finishing late) never replaces the newer figure.
            "  reported_cost = CASE WHEN excluded.reported_cost IS NOT NULL AND "
            "    excluded.last_synced_at >= COALESCE(billing_reconcile.last_synced_at, 0) "
            "    THEN excluded.reported_cost ELSE billing_reconcile.reported_cost END, "
            "  currency = excluded.currency, "
            "  last_synced_at = MAX(excluded.last_synced_at, "
            "    COALESCE(billing_reconcile.last_synced_at, 0)), "
            "  last_error = excluded.last_error, "
            "  source = CASE WHEN excluded.source != '' THEN excluded.source ELSE billing_reconcile.source END, "
            "  local_at_sync = CASE WHEN excluded.reported_cost IS NOT NULL "
            "    THEN excluded.local_at_sync ELSE billing_reconcile.local_at_sync END",
            (month, provider, rep, currency, now, error, source, at_sync),
        )

    def billing_reconcile_rows(self, month: str) -> dict[str, dict]:
        rows = self._conn().execute(
            "SELECT provider, reported_cost, currency, last_synced_at, last_error, source, "
            "local_at_sync FROM billing_reconcile WHERE month = ?",
            (month,),
        ).fetchall()
        return {
            r["provider"]: {
                "reported_cost": r["reported_cost"],
                "currency": r["currency"],
                "last_synced_at": r["last_synced_at"],
                "last_error": r["last_error"],
                "source": r["source"],
                "local_at_sync": r["local_at_sync"],
            }
            for r in rows
        }


class _BoundBillingLedger(BillingLedger):
    """The same ledger SQL over a ``SqliteState``'s own connection and tables."""

    def __init__(self, store: SqliteState) -> None:  # noqa: D107
        self._store = store
        self._journal = None  # the store's own tables: no side journal
        _ensure_billing_schema(store._conn())

    def _conn(self):
        return self._store._conn()

    def close(self) -> None:  # the store owns the connection
        return None


BILLING_BUSY_TIMEOUT_S = 30.0


def _fsync_dir(path) -> None:
    import os

    with contextlib.suppress(OSError):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _durable_append(path, text: str) -> None:
    import os

    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    _fsync_dir(path.parent)


def _durable_replace(path, text: str) -> None:
    import os

    tmp = path.with_name(f"{path.name}.compact.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


# Retries made from a budget check wait at most this long on a busy database,
# so a stalled writer delays an admission decision by about a second, not 30.
BILLING_CHECK_BUSY_MS = 1000

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_DAY_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


UNREADABLE_MARKER_USD = 5.0
_ENTRY_KEYS = ("id", "month", "day", "provider", "computed_cost", "conservative_cost",
               "unpriced_requests", "unpriced_tokens")
_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_INSTANCE: tuple[int, str] | None = None


def _instance_id() -> str:
    """This process's marker identity: pid, start time and a random part."""
    import os
    import uuid

    global _INSTANCE
    pid = os.getpid()
    if _INSTANCE is None or _INSTANCE[0] != pid:  # recomputed after a fork
        ident = _process_identity()
        _INSTANCE = (pid, f"{pid}-{ident['start']}-{uuid.uuid4().hex[:12]}")
    return _INSTANCE[1]


def _proc_start(pid: int) -> str | None:
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8", errors="replace") as fh:
            data = fh.read()
        return data[data.rindex(")") + 2:].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _process_identity() -> dict:
    import os

    return {"pid": os.getpid(), "start": _proc_start(os.getpid()) or "?", "boot": _boot_id()}


def _identity_from_name(name: str) -> dict:
    """pid and start time from a marker name ``...unsaved.<pid>-<start>-<rand>``."""
    tail = name.rsplit(".unsaved.", 1)[-1]
    parts = tail.split("-")
    try:
        return {"pid": int(parts[0]), "start": parts[1] if len(parts) > 1 else None,
                "boot": None}
    except (ValueError, IndexError):
        return {"pid": None, "start": None, "boot": None}


def _process_alive(ident: dict) -> bool:
    """Whether the worker that wrote a marker is still the same running process."""
    import os

    pid = ident.get("pid") if isinstance(ident, dict) else None
    if not isinstance(pid, int) or pid <= 0:
        return False
    boot = ident.get("boot")
    if boot and boot != _boot_id():
        return False  # written before a reboot
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # exists, owned by someone else
    start = ident.get("start")
    current = _proc_start(pid)
    if start and current and start != "?" and current != start:
        return False  # the pid now belongs to a different process
    return True


def _month_from_raw(raw: str) -> str | None:
    m = re.search(r'"month":\s*"(\d{4}-\d{2})"', raw)
    return m.group(1) if m and _MONTH_RE.match(m.group(1)) else None


def _clean_str(v, maxlen: int) -> bool:
    """A string SQLite can bind as UTF-8 (no lone surrogates), within *maxlen*."""
    if not isinstance(v, str) or not (0 < len(v) <= maxlen):
        return False
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return v.isprintable()


_SQLITE_INT_MAX = 2**63 - 1
_MAX_COST_USD = 1e9  # far above any real monthly bill; anything larger is corrupt


def _valid_amount(v, *, integer: bool) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return 0 <= v <= (_SQLITE_INT_MAX if integer else _MAX_COST_USD)
    if integer or not isinstance(v, float):
        return False
    return math.isfinite(v) and 0.0 <= v <= _MAX_COST_USD


def _valid_journal_entry(entry) -> bool:
    """A journal record that can be applied as it stands (every field checked).

    Never raises: amounts are range-checked against what SQLite can bind (and
    a sane ceiling for dollars) without converting huge integers to float.
    """
    try:
        if not isinstance(entry, dict):
            return False
        eid, month, prov, day = (entry.get("id"), entry.get("month"),
                                 entry.get("provider"), entry.get("day"))
        if not (_clean_str(eid, 64) and _ID_RE.match(eid)):
            return False
        if not (_clean_str(month, 7) and _MONTH_RE.match(month)):
            return False
        if not (_clean_str(prov, 200) and prov.strip()):
            return False
        if day is not None and not (_clean_str(day, 10) and _DAY_RE.match(day)
                                    and day.startswith(month + "-")):
            return False
        for k in ("computed_cost", "conservative_cost"):
            if not _valid_amount(entry.get(k, 0.0), integer=False):
                return False
        for k in ("unpriced_requests", "unpriced_tokens"):
            if not _valid_amount(entry.get(k, 0), integer=True):
                return False
        return True
    except Exception:  # noqa: BLE001 -- anything odd is simply not valid
        return False


_SPEND_UPSERT_SQL = (
    "INSERT INTO monthly_spend("
    "  month, provider, computed_cost, conservative_cost,"
    "  unpriced_requests, unpriced_tokens, updated_at"
    ") VALUES(?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(month, provider) DO UPDATE SET "
    "  computed_cost = ROUND(computed_cost + excluded.computed_cost, 10), "
    "  conservative_cost = ROUND(conservative_cost + excluded.conservative_cost, 10), "
    "  unpriced_requests = unpriced_requests + excluded.unpriced_requests, "
    "  unpriced_tokens = unpriced_tokens + excluded.unpriced_tokens, "
    "  updated_at = excluded.updated_at"
)


_DAILY_UPSERT_SQL = (
    "INSERT INTO daily_spend("
    "  day, provider, computed_cost, conservative_cost, unpriced_requests, unpriced_tokens"
    ") VALUES(?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(day, provider) DO UPDATE SET "
    "  computed_cost = ROUND(computed_cost + excluded.computed_cost, 10), "
    "  conservative_cost = ROUND(conservative_cost + excluded.conservative_cost, 10), "
    "  unpriced_requests = unpriced_requests + excluded.unpriced_requests, "
    "  unpriced_tokens = unpriced_tokens + excluded.unpriced_tokens"
)


def _daily_params(day: str, provider: str, amounts: dict) -> tuple:
    return _spend_params(day, provider, amounts)[:-1]


def _spend_params(month: str, provider: str, amounts: dict) -> tuple:
    return (
        month,
        provider,
        max(0.0, float(amounts.get("computed_cost") or 0.0)),
        max(0.0, float(amounts.get("conservative_cost") or 0.0)),
        max(0, int(amounts.get("unpriced_requests") or 0)),
        max(0, int(amounts.get("unpriced_tokens") or 0)),
        time.time(),
    )


def _ensure_billing_schema(conn) -> None:
    """Create the ledger tables, and add columns newer than an existing file."""
    for stmt in _BILLING_DDL:
        conn.execute(stmt)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(billing_reconcile)").fetchall()}
    if "local_at_sync" not in cols:
        import sqlite3
        with contextlib.suppress(sqlite3.OperationalError):  # a racing worker added it
            conn.execute("ALTER TABLE billing_reconcile ADD COLUMN local_at_sync REAL")


_BILLING_DB_PATH: str | None = None
# Why the durable ledger cannot be used, or None. While set, budgeted paid
# providers are refused (fail closed) instead of starting again from $0.
_BILLING_UNAVAILABLE: str | None = None


def configure_billing(db_path) -> None:
    """Choose where month-to-date spend persists. Called before forking.

    Set for every worker count, one included. None keeps spend in process
    memory, which only tests should ever do; a deployment whose ledger cannot
    be opened calls ``mark_billing_unavailable`` instead. Clears any earlier
    unavailable mark.
    """
    global _BILLING_DB_PATH, _BILLING_UNAVAILABLE
    _BILLING_DB_PATH = str(db_path) if db_path else None
    _BILLING_UNAVAILABLE = None


def mark_billing_unavailable(reason: str) -> None:
    """Record that month-to-date spend cannot be read or written durably.

    Budgeted paid routing then fails closed: a budget whose balance cannot be
    read must not reopen at $0 (see ``server._check_provider_budget``).
    """
    global _BILLING_UNAVAILABLE
    _BILLING_UNAVAILABLE = str(reason) or "billing ledger unavailable"


def billing_unavailable_reason() -> str | None:
    return _BILLING_UNAVAILABLE


def billing_db_path() -> str | None:
    return _BILLING_DB_PATH


def probe_billing_store(db_path) -> str | None:
    """Open the billing ledger for real; return None on success, else the reason."""
    try:
        ledger = BillingLedger(db_path)
    except Exception as exc:  # noqa: BLE001 -- every failure is reported, not raised
        return f"{type(exc).__name__}: {exc}"
    ledger.close()
    return None
