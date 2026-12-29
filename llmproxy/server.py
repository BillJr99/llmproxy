"""
server.py — OpenAI-compatible proxy server for llmproxy.

Implements the following OpenAI API endpoints:
  GET  /v1/models                  Aggregate models from all providers
  GET  /v1/models/<model_id>       Single model metadata lookup
  POST /v1/chat/completions        Proxy chat completions (streaming + non-streaming)
  POST /v1/completions             Proxy legacy completions (chat/completions fallback)
  POST /v1/embeddings              Proxy embeddings
  POST /v1/systemone               Proxy TypeSafe Jev decision requests (native body)
  GET  /v1/usage                  Token + cost accounting report
  POST /v1/usage/reset             Clear usage counters (admin-gated)
  GET  /health                     Health check

Model naming convention
-----------------------
GET /v1/models advertises every model in the canonical display form:
    <provider_name>__<upstream_model_id>

For example, an "ollama" provider serving "qwen2.5vl:3b" is shown as
"ollama__qwen2.5vl:3b".  Spaces in either side are replaced with "_".  The
"__" (double underscore) is the unambiguous provider separator; a single "/"
may still appear *inside* the upstream model portion (e.g.
"openrouter__deepseek/deepseek-chat-v3").  This keeps the advertised id free of
a leading "provider/…" segment, which matters for clients that group their
model picker by the text before the first "/" (e.g. opencode) — a leading slash
would collapse every model under one provider group.

Upstream ids that contain multiple slashes are flattened so the display id
carries at most one "/": all but the last slash become "_".  For example an
"openrouter" provider serving "meta-llama/llama-3/instruct" is shown as
"openrouter__meta-llama_llama-3/instruct".  Routing always uses the original
(un-flattened) upstream id when forwarding upstream.

Virtual models (the reserved "llmproxy" namespace) are the exception: they are
advertised in the "llmproxy/<name>" slash form, with any "/" inside <name>
encoded as "__" (e.g. "llmproxy/deep__free", "llmproxy/loadbalanced").  This puts
every virtual under one "llmproxy" picker group with a distinct label per entry
instead of collapsing them.  Each virtual also carries a human-readable,
slash-free ``name`` (e.g. "[llmproxy] Deep — Free") for UIs that display the
``name`` field.

The following input forms are also accepted on every proxied endpoint:
    <provider_name>/<upstream_model_id>     (slash form; interior "/" as "__")
    <upstream_model_id>__<provider_name>    (PR #27 legacy display form)
    <upstream_model_id> (<provider_name>)   (pre-PR #27 legacy display form)
For virtual models the canonical "llmproxy__<name>" form, the legacy three-part
"llmproxy/<name>/<dimension>" form, and an all-"__" spelling are also accepted.

The server strips the provider prefix/suffix before forwarding each request
to the appropriate upstream base URL.
"""

import contextlib
import copy
import datetime
import gzip
import hashlib
import io
import itertools
import json
import logging
import math
import os
import queue
import random
import re
import shutil
import socket
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache

import requests
from flask import (
    Flask,
    Response,
    g,
    has_request_context,
    jsonify,
    make_response,
    request,
    stream_with_context,
)

from . import USER_AGENT, __version__, caching
from . import billing as _billing
from . import fusion as _fusion
from . import route_report as _route_report
from . import stream_normalize as _stream_normalize
from . import toolcall_repair as _toolcall
from .config import (
    DEFAULT_FREE_TIER_CONFIG,
    RESERVED_PROVIDER_NAMES,
    account_bound_cfg,
    flagship_tier_cfg,
    get_config_path,
    get_provider,
    get_routing_metadata_path,
    is_local_provider,
    is_local_url,
    load_config,
    load_flagship_state,
    load_routing_metadata,
    model_is_allowed,
    parse_model_string,
    provider_account_id,
    provider_account_strategy,
    provider_accounts,
    provider_admin_api_key,
    provider_api_key,
    provider_base_url,
    provider_budget_warn_fraction,
    provider_monthly_budget,
    resolve_env_refs,
    routing_metadata_cfg,
    save_config,
    save_flagship_state,
    save_routing_metadata,
)
from .dialects import get_inbound, get_outbound
from .dialects import typesafe as typesafe_dialect
from .dialects.anthropic import ANTHROPIC_VERSION
from .dialects.base import iter_sse_events
from .dialects.responses import UnknownPreviousResponse
from .providers import (
    OVERLAY_REASONING_LEVELS,
    REASONING_LEVELS,
    capabilities_from_listing,
    direct_catalog,
    direct_catalog_allows,
    get_provider_free_info,
    is_local_native_model_id,
)
from .signals import (
    SOURCE_NEUTRAL,
    extract_tool_signals,
    score_signals,
    tier_adjustment,
)

try:
    import fcntl  # POSIX advisory file locking
except ImportError:  # pragma: no cover - non-POSIX (e.g. Windows)
    fcntl = None
from .state import (
    FAILURE_LOG_MAX,
    FAILURE_LOG_TTL_S,
    MAX_SATURATION_COOLDOWN_S,
    get_backend,
)
from .usage import (
    compute_cost,
    extract_usage,
    load_detailed_pricing_map,
    load_pricing_map,
    parse_stream_usage,
)

_ORIG_LOAD_PRICING_MAP = load_pricing_map


def _runtime_pricing_map():
    """Prefer cache-aware PricingEntry map unless load_pricing_map was patched."""
    if load_pricing_map is not _ORIG_LOAD_PRICING_MAP:
        return load_pricing_map()
    return load_detailed_pricing_map()

# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------

app = Flask(__name__)
logger = logging.getLogger("llmproxy.server")

# The per-request audit channel, deliberately separate from `logger`.
#
# It writes bare JSON — one object per line, no level, no timestamp prefix — to
# **stdout**, while everything else llmproxy logs goes to stderr. That split is
# the point: `docker logs` and every collector can tee the two apart, so a
# machine-readable record stream never has to be grepped out of human log
# chatter, and turning the audit on does not change the operational log at all.
#
# ``propagate = False`` keeps these lines out of the root handler that
# ``logging.basicConfig`` installs, which would otherwise print each record a
# second time on stderr with a level prefix, and ``_request_log_mode`` gates
# emission rather than the log level, so the record stream is independent of
# ``server.log_level``.
request_logger = logging.getLogger("llmproxy.requests")
request_logger.propagate = False
if not request_logger.handlers:
    _request_log_handler = logging.StreamHandler(sys.stdout)
    _request_log_handler.setFormatter(logging.Formatter("%(message)s"))
    request_logger.addHandler(_request_log_handler)
    # NOTSET so the channel inherits the root level that logging.basicConfig
    # sets from server.log_level. Pinning it to INFO here would swallow the
    # body-carrying records even with log_level: DEBUG, since propagate is off
    # and this logger's own level would be the one that decides.
    request_logger.setLevel(logging.NOTSET)


def _today_str() -> str:
    """Local calendar day, the daily request file's name. Split out for tests."""
    return datetime.date.today().isoformat()


class _DailyRequestFileHandler(logging.Handler):
    """Append request records to ``<dir>/requests-YYYY-MM-DD.log``.

    One instance per process. Every worker opens its own file description
    with O_APPEND, so several workers share one day file: positions never
    interleave, only whole small writes can. The local date is checked on
    every emit, so the first record after local midnight opens (creating with
    mode 0600) the new day file. Files are never deleted or truncated here.
    """

    def __init__(self, log_dir: str) -> None:
        super().__init__()
        self._dir = log_dir
        self._day: str | None = None
        self._fh = None
        self._lock = threading.Lock()
        self.setFormatter(logging.Formatter("%(message)s"))

    def _open_day(self, day: str) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001 -- closing a stale day file must not fail a request
                pass
            self._fh = None
        fd = os.open(os.path.join(self._dir, f"requests-{day}.log"),
                     os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._fh = os.fdopen(fd, "a", encoding="utf-8")
        self._day = day

    def emit(self, record: logging.LogRecord) -> None:
        day = _today_str()
        with self._lock:
            if self._fh is None or day != self._day:
                self._open_day(day)
            self._fh.write(self.format(record) + "\n")
            self._fh.flush()

    def probe(self) -> None:
        """Open (creating) today's file and close it without writing a record.

        Fails loudly on a missing or unwritable directory, so attach time —
        not the first real request — is where a bad server.log_dir surfaces.
        """
        with self._lock:
            self._open_day(_today_str())
            fh, self._fh = self._fh, None
            self._day = None
        fh.close()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:  # noqa: BLE001 -- see _open_day
                    pass
                self._fh = None
                self._day = None
        super().close()


_UNSET: object = object()
_request_file_dir: object = _UNSET
_request_file_handler: _DailyRequestFileHandler | None = None
_request_file_lock = threading.Lock()


def validate_log_dir(server_cfg: dict) -> None:
    """Refuse a bad request-log directory loudly at startup. See log_dir."""
    want = server_cfg.get("log_dir")
    if not want:
        return
    if not isinstance(want, str) or not os.path.isdir(want):
        raise ValueError(f"server.log_dir is not a directory: {want!r}.")
    if not os.access(want, os.W_OK):
        raise ValueError(f"server.log_dir is not writable: {want!r}.")


def _ensure_request_file_handler(server_cfg: dict) -> None:
    """Attach (or move) the daily request file to ``server.log_dir``.

    Called on every record: cheap pointer comparison in the steady state, and
    it follows a config change without a restart. A bad directory is reported
    once per change and leaves stdout logging untouched.
    """
    global _request_file_dir, _request_file_handler
    # Locked: two first requests racing here used to attach two handlers,
    # and every record was then written twice.
    with _request_file_lock:
        want = server_cfg.get("log_dir")
        if want == _request_file_dir:
            return
        if _request_file_handler is not None:
            request_logger.removeHandler(_request_file_handler)
            _request_file_handler.close()
            _request_file_handler = None
        _request_file_dir = want
        if not want:
            return
        try:
            handler = _DailyRequestFileHandler(want)
            handler.probe()
            request_logger.addHandler(handler)
            _request_file_handler = handler
        except Exception as e:  # noqa: BLE001 -- file logging is best-effort beside stdout
            print(f"[server:request-log] cannot write request records to {want!r}: {e}")


class _StripApiPrefix:
    """Mirror every API route under an ``/api`` prefix.

    Many clients (OpenRouter-, Open WebUI-, and Ollama-style) assume the API
    lives under ``/api`` or ``/api/v1`` and probe e.g. ``/api/v1/models`` before
    falling back. Rather than duplicating ``@app.route`` decorators, this WSGI
    shim strips a leading ``/api`` from PATH_INFO so ``/api/v1/...`` and
    ``/api/v1beta/...`` reach the same handlers as ``/v1/...``. The original
    ``/v1`` surface is unchanged.

    ``/api/admin`` is intentionally NOT aliased: the admin UI/API stays reachable
    only at its canonical ``/admin`` path to keep that surface area small.
    """

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "")
        if path == "/api" or path.startswith("/api/"):
            stripped = path[4:] or "/"
            if not stripped.startswith("/admin"):
                environ["PATH_INFO"] = stripped
        return self.wsgi_app(environ, start_response)


app.wsgi_app = _StripApiPrefix(app.wsgi_app)

# Canonical tier order lives in llmproxy/providers.py; see REASONING_LEVELS
# there for why it is ordered and why flagship is an overlay. Aliased here
# because the virtual-model name sets below are comprehensions over it.
_REASONING_LEVELS: tuple[str, ...] = REASONING_LEVELS
# Tiers whose membership is computed rather than read from model_reasoning.
_OVERLAY_REASONING_LEVELS: frozenset[str] = OVERLAY_REASONING_LEVELS
# The strongest tier a prompt-size heuristic may target on its own. Overlay
# tiers are opt-in by name only, never reached by the router drifting upward.
_MAX_INFERRED_LEVEL_INDEX: int = max(
    i for i, lvl in enumerate(_REASONING_LEVELS) if lvl not in OVERLAY_REASONING_LEVELS
)
# Capabilities that get their own capability-selecting virtual endpoints
# (llmproxy__tools, llmproxy__vision, and their /free variants).
_CAPABILITY_VIRTUALS: tuple[str, ...] = ("tools", "vision")
# Dimensions a single provider can be sliced into via per-provider virtual models
# (llmproxy__<provider>/<dimension>).  The bare "" form (llmproxy__<provider>)
# cycles through ALL of that provider's models and is handled separately.
_PER_PROVIDER_DIMENSIONS: tuple[str, ...] = (*_REASONING_LEVELS, *_CAPABILITY_VIRTUALS, "free")
# Per-candidate timeout for virtual-model cycling so a slow upstream doesn't block all failover.
_VIRTUAL_CANDIDATE_TIMEOUT: int = 60
# Extra attempts on the *same* candidate when it returns a transient failure
# (HTTP 429 / 5xx, timeout, connection error). To keep cost and latency low,
# these same-candidate retries are only spent on the LAST candidate — while
# alternatives remain, a transient failure fails over to the next candidate
# immediately (no backoff), since trying a different (often free/local) model
# beats waiting on a rate-limited one. See _candidate_max_attempts.
_VIRTUAL_MAX_RETRIES: int = 1
# Backoff (seconds) between those same-candidate retries.
_VIRTUAL_RETRY_BACKOFF: float = 0.5
# Auto-budget escalation: when a candidate answers 200 but the completion is
# empty *because* it was truncated on ``max_tokens`` (a reasoning model that
# spent the whole budget thinking), the same candidate is retried with a larger
# budget before failing over. The budget is multiplied by _BUDGET_BUMP_FACTOR
# each retry, capped at _BUDGET_BUMP_CEILING, for at most _BUDGET_BUMP_MAX_RETRIES
# rounds — bounded so a pathological model can't drive unbounded cost/latency.
# Factor 16 rather than a gentler ramp because the models that hit this are
# reasoning models: one starved at 8 tokens is starved at 32 and at 128 too, so
# the intermediate rungs are pure waste — three full round trips to learn what
# the first one already implied. Sixteen reaches the ceiling in at most four
# bumps from any starting budget (8 -> 128 -> 2048 -> 32768 -> 65535), so a
# later retry is margin for an unusually small budget rather than a step that
# normally fires: _bumped_budget returns None at the ceiling and the loop exits
# without spending a call.
#
# The ceiling is high on purpose, and is clamped per model below: nothing in
# llmproxy knows a model's real maximum output, so a model whose context window
# is known never gets a budget past it. An unknown window is left alone.
_BUDGET_BUMP_FACTOR: int = 16
_BUDGET_BUMP_CEILING: int = 65535
_BUDGET_BUMP_MAX_RETRIES: int = 4
# Stable per-process timestamp used as the OpenAI-standard ``created`` fallback
# for models whose upstream listing omits it (and for synthetic virtual models).
_SERVER_EPOCH: int = int(time.time())
# Bytes of the streamed SSE response kept buffered so the final `usage` chunk can
# be parsed for token/cost accounting without buffering the whole stream.
_STREAM_TAIL_BYTES: int = 16384
# Virtual models use the "llmproxy__" prefix (same double-underscore as the
# provider display form) so strict clients accept them and they sort together.
# The legacy "llmproxy/" prefix is kept in the membership set so pinned client
# configs continue to resolve; only the new form is advertised in /v1/models.
_NEW_VIRTUAL_MODELS: frozenset[str] = frozenset({
    "llmproxy__free", "llmproxy__local", "llmproxy__loadbalanced",
    *(f"llmproxy__{lvl}" for lvl in _REASONING_LEVELS),
    *(f"llmproxy__{lvl}/free" for lvl in _REASONING_LEVELS),
    *(f"llmproxy__{lvl}/local" for lvl in _REASONING_LEVELS),
    *(f"llmproxy__{cap}" for cap in _CAPABILITY_VIRTUALS),
    *(f"llmproxy__{cap}/free" for cap in _CAPABILITY_VIRTUALS),
})
_LEGACY_VIRTUAL_MODELS: frozenset[str] = frozenset({
    "llmproxy/free", "llmproxy/local", "llmproxy/loadbalanced",
    *(f"llmproxy/{lvl}" for lvl in _REASONING_LEVELS),
    *(f"llmproxy/{lvl}/free" for lvl in _REASONING_LEVELS),
    *(f"llmproxy/{lvl}/local" for lvl in _REASONING_LEVELS),
    *(f"llmproxy/{cap}" for cap in _CAPABILITY_VIRTUALS),
    *(f"llmproxy/{cap}/free" for cap in _CAPABILITY_VIRTUALS),
})
_VIRTUAL_MODELS: frozenset[str] = _NEW_VIRTUAL_MODELS | _LEGACY_VIRTUAL_MODELS
# Fusion (multi-model deliberation) virtual models. These do NOT cycle/failover
# like the sets above; they fan out to a panel, judge, and synthesize, so they
# are dispatched on a separate path (_proxy_fusion) before the cycling logic.
# They are members of _VIRTUAL_MODELS (so the cache-bypass and model-listing
# machinery recognizes them) but intentionally NOT of _FREE_VIRTUAL_MODELS:
# fusion/free does its own free-pool selection.
_NEW_FUSION_MODELS: frozenset[str] = frozenset({"llmproxy__fusion", "llmproxy__fusion/free"})
_LEGACY_FUSION_MODELS: frozenset[str] = frozenset({"llmproxy/fusion", "llmproxy/fusion/free"})
_FUSION_VIRTUAL_MODELS: frozenset[str] = _NEW_FUSION_MODELS | _LEGACY_FUSION_MODELS
# Recognized by _is_virtual_model (cache bypass, listing) but dispatched separately.
_VIRTUAL_MODELS = _VIRTUAL_MODELS | _FUSION_VIRTUAL_MODELS
# Virtual models that use capacity-aware free-tier load balancing.
_FREE_VIRTUAL_MODELS: frozenset[str] = frozenset({
    "llmproxy__free", "llmproxy/free",
    *(f"llmproxy__{lvl}/free" for lvl in _REASONING_LEVELS),
    *(f"llmproxy/{lvl}/free" for lvl in _REASONING_LEVELS),
    *(f"llmproxy__{cap}/free" for cap in _CAPABILITY_VIRTUALS),
    *(f"llmproxy/{cap}/free" for cap in _CAPABILITY_VIRTUALS),
})
# Virtual models served strictly from the localhost-backed pool. Mirror of
# _FREE_VIRTUAL_MODELS: the global local aggregator plus the reasoning-level
# /local sub-virtuals. (There are no capability /local virtuals.) Per-provider
# <provider>/local forms are recognized separately via _split_per_provider_virtual.
_LOCAL_VIRTUAL_MODELS: frozenset[str] = frozenset({
    "llmproxy__local", "llmproxy/local",
    *(f"llmproxy__{lvl}/local" for lvl in _REASONING_LEVELS),
    *(f"llmproxy/{lvl}/local" for lvl in _REASONING_LEVELS),
})
# Virtual models backed by an overlay tier whose membership is computed from
# benchmark scores (today: flagship). These are the only pools with a measured
# per-model ranking, so they are ordered by it rather than rotated or
# load-spread — see _flagship_ordered_candidates. Generated from
# _OVERLAY_REASONING_LEVELS so a future overlay tier is picked up automatically.
# The per-provider <provider>/flagship form is recognized separately, via
# _split_per_provider_virtual in _is_flagship_virtual_model.
_FLAGSHIP_VIRTUAL_MODELS: frozenset[str] = frozenset({
    *(f"{pfx}{lvl}" for lvl in _OVERLAY_REASONING_LEVELS
      for pfx in ("llmproxy__", "llmproxy/")),
    *(f"{pfx}{lvl}/{dim}" for lvl in _OVERLAY_REASONING_LEVELS
      for dim in ("free", "local") for pfx in ("llmproxy__", "llmproxy/")),
})
# The cost-tiered "just pick something sensible and cheap" virtual. It owns its
# own ordering (free → local → paid waterfall, optimized per-prompt within each
# tier) and is the ONLY virtual that crosses tiers, so it is deliberately NOT in
# _FREE_VIRTUAL_MODELS / _LOCAL_VIRTUAL_MODELS (single-tier, request-fit-triaged).
_LOADBALANCED_MODELS: frozenset[str] = frozenset({
    "llmproxy__loadbalanced", "llmproxy/loadbalanced",
})

# Maps proxy display ID -> (provider_name, upstream_id).
# Always access under _model_route_cache_lock.
_model_route_cache: dict[str, tuple[str, str]] = {}
_model_route_cache_lock = threading.Lock()

# Per-model context windows discovered from provider /models listings, keyed by
# lowercased "provider/upstream_id". Kept beside the route cache rather than
# folded into its tuple: the route cache is dual-keyed and unpacked as a 2-tuple
# in roughly twenty places plus six test modules, while the ordering passes that
# need context have already lost the proxy_id and hold only
# (provider, cfg, upstream_id) — so the qualified key is the natural shape here.
# Rebuilt atomically with the route cache under the SAME lock, so routing and
# context can never disagree about which models exist.
_model_context_cache: dict[str, int] = {}

# Context windows INFERRED for models whose own provider lists none, keyed like
# ``_model_context_cache``. Each entry is the most common window that other
# providers report for the same weights (joined on
# ``flagship.normalize_model_id``). Kept apart from the discovered cache on
# purpose: the flagship spec gate reads that cache as "this exact endpoint said
# so" and must not start treating a borrowed number as native. Replaced
# wholesale on every rebuild (one reference swap), so readers never need a lock.
_model_context_inferred: dict[str, int] = {}

# Capabilities each provider publishes about its own models, keyed by
# lowercased "provider/upstream_id". Kept beside the context cache and rebuilt
# with it, from the same listing, so it costs no extra fetch and can never
# describe a model the route cache does not have. Deliberately in memory: it is
# derived from a listing refetched every models_cache_ttl, so persisting it
# would only let it go stale.
_model_capability_cache: dict[str, set[str]] = {}

# Cached full model list returned by GET /v1/models.
# Tuple is (model_list, timestamp).  Protected by _models_list_cache_lock.
_models_list_cache: tuple[list[dict], float] | None = None
_models_list_cache_lock = threading.Lock()
_DEFAULT_MODELS_CACHE_TTL = 60

# Guards the stale-while-revalidate background refresh of _models_list_cache so a
# burst of requests arriving after expiry spawns at most one refresh thread.
_models_refresh_lock = threading.Lock()
_models_refresh_active = False

# Serializes full route-cache rebuilds: one fetch round at a time, no matter
# how many requests, warms and refreshes arrive together. Waiters re-check
# under the lock and share the winner's result instead of refetching.
# (Under gevent this lock is cooperative, so waiters park the greenlet
# instead of freezing the worker.)
_rebuild_lock = threading.Lock()
# The flat model list of the last completed rebuild, the provider settings it
# was built from, and when it finished. Lets only_if_empty callers return
# without any fetch when the cache already covers their providers, and lets
# a full-rebuild caller that queued behind another rebuild share the
# winner's result instead of refetching every provider a second time.
# Sharing needs the same provider NAMES and the same SETTINGS: an admin edit
# of a base URL, key or filter keeps the names, and serving the previous
# build's list would silently keep routing on the old config.
_models_last_built: list[dict] = []
_models_last_built_config: dict = {}
_models_last_built_at: float = 0.0


def _maybe_yield_to_hub(every_n: int = 256) -> None:
    """Yield the event loop from inside long per-model CPU loops.

    A no-op unless the worker runs patched (gevent): under gthread there is
    nothing to yield to, and an unpatched import is just skipped. Every
    ``every_n``-th call parks the loop once, so a /health check (or any
    other greenlet) can run between chunks instead of waiting out the whole
    multi-thousand-model pass. Walk ``_yielding`` for loops over routes.
    """
    _maybe_yield_to_hub.counter += 1
    if _maybe_yield_to_hub.counter % every_n:
        return
    try:
        from gevent import monkey

        if _maybe_yield_to_hub.patched is None:
            _maybe_yield_to_hub.patched = monkey.is_module_patched("threading")
        if _maybe_yield_to_hub.patched:
            import gevent

            gevent.sleep(0)
    except ImportError:
        pass


_maybe_yield_to_hub.counter = 0
_maybe_yield_to_hub.patched = None


def _yielding(items):
    """Yield items, parking the event loop every few hundred of them.

    Use it for every loop that walks all routes or all models: under gevent
    it keeps a multi-thousand-iteration scan preemptible so /health (or any
    other greenlet) answers between chunks; under gthread it is a pass-through
    with negligible cost.
    """
    for item in items:
        _maybe_yield_to_hub()
        yield item

# Rendered GET /v1/models bytes, rebuilt once for each change of the list.
# Tuple is (cache_tuple, etag, plain_bytes, gzip_bytes), holding a strong ref
# to the cache tuple so identity comparison is safe. Protected by
# _models_rendered_lock. The plain bytes are exactly what jsonify produced
# before this cache existed, so clients without Accept-Encoding: gzip see no
# change; the ETag is over those plain bytes. No client-specific or key data
# is in here — the list is the same for every caller.
_models_rendered: tuple[tuple, str, bytes, bytes] | None = None
_models_rendered_lock = threading.Lock()


def _rendered_models_list(cache_tuple: tuple) -> tuple[str, bytes, bytes]:
    """Return (etag, plain, gzip) for a _models_list_cache tuple.

    Renders at most once per distinct list: repeated calls with the same cache
    tuple object reuse the stored bytes, including the compressed form.
    """
    global _models_rendered
    with _models_rendered_lock:
        if _models_rendered is not None and _models_rendered[0] is cache_tuple:
            return _models_rendered[1:]
        data = cache_tuple[0]
        plain = jsonify({"object": "list", "data": data}).get_data()
        etag = f'"{hashlib.sha256(plain).hexdigest()}"'
        gz = gzip.compress(plain)
        _models_rendered = (cache_tuple, etag, plain, gz)
        return etag, plain, gz


def _client_accepts_gzip() -> bool:
    """True when the request's Accept-Encoding names gzip with q > 0."""
    header = request.headers.get("Accept-Encoding", "")
    for part in header.split(","):
        pieces = part.strip().split(";")
        if pieces[0].strip().lower() != "gzip":
            continue
        for param in pieces[1:]:
            name, _, value = param.strip().partition("=")
            if name.strip().lower() == "q":
                try:
                    if float(value) <= 0:
                        return False
                except ValueError:
                    pass
        return True
    return False


def _etag_matches(header_value: str, etag: str) -> bool:
    """Weak comparison of an If-None-Match header against our ETag."""
    if header_value.strip() == "*":
        return True
    want = etag.strip().removeprefix("W/").strip('"')
    for part in header_value.split(","):
        candidate = part.strip().removeprefix("W/").strip().strip('"')
        if candidate == want:
            return True
    return False


def _models_list_response(cache_tuple: tuple):
    """Serve a cached model list with gzip, ETag and 304 handling."""
    etag, plain, gz = _rendered_models_list(cache_tuple)
    inm = request.headers.get("If-None-Match")
    if inm and _etag_matches(inm, etag):
        resp = make_response(b"", 304)
    elif _client_accepts_gzip():
        resp = make_response(gz)
        resp.headers["Content-Type"] = "application/json"
        resp.headers["Content-Encoding"] = "gzip"
    else:
        resp = make_response(plain)
        resp.headers["Content-Type"] = "application/json"
    resp.headers["ETag"] = etag
    resp.headers["Cache-Control"] = "private, max-age=300"
    resp.headers["Vary"] = "Accept-Encoding"
    return resp

# ---------------------------------------------------------------------------
# Per-model usage tracking (free-tier capacity-aware load balancing + accounting)
# ---------------------------------------------------------------------------
# Resets on server restart. Shared between workers when there is more than one
# (see state.py); per-process otherwise, which is the same thing when there is
# only one process.
#
# The storage lives in state.py behind one interface. The functions below keep
# their policy: they build the keys, read the config and write the log lines,
# and hand the backend only what to store. The pure counter / cost primitives
# stay in usage.py so the scraper probe can reuse them.

# Serializes the best-effort config.json append in _persist_cost_observed so two
# concurrent first-observations don't race the read-modify-write.
_cost_observed_persist_lock = threading.Lock()
# At most one background sidecar-update+PR reaction runs at a time; a run reads
# the freshly-persisted config, so it covers every entry recorded before it
# started. Concurrent observations skip rather than pile up duplicate scrapes.
# Held as a lease now (see _claim_job), so "at a time" means across every
# worker rather than within one.
COST_OBSERVED_KEY = "cost_observed_free_tier"


# ---------------------------------------------------------------------------
# Saturation registry — remember quota-exhausted candidates across requests
# ---------------------------------------------------------------------------
#
# The in-request cycling engine already rotates off a 429; this registry makes
# that rotation *sticky*: a candidate that returns a quota/rate-limit error is
# cooled until its documented reset (Retry-After when provided, else a default
# window), so subsequent requests on any virtual endpoint skip it instead of
# re-picking the same depleted model/account first. Per-worker & in-memory, like
# the usage counters. Keyed identically to the usage registry (per account when
# a provider has several); a provider-wide sentinel model opens a circuit for a
# whole provider/account when its shared allowance is depleted.
_DEFAULT_SATURATION_COOLDOWN_S = 60.0
# Single-sourced with the backend, which applies the same bound as a
# read-side clamp against clock jumps.
_MAX_SATURATION_COOLDOWN_S = MAX_SATURATION_COOLDOWN_S
_PROVIDER_CIRCUIT_MODEL = "__provider__"  # sentinel model for a provider-wide circuit

# --- oversized-request memory ---
#
# A 413 says this request was too big for this endpoint. Cycling past it already
# works (413 is not transient, so the loop fails straight over), but nothing was
# remembered, so the same candidate kept its rank and was tried first again next
# request. Under a random rotation that cost one wasted call in N; under the
# deterministic flagship ranking it costs one on every single request.
#
# Cooling it like a 429 would overshoot: a 413 is a property of *this request's
# size*, not of the candidate's availability, so a blanket cooldown would also
# divert small requests the model would have accepted. Instead remember the
# smallest body each target has ever rejected, and skip it only for requests at
# least that large.
#
# Deliberately in memory and per process. A body limit is cheap to relearn — the
# first oversized request after a restart rediscovers it, at the cost of one
# failover — so persisting it would buy a schema and a staleness problem and
# nothing else. The dict is bounded by the number of routing targets.
# Stored in state.py; the watermark keeps the minimum observed being refused.

# provider/model -> capabilities the upstream has REFUSED to serve, learned from
# rejections rather than from any listing. The proactive path (a provider's own
# supported_parameters, the catalog, the learned layer) is only as good as what
# providers publish, and a gateway that advertises tool support it cannot route
# to is exactly the case no amount of metadata-reading catches. See
# _record_capability_gap.
# Stored in state.py as a per-target set union; never cleared in normal running.


def _oversize_key(provider_name: str, upstream_model: str) -> str:
    """Registry key for a routing target's body limit.

    Deliberately NOT account-scoped, which is the one place this differs from
    ``_usage_key``: a request-size limit belongs to the endpoint, not to the
    credential presented to it, so every account of a provider shares one
    watermark and one account's 413 informs the rest.
    """
    return _usage_key(provider_name, upstream_model, None)


def _payload_size_bytes(payload: dict) -> int:
    """Serialized size of the upstream body, in bytes.

    Bytes rather than ``_estimate_payload_tokens``, which counts only message
    text: a 413 is about what goes on the wire, and the tool definitions, base64
    images and attachments that text estimate ignores are exactly what push a
    request over a byte limit.

    Always measure the CLIENT's payload, never the per-candidate upstream body.
    The upstream body substitutes the model id and, on a non-OpenAI surface, is
    dialect-rendered — so its size varies by candidate. Recording one measure
    and comparing against another would make the watermark wrong by however much
    those differ. A consistent proxy for the wire size answers the only question
    asked of it, which is whether this request is at least as large as one that
    was already refused.

    Returns 0 when the payload cannot be serialized, which disables the check
    rather than guessing.
    """
    try:
        return len(json.dumps(payload, default=str).encode("utf-8"))
    except Exception:  # noqa: BLE001 — routing must never fail on a payload shape
        return 0


def _record_oversize(provider_name: str, upstream_model: str, size_bytes: int) -> None:
    """Remember the smallest request *this* target has rejected as too large.

    Keeps the minimum, so a later, smaller rejection tightens the watermark and
    a larger one never loosens it — the limit can only be bounded from above by
    what we have actually observed being refused.
    """
    get_backend().record_oversize(
        _oversize_key(provider_name, upstream_model), size_bytes)


def _is_oversize_for(provider_name: str, upstream_model: str, size_bytes: int) -> bool:
    """True when this request is at least as large as one this target refused."""
    return get_backend().is_oversize(
        _oversize_key(provider_name, upstream_model), size_bytes)


# OpenRouter names the filter that eliminated every endpoint; other gateways
# only say it in prose. Both are matched, and narrowly: a false positive here
# sidelines a working model for a capability it actually has.
_CAPABILITY_REJECTION_STEPS: dict[str, str] = {
    "filter by tool compatibility": "tools",
}
_CAPABILITY_REJECTION_PHRASES: tuple[tuple[str, str], ...] = (
    ("no endpoints found that support tool use", "tools"),
    ("no endpoints found that support tool calling", "tools"),
    ("no endpoints found that support image input", "vision"),
    ("no endpoints found that support structured outputs", "json"),
)


def _detect_capability_rejection(status: int | None, body: bytes | None) -> str | None:
    """The capability an upstream rejection proves this target cannot serve.

    Returns a capability name, or None when the body is not capability-shaped.

    This is the reactive counterpart to the spec gate: a provider that lists a
    model it cannot actually route a tool call to produces a non-transient 404
    that no listing predicted. Keeping the matcher narrow is the whole safety
    story, so it fires only on a recognised routing-funnel step or one of a few
    exact phrases, never on the mere presence of the word "tool".
    """
    if not body:
        return None
    if status is not None and status not in (400, 404, 422):
        return None
    try:
        text = body.decode("utf-8", "replace").lower()
    except Exception as e:  # noqa: BLE001 — a diagnostic must never fail a request
        print(f"[server:_detect_capability_rejection] {e}")
        traceback.print_exc()
        return None
    for step, cap in _CAPABILITY_REJECTION_STEPS.items():
        if step in text:
            return cap
    for phrase, cap in _CAPABILITY_REJECTION_PHRASES:
        if phrase in text:
            return cap
    return None


def _record_capability_gap(provider_name: str, upstream_model: str, cap: str) -> None:
    """Remember that this exact target refused to serve *cap*.

    Per routing target, never per normalized model: the whole reason this exists
    is that one deployment of some weights cannot do what another can. Logged at
    warning because silently deciding a model is incapable would be invisible
    exactly when it is wrong.
    """
    key = _oversize_key(provider_name, upstream_model)
    if not get_backend().record_capability_gap(key, cap):
        return
    logger.warning(
        "[capability] %s/%s rejected a request for lack of '%s'; it will not be "
        "selected for requests needing that capability",
        provider_name, upstream_model, cap,
    )


def _learned_capability_gaps(provider_name: str, upstream_model: str) -> set[str]:
    """Capabilities this target has been observed refusing."""
    return get_backend().capability_gaps(_oversize_key(provider_name, upstream_model))


def _note_capability_rejection(
    provider_name: str, upstream_model: str, status: int | None, body: bytes | None
) -> str | None:
    """Record a capability gap when *body* is a capability-shaped rejection."""
    cap = _detect_capability_rejection(status, body)
    if cap:
        _record_capability_gap(provider_name, upstream_model, cap)
    return cap


def _note_accepted_size(provider_name: str, upstream_model: str, size_bytes: int) -> None:
    """Drop a target's watermark when it accepts a request that large.

    A demoted candidate is never dropped, so it is still reached as a last
    resort — which means a watermark set by a one-off 413 (a gateway hiccup, a
    limit since raised) can be disproved by an actual success. Without this, one
    spurious rejection would sideline a model for large requests until the
    process restarted.

    Only a success at or above the watermark is evidence: a smaller request
    succeeding says nothing about the limit, so it leaves the watermark alone.
    """
    key = _oversize_key(provider_name, upstream_model)
    if get_backend().clear_oversize_at(key, size_bytes):
        logger.info(
            "  %s/%s accepted a %d-byte request after refusing one that size — "
            "forgetting its size limit",
            provider_name, upstream_model, size_bytes,
        )


def _reset_oversize() -> None:
    """Drop every watermark. For tests."""
    get_backend().reset_oversize()


# HTTP statuses that mean "out of quota / rate limited": 402 Payment Required
# (out of credits) and 429 Too Many Requests. Both mark the model unavailable
# until its reset; a plain 5xx is transient and retried without a cooldown.
_QUOTA_STATUSES = frozenset({402, 429})

# Machine-readable quota codes (specific enough to trust on their own) and
# generic phrases (only trusted inside an error-shaped body).
_QUOTA_CODES = ("resource_exhausted", "insufficient_quota", "rate_limit_exceeded")
_QUOTA_PHRASES = ("quota", "rate limit", "too many requests")


# Substrings that identify a read timeout arriving dressed as something else.
# urllib3 raises ReadTimeoutError inside iter_content and requests re-raises it
# as a ConnectionError, so the exception TYPE cannot be trusted to tell "the
# upstream went quiet" from "the socket broke" — only the message can.
_TIMEOUT_MARKERS: tuple[str, ...] = ("timed out", "timeout")

# Attribute stamped on a synthesized 504 so the cycling loops can tell a timeout
# apart from an upstream that genuinely returned 504. Carried on the Response
# object rather than in a header or the body: a header would leak to the client
# on the last candidate, and parsing our own error body back out would couple the
# loops to its wording.
_TIMEOUT_ATTR = "llmproxy_timed_out"


def _looks_like_timeout(exc: BaseException) -> bool:
    """True when *exc* is a timeout, however it is dressed.

    ``requests.exceptions.Timeout`` covers the honest cases. The one that matters
    here is the dishonest one: a mid-stream read timeout surfaces as a
    ``ConnectionError`` whose message is "HTTPSConnectionPool(...): Read timed
    out.", which is exactly the stall this is meant to catch.
    """
    if isinstance(exc, requests.exceptions.Timeout):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in _TIMEOUT_MARKERS)


def _mark_timeout(resp: Response) -> Response:
    """Stamp *resp* as a synthesized timeout and return it."""
    try:
        setattr(resp, _TIMEOUT_ATTR, True)
    except Exception:  # noqa: BLE001 — a missing mark costs a cooldown, not a reply
        pass
    return resp


def _is_timeout_response(resp: Response) -> bool:
    """True for a response this proxy synthesized because a candidate timed out."""
    return bool(getattr(resp, _TIMEOUT_ATTR, False))


def _is_quota_error(status: int | None, body_bytes: bytes | None = None) -> bool:
    """True when a response signals quota / rate-limit exhaustion.

    Fires on HTTP 402/429 and on error bodies (a 200-with-error or a 4xx) whose
    code or message matches a known quota marker — Gemini ``RESOURCE_EXHAUSTED``,
    OpenAI ``insufficient_quota`` / ``rate_limit_exceeded``, or a generic
    "quota" / "rate limit" / "too many requests" phrase inside an error body.
    Deliberately distinct from a plain transient 5xx (retryable, but no cooldown).
    """
    if status in _QUOTA_STATUSES:
        return True
    if not body_bytes:
        return False
    try:
        text = body_bytes.decode("utf-8", "ignore").lower()
    except Exception:  # noqa: BLE001
        return False
    if any(code in text for code in _QUOTA_CODES):
        return True
    if "error" in text and any(p in text for p in _QUOTA_PHRASES):
        return True
    return False


def _parse_retry_after(value) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP-date) to seconds."""
    if not value:
        return None
    value = str(value).strip()
    if value.isascii() and value.isdecimal():
        seconds = float(value)
        return seconds if math.isfinite(seconds) else _MAX_SATURATION_COOLDOWN_S
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(value)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.UTC)
        return max(0.0, (dt - datetime.datetime.now(datetime.UTC)).total_seconds())
    except Exception:  # noqa: BLE001
        return None


def _saturation_cooldown_seconds(retry_after=None) -> float:
    """Resolve the cooldown window: Retry-After if given, else configured default."""
    parsed = _parse_retry_after(retry_after)
    if parsed is not None and parsed > 0:
        return min(parsed, _MAX_SATURATION_COOLDOWN_S)
    try:
        configured = load_config().get("server", {}).get(
            "saturation_cooldown_seconds", _DEFAULT_SATURATION_COOLDOWN_S
        )
        cooldown = float(configured)
    except (TypeError, ValueError):
        cooldown = _DEFAULT_SATURATION_COOLDOWN_S
    return max(0.0, min(cooldown, _MAX_SATURATION_COOLDOWN_S))


def _mark_saturated(key: str, retry_after=None) -> None:
    """Cool *key* (a usage-registry key) until its reset so callers rotate off it."""
    cooldown = _saturation_cooldown_seconds(retry_after)
    if cooldown <= 0:
        return
    get_backend().mark_saturated(key, cooldown)
    _invalidate_snapshot()


def _is_saturated(key: str) -> bool:
    """True while *key* is still cooling."""
    return _snap().is_saturated(key)


def _mark_provider_circuit(provider_name: str, account_id: str | None = None, retry_after=None) -> None:
    """Open a provider-wide (per-account) circuit so concurrent requests skip it."""
    _mark_saturated(_usage_key(provider_name, _PROVIDER_CIRCUIT_MODEL, account_id), retry_after)


def _is_candidate_saturated(provider_name: str, upstream_model: str, account_id: str | None = None) -> bool:
    """True when either this model/account or its provider-wide circuit is cooling."""
    return (
        _is_saturated(_usage_key(provider_name, upstream_model, account_id))
        or _is_saturated(_usage_key(provider_name, _PROVIDER_CIRCUIT_MODEL, account_id))
    )


def _usage_key(provider_name: str, upstream_model: str, account_id: str | None = None) -> str:
    """Build the registry key for a provider/model, optionally scoped to an account.

    With ``account_id=None`` this reproduces the historical ``provider/model``
    key byte-for-byte, so single-credential providers meter exactly as before.
    When a provider has multiple accounts, each meters its own free-tier quota
    under ``provider#<account_id>/model`` — the ``#`` segment never collides with
    the ``/`` provider-separator or an upstream id.
    """
    if account_id:
        return f"{provider_name}#{account_id}/{upstream_model}".lower()
    return f"{provider_name}/{upstream_model}".lower()


def _flag_paid_free(key: str, cost: float, source: str) -> bool:
    """Record (once-warned) that a believed-free model reported a cost.

    Returns True only on the *first* observation of this model, so the caller can
    persist it to ``cost_observed_free_tier`` exactly once rather than on every
    request.
    """
    if not get_backend().flag_paid_free(key, cost, source):
        return False
    logger.warning(
        "[usage] believed_free model %s reported a cost (%.8f, source=%s); "
        "adding to %s so the updater stops re-adding it to believed_free.",
        key, cost, source, COST_OBSERVED_KEY,
    )
    return True


_estimated_free_cost_noted: set[str] = set()
_estimated_free_cost_lock = threading.Lock()
_warned_unpriced_models: set[str] = set()
_warned_unpriced_lock = threading.Lock()


def _warn_unpriced_paid_model(provider_name: str, upstream_model: str, tokens: int) -> None:
    """Log one warning per process when a paid model records unknown-cost traffic."""
    qualified = f"{provider_name}/{upstream_model}".lower()
    with _warned_unpriced_lock:
        if qualified in _warned_unpriced_models:
            return
        _warned_unpriced_models.add(qualified)
    logger.warning(
        "[usage] paid model %s has no pricing entry (cost=unknown, tokens=%d); "
        "add it to providers.json pricing or pricing_overrides.",
        qualified, tokens,
    )


def _note_estimated_free_cost(key: str, cost: float, source: str) -> None:
    """Log, once per model per process, a believed-free model priced by estimate.

    Not a cost observation: nothing is flagged or persisted, and the model stays
    free. The line is there so an operator who suspects a real charge can check
    the provider's billing page rather than have a catalog price decide it.
    """
    with _estimated_free_cost_lock:
        if key in _estimated_free_cost_noted:
            return
        _estimated_free_cost_noted.add(key)
    logger.info(
        "[usage] believed_free model %s has an estimated cost (%.8f, source=%s); "
        "not treated as a charge because the provider did not report one.",
        key, cost, source,
    )


def _persist_cost_observed(qualified_id: str) -> None:
    """Record *qualified_id* as cost-observed in the routing-metadata sidecar.

    Written to the learned layer, never to config.json. A model reporting a real
    cost while marked free is something llmproxy discovered at runtime, so it
    belongs with the rest of what the refresh learns — and a machine process
    editing the file the user hand-edits is exactly what the three-layer split
    exists to stop.

    Best-effort and idempotent: adds the id if absent (case-insensitive), drops
    it from the learned believed_free so the sidecar is self-consistent, and
    invalidates the memo so the next request routes on the new fact. Any failure
    is logged and swallowed — usage accounting must never break a request.
    """
    try:
        provider, _, model = qualified_id.partition("/")
        if not provider or not model:
            return
        with _routing_sidecar_txn() as state:
            by_provider = state.setdefault("by_provider", {})
            if not isinstance(by_provider, dict):
                return
            entry = by_provider.setdefault(provider, {})
            if not isinstance(entry, dict):
                return

            observed = [x for x in entry.get(COST_OBSERVED_KEY) or [] if isinstance(x, str)]
            if model.lower() in {x.lower() for x in observed}:
                return  # already recorded
            observed.append(model)
            entry[COST_OBSERVED_KEY] = sorted(set(observed), key=str.lower)
            # Drop it from the learned believed_free too, so the sidecar does not
            # assert both at once. Routing already avoids it via _is_cost_observed;
            # this keeps the file honest.
            believed = entry.get("believed_free")
            if isinstance(believed, list):
                entry["believed_free"] = [
                    m for m in believed
                    if not (isinstance(m, str) and m.lower() == model.lower())
                ]
            logger.info(
                "[usage] recorded %s as cost-observed in routing_metadata.json",
                qualified_id,
            )
    except Exception as exc:  # noqa: BLE001 — never let persistence break a request
        logger.warning("[usage] could not persist %s to %s: %s",
                       qualified_id, COST_OBSERVED_KEY, exc)
        return
    # Propagate to the bundled sidecar + config.example.json and open a providers
    # PR (best-effort, in the background) so the change isn't just local.
    _react_to_cost_observed_async()


def _react_to_cost_observed_async() -> None:
    """Run the updater + providers-PR in the background after a cost observation.

    Reuses the startup updater path: with the model now in
    ``cost_observed_free_tier``, the updater's denylist removes it from the
    bundled providers.json believed_free, regenerates config.example.json, and
    opens/refreshes the providers PR. Gated on the same opt-in flags as the
    startup flow, and limited to one in-flight run (which picks up every recorded
    entry, so concurrent observations don't spawn duplicate scrapes).
    """
    config = load_config()
    free_tier = config.get("free_tier", {}) if isinstance(config.get("free_tier"), dict) else {}
    pr_enabled = config.get("providers_pr", {}).get("enabled") is True
    if not (pr_enabled or free_tier.get("update_on_startup") is True):
        return  # operator hasn't opted into sidecar updates / PRs

    token = _claim_job("cost-observed-react")
    if token is None:
        return

    def _run() -> None:
        try:
            logger.info("[usage] propagating cost_observed change to sidecar / PR")
            _run_free_models_update(load_config(), None)
            with _models_list_cache_lock:
                global _models_list_cache
                _models_list_cache = None
                get_backend().bump_cache_epoch()
        except Exception as exc:  # noqa: BLE001 — background best-effort
            logger.warning("[usage] cost_observed propagation failed: %s", exc)
        finally:
            _release_job("cost-observed-react", token)

    threading.Thread(target=_run, daemon=True, name="cost-observed-react").start()


_budget_alerted: set[tuple[str, str, str]] = set()
_budget_alerted_lock = threading.Lock()


def _is_paid_call(
    provider_name: str,
    provider_cfg: dict | None,
    upstream_model: str | None,
    config: dict,
) -> bool:
    """Return True if routing to *provider_name* / *upstream_model* may incur spend."""
    if isinstance(provider_cfg, dict) and is_local_provider(provider_cfg):
        return False
    if upstream_model and _is_model_free(provider_name, upstream_model, config):
        return False
    return True


def _maybe_log_budget_alert(status: dict) -> None:
    """Log once per (month, provider, level) when a warn or hard budget threshold is reached."""
    if status.get("status") == "unavailable":
        level = "unavailable"
    elif status.get("exceeded"):
        level = "exceeded"
    elif status.get("warning"):
        level = "warning"
    else:
        return
    key = (str(status.get("month") or ""), str(status.get("provider") or ""), level)
    with _budget_alerted_lock:
        if key in _budget_alerted:
            return
        _budget_alerted.add(key)
    if level == "unavailable":
        logger.error(
            "[budget] provider '%s' has a monthly budget but its spend ledger is "
            "unavailable (%s); refusing its paid calls",
            status["provider"], status.get("ledger_error"),
        )
    elif level == "exceeded":
        logger.warning(
            "[budget] provider '%s' exceeded monthly budget $%.2f (spend $%.4f for %s)",
            status["provider"], status["limit_usd"], status["spend_usd"], status["month"],
        )
    else:
        logger.warning(
            "[budget] provider '%s' reached %.1f%% of monthly budget $%.2f (spend $%.4f for %s)",
            status["provider"], status.get("percent") or 0.0,
            status["limit_usd"], status["spend_usd"], status["month"],
        )


def _ledger_admission_problem(backend) -> str | None:
    """Why the durable balance cannot be trusted right now, or None.

    Retries held spend first (bounded to about a second each for a running
    flush and a busy database), then checks for spend records that could not
    be applied. Either one keeps budgeted providers refused.
    """
    from . import state as _state

    flush = getattr(backend, "flush_pending_spend", None)
    if callable(flush):
        pending_error = flush(busy_ms=_state.BILLING_CHECK_BUSY_MS, wait_s=1.0)
        if pending_error is not None:
            return f"spend not yet saved: {pending_error}"
    ledger = getattr(backend, "billing_ledger", None)
    unresolved = getattr(ledger, "unresolved_reason", None)
    if callable(unresolved):
        return unresolved()
    return None


def _check_provider_budget(provider_name: str, provider_cfg: dict | None) -> dict | None:
    """Evaluate budget status if *provider_cfg* defines monthly_budget_usd, else None.

    Fails closed: when the durable spend ledger could not be opened, or a read
    of it fails, a budgeted provider reports ``status: "unavailable"`` with
    ``exceeded`` set, so paid calls to it are refused instead of the budget
    quietly restarting from $0. Unbudgeted providers are unaffected.
    """
    if not isinstance(provider_cfg, dict) or provider_monthly_budget(provider_cfg) is None:
        return None
    from . import state as _state
    # Build (and attach the ledger to) the backend first: attaching can be what
    # discovers the ledger is unavailable, and that must count for this check.
    backend = get_backend()
    reason = _state.billing_unavailable_reason()
    if reason is None:
        # Spend a busy ledger could not take yet is retried here. While that
        # write still fails the balance is not durable, so the budget refuses;
        # the first flush that succeeds reopens it (nothing latches).
        reason = _ledger_admission_problem(backend)
    if reason is None:
        try:
            return _billing.evaluate_provider_budget(provider_name, provider_cfg, get_backend())
        except Exception as exc:  # noqa: BLE001 -- an unreadable balance must refuse, not pass
            reason = f"{type(exc).__name__}: {exc}"
            logger.error("[budget] cannot read month-to-date spend for '%s' (%s); "
                         "refusing its paid calls", provider_name, reason)
    return _billing.ledger_unavailable_status(provider_name, provider_cfg, reason)


def _enforce_provider_budget(
    provider_name: str,
    provider_cfg: dict | None,
    upstream_model: str | None,
    config: dict,
) -> Response | None:
    """Return an HTTP 402 Response when a paid request exceeds the provider's budget."""
    if not _is_paid_call(provider_name, provider_cfg, upstream_model, config):
        return None
    status = _check_provider_budget(provider_name, provider_cfg)
    if status is not None and status["exceeded"]:
        _maybe_log_budget_alert(status)
        return _error_body_response(_billing.budget_exceeded_error_body(status),
                                    _billing.budget_refusal_status_code(status))
    return None


_USAGE_COUNTER_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens",
                       "input_tokens", "output_tokens", "reasoning_tokens",
                       "cache_read_tokens", "cache_creation_tokens",
                       "cache_read_input_tokens", "cache_creation_input_tokens")


def _usage_has_signal(usage: dict) -> bool:
    """True when *usage* carries a positive token counter or a reported cost."""
    if not isinstance(usage, dict):
        return False
    for k in ("cost", "total_cost", "cost_details"):
        if usage.get(k) is not None:
            return True
    for k in _USAGE_COUNTER_KEYS:
        v = usage.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return True
    for k in ("completion_tokens_details", "prompt_tokens_details", "output_tokens_details"):
        d = usage.get(k)
        if isinstance(d, dict) and any(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in d.values()
        ):
            return True
    return False


def _record_usage(
    provider_name: str,
    upstream_model: str,
    *,
    usage: dict | None = None,
    config: dict | None = None,
    count_request: bool = True,
    account_id: str | None = None,
    final: bool = True,
    request_payload: dict | None = None,
    streamed_output_tokens: int | None = None,
    response_body=None,
) -> None:
    """Record a served request and/or its token + cost usage.

    *count_request* increments the request windows used by the free-tier load
    balancer; the streaming path counts the request up front (no usage yet) and
    calls again post-stream with ``count_request=False`` to add the token totals
    parsed from the final SSE chunk.

    *final* says this call closes the request's accounting. A final call on a
    paid route with no usage at all (a stream without a usage chunk, a client
    that disconnected first, a passthrough endpoint) is counted as unpriced and
    charged a conservative estimate sized from *request_payload* (or the
    current Flask request), so a provider that omits usage cannot spend past a
    budget. The streaming pre-count passes ``final=False``.

    *account_id* scopes the request to one of a provider's credentials so each
    account meters its own free-tier quota; ``None`` (the default) keeps the
    historical per-model accounting untouched.
    """
    key = _usage_key(provider_name, upstream_model, account_id)
    if usage and not _usage_has_signal(usage):
        # A usage block of zeros (some translated streams emit one) says
        # nothing about cost; treat it as missing so a paid call is charged.
        usage = None

    prompt = completion = total = 0
    cost = 0.0
    source: str | None = None
    if usage:
        prompt = usage.get("prompt_tokens", 0)
        completion = usage.get("completion_tokens", 0)
        total = usage.get("total_tokens", 0) or (prompt + completion)
        cost, source = compute_cost(
            provider_name, upstream_model, usage, _runtime_pricing_map()
        )
    # Normalised by extract_usage on most paths; the translated streaming path
    # hands over the raw canonical usage, so read the counters from it here.
    cache_read = cache_creation = 0
    if usage:
        cache_read = usage.get("cache_read_tokens") or 0
        cache_creation = usage.get("cache_creation_tokens") or 0
        if not (cache_read or cache_creation):
            cache_read, cache_creation = caching.cache_counters(usage)

    cfg = config if config is not None else load_config()
    prov_cfg = (cfg.get("providers") or {}).get(provider_name) or {}
    is_free = _is_model_free(provider_name, upstream_model, cfg)
    is_local = is_local_provider(prov_cfg) if isinstance(prov_cfg, dict) else False
    is_unmetered_paid = (not usage) and final and not is_free and not is_local
    is_unpriced_paid = (
        (bool(usage) and source == "unknown" and not is_free and not is_local)
        or is_unmetered_paid
    )
    if is_unpriced_paid:
        _warn_unpriced_paid_model(provider_name, upstream_model, total)

    get_backend().record_usage(
        key,
        requests=1 if count_request else 0,
        prompt=prompt, completion=completion, total=total,
        cost=cost, cost_source=source,
        cache_read=cache_read, cache_creation=cache_creation,
        unpriced=is_unpriced_paid,
    )
    if is_unmetered_paid or (usage and (
        is_unpriced_paid
        or (not is_local and (not is_free or (source == "provider" and cost > 0)))
    )):
        unpriced_tokens = total
        if is_unmetered_paid:
            measured = streamed_output_tokens
            if measured is None and response_body is not None:
                # A finished body without usage: size the output it holds.
                measured = _billing.estimate_output_tokens_from_body(response_body)
            conservative, unpriced_tokens = _billing.estimate_unmetered_cost(
                _unmetered_payload(request_payload),
                _pricing_entry_for(provider_name, upstream_model),
                streamed_output_tokens=measured,
            )
        elif is_unpriced_paid:
            conservative = _billing.estimate_conservative_cost(usage)
        else:
            conservative = 0.0
        computed = cost if (source != "unknown" and cost > 0) else 0.0
        # Month and UTC day from one clock reading, so a call at midnight on
        # the last day of a month never lands in one month and the next day.
        from . import state as _state
        spend_ts = time.time()
        try:
            get_backend().record_monthly_spend(
                _billing.current_month_utc(spend_ts),
                provider_name,
                day=_state.utc_day(spend_ts),
                computed_cost=computed,
                conservative_cost=conservative,
                unpriced_requests=1 if is_unpriced_paid else 0,
                unpriced_tokens=unpriced_tokens if is_unpriced_paid else 0,
            )
        except Exception as exc:  # noqa: BLE001 -- a recording failure must not fail the reply
            # The ledger-backed store holds a failed write and retries it (see
            # InMemoryState.flush_pending_spend), so reaching here means a
            # backend without that retry; log it rather than fail the reply.
            logger.error(
                "[budget] could not record $%.6f of spend for '%s' (%s: %s)",
                computed + conservative, provider_name, type(exc).__name__, exc,
            )
        b_status = _check_provider_budget(
            provider_name, prov_cfg if isinstance(prov_cfg, dict) else None,
        )
        if b_status is not None:
            _maybe_log_budget_alert(b_status)
    _invalidate_snapshot()

    if usage and cost > 0:
        if is_free:
            # Only a cost the UPSTREAM reported is evidence of a charge. A
            # "computed" cost is token counts multiplied by the litellm catalog
            # rate: a list price for the model, not a bill to this account, and
            # exactly what a free-tier key produces whenever the catalog prices
            # the model. Treating it as a charge is how free groq models kept
            # being reclassified as paid and re-proposed in every providers PR.
            if source != "provider":
                _note_estimated_free_cost(
                    _usage_key(provider_name, upstream_model), cost, source or "unknown")
            # Cost-observation is a property of the *model*, not the account, so
            # it is flagged/persisted at model granularity regardless of account.
            elif _flag_paid_free(_usage_key(provider_name, upstream_model), cost, source):
                # First observation — persist the original-cased qualified id so
                # the updater never re-adds it to believed_free.
                _persist_cost_observed(f"{provider_name}/{upstream_model}")


def _unmetered_payload(request_payload: dict | None) -> dict | None:
    """The request body to size an unmetered call from: given, else the live request."""
    if isinstance(request_payload, dict):
        return request_payload
    try:
        from flask import has_request_context
        if has_request_context():
            body = request.get_json(force=True, silent=True)
            return body if isinstance(body, dict) else None
    except Exception:  # noqa: BLE001 -- sizing is best effort; the minimum still applies
        return None
    return None


def _pricing_entry_for(provider_name: str, upstream_model: str):
    """The model's PricingEntry when known (used to floor unmetered estimates)."""
    try:
        from .providers import lookup_pricing
        return lookup_pricing(provider_name, upstream_model, load_detailed_pricing_map())
    except Exception:  # noqa: BLE001
        return None


_CHARGED_ATTR = "_llmproxy_spend_recorded"


def _mark_charged(resp) -> None:
    """Remember that this upstream response's spend has been recorded."""
    with contextlib.suppress(Exception):
        setattr(resp, _CHARGED_ATTR, True)


def _already_charged(resp) -> bool:
    return bool(getattr(resp, _CHARGED_ATTR, False))


def _charge_response_once(provider_name: str, upstream_model: str, resp, config,
                          *, account_id: str | None = None,
                          request_payload: dict | None = None) -> None:
    """Record a used upstream response's usage unless it was already charged.

    The account failover charges a quota-shaped 2xx it rotates past and may
    still hand that same response back when every account is exhausted; the
    mark keeps the caller from charging it a second time.
    """
    if resp is None or _already_charged(resp):
        return
    body = resp.get_data()
    _record_usage(provider_name, upstream_model, usage=extract_usage(body),
                  config=config, account_id=account_id, request_payload=request_payload,
                  response_body=body)
    _mark_charged(resp)


def _charge_discarded_response(
    provider_name: str,
    upstream_model: str,
    body,
    config: dict | None,
    *,
    account_id: str | None = None,
    request_payload: dict | None = None,
) -> None:
    """Charge a completed 2xx response that routing decided not to use.

    Fusion rejecting an empty panel answer, a judge or synthesizer whose body is
    unusable, a cycling candidate that ignored a forced capability, a
    budget-starved reply that is retried with more room: each was a finished,
    billed upstream call, so its spend is recorded before the next attempt is
    budget-checked. A 200 that carries only an error object (some providers
    report quota exhaustion that way) and no usage is not a billed completion
    and is skipped.
    """
    resp_obj = None
    if hasattr(body, "get_data"):
        resp_obj = body
        if _already_charged(resp_obj):
            return
        body = resp_obj.get_data()
    usage = extract_usage(body)
    if usage is None:
        try:
            obj = json.loads(body) if isinstance(body, (bytes, bytearray, str)) else body
        except (TypeError, ValueError):
            obj = None
        if isinstance(obj, dict) and obj.get("error"):
            return
    _record_usage(provider_name, upstream_model, usage=usage, config=config,
                  account_id=account_id, request_payload=request_payload,
                  response_body=body)
    if resp_obj is not None:
        _mark_charged(resp_obj)


def _record_stream_usage(
    provider_name: str,
    upstream_model: str,
    tail: bytes,
    config: dict | None,
    account_id: str | None = None,
    request_payload: dict | None = None,
    streamed_output_tokens: int | None = None,
    final: bool = True,
) -> None:
    """Parse the tail of a streamed response and record its tokens/cost (no request count).

    A stream that ended without a usage chunk still closes its accounting, so a
    paid one is charged a conservative estimate (see ``_record_usage``).
    """
    usage = parse_stream_usage(tail)
    _record_usage(
        provider_name, upstream_model, usage=usage or None, config=config,
        count_request=False, account_id=account_id, request_payload=request_payload,
        streamed_output_tokens=streamed_output_tokens, final=final,
    )


_SNAPSHOT_ATTR = "_llmproxy_state_snapshot"


def _snap():
    """This request's view of the routing state, taken once and reused.

    The three ordering passes read the accessors once per candidate, which is
    roughly a thousand reads on a large free pool against about four writes.
    With in-process dicts those are lookups and this changes nothing; against a
    shared database it is the difference between five queries and a thousand.

    Invalidated by every write, so read-your-own-writes still holds: a candidate
    cooled by a 429 during failover must be cooled for the very next ordering
    pass in the same request, or the loop hands the request straight back to the
    endpoint that just refused it.

    Outside a request — the background refresh threads — there is no ``g`` to
    memoize on, so each call takes its own view. Those paths read a handful of
    keys, not a thousand.
    """
    try:
        cached = getattr(g, _SNAPSHOT_ATTR, None)
        if cached is not None:
            return cached
    except RuntimeError:                      # no application context
        return get_backend().snapshot()
    snap = get_backend().snapshot()
    setattr(g, _SNAPSHOT_ATTR, snap)
    return snap


def _invalidate_snapshot() -> None:
    """Drop this request's view after a write, so the next read sees it."""
    try:
        if has_request_context():
            setattr(g, _SNAPSHOT_ATTR, None)
    except RuntimeError:                      # pragma: no cover — no context
        pass


def _get_usage_snapshot(key: str) -> tuple[int, int]:
    """Return (requests_last_60s, requests_today) for the given provider/model key."""
    row = _snap().row(key)
    return row.req_min, row.req_day


def _get_token_snapshot(key: str) -> tuple[int, int]:
    """Return (tokens_last_60s, tokens_today) for the given provider/model key."""
    row = _snap().row(key)
    return row.tok_min, row.tok_day


def _get_health_snapshot(key: str) -> tuple[float, float, int]:
    """Return (success_rate, avg_latency_ms, samples) for a provider/model key."""
    row = _snap().row(key)
    return row.success_rate, row.avg_latency_ms, row.health_samples


def _record_outcome(
    provider_name: str,
    upstream_model: str,
    ok: bool,
    *,
    latency_ms: float | None = None,
    account_id: str | None = None,
) -> None:
    """Record whether one upstream attempt worked, for health-aware ordering."""
    get_backend().record_outcome(
        _usage_key(provider_name, upstream_model, account_id), ok, latency_ms)
    _invalidate_snapshot()


# Exception types and message fragments that mean *the client went away* or that
# llmproxy's own stream plumbing closed, rather than that the upstream failed.
#
# Counting these against a provider is the classic circuit-breaker mistake: one
# user pressing Ctrl-C mid-stream would demote a healthy provider, and on a pool
# whose last candidate is the only one left it can dead-end the rotation
# entirely. The distinction matters here more than in most proxies because
# llmproxy streams by default.
_CLIENT_ABORT_MARKERS: tuple[str, ...] = (
    "client disconnected",
    "connection reset by peer",
    "broken pipe",
    "response closed",
    "controller is already closed",
    "request aborted",
    "aborted by the client",
    "generatorexit",
)


def _is_upstream_failure(exc: BaseException | None = None, status: int | None = None) -> bool:
    """True when a failed attempt should count against the provider's health.

    Returns False for client aborts and llmproxy's own stream-lifecycle errors —
    see ``_CLIENT_ABORT_MARKERS``. A 4xx that is not a quota error is the
    caller's fault (a malformed request will fail identically everywhere), so it
    is not counted either; 402/429 already have their own cooldown path and are
    counted so a chronically exhausted candidate also sinks in the ordering.
    """
    if exc is not None:
        if isinstance(exc, GeneratorExit):
            return False
        text = f"{type(exc).__name__}: {exc}".lower()
        if any(marker in text for marker in _CLIENT_ABORT_MARKERS):
            return False
        return True
    if status is None:
        return False
    if status >= 500:
        return True
    if status in _QUOTA_STATUSES:
        return True
    return False


# Health scoring. Below this many observed attempts a candidate is treated as
# healthy: demoting on one or two samples punishes cold models and newly added
# providers for noise, which is exactly backwards.
_HEALTH_MIN_SAMPLES = 5
# Success rate under which a candidate is considered degraded. Sits well below
# 1.0 so ordinary transient failure does not demote, and above 0.5 so a coin-flip
# provider always does.
_HEALTH_DEGRADED_RATE = 0.75
# Floor on the multiplier, so even a fully broken candidate keeps a non-zero
# score and stays in the pool as a last resort rather than being excluded.
_HEALTH_MIN_MULTIPLIER = 0.05
# Latency at or below which a candidate is considered simply "normal speed".
# Below this the latency term must be exactly 1.0, otherwise a candidate with a
# proven-good record would score *below* an untried one — an inversion that
# would quietly punish every model the proxy has actually used.
_HEALTH_FAST_MS = 2000.0


def _health_score(provider_name: str, upstream_model: str, account_id: str | None = None) -> float:
    """Return a health multiplier in [_HEALTH_MIN_MULTIPLIER, 1.0].

    1.0 means "no reason to avoid this"; lower means recent attempts have been
    failing or slow. Applied as a *multiplier* on an existing ordering score
    rather than as a filter, so an unhealthy candidate sinks to the back of the
    rotation but is still tried when nothing better is left — llmproxy never
    drops a candidate, and a degraded provider answering is better than a 503.

    Latency is folded in logarithmically and only above ``_HEALTH_FAST_MS``, so
    that "slow" nudges the ordering without ever dominating "broken": the whole
    latency term spans a factor of two, while a failing provider can lose an
    order of magnitude.
    """
    rate, avg_latency, samples = _get_health_snapshot(
        _usage_key(provider_name, upstream_model, account_id)
    )
    if samples < _HEALTH_MIN_SAMPLES:
        return 1.0

    score = rate
    if rate < _HEALTH_DEGRADED_RATE:
        # Degraded band: penalise beyond the raw rate so a candidate that is
        # failing a quarter of the time ranks clearly below one that is not.
        score *= rate
    if avg_latency > _HEALTH_FAST_MS:
        # Neutral up to _HEALTH_FAST_MS, then decays by a quarter per decade and
        # bottoms out at 0.5: ~0.75 at 20s, 0.5 at 200s. Bounded so a wild
        # latency reading can nudge but never invert the ordering.
        decades = math.log10(avg_latency / _HEALTH_FAST_MS)
        score *= max(0.5, 1.0 - 0.25 * decades)
    return max(_HEALTH_MIN_MULTIPLIER, min(1.0, score))


def _reset_usage() -> None:
    """Clear all usage counters, paid-free flags, and saturation state."""
    get_backend().reset_usage()
    with _estimated_free_cost_lock:
        _estimated_free_cost_noted.clear()
    with _warned_unpriced_lock:
        _warned_unpriced_models.clear()


# ---------------------------------------------------------------------------
# Local provider startup sync
# ---------------------------------------------------------------------------
# Tracks whether the one-time local model sync has run since startup.
_local_sync_done: bool = False
_local_sync_lock = threading.Lock()

# Tracks whether the one-time startup run of update_free_models has fired.
_startup_update_done: bool = False
_startup_update_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Periodic interval checks (free-models sweep, flagship recompute, cost probe,
# PR creation)
# ---------------------------------------------------------------------------
# State files are re-read at most once per _PROBE_INTERVAL_GATE_SEC so
# concurrent requests don't all hit disk simultaneously. The actual cadences
# come from free_tier.update_frequency_days and
# flagship_tier.refresh_frequency_days, with free_tier.cost_probe.frequency_days
# throttling that one expensive source within a sweep.
_PROBE_INTERVAL_GATE_SEC = 60   # check state files at most once per minute
_last_probe_interval_check: float = 0.0
_probe_interval_check_lock = threading.Lock()

# Latched the first time a flagship pool is served without a ranking, so the
# explanation is logged once rather than on every request. The route reason
# already carries the fact, but nobody reads a header until something looks
# wrong — which is exactly how an inert ranking survived a deploy unnoticed.
_flagship_unranked_warned: bool = False
# Latched the first time the live flagship free pool is found below its floor
# with no recompute able to fix it. Saying it once names a tier that cannot
# meet the guarantee it advertises; saying it every interval tick would bury
# the log.
_flagship_floor_warned: bool = False
# The interval refreshes themselves are single-flighted by lease (_claim_job),
# not by a per-process flag: a flag only ever deduplicated within one worker,
# so N workers each ran the whole scrape.

# ---------------------------------------------------------------------------
# Short-lived response cache (non-streaming only)
# ---------------------------------------------------------------------------
# Keyed on SHA-256(endpoint + sorted JSON payload).  Only 2xx responses are
# stored.  Entries expire after server.response_cache_ttl seconds (default 120).

# The entry carries the selected model alongside the body: a cache hit never
# reaches an upstream, so it is the only way a replayed reply can still say
# which model produced it.
_response_cache: dict[str, tuple[bytes, int, str, str | None, float]] = {}
_response_cache_lock = threading.Lock()
_DEFAULT_RESPONSE_CACHE_TTL = 120


def _response_cache_key(endpoint: str, payload: dict, auth: str = "", extra: str = "") -> str:
    """Stable hash of the request, scoped by caller identity and excluding 'stream'.

    ``extra`` scopes entries that render differently for identical payloads,
    such as a Responses reply whose echoed ``store`` flag follows server policy.
    """
    filtered = {k: v for k, v in payload.items() if k != "stream"}
    # The caller's payload is merged first: a client-supplied "_endpoint" or
    # "_auth" key must not be able to overwrite the real scope of the entry.
    raw = json.dumps({**filtered, "_endpoint": endpoint, "_auth": auth, "_extra": extra},
                     sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _response_cache_prune(ttl: int) -> None:
    """Evict all expired entries. Must be called with _response_cache_lock held."""
    now = time.monotonic()
    expired = [k for k, (*_, ts) in _response_cache.items() if now - ts > ttl]
    for k in expired:
        del _response_cache[k]


def _response_cache_get(key: str, ttl: int) -> tuple[bytes, int, str, str | None] | None:
    """Return ``(content, status, content_type, selected_model)`` or None."""
    with _response_cache_lock:
        _response_cache_prune(ttl)
        entry = _response_cache.get(key)
    if entry is None:
        return None
    content, status, content_type, selected_model, _ = entry
    return content, status, content_type, selected_model


def _response_cache_put(
    key: str,
    content: bytes,
    status: int,
    content_type: str,
    ttl: int,
    selected_model: str | None = None,
) -> None:
    with _response_cache_lock:
        _response_cache_prune(ttl)
        _response_cache[key] = (content, status, content_type, selected_model, time.monotonic())


# ---------------------------------------------------------------------------
# Recent upstream failures
# ---------------------------------------------------------------------------
#
# Health scores say a candidate is unwell; they cannot say WHY, because
# ``record_outcome`` stores a bare boolean. When a pool is exhausted and the
# client gets a 502, the operator's next question is always which models failed
# and with what — and the answer should not require turning on the request log
# and grepping it, not least because the log is off by default.
#
# So failures are recorded structurally, in a bounded ring: newest first,
# capped, and pruned by age. Shared between workers when there is more than one,
# so the cap means "the last 250 failures" rather than "the last 250 this worker
# happened to serve" -- which was never the question anyone was asking.

# The ring and its bounds live in state.py, with the storage they bound: two
# copies of a cap is one copy too many, and the endpoint below reports these
# numbers as fact.
_FAILURE_LOG_MAX: int = FAILURE_LOG_MAX
_FAILURE_LOG_TTL_S: float = FAILURE_LOG_TTL_S
_FAILURE_DETAIL_MAX_CHARS: int = 300

# Credential shapes that must never reach the failure report. Request headers
# are never recorded at all (see the audit-record note below, and _log_request),
# but an upstream is free to quote a key back inside an error MESSAGE, and that
# message is the one field here that comes from outside.
_SECRET_PATTERNS: tuple[re.Pattern, ...] = (
    # A labelled credential, consuming the value that follows the label so
    # "Authorization: Bearer abc123" does not leave "abc123" behind.
    re.compile(
        r"(?i)\b(?:authorization|api[-_ ]?key|access[-_ ]?token|token|bearer)\b"
        r"\s*[:=]?\s*(?:bearer\s+)?[A-Za-z0-9._\-]{6,}"
    ),
    # Vendor-prefixed keys, which are recognisable on their own.
    re.compile(r"\b(?:sk|pk|rk|xoxb|ghp|gho|glpat)-[A-Za-z0-9_\-]{8,}"),
    # A long unbroken opaque run. Deliberately excludes hyphens and requires 40
    # characters, so hyphenated model ids and ordinary prose survive intact
    # while base64/hex key material does not.
    re.compile(r"\b[A-Za-z0-9_]{40,}\b"),
)


def _scrub_secrets(text: str) -> str:
    """Redact anything credential-shaped from a string bound for the report."""
    if not text:
        return ""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text


# Cloudflare's own error codes, as they appear in its interstitial HTML. Only
# the ones an API caller can actually hit and act on are named; anything else
# falls back to the bare code.
_CDN_BLOCK_CODES = {
    "1010": "browser signature",
    "1015": "rate limited",
    "1020": "firewall rule",
    "1006": "IP banned",
    "1009": "country blocked",
}
# Two independent markers must BOTH appear. A single one is not enough: an
# upstream that serves a model called "cloudflare/llama-3" would otherwise have
# every one of its ordinary JSON errors relabelled as a CDN block, which is
# worse than the bare status this replaces.
_CDN_MARKERS = re.compile(
    r"cloudflare|cf-error-details|__cf_|attention required|cf-ray",
    re.IGNORECASE,
)
_CDN_ERROR_CODE_RE = re.compile(r"error\s+code[:\s]+(\d{4})", re.IGNORECASE)


def _cdn_block_detail(text: str) -> str | None:
    """A one-line explanation when *text* is a CDN block page, else None.

    An upstream behind a CDN answers a refused request with an HTML
    interstitial, not with an API error. Recorded raw, that lands in the failure
    ring as "Backend request failed with status 403" plus four kilobytes of
    markup, and the one fact that would explain it — that the CDN, not the API,
    said no — is the fact that gets lost. Naming it turns an afternoon of
    bisecting headers into a glance at /v1/failures.
    """
    if "<html" not in text.lower() and "<!doctype" not in text.lower():
        return None
    if not _CDN_MARKERS.search(text):
        return None
    match = _CDN_ERROR_CODE_RE.search(text)
    if match:
        code = match.group(1)
        meaning = _CDN_BLOCK_CODES.get(code)
        named = f"error {code} ({meaning})" if meaning else f"error {code}"
    else:
        named = "no error code in the page"
    return (f"CDN blocked the request before it reached the API: Cloudflare "
            f"{named}. The upstream never saw it.")


def _failure_detail(body: bytes | str | None) -> str:
    """A short, scrubbed, human-readable excerpt of an upstream error body.

    Prefers the ``error.message`` an OpenAI-compatible error carries, since that
    is the sentence an operator wants; falls back to the raw body. Always
    scrubbed and always truncated — this is a diagnostic, not a transcript.
    """
    if not body:
        return ""
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    text = body.strip()
    # Checked BEFORE the JSON parse: a block page is not JSON, so the parse
    # would fall through and hand back a slice of raw markup.
    cdn = _cdn_block_detail(text)
    if cdn:
        return cdn
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                text = err["message"]
            elif isinstance(err, str):
                text = err
    except Exception:  # noqa: BLE001 — a non-JSON body is fine, use it as-is
        pass
    text = _scrub_secrets(" ".join(text.split()))
    if len(text) > _FAILURE_DETAIL_MAX_CHARS:
        text = text[:_FAILURE_DETAIL_MAX_CHARS].rstrip() + "…"
    return text


def _record_failure(
    provider_name: str,
    upstream_model: str,
    *,
    status: int | None = None,
    kind: str = "upstream",
    detail: bytes | str | None = None,
    virtual_model: str | None = None,
    duration_ms: float | None = None,
) -> None:
    """Append one structured failure record to the ring.

    *kind* classifies the failure for the report: ``timeout``, ``connection``,
    ``quota``, ``capability``, ``oversize``, ``stream``, ``server`` or
    ``upstream``. Never raises: a diagnostic that can fail a request is worse
    than no diagnostic.

    *duration_ms* is what separates "this pool answers fast and wrongly" from
    "this pool burns a full candidate timeout each time", which are different
    operational problems with the same status code.
    """
    try:
        detail_text = _failure_detail(detail)
        # A CDN refusal and an API error are different problems wearing the same
        # status code, so they get different kinds. Only an otherwise-unclassified
        # "upstream" failure is upgraded: a caller that already named the kind
        # (a timeout, a capability rejection) knows more than this does.
        if kind == "upstream" and detail_text.startswith("CDN blocked"):
            kind = "cdn_block"
        record = {
            "at": datetime.datetime.now(datetime.UTC).isoformat(),
            "ts": time.time(),
            "provider": provider_name,
            "model": upstream_model,
            "target": f"{provider_name}/{upstream_model}",
            "virtual_model": virtual_model,
            "status": status,
            "kind": kind,
            "detail": detail_text,
            "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
        }
        get_backend().record_failure(record)
    except Exception as e:  # noqa: BLE001 — never fail a request over a diagnostic
        print(f"[server:_record_failure] {e}")
        traceback.print_exc()


# Statuses that describe THE REQUEST rather than the upstream, and so remain
# true no matter which candidate served it. Passed through on exhaustion only
# when every candidate agreed, because one gateway rejecting a parameter another
# accepts is a routing fact, not a verdict on the request.
_CLIENT_FAULT_STATUSES: frozenset[int] = frozenset({400, 413, 422})


def _exhausted_pool_status(attempted: list[tuple[str, str, int | None]]) -> int:
    """The status llmproxy should return once every candidate has failed.

    llmproxy is a gateway, so the status it returns describes ITS boundary. The
    client asked for a virtual id that exists; replaying the last candidate's
    status attributes the upstream's problem to the caller. A relayed 404 is the
    damaging case: to an OpenAI-compatible client it means "no such model",
    which is terminal, so a client with a perfectly good retry budget abandons
    the request instead of retrying a transient pool outage.

    The rule is deliberately narrow, so only the misleading case changes:

    * a UNANIMOUS status that is already honest is relayed untouched — a
      client-fault 400/413/422 (if every candidate rejects the request
      identically, the request really is the problem), a 429 (accurate, and it
      clears by itself), or any 5xx (already says "server side", and relaying it
      preserves the upstream diagnostic);
    * anything else -> 502. That is every 4xx which attributes the failure to
      the caller when it belongs to the upstream — 404, 401, 403 and whatever
      a gateway invents next — plus any MIXTURE, where no single upstream
      status can speak for the pool.

    503 is deliberately not produced here; it keeps its existing meaning of
    "there was nothing to try", so the status line alone distinguishes an empty
    pool from an exhausted one.
    """
    statuses = {st for _p, _m, st in attempted if st is not None}
    # Unanimity means every attempt produced the same status. A candidate that
    # raised before answering (status None) is not agreement, so a mixture of a
    # 400 and a connection error must not be relayed as a terminal client fault.
    if len(statuses) == 1 and None not in {st for _p, _m, st in attempted}:
        only = next(iter(statuses))
        if only in _CLIENT_FAULT_STATUSES or only == 429 or only >= 500:
            return only
    return 502


def _exhausted_pool_body(
    label: str, attempted: list[tuple[str, str, int | None]], detail: str
) -> dict:
    """The error body for an exhausted pool, naming every candidate tried.

    The per-candidate roll-call is the point: "all candidates failed" with no
    list is precisely the message that sends an operator to the logs. Details
    are scrubbed on the way in (see ``_failure_detail``).
    """
    return {
        "error": {
            "message": (
                f"All {len(attempted)} '{label}' candidate(s) failed. "
                f"Last upstream error: {detail}" if detail
                else f"All {len(attempted)} '{label}' candidate(s) failed."
            ),
            "type": "upstream_error",
            "code": "all_candidates_failed",
            "llmproxy_candidates": [
                {"target": f"{pn}/{um}", "status": st} for pn, um, st in attempted
            ],
        }
    }


def _classify_failure(
    status: int | None,
    body: bytes | str | None,
    *,
    capability: str | None = None,
    timed_out: bool = False,
) -> str:
    """Bucket one failure for the report, most specific cause first.

    The ordering matters: a capability rejection and an oversize rejection are
    both 4xx, and both would otherwise read as a generic "upstream" failure,
    which is exactly the ambiguity this report exists to remove.
    """
    if timed_out:
        return "timeout"
    if capability:
        return "capability"
    if status == 413:
        return "oversize"
    if _is_quota_error(status, body):
        return "quota"
    if status is not None and status >= 500:
        return "server"
    return "upstream"


def _note_candidate_failure(
    attempted: list[tuple[str, str, int | None]],
    provider_name: str,
    upstream_model: str,
    *,
    status: int | None = None,
    kind: str = "upstream",
    detail: bytes | str | None = None,
    virtual_model: str | None = None,
    duration_ms: float | None = None,
) -> str:
    """Record one candidate's failure, for both the report and the final status.

    Returns the scrubbed detail it recorded, so a caller that must describe the
    failure later (the exhausted-pool reply) reuses exactly what the report
    shows rather than re-deriving it from a raw body.

    Recording a failover takes two coupled steps — the cycling loop's roll-call
    of what it tried, and the ring the failure report reads — and keeping them
    as separate statements is how six of the streaming loop's eight failover
    paths ended up recording neither. They are one call now so a new path cannot
    silently record half of it.
    """
    attempted.append((provider_name, upstream_model, status))
    _record_failure(
        provider_name, upstream_model,
        status=status, kind=kind, detail=detail,
        virtual_model=virtual_model, duration_ms=duration_ms,
    )
    return _failure_detail(detail)


def _exception_failure_kind(exc: BaseException) -> str:
    """Bucket a connect- or stream-level exception for the report.

    A timeout and a refused connection look alike in a log line and mean quite
    different things: one is an upstream that accepted the socket and then went
    quiet, the other is one that was never there.
    """
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "connection"
    return "upstream"


def _failure_records(since_ts: float | None = None) -> list[dict]:
    """Recent failures, newest first, pruned of anything past the TTL."""
    return get_backend().failure_records(since_ts)


_SINCE_UNITS: dict[str, int] = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def _parse_since(raw: str | None) -> float | None:
    """A ``since`` query parameter as an absolute unix timestamp, or None.

    Accepts a bare unix timestamp or a relative age (``30s``, ``15m``, ``2h``,
    ``1d``). Anything unparseable means "no filter" rather than an error: this
    is a diagnostic endpoint and a typo should not turn into a 400.
    """
    if not raw:
        return None
    raw = raw.strip().lower()
    try:
        unit = _SINCE_UNITS.get(raw[-1:])
        if unit is not None and raw[:-1]:
            return time.time() - float(raw[:-1]) * unit
        value = float(raw)
    except (TypeError, ValueError):
        return None
    # A small number is an age in seconds; a large one is an absolute epoch.
    return value if value > 10_000_000 else time.time() - value


def _reset_failures() -> None:
    """Clear the failure ring."""
    get_backend().reset_failures()


# ---------------------------------------------------------------------------
# Per-request audit records
# ---------------------------------------------------------------------------
#
# The human log says what llmproxy is doing; this says what it did. The two ``→``
# / ``←`` lines cannot be paired under concurrency (no id), carry no model,
# tokens or route reason, and — because Flask runs ``after_request`` before the
# WSGI server iterates a streamed body — report time-to-headers rather than the
# real duration of the request that matters most. One structured record per
# request, emitted when the response has actually finished, fixes all three.
#
# Request headers are never recorded. They carry the client's Authorization, and
# a record stream that must be handled as credential material is one nobody will
# keep. The bodies are recorded in ``full`` mode, so prompts and completions do
# land in the stream; that is the mode's whole purpose and is why it is off by
# default and documented as a data-handling decision rather than a log level.


def _body_capture_allowed(path: str) -> bool:
    """False for paths whose bodies carry credentials rather than content.

    The admin API takes API keys in the clear — that is how you set one — so in
    ``full`` mode its request bodies would put plaintext provider keys into the
    record stream. ``admin.py`` masks keys on the way *out* for exactly this
    reason; this is the same rule applied on the way in. Admin requests are
    still recorded, just without their bodies, so the audit trail keeps the fact
    that a config change happened without becoming credential material.
    """
    return not path.startswith("/admin")


def _json_or_text(raw: bytes | None, limit: int) -> object:
    """Decode a body for the record: parsed JSON where possible, else text.

    Parsing rather than escaping keeps a record one object instead of an object
    wrapping a long JSON string, which is what makes ``jq`` useful over the
    stream. A body that is not JSON (an SSE stream, a provider's HTML error
    page) is kept as text so nothing is silently dropped.
    """
    if not raw:
        return None
    truncated = bool(limit) and len(raw) > limit
    body = raw[:limit] if truncated else raw
    text = body.decode("utf-8", "replace")
    if not truncated:
        try:
            return json.loads(text)
        except Exception:  # noqa: BLE001 — not JSON is normal, not an error
            pass
    return {"truncated": True, "bytes": len(raw), "text": text} if truncated else text


def _emit_request_record(
    status: int,
    elapsed_ms: float,
    *,
    mode: str,
    method: str,
    path: str,
    request_id: str,
    requested_model: object = None,
    request_body: bytes | None = None,
    response_body: bytes | None = None,
    streamed: bool = False,
    selected_model: str | None = None,
    route_reason: str | None = None,
) -> None:
    """Write one JSON record for a completed request. Never raises."""
    try:
        _ensure_request_file_handler(load_config().get("server", {}))
        record: dict = {
            "object": "request.record",
            "id": request_id,
            "ts": datetime.datetime.now(datetime.UTC).isoformat(),
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": round(elapsed_ms, 1),
            "streamed": streamed,
            "model": requested_model,
            "selected_model": selected_model,
            "route_reason": route_reason,
        }
        # failed_over is the question anyone reading these actually asks, and it
        # is already encoded in the reason; surfacing it saves parsing.
        if route_reason:
            record["failed_over"] = ROUTE_SOURCE_FAILOVER in route_reason
        if mode == "full":
            if _body_capture_allowed(path):
                limit = _config_int("request_log_max_body_bytes",
                                    _DEFAULT_REQUEST_LOG_MAX_BODY)
                record["request_body"] = _json_or_text(request_body, limit)
                record["response_body"] = _json_or_text(response_body, limit)
            else:
                record["bodies_omitted"] = "credential-bearing path"
        # A record carrying bodies is DEBUG-tier by nature: it puts prompts and
        # completions wherever stdout goes, for as long as those logs are kept.
        # Emitting it at DEBUG means "full" alone is not enough — server.log_level
        # has to be DEBUG too — so content needs two deliberate switches rather
        # than one, while a metadata-only audit trail still runs at INFO.
        if mode == "full":
            request_logger.debug(json.dumps(record, default=str))
        else:
            request_logger.info(json.dumps(record, default=str))
    except Exception as e:  # noqa: BLE001 — a record must never break a reply
        print(f"[server:_emit_request_record] {e}")
        traceback.print_exc()


def _record_wrapped_stream(
    iterable, on_done: Callable[[bytes], None]
) -> Iterator[bytes]:
    """Relay *iterable* unchanged, then hand the joined bytes to *on_done*.

    This is what moves the record past the end of a streamed reply. Flask's
    ``after_request`` fires before the WSGI server pulls a single chunk, so a
    record written there would report the wrong duration and an empty body. The
    ``finally`` covers the client hanging up mid-stream too, which is a real
    outcome worth recording rather than a reason to lose the record.
    """
    chunks: list[bytes] = []
    try:
        for chunk in iterable:
            if chunk:
                # Werkzeug encodes str chunks itself; bytes(chunk) would raise
                # "string argument without an encoding" and break the stream.
                chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
            yield chunk
    finally:
        try:
            on_done(b"".join(chunks))
        except Exception as e:  # noqa: BLE001
            print(f"[server:_record_wrapped_stream] {e}")
            traceback.print_exc()


@app.before_request
def _log_request() -> None:
    g._start_time = time.monotonic()
    # A correlation id, so the two human log lines and the audit record for one
    # request can be tied together under concurrency — which the ``→``/``←``
    # pair alone never could. Echoed back as X-LLMProxy-Request-Id so a client
    # reporting a problem can name the exact request.
    g.llmproxy_request_id = uuid.uuid4().hex
    g.llmproxy_log_mode = _request_log_mode()
    if g.llmproxy_log_mode != "off":
        # Capture the requested model HERE, before the view canonicalises
        # payload["model"] in place (llmproxy/flagship -> llmproxy__flagship, a
        # slash form -> the internal one). The record's job is to say what was
        # asked for; what it resolved to is selected_model. Read afterwards, the
        # record would report the rewritten id instead.
        try:
            parsed = request.get_json(silent=True)
            g.llmproxy_requested_model = (
                parsed.get("model") if isinstance(parsed, dict) else None
            )
        except Exception:  # noqa: BLE001 — auditing never fails a request
            g.llmproxy_requested_model = None
    if g.llmproxy_log_mode == "full":
        # Read the body here too, while it is certainly still readable. Flask
        # caches it, so the view's own get_json() is unaffected, and a view that
        # fails before parsing still leaves the record with what was actually
        # sent.
        try:
            g.llmproxy_request_body = request.get_data(cache=True)
        except Exception:  # noqa: BLE001
            g.llmproxy_request_body = None
    # Fire the one-time startup tasks (warm the virtual-model route cache and,
    # if enabled, run the free-models updater). This is a fallback safety net for
    # deployments where the eager per-worker trigger in __main__ did not fire; it
    # is a no-op after the first invocation.
    _run_startup_tasks_once()
    # Check probe / PR frequency intervals on every request (debounced by
    # _PROBE_INTERVAL_GATE_SEC so state files are read at most once per minute).
    _maybe_fire_interval_probes()
    logger.info("→ %s %s", request.method, request.path)


@app.after_request
def _log_response(response: Response) -> Response:
    elapsed_ms = (time.monotonic() - g._start_time) * 1000
    logger.info("← %s %s  %d  %.0fms", request.method, request.path, response.status_code, elapsed_ms)
    # Last stop before the bytes leave the app: apply the route provenance
    # recorded at selection time. See _stamp_route_provenance for why the
    # guarantee has to be enforced here rather than at each return site.
    response = _stamp_route_provenance(response)
    return _attach_request_record(response, elapsed_ms)


def _attach_request_record(response: Response, elapsed_ms: float) -> Response:
    """Emit this request's audit record, or arrange for it to be emitted.

    A buffered reply is complete right now, so its record goes out immediately.
    A streamed one is not: ``after_request`` runs before the WSGI server pulls a
    single chunk, so the record is deferred onto the end of the stream, where
    the duration is the real one and the body exists. Everything the record
    needs is captured into locals first, because the request context is gone by
    the time that generator finishes.
    """
    mode = g.get("llmproxy_log_mode", "off")
    request_id = g.get("llmproxy_request_id") or ""
    if request_id:
        response.headers["X-LLMProxy-Request-Id"] = request_id
    if mode == "off":
        return response
    try:
        common = {
            "mode": mode,
            "method": request.method,
            "path": request.path,
            "request_id": request_id,
            "requested_model": _requested_model_for_record(),
            "request_body": g.get("llmproxy_request_body"),
            "selected_model": g.get("llmproxy_selected_model"),
            "route_reason": g.get("llmproxy_route_reason"),
        }
        status = response.status_code
        started = g._start_time
        if response.is_streamed:
            def _done(body: bytes, _s=status, _c=common, _t=started) -> None:
                _emit_request_record(
                    _s, (time.monotonic() - _t) * 1000,
                    response_body=body, streamed=True, **_c,
                )
            response.response = _record_wrapped_stream(response.response, _done)
            return response
        _emit_request_record(
            status, elapsed_ms,
            response_body=response.get_data() if mode == "full" else None,
            streamed=False, **common,
        )
    except Exception as e:  # noqa: BLE001 — a record must never break a reply
        print(f"[server:_attach_request_record] {e}")
        traceback.print_exc()
    return response


def _requested_model_for_record() -> object:
    """The model id the client asked for, as the client wrote it.

    Captured in ``before_request`` rather than read here, because by now the
    proxy has canonicalised ``payload["model"]`` in place. Returns None for a
    request that names no model, which is most of the non-proxy surface.
    """
    return g.get("llmproxy_requested_model")


# ---------------------------------------------------------------------------
# Utility: build upstream headers
# ---------------------------------------------------------------------------

_FORWARDED_REQUEST_HEADERS = {
    "Content-Type",
    "HTTP-Referer",
    "X-Title",
    "User-Agent",
    "X-Request-ID",
    # Anthropic gates several features behind a beta opt-in header, prompt
    # caching among them historically. Dropping it meant a client could place
    # perfectly good cache_control breakpoints and still be billed uncached,
    # with nothing in the response to say why. The header only ever names
    # features, never credentials, so relaying it leaks nothing.
    "anthropic-beta",
}


def _build_upstream_request(outbound, endpoint, base_url, provider_cfg, payload,
                            *, stream, forwarded_headers):
    """``outbound.build_request`` plus prompt-caching shaping.

    Every upstream chat call goes through here so the ``prompt_caching``
    settings (global block, environment, provider entry) apply the same way on
    the buffered path, the streaming path and the cycling loop. See
    ``llmproxy/caching.py`` for what is added per provider.
    """
    if direct_catalog(base_url):
        forwarded_headers = {k: v for k, v in forwarded_headers.items()
                             if k.lower() not in {"http-referer", "x-title"}}
    url, headers, body = outbound.build_request(
        endpoint, base_url, provider_cfg, payload,
        stream=stream, forwarded_headers=forwarded_headers,
    )
    try:
        settings = caching.resolve_settings(load_config(), provider_cfg)
        if settings["enabled"] or settings["passthrough"] is not True:
            body, headers = caching.apply(
                outbound.name, provider_cfg, body, headers, settings,
                endpoint=endpoint, affinity_key=_affinity_key(payload),
            )
    except Exception as exc:  # noqa: BLE001 - caching must never break a request
        logger.warning("[caching] request shaping skipped: %s", exc)
    return url, headers, body


def _upstream_headers(provider_cfg: dict) -> dict:
    """
    Build the header dict to send to an upstream provider.

    Always injects the provider's API key as the Bearer token.  Selected
    client-supplied headers are forwarded where the upstream is likely to
    consume them (e.g., HTTP-Referer for OpenRouter rate-limit attribution),
    including the ``User-Agent`` that ``_forwarded_client_headers`` resolves.

    NOTE: nothing in the live request path calls this any more — every one of
    them goes through a dialect adapter's ``build_request`` instead, and only
    tests reference this. It is left in place, and wired to the same resolver,
    so it cannot quietly become the one header builder that still leaks a bare
    library default if something starts calling it again.
    """
    headers = {"Content-Type": "application/json"}
    api_key = provider_api_key(provider_cfg)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    headers.update(_forwarded_client_headers())
    return headers


# Bare library and runtime defaults. These identify an HTTP STACK rather than a
# client, and they are exactly what CDN bot filters match on: a relayed
# "Python-urllib/3.11" is refused by Cloudflare's Browser Integrity Check with a
# 403 and an HTML block page, measured against a real provider.
#
# curl and wget are deliberately absent. Both pass that check, and rewriting
# them would mislead anyone reproducing a problem by hand -- which is most
# people, most of the time.
#
# Anything naming a product ("OpenAI/Python 2.24.0") passes through untouched:
# it is a real client identity, upstreams use it for attribution, and replacing
# it would throw away information the operator may be relying on.
_GENERIC_CLIENT_UA_RE = re.compile(
    r"^(?:python-urllib|urllib|python-requests|requests|python-httpx|httpx"
    r"|aiohttp|go-http-client|java|okhttp|libwww-perl|ruby|php|node-fetch"
    r"|axios|apache-httpclient|guzzlehttp)[/ ]",
    re.IGNORECASE,
)


def _configured_user_agent(config: dict | None = None) -> str:
    """The string llmproxy calls itself, honouring ``server.user_agent``."""
    try:
        cfg = config if config is not None else load_config()
        raw = cfg.get("server", {}).get("user_agent")
    except Exception:  # noqa: BLE001 -- identifying ourselves must never raise
        raw = None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return USER_AGENT


def _outbound_user_agent(client_ua: str | None, config: dict | None = None) -> str | None:
    """The ``User-Agent`` to send upstream for a request from *client_ua*.

    ``server.forward_user_agent`` picks the policy:

    * ``"auto"`` (default) -- replace a MISSING or generic-library UA with our
      own, pass anything else through. This keeps attribution for clients that
      identify themselves properly while making sure a caller's choice of HTTP
      library cannot decide whether an upstream answers.
    * ``true`` -- relay whatever arrived and nothing else, which is exactly the
      behaviour that shipped before this setting existed. Returns None when the
      client sent none, leaving the HTTP library's default in place.
    * ``false`` -- always send our own, never relay.

    Returns None only in the ``true`` case with no inbound UA; every other path
    returns a string, so llmproxy is identifiable by default.
    """
    try:
        cfg = config if config is not None else load_config()
        mode = cfg.get("server", {}).get("forward_user_agent", "auto")
    except Exception:  # noqa: BLE001
        cfg, mode = None, "auto"

    ours = _configured_user_agent(cfg)
    # `true`/`false` are the natural things to write for a setting spelled
    # "forward_user_agent", so both the booleans and the string modes are
    # accepted. An unrecognised value reads as "auto" rather than as an error:
    # a typo should not silently restore the behaviour this exists to fix.
    if mode is True or str(mode).strip().lower() == "true":
        return client_ua or None
    if mode is False or str(mode).strip().lower() == "false":
        return ours
    if not client_ua or not client_ua.strip():
        return ours
    if _GENERIC_CLIENT_UA_RE.match(client_ua.strip()):
        return ours
    return client_ua


def _forwarded_client_headers() -> dict:
    """Selected client headers we relay upstream (OpenRouter attribution etc.).

    Returns only the present subset of _FORWARDED_REQUEST_HEADERS. Outbound
    dialect adapters decide whether to merge these (the OpenAI adapter does;
    native Anthropic/Gemini ignore them).

    The ``User-Agent`` is resolved through ``_outbound_user_agent`` rather than
    relayed blindly: see the note on ``_GENERIC_CLIENT_UA_RE``. Doing it here,
    in the single producer of this dict, is what gets every outbound request
    path -- buffered, streaming, cycling and fusion -- without four separate
    edits that could drift apart.

    Off the request thread (a background or fusion worker) there is no client to
    relay, so the result carries our own identity alone rather than being empty.
    That is the case that previously sent ``python-requests/x``. Such callers
    should still capture the full set on the request thread
    and pass them down (see _proxy_fusion's panel fan-out, which forwards them via
    ``_proxy_request(..., forwarded_headers=...)``).
    """
    if not has_request_context():
        return {"User-Agent": _configured_user_agent()}
    out: dict = {}
    for header in _FORWARDED_REQUEST_HEADERS - {"Content-Type", "User-Agent"}:
        value = request.headers.get(header)
        if value:
            out[header] = value
    resolved = _outbound_user_agent(request.headers.get("User-Agent"))
    if resolved:
        out["User-Agent"] = resolved
    return out


# ---------------------------------------------------------------------------
# Utility: error response helpers
# ---------------------------------------------------------------------------

def _error(message: str, status: int = 400, code: str = "invalid_request_error") -> Response:
    """Return an OpenAI-schema-compatible JSON error response."""
    return make_response(jsonify({
        "error": {
            "message": message,
            "type": code,
            "code": None,
        }
    }), status)


def _error_body_response(body: dict, status: int) -> Response:
    """Return a pre-built error object as JSON, for errors richer than _error().

    ``_error`` builds the body from a single message; an exhausted pool needs to
    carry a per-candidate roll-call alongside it, which is the whole reason that
    response is worth reading.
    """
    # Built without jsonify: the cycling loops can reach this outside a Flask
    # application context, and a diagnostic must not fail for want of one.
    return Response(json.dumps(body), status=status, content_type="application/json")


def _upstream_error(provider_name: str, e: Exception, status: int = 502) -> Response:
    logger.error("[server:upstream_error] provider=%s: %s", provider_name, e)
    traceback.print_exc()
    return _error(
        f"Upstream provider '{provider_name}' returned an error: {e}",
        status=status,
        code="upstream_error",
    )


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health() -> Response:
    """Simple health check endpoint."""
    config = load_config()
    providers = list(config.get("providers", {}).keys())
    payload: dict = {"status": "ok", "providers": providers}
    unpriced_models: set[str] = set()
    unpriced_tokens = 0
    for key, snap in get_backend().usage_rows():
        u_reqs = snap.get("unpriced_requests", 0) or 0
        if u_reqs > 0:
            prov, _acct, mid = _split_usage_key(key)
            unpriced_models.add(f"{prov}/{mid}" if mid else key)
            unpriced_tokens += snap.get("unpriced_tokens", 0) or 0
    if unpriced_models:
        payload["warnings"] = ["paid traffic with unknown cost"]
        payload["unpriced_paid_models"] = sorted(unpriced_models)
        payload["unpriced_tokens"] = unpriced_tokens
    return jsonify(payload)


# ---------------------------------------------------------------------------
# /version
# ---------------------------------------------------------------------------

@app.route("/version", methods=["GET"])
def version() -> Response:
    """Report the running llmproxy version.

    Clients and uptime probes commonly poll /version. Without this explicit
    route Flask returns 404, since the /v1/<path> pass-through only covers
    /v1/* paths.
    """
    return jsonify({"name": "llmproxy", "version": __version__})


# ---------------------------------------------------------------------------
# /v1/models  (GET)
# ---------------------------------------------------------------------------

def _flatten_display_model(stripped: str) -> str:
    """Collapse all but the LAST '/' in an upstream model id into '_'.

    This keeps the proxy display id (``provider__model``) to at most one slash so
    that "__" is the unambiguous provider separator and "/" appears at most once.
    A 0- or 1-slash id is returned unchanged.

    Examples
    --------
    >>> _flatten_display_model("gpt-4o")
    'gpt-4o'
    >>> _flatten_display_model("anthropic/claude-3.5-sonnet")
    'anthropic/claude-3.5-sonnet'
    >>> _flatten_display_model("meta-llama/llama-3/instruct")
    'meta-llama_llama-3/instruct'
    """
    last = stripped.rfind("/")
    if last == -1:
        return stripped
    return stripped[:last].replace("/", "_") + "/" + stripped[last + 1:]


def _virtual_display_name(canonical_vid: str) -> str:
    """Return a human-readable ``name`` for a virtual model id.

    The name is suitable for display in client model pickers: it contains no
    ``/`` so clients that derive a label by stripping to the last ``/`` (e.g.
    opencode's lmstudio plugin) show it verbatim rather than just a trailing
    segment like a bare ``free``.

    Examples
    --------
    >>> _virtual_display_name("llmproxy__free")
    '[llmproxy] Free'
    >>> _virtual_display_name("llmproxy__exploratory/free")
    '[llmproxy] Exploratory — Free'
    >>> _virtual_display_name("llmproxy__openrouter/free")
    '[llmproxy] Openrouter — Free'
    """
    _, sep, rest = canonical_vid.partition("__")
    if not sep:
        return canonical_vid
    parts = [p.replace("_", " ").title() for p in rest.replace("/", "__").split("__")]
    return "[llmproxy] " + " — ".join(parts)


def _display_id(canonical_id: str) -> str:
    """Convert a canonical ``provider__model`` id to the advertised ``provider/model`` form.

    The first ``__`` (the provider separator) becomes ``/`` and every remaining ``/``
    inside the model portion becomes ``__``, so the advertised id carries exactly one
    ``/`` — right after the provider. Clients that derive a display *name* by stripping
    to the last ``/`` (e.g. opencode's lmstudio plugin) then show the full model portion
    instead of just a trailing path segment like a bare ``free``.

    Examples
    --------
    >>> _display_id("openrouter__deepseek/deepseek-chat-v3")
    'openrouter/deepseek__deepseek-chat-v3'
    >>> _display_id("llmproxy__exploratory/free")
    'llmproxy/exploratory__free'
    >>> _display_id("llmproxy__free")
    'llmproxy/free'

    The inverse is handled inbound by ``_canonicalize_model_id``. Ids with no ``__``
    (already-foreign ``provider/model`` ids) are returned unchanged.

    Used both inbound (to dual-key the route cache) and outbound (to advertise
    virtual model ids in ``/v1/models`` so clients like opencode show a distinct
    label per virtual, e.g. ``llmproxy/deep__free``, ``llmproxy/loadbalanced``).
    """
    provider, sep, model = canonical_id.partition("__")
    if not sep:
        return canonical_id
    return provider + "/" + model.replace("/", "__")


def _architecture_block(
    input_mods: "list | None", output_mods: "list | None",
) -> dict:
    """Build an OpenRouter-style ``architecture`` block from modality lists.

    Falls back to text-only when a side is missing/empty. ``modality`` is the
    compact OpenRouter string form, e.g. ``"text+image->text"``.
    """
    # An upstream that publishes a bare string ("text") instead of a list would
    # otherwise be iterated character by character, advertising "t+e+x+t".
    def _mods(value) -> list[str]:
        if isinstance(value, str):
            value = [value]
        return [m for m in (value or []) if isinstance(m, str)]

    inp = _mods(input_mods) or ["text"]
    out = _mods(output_mods) or ["text"]
    return {
        "input_modalities": inp,
        "output_modalities": out,
        "modality": "+".join(inp) + "->" + "+".join(out),
    }


def _supported_parameters(
    provider_name: str,
    upstream_id: str,
    config: dict,
    cap_map: "dict[str, set[str]] | None" = None,
) -> list[str]:
    """OpenRouter-style ``supported_parameters`` derived from llmproxy config.

    Surfaces the tool/reasoning capabilities llmproxy already tracks so clients
    can classify a model without a separate probe. ``cap_map`` may be passed in
    to avoid recomputing it per model when annotating a whole list.

    ``"reasoning"`` means what it means on OpenRouter: the model accepts a
    reasoning request (``reasoning_effort``). It comes only from the
    ``reasoning`` capability (tagged by hand, reported by an upstream listing,
    or learned), never from ``model_reasoning``. That map is llmproxy's routing
    quality tier (exploratory / standard / deep) and is inferred from model
    names, so almost every model has one; advertising it here made clients such
    as pi-openai-compat offer thinking levels and send ``reasoning_effort`` to
    models that reject it.
    """
    if cap_map is None:
        cap_map = _model_capabilities(config)
    params: list[str] = []
    if _model_has_capability(provider_name, upstream_id, "tools", cap_map):
        params += ["tools", "tool_choice"]
    if _model_has_capability(provider_name, upstream_id, "reasoning", cap_map):
        params.append("reasoning")
    return params


# What a reasoning-capable model accepts as ``reasoning_effort`` when its upstream
# listing says nothing more specific.
_DEFAULT_REASONING_LADDER = ("low", "medium", "high")


def _advertise_reasoning(model: dict, params: "list[str]") -> None:
    """Add the reasoning fields clients read from a ``/v1/models`` row.

    ``supported_parameters`` says *whether* a model reasons, but several clients
    read the reasoning surface from other keys: Oh My Pi (and codex-lb style
    gateways) read ``supported_reasoning_levels`` and ``default_reasoning_level``
    and never look at ``supported_parameters``; pi-openai-compat also reads a
    plain ``reasoning: true``. Without them a client falls back to guessing from
    the model id, and llmproxy's ``provider__model`` ids match no client catalog,
    so every model looked non-reasoning.

    Only rows already advertised with ``"reasoning"`` (the reasoning capability,
    never the routing tier) get the fields. An upstream's own ladder or default
    is kept. Nothing is added for other rows: silence means "unknown", and an
    explicit ``reasoning: false`` would wrongly overrule a client's own catalog.
    """
    if "reasoning" not in params:
        return
    model.setdefault("reasoning", True)
    levels = model.get("supported_reasoning_levels")
    if not isinstance(levels, list) or not levels:
        model["supported_reasoning_levels"] = list(_DEFAULT_REASONING_LADDER)
    model.setdefault("default_reasoning_level", "medium")


def _describe_fetch_failure(url: str, resp: "requests.Response | None") -> str:
    """
    Build a secret-free diagnostic suffix for a failed /models fetch.

    Includes the request URL and, when a response was received, the HTTP
    status, the upstream Content-Type, and a short snippet of the response
    body. Request headers (which carry the Authorization bearer token) are
    never included, and the body snippet is truncated so we don't dump large
    upstream payloads into the logs.
    """
    parts = [f" [url={_scrub_secrets(url)}"]
    if resp is not None:
        parts.append(f" status={resp.status_code}")
        content_type = resp.headers.get("Content-Type", "")
        if content_type:
            parts.append(f" content_type={content_type}")
        body = (resp.text or "").strip()
        if body:
            # Collapse every line-break flavour (LF, CR, CRLF) to a single
            # space so multi-line bodies don't break log formatting.
            snippet = " ".join(body[:200].splitlines())
            suffix = "…" if len(body) > 200 else ""
            # An upstream can echo the Authorization value or an api_key query
            # parameter back in its error body; this suffix is logged, so it
            # goes through the same redaction as every other diagnostic.
            parts.append(f" body={_scrub_secrets(snippet)!r}{suffix}")
    parts.append("]")
    return "".join(parts)


_DECISION_MODEL_RE = re.compile(r"^jev(?:[-_.:@]|$)")


def _is_decision_model(upstream_id: str) -> bool:
    """True for TypeSafe's Jev models, under any provider that relays them.

    Jev is a "System One" decision model: it returns probabilities for typed
    questions, never text, so it has no place in a chat candidate pool. It is
    matched on the last path segment because gateways namespace it differently
    (``typesafe/jev-1.13.0`` on Requesty, ``typesafe-ai/jev`` on Vercel, bare
    ``jev-latest`` on TypeSafe itself).
    """
    leaf = upstream_id.rsplit("/", 1)[-1].lower()
    return bool(_DECISION_MODEL_RE.match(leaf))


def _fetch_provider_models(provider_name: str, provider_cfg: dict, timeout: int) -> list[dict]:
    """
    Fetch the model list from a single provider, apply any configured filter,
    and build a proxy model ID in the '<provider_name>__<upstream_model_id>'
    format.

    Returns an empty list on any failure so that one bad provider does not
    prevent the aggregate response from including all healthy providers.
    Callers that must tell "unreachable" apart from "reachable but lists no
    models" use ``_fetch_provider_models_with_status`` instead.
    """
    return _fetch_provider_models_with_status(provider_name, provider_cfg, timeout)[0]


def _fetch_provider_models_with_status(
    provider_name: str, provider_cfg: dict, timeout: int,
) -> tuple[list[dict], bool, str | None]:
    """
    Same fetch as ``_fetch_provider_models``, but also report whether the
    provider answered.

    Returns ``(models, reachable, error)``. ``reachable`` is True when the
    catalog request succeeded and its payload parsed, even if it listed no
    models or every model was filtered out: a connected provider with an empty
    catalog is not a failure. ``error`` is a short "<Type>: <message>" string
    when the fetch failed, else None. On failure ``models`` may still be
    non-empty, synthesized from ``model_filter``.
    """
    base_url = provider_base_url(provider_cfg)
    # Most providers list models at <base_url>/models. A few expose the catalog
    # at a different path entirely (e.g. Cloudflare Workers AI has no
    # GET /v1/models and lists at /ai/models/search). Allow a per-provider
    # override so those upstreams can still be discovered.
    url = resolve_env_refs(provider_cfg.get("models_url")) or f"{base_url}/models"
    # Field on each model object that carries the upstream model id. Defaults to
    # the OpenAI "id"; Cloudflare's /ai/models/search puts the usable id (the
    # "@cf/..." name) in "name" and reserves "id" for an internal UUID.
    id_field = provider_cfg.get("models_id_field") or "id"
    # Optional task filter: when set, keep only models whose task.name matches
    # (case-insensitive). Cloudflare's catalog mixes Text Generation, embeddings,
    # image, etc. into one list; this restricts it to chat-capable models.
    keep_task = provider_cfg.get("models_keep_task")
    # Identify ourselves. This one matters more than the request paths: it
    # builds the route cache, so a CDN refusing it makes the provider vanish
    # from every pool at once, which reads as "that provider has no models"
    # rather than as a block. It also runs on a background thread, where there
    # is no client UA to relay in the first place.
    headers = {"Content-Type": "application/json",
               "User-Agent": _configured_user_agent()}
    api_key = provider_api_key(provider_cfg)
    catalog = direct_catalog(base_url)
    if catalog:
        if not api_key.strip() or api_key.strip() == "...":
            return [], False, "API key not configured"
        # These catalogs are public. Never send the inference key to discovery.
        url, id_field = f"{base_url}/models", "id"
    elif str(provider_cfg.get("protocol") or "").lower() == "anthropic":
        # Anthropic's GET /v1/models answers 401 to a Bearer API key; it takes
        # the same x-api-key + anthropic-version pair as /v1/messages. Its
        # {"data": [{"id": ...}]} body is already the OpenAI shape, but it pages
        # 20 at a time by default, so ask for the whole catalog in one page.
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if not provider_cfg.get("models_url"):
            url = f"{base_url}/models?limit=1000"
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = None
    reachable = True
    fetch_error: str | None = None
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # Normalize the various shapes upstreams return for /models:
        #   - OpenAI style: {"data": [...]}
        #   - Cloudflare / some gateways: {"result": [...]}
        #   - Aion Labs: {"models": [...]}
        #   - Together, GitHub catalog, and others return a bare JSON array: [...]
        raw_models: list[dict]
        if catalog:
            if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                raise ValueError("expected a public data array")
            raw_models = data["data"]
        elif isinstance(data, list):
            raw_models = data
        elif isinstance(data, dict):
            # Pick the first key that is actually present rather than the first
            # truthy value: an upstream that legitimately returns an empty
            # {"data": []} must not fall through to "result".
            if "data" in data:
                raw_models = data["data"]
            elif "result" in data:
                raw_models = data["result"]
            elif "models" in data:
                raw_models = data["models"]
            else:
                raw_models = []
            if not isinstance(raw_models, list):
                raise ValueError(
                    f"unexpected 'data'/'result'/'models' type "
                    f"{type(raw_models).__name__}; "
                    f"top-level keys: {sorted(data.keys())}"
                )
        else:
            raise ValueError(
                f"unexpected /models payload type {type(data).__name__}"
            )
    except Exception as e:
        logger.warning(
            "[server:_fetch_provider_models] provider=%s fetch failed: %s: %s%s",
            provider_name,
            type(e).__name__,
            e,
            _describe_fetch_failure(url, resp),
        )
        reachable = False
        fetch_error = f"{type(e).__name__}: {e}"
        model_filter = provider_cfg.get("model_filter")
        if catalog or not model_filter:
            return [], reachable, fetch_error
        logger.info(
            "[server:_fetch_provider_models] provider=%s: /models unavailable; "
            "synthesizing %d model(s) from model_filter",
            provider_name, len(model_filter),
        )
        raw_models = [{id_field: uid, "object": "model"} for uid in model_filter]
    model_filter = provider_cfg.get("model_filter")

    result = []
    for model in raw_models:
        # One malformed element must not take down the provider's whole catalog
        # (or the aggregate /v1/models response): the loop sits outside the
        # fetch's try/except, so an unguarded .get()/.lower() here escapes.
        if not isinstance(model, dict):
            logger.info("  skipping non-object model entry from %s", provider_name)
            continue
        if catalog and not direct_catalog_allows(catalog, model):
            continue
        upstream_id = model.get(id_field, "")
        if not isinstance(upstream_id, str):
            logger.info(
                "  skipping %s model entry with non-string %s=%r",
                provider_name, id_field, upstream_id,
            )
            continue
        if model_filter is not None and upstream_id not in model_filter:
            continue
        # Drop models whose task doesn't match the configured filter (e.g.
        # Cloudflare's catalog includes Text-to-Image and embedding tasks that
        # cannot serve chat/completions).
        if keep_task is not None:
            task = model.get("task")
            task_name = task.get("name", "") if isinstance(task, dict) else ""
            if not isinstance(task_name, str):
                task_name = ""
            if task_name.lower() != keep_task.lower():
                logger.info(
                    "  skipping %s/%s (task=%r != %r)",
                    provider_name, upstream_id, task_name, keep_task,
                )
                continue
        # Skip embedding models — clients that validate modalities (e.g.
        # opencode) reject "embedding" as an output type, and these models
        # cannot be used for chat/completions anyway.  Check the modalities
        # field when present, and fall back to the model name for upstreams
        # (e.g. nvidia) that don't include modalities in their /models response.
        modalities = model.get("modalities")
        output_modalities = (
            modalities.get("output") if isinstance(modalities, dict) else None
        )
        if not isinstance(output_modalities, list):
            output_modalities = []
        is_embedding = "embedding" in output_modalities or (
            not output_modalities and "embed" in upstream_id.lower()
        )
        if is_embedding:
            logger.info(
                "  skipping embedding model %s/%s", provider_name, upstream_id,
            )
            continue
        # Skip decision models (TypeSafe Jev) for the same reason: they answer
        # typed questions through /v1/systemone and cannot serve a chat turn, so
        # every virtual pool built from the route cache must never see them.
        if _is_decision_model(upstream_id):
            logger.info(
                "  skipping decision model %s/%s (use /v1/systemone)",
                provider_name, upstream_id,
            )
            continue
        # Build a proxy-facing model object.  Drop non-standard fields that
        # some upstreams (e.g. LM Studio) add and that strict clients reject.
        proxy_model = {k: v for k, v in model.items() if k != "modalities"}
        # Re-expose the upstream modalities as an OpenRouter-style ``architecture``
        # block instead of the raw ``modalities`` field.  Raw ``modalities`` is
        # dropped because strict clients (e.g. opencode) reject unexpected values
        # there, but the classification signal it carries is exactly what clients
        # need to infer a model's type, so we surface it in the well-defined
        # ``architecture`` shape that OpenRouter-schema clients (e.g. Hermes) read
        # and OpenAI-strict clients ignore.
        modalities = model.get("modalities") if isinstance(model.get("modalities"), dict) else {}
        proxy_model["architecture"] = _architecture_block(
            modalities.get("input"), modalities.get("output"),
        )
        # OpenAI-standard ``created`` (unix ts): keep upstream's value when present,
        # else fall back to a stable per-process timestamp so clients that require
        # the field don't choke.
        proxy_model.setdefault("created", _SERVER_EPOCH)
        # Normalize the context window onto the OpenRouter-standard key.
        if "context_length" not in proxy_model and "context_window" in proxy_model:
            proxy_model["context_length"] = proxy_model["context_window"]
        # Strip a duplicate provider prefix so "nvidia/nvidia/llama-x" → "llama-x".
        auto_prefix = provider_name + "/"
        stripped = upstream_id[len(auto_prefix):] if upstream_id.startswith(auto_prefix) else upstream_id
        # Use "provider__model" as the proxy ID.  The double-underscore separator
        # satisfies two constraints that previous formats failed:
        #   - no spaces or parens, so strict clients (e.g. Hermes) that validate
        #     model names against a "no whitespace / no special chars" rule accept it
        #   - no "/", so clients that silently truncate at the first "/" still show
        #     the full id in their menus
        # The provider goes first to mirror the canonical "provider/model" slash form
        # used everywhere else in the codebase.
        # Any spaces in the upstream model id or provider name are replaced with "_"
        # for the same reason — strict validators reject whitespace in model names.
        # Upstream ids with multiple slashes are flattened so the display id carries
        # at most one "/" (see _flatten_display_model); this keeps the proxy grammar
        # unambiguous — "__" always separates the provider and there is never more
        # than a single "/" — which matters for per-provider virtual-model parsing.
        # The route cache keys on this sanitized display id; routing still uses the
        # original upstream_id when forwarding to the provider.
        safe_stripped = _flatten_display_model(stripped).replace(" ", "_")
        safe_provider = provider_name.replace(" ", "_")
        proxy_id = f"{safe_provider}__{safe_stripped}"
        proxy_model["id"] = proxy_id
        proxy_model["name"] = proxy_id
        proxy_model["_upstream_id"] = upstream_id
        proxy_model["_route"] = (provider_name, upstream_id)
        proxy_model["_provider"] = provider_name
        result.append(proxy_model)

    filter_desc = f"filter={model_filter}" if model_filter is not None else "no filter"
    logger.info(
        "[server:_fetch_provider_models] provider=%s: %d/%d models kept (%s)",
        provider_name, len(result), len(raw_models), filter_desc,
    )
    return result, reachable, fetch_error


def _rebuild_route_cache(providers_cfg: dict, timeout: int,
                         only_if_empty: bool = False) -> list[dict]:
    """
    Fetch models from all providers concurrently, rebuild _model_route_cache
    atomically, and return the full flat model list.

    The cache is replaced wholesale on each call so that removed or renamed
    upstream models do not linger as stale entries.

    When ``only_if_empty`` is set (the warm-on-empty paths), the freshly fetched
    cache is applied only if the live cache is *still* empty under the lock — the
    network fetch can take seconds, and a concurrent request (or, in tests, a
    direct seed) may have populated the cache meanwhile. Clobbering it then would
    wipe live routing data; the warm should defer to whoever populated it first.
    The flat model list is still returned either way.

    When the cache already covers these providers with the same settings, there
    is no fetch at all: the last built list is returned. And concurrent
    callers share one rebuild under ``_rebuild_lock`` instead of each fetching
    every provider.
    """
    global _models_last_built, _models_last_built_config, _models_last_built_at
    if not providers_cfg:
        with _model_route_cache_lock:
            _model_route_cache.clear()
        return []

    # Deep copies both ways: _build_models_list rewrites ids/names in place,
    # so sharing the stored dicts would corrupt the next warm hit (suffixes
    # appended twice, display-form ids re-looked-up).
    if only_if_empty:
        with _model_route_cache_lock:
            if _model_route_cache and providers_cfg == _models_last_built_config:
                return copy.deepcopy(_models_last_built)

    wait_started = time.monotonic()
    with _rebuild_lock:
        with _model_route_cache_lock:
            if _model_route_cache and providers_cfg == _models_last_built_config and (
                only_if_empty or _models_last_built_at >= wait_started
            ):
                return copy.deepcopy(_models_last_built)

        all_models: list[dict] = []
        # Announce the sweep BEFORE it runs, not only when it finishes. A rebuild
        # fans out to every provider's /models and can take seconds; logged only on
        # completion, a slow one is indistinguishable from a hang, and the request
        # waiting on it shows nothing between its arrival line and its first
        # candidate. One line here is the difference between "it is working" and an
        # hour of guessing.
        _rebuild_started = time.monotonic()
        logger.info(
            "[server:_rebuild_route_cache] fetching listings from %d provider(s)…",
            len(providers_cfg),
        )

        with ThreadPoolExecutor(max_workers=min(len(providers_cfg), 10)) as executor:
            futures = {}
            for name, cfg in providers_cfg.items():
                if name in RESERVED_PROVIDER_NAMES:
                    logger.error(
                        "[server:_rebuild_route_cache] Provider name %r is reserved; "
                        "skipping it to avoid virtual-model namespace collision. "
                        "Rename it in your config.",
                        name,
                    )
                    continue
                futures[executor.submit(_fetch_provider_models, name, cfg, timeout)] = name
            if not futures and providers_cfg:
                logger.error(
                    "[server:_rebuild_route_cache] All configured provider names are reserved "
                    "(%s); no real providers will be queried.",
                    ", ".join(repr(n) for n in providers_cfg),
                )
            for future in as_completed(futures):
                try:
                    all_models.extend(future.result())
                except Exception as e:
                    provider_name = futures[future]
                    logger.warning(
                        "[server:_rebuild_route_cache] Unexpected error from provider %s: %s",
                        provider_name, e,
                    )

        new_cache: dict[str, tuple[str, str]] = {}
        new_context: dict[str, int] = {}
        new_caps: dict[str, set[str]] = {}
        for m in all_models:
            _maybe_yield_to_hub()
            route = m.pop("_route", None)
            window = _coerce_context_length(m.get("context_length"))
            caps = capabilities_from_listing(m)
            if route:
                # Dual-key on both the canonical "provider__model" id and the advertised
                # "provider/model" form so an inbound id in either form resolves to the
                # exact upstream losslessly (no string-level reverse needed on the hot path).
                new_cache[m["id"]] = route
                new_cache[_display_id(m["id"])] = route
                if window is not None:
                    new_context[f"{route[0]}/{route[1]}".lower()] = window
                if caps:
                    new_caps[f"{route[0]}/{route[1]}".lower()] = caps

        new_inferred = _infer_sibling_context(set(new_cache.values()), new_context)

        with _model_route_cache_lock:
            if only_if_empty and _model_route_cache:
                logger.info(
                    "[server:_rebuild_route_cache] cache populated concurrently "
                    "(%d entries); keeping it, discarding warm result.",
                    len(_model_route_cache),
                )
                return all_models
            old_routes = set(_model_route_cache.values())
            _model_route_cache.clear()
            _model_route_cache.update(new_cache)
            _models_last_built = copy.deepcopy(all_models)
            _models_last_built_config = copy.deepcopy(providers_cfg)
            _models_last_built_at = time.monotonic()
            # Includes the startup warm (old_routes empty): the persisted tier may
            # predate this process, and _flagship_refresh_due floors the cost.
            if set(new_cache.values()) - old_routes:
                global _flagship_new_routes_pending
                _flagship_new_routes_pending = True
            # Swapped inside the same acquisition as the route cache: a reader must
            # never see routes from one rebuild and context from another.
            _model_context_cache.clear()
            _model_context_cache.update(new_context)
            global _model_context_inferred
            _model_context_inferred = new_inferred
            _model_capability_cache.clear()
            _model_capability_cache.update(new_caps)
        # The listing layer is built from the capability snapshot just swapped, so
        # every memoized merge is now stale. Outside the lock: the bump takes a
        # different one and nothing here needs them held together.
        _bump_routing_generation()

        logger.info(
            # Report MODELS, not cache entries. The cache is dual-keyed, so
            # len(new_cache) is twice the model count while len(new_context) is not
            # — printed side by side they read as though at most half the models
            # have a known context window.
            "[server:_rebuild_route_cache] %d model(s) (%d with a known context window, "
            "%d more inferred from other providers) in %.1fs",
            len(set(new_cache.values())), len(new_context), len(new_inferred),
            time.monotonic() - _rebuild_started,
        )
        return all_models


def _infer_sibling_context(
    routes: set[tuple[str, str]],
    known: dict[str, int],
) -> dict[str, int]:
    """Borrow a context window for every route whose provider lists none.

    Several free gateways (tokenrouter, aihubmix, teamorouter, the opencode
    console) publish no ``context_length`` at all, while the same weights are
    listed with a window by other providers in the same deployment. This joins
    them on ``flagship.normalize_model_id`` and takes the LARGEST window among
    the siblings, ignoring values under ``_SUSPECT_CONTEXT_WINDOW`` whenever a
    larger one exists (those are usually an output cap a gateway reported as
    ``context_length``), so a capped gateway cannot drag the answer down.

    Why borrowing is safe for routing even though a free variant may really be
    smaller than its parent: a borrowed window is DEMOTE-ONLY (see
    ``_context_window_droppable``). It can move a candidate behind the ones
    known to fit, but never drops it and never justifies a
    context_length_exceeded 400, so it never removes a model that would have
    worked. A ``model_context`` config entry overrides the borrowed value.
    """
    from collections import Counter

    from .flagship import normalize_model_id

    by_family: dict[str, Counter] = {}
    for qualified, window in _yielding(known.items()):
        _pn, _sep, upstream = qualified.partition("/")
        key = normalize_model_id(upstream)
        if key:
            by_family.setdefault(key, Counter())[window] += 1
    out: dict[str, int] = {}
    if not by_family:
        return out
    for provider_name, upstream in _yielding(routes):
        qualified = f"{provider_name}/{upstream}".lower()
        if qualified in known:
            continue
        counts = by_family.get(normalize_model_id(upstream))
        if not counts:
            continue
        # The largest plausible window: erring high is the safe direction for
        # a demote-only value, and a small outlier is usually an output cap.
        plausible = [w for w in counts if w >= _SUSPECT_CONTEXT_WINDOW]
        out[qualified] = max(plausible) if plausible else max(counts)
    return out


def _get_model_context_inferred() -> dict[str, int]:
    """The current map of borrowed context windows (see ``_infer_sibling_context``)."""
    return _model_context_inferred


def _coerce_context_length(value) -> int | None:
    """Coerce an upstream ``context_length``/``context_window`` to a positive int.

    Returns None for anything unusable: missing, bool (an int subclass, so it has
    to be excluded explicitly), zero or negative, or non-numeric. Callers treat
    None as *unknown*, which is neutral — deliberately, because reading junk as a
    tiny window would demote a perfectly good model.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _get_model_context_snapshot() -> dict[str, int]:
    """Point-in-time copy of the discovered per-model context windows.

    Unlike ``_get_route_cache_snapshot`` this never warms the cache: it is only
    consulted on a path where the route cache has already been read, and an empty
    map simply means "no context metadata", which every consumer treats as
    neutral.
    """
    with _model_route_cache_lock:
        return dict(_model_context_cache)


def _get_model_capability_snapshot() -> dict[str, set[str]]:
    """Point-in-time copy of what each provider says its own models can do."""
    with _model_route_cache_lock:
        return {k: set(v) for k, v in _model_capability_cache.items()}


def _get_route_cache_snapshot() -> dict[str, tuple[str, str]]:
    """
    Return a point-in-time copy of the route cache.

    If the cache is empty (e.g. gunicorn worker that has not yet served a
    /v1/models request), the cache is warmed on-demand before the snapshot
    is taken so that virtual model routing works from the very first request.
    """
    with _model_route_cache_lock:
        if _model_route_cache:
            return dict(_model_route_cache)

    config = load_config()
    providers_cfg = config.get("providers", {})
    timeout = config.get("server", {}).get("request_timeout", 120)
    _rebuild_route_cache(providers_cfg, timeout, only_if_empty=True)

    with _model_route_cache_lock:
        return dict(_model_route_cache)


def _get_distinct_routes() -> list[tuple[str, str]]:
    """Every ``(provider, upstream_id)`` in the route cache, each exactly once.

    The cache is dual-keyed: ``_rebuild_route_cache`` stores every model under
    both the canonical ``provider__model`` id and the advertised
    ``provider/model`` form, so an inbound id in either shape resolves without
    string surgery. That is right for a lookup and wrong for a walk — iterating
    ``.items()`` yields every model twice, which silently doubled every virtual
    candidate pool in the proxy.

    Callers building a pool want routing targets, not cache keys, so they walk
    this instead. First-seen order is preserved, which is canonical-id insertion
    order, so the sequence every downstream ordering pass builds on is exactly
    what it was minus the duplicate.

    Callers walking the whole route set under gevent should iterate it via
    ``_yielding(...)`` so a multi-thousand-route scan stays preemptible.
    """
    return list(dict.fromkeys(_get_route_cache_snapshot().values()))


def _sync_local_provider_models_once() -> None:
    """
    On first call after startup, poll every localhost provider's /models endpoint
    and sync unprefixed model IDs into config['model_reasoning'].

    Local providers participate in the dedicated llmproxy__local and
    llmproxy__<level>/local virtual-endpoint families, not in llmproxy__free.
    Models served from a localhost URL are therefore NOT added to
    config['believed_free'] — believed_free is reserved for provider grace
    tiers ("free" as in dollars), while /local routes on host topology.

    Behaviour:
      - Models with "/" in their ID are skipped (they are externally namespaced
        passthroughs like 'openai/gpt-4o' piped through OpenWebUI), unless the
        prefix is a local runner namespace (Docker Model Runner's 'ai/...').
      - Models no longer returned by a local provider are pruned from
        model_reasoning.
      - As a one-time cleanup, any pre-existing believed_free / free_limits
        entries for a local provider are also pruned (corrects historical
        configs that were polluted before this fix landed).
      - If the config changes it is persisted to disk so the sync survives
        server restart.
      - Runs in a background thread so it never blocks the first /v1/models
        response.
    """
    global _local_sync_done
    with _local_sync_lock:
        if _local_sync_done:
            return
        _local_sync_done = True

    def _run() -> None:
        config = load_config(force_reload=True)
        providers: dict = config.get("providers", {})

        local_providers = {
            name: cfg for name, cfg in providers.items()
            if is_local_provider(cfg)
        }
        if not local_providers:
            return

        # These land in the sidecar's curated section, not config.json. This
        # sync is a machine process, and having it rewrite the file a person
        # hand-edits is what made config.json unusable as a record of intent —
        # it silently re-seeded the very keys a migration had just stripped.
        #
        # Read without the write lock: this is a read, and taking the
        # transaction here would rewrite the file just to look at it.
        _curated = (_load_routing_sidecar() or {}).get("curated") or {}
        existing_kf: list = list(_curated.get("believed_free") or [])
        existing_mr: dict = dict(_curated.get("model_reasoning") or {})
        existing_fl: dict = dict(_curated.get("free_limits") or {})
        # Deltas rather than a wholesale snapshot. The network calls below take
        # seconds, and assigning the whole section afterwards would discard any
        # edit made in between — including an admin correction to a model this
        # sync knows nothing about.
        drop_kf: set[str] = set()
        drop_fl: set[str] = set()
        drop_mr: set[str] = set()
        add_mr: dict[str, str] = {}
        modified = False

        for provider_key, provider_cfg in local_providers.items():
            base_url = provider_base_url(provider_cfg)
            api_key = provider_api_key(provider_cfg)
            local_headers = {"User-Agent": _configured_user_agent()}
            if api_key:
                local_headers["Authorization"] = f"Bearer {api_key}"
            try:
                resp = requests.get(
                    f"{base_url}/models",
                    headers=local_headers,
                    timeout=8,
                )
                resp.raise_for_status()
                live_ids = {m.get("id", "") for m in resp.json().get("data", []) if m.get("id")}
            except Exception as exc:
                logger.warning("[local-sync] Could not reach '%s': %s", provider_key, exc)
                continue

            prefix = f"{provider_key}/"
            # Reasoning entries are added and pruned only for ids the provider
            # serves itself. A "/" id outside a runner namespace (openai/gpt-4o
            # piped through OpenWebUI) is cloud-backed: tagging it "local" would
            # let /local/<level> route a paid cloud model. A person's own entry
            # for such an id is left alone.
            live_native = {f"{prefix}{mid}" for mid in live_ids
                           if is_local_native_model_id(mid)}

            # Prune ALL believed_free entries for this provider — local models
            # never belong here (one-time cleanup for historically polluted configs).
            stale_kf = [e for e in existing_kf if e.startswith(prefix)]
            for e in stale_kf:
                drop_kf.add(e)
                modified = True
                logger.info(
                    "[local-sync] Removed %s from believed_free "
                    "(local provider — routed via llmproxy__local instead).", e,
                )

            # Same for free_limits — local models don't use the capacity-aware
            # free-tier scheduler.
            stale_fl = [k for k in existing_fl if isinstance(k, str) and k.startswith(prefix)]
            for k in stale_fl:
                drop_fl.add(k)
                modified = True
                logger.info("[local-sync] Removed %s from free_limits.", k)

            # Prune only the entries for ids the host no longer lists. An id the
            # host still serves keeps its tier even when it is a cloud-backed
            # passthrough: a person may have put it there on purpose.
            live_qualified = {f"{prefix}{mid}" for mid in live_ids}
            stale_mr = [k for k in existing_mr
                        if k.startswith(prefix) and k not in live_qualified]
            for k in stale_mr:
                drop_mr.add(k)
                modified = True
                logger.info("[local-sync] Pruned stale model_reasoning: %s", k)

            # Add new model_reasoning entries so /local/<level> routing works.
            for qualified in sorted(live_native):
                if qualified not in existing_mr:
                    model_id = qualified[len(prefix):]
                    add_mr[qualified] = _infer_local_reasoning_level(model_id)
                    modified = True
                    logger.info("[local-sync] Added model_reasoning: %s -> %s",
                                qualified, add_mr[qualified])

        if modified:
            # Apply the deltas to whatever the file says NOW, so nothing written
            # while the providers were being polled is lost.
            with _routing_sidecar_txn() as state:
                curated = _curated_facts(state)
                kf = curated.setdefault("believed_free", [])
                curated["believed_free"] = [e for e in kf if e not in drop_kf]
                fl = curated.setdefault("free_limits", {})
                for k in drop_fl:
                    fl.pop(k, None)
                mr = curated.setdefault("model_reasoning", {})
                for k in drop_mr:
                    mr.pop(k, None)
                for k, level in add_mr.items():
                    mr.setdefault(k, level)   # never over-write a later edit

    import threading as _t
    _t.Thread(target=_run, daemon=True, name="local-model-sync").start()


class _LineLoggingStream(io.TextIOBase):
    """Write-only text stream that emits each completed line via a callback.

    Passed to contextlib.redirect_stdout so a subprocess-free script that reports
    progress with print() has each line streamed to the server log in real time,
    rather than buffered and dumped all at once when the script returns. ANSI
    color codes are stripped before logging.
    """

    _ansi = re.compile(r"\x1b\[[0-9;]*m")

    def __init__(self, log_fn: Callable[[str], None]) -> None:
        self._log = log_fn
        self._buf = ""

    def write(self, s: str) -> int:  # noqa: D102
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)
        return len(s)

    def _emit(self, line: str) -> None:
        clean = self._ansi.sub("", line).rstrip()
        if clean:
            self._log(clean)

    def flush(self) -> None:  # noqa: D102
        if self._buf:
            self._emit(self._buf)
            self._buf = ""


def _warm_route_cache_if_empty() -> None:
    """Populate the virtual-model route cache from config, unless already warm.

    Skips the rebuild when the cache is already populated (e.g. a /v1/models
    request beat us to it) so the eager startup warm never clobbers an existing
    cache nor issues a redundant upstream fetch. Mirrors the provider selection in
    list_models() (reserved names skipped). Best-effort: failures are logged,
    never raised.
    """
    with _model_route_cache_lock:
        if _model_route_cache:
            return
    config = load_config()
    providers_cfg = {
        k: v for k, v in config.get("providers", {}).items()
        if k not in RESERVED_PROVIDER_NAMES
    }
    if not providers_cfg:
        return
    timeout = config.get("server", {}).get("request_timeout", 120)
    try:
        _rebuild_route_cache(providers_cfg, timeout, only_if_empty=True)
    except Exception as exc:  # noqa: BLE001 — warming must never crash the worker
        logger.warning("[startup] route-cache warm failed: %s", exc)


def _sync_believed_free_from_sidecar(config_path: str | None) -> bool:
    """Invoke the updater's config-sync entry point, which is now a no-op.

    It once copied providers.json's free-tier sections into config.json. That
    copy is what froze them: it ran once and the data never moved again. The
    runtime now reads providers.json directly as the defaults layer, with
    routing_metadata.json above it and config.json overriding both, so there is
    nothing left to reconcile.

    The call is kept because --sync-config-only and free_tier.sync_on_startup
    are documented and still honoured, and because a future deployment may need
    a real migration here again.

    Returns False always: nothing changed, so the caller must not invalidate the
    models cache. Reporting a change that did not happen logged a cache
    invalidation "after update" on every boot, for an update that never ran.
    """
    import os
    import sys
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from scripts.update_free_models import main as _update_main
    except Exception as exc:  # noqa: BLE001 — updater is optional at runtime
        logger.warning(
            "[startup-sync] updater unavailable in this deployment "
            "(scripts/ not found next to the package): %s", exc,
        )
        return False
    path = config_path
    if not path:
        try:
            from .config import get_config_path
            path = str(get_config_path(None))
        except Exception:  # noqa: BLE001
            path = None
    if not path:
        logger.warning("[startup-sync] no config path resolved; skipping live sync")
        return False
    stream = _LineLoggingStream(lambda line: logger.info("[startup-sync] %s", line))
    # No admin write lock: the call performs no read-modify-write of config.json,
    # so serializing against concurrent admin edits would block them for nothing.
    try:
        with contextlib.redirect_stdout(stream):
            _update_main(["--sync-config-only", "--config", path])
    except SystemExit:
        pass
    except Exception as exc:  # noqa: BLE001 — never let a sync failure crash the worker
        logger.warning("[startup-sync] failed: %s", exc)
        return False
    finally:
        stream.flush()
    return False


def _run_free_models_update(config: dict, config_path: str | None) -> bool:
    """Run scripts/update_free_models and stream its output to the server log.

    Returns True if the updater actually ran (so the caller knows to refresh the
    virtual-model cache afterwards), False if the updater package is unavailable.
    The updater refreshes believed_free / free_limits / pricing in providers.json,
    regenerates config.example.json, and syncs the user config; its changes are
    picked up by the normal mtime-based config reload.

    When free_tier.cost_probe.enabled is true the updater also actively probes
    believed_free models for cost (see scripts/sources/cost_probe.py).
    """
    # The scraper lives in the repo-root `scripts/` package, which sits next to
    # the installed `llmproxy/` package but may not be on sys.path (e.g. under
    # gunicorn). Add the package's parent dir so `import scripts` resolves
    # whenever scripts/ shipped alongside the package.
    import os
    import sys
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from scripts.update_free_models import main as _update_main
    except Exception as exc:  # noqa: BLE001 — updater is optional at runtime
        logger.warning(
            "[startup-update] updater unavailable in this deployment "
            "(scripts/ not found next to the package): %s", exc,
        )
        return False
    argv: list[str] = []
    path = config_path
    if not path:
        try:
            from .config import get_config_path
            path = str(get_config_path(None))
        except Exception:  # noqa: BLE001
            path = None
    if path:
        argv += ["--config", path]
    logger.info("[startup-update] running update_free_models %s", argv or "(sidecar only)")
    # Snapshot the sidecar so we can tell whether the scrape actually changed it
    # (and therefore whether a PR is warranted).
    from . import providers as _providers_mod
    sidecar_path = _providers_mod.DATA_PATH
    before = sidecar_path.read_bytes() if sidecar_path.exists() else b""
    # Stream the updater's print() progress (providers.json / config.example.json
    # writes, believed_free adds/removes, config sync) to the server log line by
    # line so it is visible in docker logs as it happens.
    stream = _LineLoggingStream(lambda line: logger.info("[startup-update] %s", line))
    try:
        with contextlib.redirect_stdout(stream):
            _update_main(argv)
    except SystemExit:
        pass
    except Exception as exc:  # noqa: BLE001 — never let a scrape failure crash the worker
        logger.warning("[startup-update] failed: %s", exc)
    finally:
        stream.flush()
    after = sidecar_path.read_bytes() if sidecar_path.exists() else b""
    providers_text: str | None = None
    example_text: str | None = None
    if after != before:
        # Sidecar persisted normally (writable deployment).
        logger.info("[startup-update] providers.json changed")
        providers_text = after.decode("utf-8")
        example_file = os.path.join(repo_root, "config.example.json")
        if os.path.exists(example_file):
            with open(example_file, encoding="utf-8") as fh:
                example_text = fh.read()
    # There is no else-branch here on purpose. This used to look for a mirrored
    # copy of providers.json beside config.json, written by the updater when the
    # bundled file was read-only. The updater stopped mirroring
    # (scripts.update_free_models._write_sidecar_fallback is a deliberate no-op:
    # a second copy beside config.json would shadow nothing, drift immediately,
    # and invite hand-edits to a machine-written file), so the branch could
    # never fire. On a read-only image the sweep's changes now stay in memory
    # and the comparison below simply reports the file as unchanged.

    if providers_text is not None:
        _maybe_open_providers_pr(config, providers_text, example_text)
    else:
        logger.info("[startup-update] providers.json unchanged")
    logger.info("[startup-update] complete")
    return True


# Background jobs that must run once per deployment, not once per worker.
#
# Each was guarded by an in-process boolean, which only ever deduplicated within
# one process. With several workers all N launched the same full provider
# scrape, all N spent cost-probe quota, and all N opened a GitHub pull request.
#
# The TTL is a ceiling on how long one run may hold the job, not an estimate of
# how long it takes: if the holder dies mid-run the job becomes claimable again
# once it lapses, where a boolean would have stayed set until the process
# restarted.
_JOB_TTLS: dict[str, float] = {
    "free-models-update": 30 * 60,
    "flagship-refresh": 15 * 60,
    "cost-probe": 30 * 60,
    "routing-metadata": 15 * 60,
    "providers-pr": 10 * 60,
    "cost-observed-react": 10 * 60,
    "config-routing-migration": 5 * 60,
    "billing-reconcile": 5 * 60,
    "usage-poll": 30 * 60,
}

_BILLING_RECONCILE_INTERVAL_S = 15 * 60
_last_billing_reconcile: float = 0.0
_billing_reconcile_lock = threading.Lock()


def _maybe_fire_billing_reconcile(config: dict) -> None:
    """Reconcile monthly billing in a lease-guarded background thread when admin keys exist."""
    global _last_billing_reconcile
    providers = config.get("providers") or {}
    if not any(
        isinstance(pcfg, dict) and bool(provider_admin_api_key(pcfg))
        for pcfg in providers.values()
    ):
        return
    now = time.monotonic()
    with _billing_reconcile_lock:
        if _last_billing_reconcile > 0.0 and (now - _last_billing_reconcile) < _BILLING_RECONCILE_INTERVAL_S:
            return
        token = _claim_job("billing-reconcile")
        if token is None:
            return
        _last_billing_reconcile = now

    def _run() -> None:
        try:
            _billing.reconcile_all_providers(load_config(), get_backend())
        except Exception as exc:  # noqa: BLE001 - background poller must never raise
            logger.warning("[billing] background reconcile failed: %s", type(exc).__name__)
        finally:
            _release_job("billing-reconcile", token)

    threading.Thread(target=_run, daemon=True, name="billing-reconcile").start()


def _claim_job(job: str) -> str | None:
    """Claim *job* for this deployment, or None if someone else holds it.

    Same shape as the ``if _x_inflight: return`` it replaces, so the call sites
    barely change -- but the claim is atomic across processes rather than only
    across the threads of one.
    """
    try:
        return get_backend().acquire_lease(job, _JOB_TTLS.get(job, 900))
    except Exception as e:  # noqa: BLE001 — a background job must never fail a request
        print(f"[server:_claim_job] {e}")
        traceback.print_exc()
        return None


def _release_job(job: str, token: str) -> None:
    """Release a claim. Holder-scoped, so an overrun run cannot release a newer one."""
    try:
        get_backend().release_lease(job, token)
    except Exception as e:  # noqa: BLE001
        print(f"[server:_release_job] {e}")
        traceback.print_exc()


def _usage_poll_minutes(value, default: float) -> float:
    """A cadence in minutes as a finite, non-negative float, or *default*.

    A hand-edited config can hold a non-numeric string, NaN, inf or a negative
    number. The poll is scheduled from the worker timer, so a bad value falls
    back rather than raising into the worker or the request path.
    """
    try:
        minutes = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(minutes * 60):
        return default
    return max(minutes, 0.0)


def _usage_poll_cadence(settings: dict) -> tuple[float, float]:
    """The poll interval and jitter in seconds, guarded."""
    interval = (_usage_poll_minutes(settings.get("interval_minutes", 60), 60.0) or 60.0) * 60.0
    jitter = _usage_poll_minutes(settings.get("jitter_minutes", 5), 5.0) * 60.0
    return interval, jitter


def _maybe_fire_usage_poll(config: dict) -> None:
    """Read each configured provider's own usage figure, one deployment at a time.

    The switch is ``usage_poll`` (on by default, an interval of an hour with
    jitter, and a per-provider off). The lease means one worker polls even with
    several running; the per-provider backoff means a 401 is retried daily and a
    429 or 5xx after the provider's own reset window. The claim is made inside
    the spawned thread, so the caller (the worker timer) only spawns and returns.
    """
    cfg = config.get("usage_poll")
    if isinstance(cfg, dict) and cfg.get("enabled") is False:
        return
    settings = cfg if isinstance(cfg, dict) else {}
    interval, jitter = _usage_poll_cadence(settings)

    def _run() -> None:
        token = _claim_job("usage-poll")
        if token is None:
            return
        try:
            _poll_provider_usage(config, interval, jitter, token)
        except Exception as exc:  # noqa: BLE001 -- a poller must never raise
            logger.warning("[usage] provider poll failed: %s", type(exc).__name__)
        finally:
            _release_job("usage-poll", token)

    threading.Thread(target=_run, daemon=True, name="usage-poll").start()


def _poll_provider_usage(config: dict, interval: float, jitter: float,
                         token: str | None = None) -> None:
    """One pass over the configured providers that have a reader."""
    from . import usage_readers

    backend = get_backend()
    now = time.time()
    for name, pcfg in (config.get("providers") or {}).items():
        if not isinstance(pcfg, dict):
            continue
        per = pcfg.get("usage_poll")
        if isinstance(per, dict) and per.get("enabled") is False:
            continue
        reader = None
        try:
            reader = usage_readers.reader_for(config, name)
        except usage_readers.ReaderRefused:
            continue
        if reader is None:
            continue
        state = _usage_reader_state(backend, name)
        due_at = float(state.get("due_at") or 0.0)
        if due_at > now:
            continue
        if token and not backend.renew_lease("usage-poll", token, _JOB_TTLS["usage-poll"]):
            return
        # Jitter is per provider, so a deployment with many does not ask them all
        # in the same second. max(1, ...) keeps a sub-second jitter from a config
        # file from dividing by zero.
        delay = (interval + (hash(name) % max(1, int(jitter)))) if jitter else interval
        out = usage_readers.fetch(config, name, usage_readers._key_for(config, name))
        status = out.get("status")
        _usage_reader_store(backend, name, {
            "status": status,
            "observed_at": out.get("observed_at") or now,
            "rows": out.get("rows") or [],
            "reason": out.get("reason"),
            "permission": out.get("permission"),
            "due_at": now + float(out.get("backoff_s") or delay),
        })


def _usage_reader_state(backend, provider: str) -> dict:
    rows = backend.usage_reader_rows() if hasattr(backend, "usage_reader_rows") else {}
    return rows.get(provider) or {}


def _usage_reader_store(backend, provider: str, state: dict) -> None:
    try:
        backend.record_usage_reader(provider, state)
    except Exception:  # noqa: BLE001 -- a reader's failure must not stop the pass
        logger.warning("[usage] could not store %s's reader state", provider)


def _maybe_fire_interval_probes(config_path: str | None = None) -> None:
    """Check frequency intervals for the free-models refresh, the cost probe,
    and PR creation.

    Fires each as a background daemon thread if its interval has elapsed.
    Gated by _PROBE_INTERVAL_GATE_SEC so state files are not read on every
    single request — the actual cadence is set in config.json.

    Free-models refresh: gated by sync_on_startup OR update_on_startup, and
      throttled by free_tier.update_frequency_days (default 7).
    Cost probe: gated by update_on_startup AND cost_probe.enabled.
    PR creation: checked independently of startup flags.
    """
    global _last_probe_interval_check
    now = time.monotonic()
    with _probe_interval_check_lock:
        if now - _last_probe_interval_check < _PROBE_INTERVAL_GATE_SEC:
            return
        _last_probe_interval_check = now

    try:
        config = load_config()
    except Exception:  # noqa: BLE001
        return
    free_tier = config.get("free_tier", {}) if isinstance(config.get("free_tier"), dict) else {}

    # Full free-models refresh — gated by sync_on_startup OR update_on_startup.
    if free_tier.get("sync_on_startup") or free_tier.get("update_on_startup"):
        _maybe_fire_free_models_update(config, free_tier, config_path)

    # Flagship membership — independent cadence, gated by flagship_tier.enabled.
    _maybe_fire_flagship_refresh(config, flagship_tier_cfg(config), config_path)
    # Routing metadata — its own cadence, so turning the flagship tier off does
    # not also stop llmproxy learning what its models can do.
    _maybe_fire_routing_metadata_refresh(
        config, routing_metadata_cfg(config), config_path)

    # Cost probe — gated by update_on_startup + cost_probe.enabled.
    if free_tier.get("update_on_startup") and free_tier.get("cost_probe", {}).get("enabled"):
        _maybe_fire_cost_probe(config, free_tier, config_path)

    # Provider usage readers run on their own 60 s worker cadence (see
    # __main__._start_usage_timer), not on the request path.

    # PR creation interval — independent of startup flags.
    _maybe_fire_pr_if_due(config, config_path)

    # Monthly billing reconciliation -- skips when no provider configures admin_api_key.
    _maybe_fire_billing_reconcile(config)


# Canonical value lives in config.DEFAULT_FREE_TIER_CONFIG so the runtime
# fallback and the generated config.example.json cannot drift apart.
DEFAULT_UPDATE_FREQUENCY_DAYS = DEFAULT_FREE_TIER_CONFIG["update_frequency_days"]


def _free_update_due(free_tier: dict, config_path: str | None) -> bool:
    """Whether the full free-models refresh is due per update_frequency_days.

    Returns False when the updater is not importable in this deployment, since
    there is then nothing to run. A frequency of 0 or less means "every time",
    matching the other throttles in this module.
    """
    try:
        import os as _os
        import sys
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from llmproxy.config import load_update_state
        from scripts.update_free_models import _probe_due
    except Exception:  # noqa: BLE001 — scripts/ may not be available
        return False
    freq_days = free_tier.get("update_frequency_days", DEFAULT_UPDATE_FREQUENCY_DAYS)
    state = load_update_state(config_path)
    due, _ = _probe_due(state.get("last_update_at"), freq_days)
    return due


def _live_flagship_free_count(config: dict, config_path: str | None) -> int:
    """Distinct models in the flagship tier that are free *right now*.

    Membership is cached at refresh time, but free-ness is re-evaluated on every
    read from live config. A member that becomes cost-observed after the refresh
    therefore drops out of ``flagship__free`` silently, and the tier shrinks
    below the floor it promised until the next cadence tick — up to
    ``refresh_frequency_days``, seven by default.

    Counted in distinct models rather than routing targets, matching the unit
    ``min_flagship_free_models`` is expressed in: the same weights served free
    by two providers are two members but one model.

    Reads the live member set through ``_get_flagship_models``, so pins and
    excludes from the current config are already applied.
    """
    from .flagship import normalize_model_id

    members = _get_flagship_models(config, config_path)
    if not members:
        return 0
    believed = _normalized_believed_free(config)
    observed = _normalized_cost_observed(config)
    scoped = _provider_scoped_ids(config)
    paid_providers = _free_excluded_providers(config)

    keys: set[str] = set()
    for qualified in members:
        provider, _, upstream = qualified.partition("/")
        if not upstream:
            continue
        if _is_model_free_with(provider, upstream, believed, observed, scoped,
                               paid_providers):
            keys.add(normalize_model_id(upstream))
    return len(keys)


# Retry floor for an EMPTY flagship cache (no members or no scored models): one
# hour, expressed in the days unit _probe_due takes. See _flagship_refresh_due.
_FLAGSHIP_EMPTY_RETRY_DAYS: float = 1.0 / 24.0
_flagship_empty_retry_checked: bool = False
# Set by _rebuild_route_cache when a rebuild adds routes the previous one did
# not have (a provider recovered from a failed fetch, a key was fixed, or the
# provider published a new model). The flagship tier is persisted and
# otherwise recomputed only every refresh_frequency_days, so without this a
# model that appears between refreshes is served by /v1/models and
# llmproxy/free but missing from llmproxy/flagship__free until a week passes.
_flagship_new_routes_pending: bool = False
# Floor between recomputes triggered that way (days, as _probe_due takes), so a
# flapping provider cannot cause a benchmark re-fetch on every rebuild.
_FLAGSHIP_NEW_ROUTES_RETRY_DAYS: float = 1.0 / 24.0


def _flagship_score_sources() -> list[str]:
    """The benchmark fields the flagship scorer currently reads, in order."""
    from .flagship import score_sources
    return score_sources()


def _flagship_refresh_due(tier_cfg: dict, config_path: str | None,
                          config: dict | None = None) -> bool:
    """Whether the flagship membership recompute is due.

    Mirrors _free_update_due. A frequency of 0 or less means "every time", and
    a disabled tier is never due.
    """
    if not tier_cfg.get("enabled", True):
        return False
    try:
        import os as _os
        import sys
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.update_free_models import _probe_due
    except Exception:  # noqa: BLE001
        return False
    state = load_flagship_state(config_path)
    if _flagship_new_routes_pending:
        floor_passed, _ = _probe_due(state.get("last_refresh_at"),
                                     _FLAGSHIP_NEW_ROUTES_RETRY_DAYS)
        if floor_passed:
            logger.info("[flagship] new routing targets appeared — recomputing now")
            return True
    # A cache written before scores were persisted carries membership but no
    # ranking, and the router silently falls back to the old ordering until it
    # is rewritten. That is a schema upgrade, not a staleness question, so the
    # cadence must not gate it: every existing deployment already holds a recent
    # last_refresh_at, and would otherwise keep the pre-ranking behaviour for up
    # to refresh_frequency_days after upgrading — a week, by default.
    #
    # Test for the KEY, not a truthy value. A deployment no benchmark source
    # covers legitimately has `model_scores: {}`, and a falsiness check would
    # make it due on every interval tick — a catalog re-fetch every minute,
    # forever. Absence of the key is true only of a genuinely pre-upgrade file,
    # so this fires once and the ordinary cadence resumes.
    if state.get("members") and "model_scores" not in state:
        logger.info(
            "[flagship] cached membership predates benchmark scores — recomputing "
            "so the tier can be ranked"
        )
        return True
    # Same reasoning for a change in which benchmark fields the scorer reads.
    # The motivating case: OpenRouter stopped publishing agentic_index, the
    # refresh scored nothing and kept only pins, and llmproxy/flagship__free
    # emptied. A build that reads more fields must not wait out the cadence
    # behind a cache the old fields produced. Once rewritten, the key matches
    # and the ordinary cadence resumes, so this fires once per scorer change.
    # An empty tier is a correctness problem, not a staleness question: with no
    # scored models nothing can be ranked, and with no members flagship and
    # flagship__free serve nothing of their own. Recompute right away instead
    # of waiting out the cadence. A short retry floor keeps a deployment that
    # genuinely has nothing to score from re-fetching every catalog on every
    # interval tick; the first check in a process ignores it, so a restart
    # always retries immediately.
    global _flagship_empty_retry_checked
    if not state.get("members") or not state.get("model_scores"):
        first_check = not _flagship_empty_retry_checked
        _flagship_empty_retry_checked = True
        floor_passed, _ = _probe_due(state.get("last_refresh_at"),
                               _FLAGSHIP_EMPTY_RETRY_DAYS)
        if first_check or floor_passed:
            logger.info("[flagship] cached tier has no scored models — recomputing now")
            return True
    if state.get("score_sources") != _flagship_score_sources():
        logger.info(
            "[flagship] cached membership was scored from different benchmark "
            "fields — recomputing"
        )
        return True
    due, _ = _probe_due(state.get("last_refresh_at"),
                        tier_cfg.get("refresh_frequency_days", 7))
    if due:
        return True

    # The floor is a promise about the tier, not about the bar walk that built
    # it, so it is re-checked against what the tier holds now. A member that
    # was free at refresh time and is cost-observed now has already left
    # `flagship__free`; waiting out the cadence leaves the pool short for up to
    # a week. Same precedent as the schema check above: an inadequate cache is
    # a correctness question, and the cadence must not gate it.
    min_free = int(tier_cfg.get("min_flagship_free_models") or 0)
    previously = state.get("free_models")
    if min_free <= 0 or not state.get("members") or not isinstance(previously, list):
        return False
    # Only when a recompute could actually help. If the LAST run already came
    # up short, this deployment simply does not have that many free models, and
    # recomputing would re-fetch every catalog on every interval tick forever.
    # Compare against what the previous run achieved, not against the floor
    # alone.
    if len(previously) < min_free:
        _warn_flagship_floor(len(previously), min_free)
        return False
    cfg = config if config is not None else load_config()
    live = _live_flagship_free_count(cfg, config_path)
    if live >= min_free:
        return False
    logger.info(
        "[flagship] only %d of %d free model(s) remain in the tier "
        "(excluded, or no longer free) — recomputing ahead of the cadence",
        live, min_free,
    )
    return True


def _warn_flagship_floor(achieved: int, min_free: int) -> None:
    """Say once that the floor cannot be met, naming the shortfall.

    A tier that under-fills for a reason no recompute can fix should say so
    rather than quietly serving fewer models than its config asks for. Latched,
    because the check runs on every interval tick.
    """
    global _flagship_floor_warned
    if _flagship_floor_warned:
        return
    _flagship_floor_warned = True
    logger.warning(
        "[flagship] min_flagship_free_models is %d but the last refresh found "
        "only %d free model(s) this deployment can reach — serving what there "
        "is. Add a provider, or lower flagship_tier.min_flagship_free_models.",
        min_free, achieved,
    )


def _flagship_specs_for(
    provider_name: str,
    upstream_id: str,
    profile: dict,
    cap_snapshot: dict[str, set[str]],
    ctx_snapshot: dict[str, int],
) -> tuple[int | None, bool | None]:
    """The ``(context_length, supports_tools)`` to gate one routing target on.

    Three sources, most specific first, because a spec belongs to the endpoint a
    request actually hits rather than to the weights in the abstract:

    1. **The provider's own listing for this exact qualified id.** A gateway is
       authoritative about its own routing target. A non-empty capability set
       that omits ``tools`` means False, not unknown: ``_rebuild_route_cache``
       only files a set when it is non-empty, so "no entry" genuinely means the
       provider said nothing and correctly falls through.
    2. **The catalog's entry for this exact id** (``profile["by_id"]``). For a
       gateway whose ids are the catalog's own, this is what the catalog said
       about *this* variant rather than about its siblings.
    3. **The merged profile**, joined on the normalized key. This is the
       documented cross-provider carry-across: a provider that publishes no
       capability data of its own is still gated on the same weights served
       elsewhere. It stays ``None`` on a miss, so a model nothing can verify
       still fails the spec gate.

    The first two exist because the merged view cannot distinguish a billing
    variant from its parent: ``z-ai/glm-5.2:free`` normalizes onto
    ``z-ai/glm-5.2`` and would otherwise inherit tool support it does not have
    and a 1M context window that is really 32k. Deliberately NOT
    ``_lookup_capabilities`` or ``_lookup_model_fact``: both reach the
    normalized form, the first by unioning it and the second by falling back to
    it, which is exactly the inheritance this is here to prevent.
    """
    qualified = f"{provider_name}/{upstream_id}".lower()

    listed_caps = cap_snapshot.get(qualified)
    supports_tools: bool | None = None
    if listed_caps:
        supports_tools = "tools" in listed_caps

    context_length = ctx_snapshot.get(qualified)

    by_id = (profile.get("by_id") or {}).get(upstream_id.lower()) or {}
    if supports_tools is None and "supports_tools" in by_id:
        supports_tools = by_id["supports_tools"]
    if context_length is None:
        context_length = by_id.get("context_length")

    if supports_tools is None:
        supports_tools = profile.get("supports_tools")
    if context_length is None:
        context_length = profile.get("context_length")
    return context_length, supports_tools


def _recompute_flagship_members(config: dict, config_path: str | None) -> dict | None:
    """Recompute flagship membership against everything this deployment sees.

    The candidate pool is the whole route cache — every model of every
    configured provider, paid included — not just believed_free and not just
    one gateway's catalog. Free status is evaluated per candidate, so the same
    weights can be free on one provider and paid on another.

    Capability specs come from the provider's own listing for this exact
    routing target where it publishes one, then from the catalog's entry for
    this exact id, and only then from the benchmark profile joined on the
    normalised model key — see ``_flagship_specs_for``. That last join is
    heuristic, which is why a pin exists to override it, and why the two
    exact-id sources take precedence: a ``:free`` variant must not be admitted
    on the tool support and context window of the paid sibling it normalises
    onto.

    Returns the state written to flagship_models.json, or None if the refresh
    could not run.
    """
    from .flagship import (
        Candidate,
        fetch_profiles,
        profile_for,
        select_flagship,
    )

    tier_cfg = flagship_tier_cfg(config)
    profiles = fetch_profiles(tier_cfg.get("sources"))
    if not profiles:
        logger.warning("[flagship] no benchmark source returned data; keeping previous membership")
        return None

    cap_snapshot = _get_model_capability_snapshot()
    ctx_snapshot = _get_model_context_snapshot()

    candidates: list[Candidate] = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg or not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        profile = profile_for(profiles, upstream_id)
        context_length, supports_tools = _flagship_specs_for(
            provider_name, upstream_id, profile, cap_snapshot, ctx_snapshot,
        )
        candidates.append(Candidate(
            provider=provider_name,
            upstream_id=upstream_id,
            is_free=(not is_local_provider(provider_cfg)
                     and _is_model_free(provider_name, upstream_id, config)),
            context_length=context_length,
            supports_tools=supports_tools,
            scores=dict(profile.get("scores") or {}),
        ))

    selection = select_flagship(candidates, tier_cfg)
    if selection.unverified_pins:
        logger.warning(
            "[flagship] pinned but not found among this deployment's models "
            "(admitted anyway, and unverifiable against the spec gate): %s",
            ", ".join(selection.unverified_pins),
        )
    state = {
        "last_refresh_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "bar": selection.bar,
        "members": selection.members,
        # The score that admitted each member, and the score of every model this
        # deployment can see. `members` alone says who is in the tier but not how
        # strong each one is, and the router needs the latter to walk the pool
        # strongest-first. See _get_flagship_scores.
        "scores": selection.scores,
        "model_scores": selection.model_scores,
        "distinct_models": selection.distinct_models,
        "free_models": selection.free_models,
        "candidates_considered": len(candidates),
        # Which benchmark fields produced these scores. A cache built by a
        # scorer that read different fields is stale whatever its age; see
        # _flagship_refresh_due.
        "score_sources": _flagship_score_sources(),
    }
    save_flagship_state(state, config_path)
    logger.info(
        "[flagship] %d routing target(s) across %d distinct model(s), "
        "%d of them free, from %d candidate(s)",
        len(selection.members), len(selection.distinct_models),
        len(selection.free_models), len(candidates),
    )
    return state


# How many models of a family must carry observed capabilities before the family
# is allowed to lend its unanimous set to a sibling that carries none. Two
# models agreeing is not evidence about a third; measured against the shipped
# providers.json, three is where the families that emerge are ones you would
# recognise (glm -> reasoning, gemma -> vision) rather than accidents.
# Overridable as routing_metadata.min_family_members.
_DEFAULT_MIN_FAMILY_MEMBERS = 3


def _routing_metadata_due(meta_cfg: dict, config_path: str | None) -> bool:
    """Whether the routing-metadata recompute is due. Mirrors the flagship gate."""
    if not meta_cfg.get("enabled", True):
        return False
    try:
        import os as _os
        import sys as _sys
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if repo_root not in _sys.path:
            _sys.path.insert(0, repo_root)
        from scripts.update_free_models import _probe_due
    except Exception:  # noqa: BLE001
        return False
    state = load_routing_metadata(config_path)
    due, _ = _probe_due(state.get("last_refresh_at"),
                        meta_cfg.get("refresh_frequency_days", 7))
    return due


def _family_capability_profiles(
    observed: dict[str, set[str]],
    raw_for_key: dict[str, str],
    min_members: int,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """What every model in a family agrees it can do.

    Returns ``(by_generation, by_bare)`` mapping a family key to the capability
    set UNANIMOUS among its members that carry observed data. Unanimity, not a
    majority: a family spanning coder, omni and vision variants agrees on what
    the weights share and disagrees on the rest, and only the agreement is safe
    to lend to a sibling we know nothing about. Measured against the shipped
    providers.json, this is what makes ``glm`` a reasoning family while ``qwen``
    contributes only ``tools`` across its twenty members.

    Families smaller than *min_members* say nothing, because one or two models
    agreeing is not evidence about a third.
    """
    from .providers import family_key

    gen_members: dict[str, list[set[str]]] = {}
    bare_members: dict[str, list[set[str]]] = {}
    for key, caps in observed.items():
        if not caps:
            continue
        raw = raw_for_key.get(key) or key
        gen = family_key(raw)
        bare = family_key(raw, generation=False)
        if gen:
            gen_members.setdefault(gen, []).append(set(caps))
        if bare:
            bare_members.setdefault(bare, []).append(set(caps))

    def _unanimous(groups: dict[str, list[set[str]]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for fam, sets in groups.items():
            if len(sets) < min_members:
                continue
            shared = set.intersection(*sets)
            if shared:
                out[fam] = shared
        return out

    return _unanimous(gen_members), _unanimous(bare_members)


def _family_capabilities_for(
    model_key: str, raw_id: str,
    by_gen: dict[str, set[str]], by_bare: dict[str, set[str]],
) -> tuple[set[str] | None, str | None]:
    """The capability set a family will lend this model, and which family lent it.

    Three attempts, most specific first:

    1. the model's own GENERATION family, so llama-4's tools never reach llama-2;
    2. its BARE family, for a generation too sparse to speak;
    3. any known family that appears as a SUBSTRING of its normalized key, with
       the LONGEST match winning.

    The third exists because deriving a family from the id only works when the
    vendor sits behind a path separator. A provider that folds it into the name
    — ``zai-glm-5-turbo``, ``claude-haiku-4.5-us-east-1`` — derives ``zaiglm5``
    or ``claudehaiku45useast1``, families of one with nothing to lend, while
    ``glm`` and ``claudehaiku`` sit right there with observed data. Matching on
    the normalized key, which has already had its separators stripped, finds
    them.

    Longest wins because a more specific family must be able to supersede a more
    general one: ``llama32`` has to beat ``llama3``, since llama-3.2's vision
    variants do not share llama-3's capability set. Shortest-wins would actively
    mislead there.

    Families shorter than ``FAMILY_MIN_SUBSTRING_LENGTH`` are excluded from the
    substring pass only. An exact match is trusted at any length.
    """
    from .providers import FAMILY_MIN_SUBSTRING_LENGTH, family_key

    gen = family_key(raw_id)
    if gen and gen in by_gen:
        return by_gen[gen], gen
    bare = family_key(raw_id, generation=False)
    if bare and bare in by_bare:
        return by_bare[bare], bare

    best_fam: str | None = None
    best_caps: set[str] | None = None
    for table in (by_gen, by_bare):
        for fam, caps in table.items():
            if len(fam) < FAMILY_MIN_SUBSTRING_LENGTH or fam not in model_key:
                continue
            if best_fam is None or len(fam) > len(best_fam):
                best_fam, best_caps = fam, caps
    return best_caps, best_fam


def _merge_model_facts(
    previous: dict, learned: dict[str, dict], fact_keys: tuple[str, ...] = ("capabilities", "reasoning"),
) -> tuple[dict[str, dict], dict[str, int]]:
    """Fold this pass's findings into what earlier passes knew.

    Two rules, and the whole point of the function is that neither was honoured
    before: a model this pass could not see KEEPS what it had, so one provider
    being down at refresh time cannot thin the routing data; and a fact may be
    replaced only by one of equal or greater provenance, so an inference can
    never overwrite a reading and nothing can overwrite a hand correction.

    Replacing ``by_model`` wholesale, as this used to, destroyed every
    ``reasoning`` tag on the first run — the refresh writes only capabilities,
    so there was nothing to carry the tiers forward.
    """
    from .providers import fact_rank

    merged: dict[str, dict] = {}
    for key, facts in (previous or {}).items():
        if isinstance(key, str) and isinstance(facts, dict):
            merged[key] = dict(facts)

    counts = {"kept": 0, "written": 0, "refused": 0}
    for key, facts in learned.items():
        entry = merged.setdefault(key, {})
        for fact in fact_keys:
            if fact not in facts:
                continue
            incoming_rank = fact_rank(facts.get(f"{fact}_source"))
            if fact in entry and fact_rank(entry.get(f"{fact}_source")) > incoming_rank:
                counts["refused"] += 1
                continue
            entry[fact] = facts[fact]
            entry[f"{fact}_source"] = facts.get(f"{fact}_source", "observed")
            counts["written"] += 1
    # Models this pass never mentioned, which is what "carried forward" means.
    # Subtracting the two sizes counted nothing of the sort once they overlapped,
    # and read 0 on a pass that carried hundreds — misleading exactly the person
    # reading this log after the next data-loss report.
    counts["kept"] = len(set(merged) - set(learned))
    return merged, counts


def _recompute_routing_metadata(config: dict, config_path: str | None) -> dict | None:
    """Relearn what this deployment's models are and can do.

    Four sources, weakest first, each recorded with its provenance so a later
    pass can tell a reading from a guess:

      inferred  the model's own name, via ``infer_reasoning_level``
      family    unanimous across the models sharing its family
      observed  the OpenRouter catalog, then the provider's own listing

    Capabilities are recorded per NORMALIZED MODEL rather than per routing
    target, so one fact covers every provider serving those weights — the same
    join that turns one benchmark score into a correctly ranked flagship tier.
    They are UNIONED across providers, never assigned: a gateway that omits a
    tag is silent, not authoritative, so a terse listing must not erase a richer
    one. Free status and rate limits stay per provider, because that is what
    they actually describe.

    Every derivation reads the RAW upstream id. ``normalize_model_id`` strips
    separators, so a regex run against its output reads digits that were never a
    parameter count: ``llama-3.1-8b`` becomes ``llama318b`` and infers "deep".

    Returns the state written, or None when nothing could be learned.
    """
    from .flagship import fetch_openrouter_profiles, normalize_model_id
    from .providers import infer_reasoning_level

    meta_cfg = routing_metadata_cfg(config)
    min_members = meta_cfg.get("min_family_members", _DEFAULT_MIN_FAMILY_MEMBERS)
    infer_tiers = meta_cfg.get("infer_reasoning", True)
    infer_family = meta_cfg.get("infer_family_capabilities", True)

    observed: dict[str, set[str]] = {}
    raw_for_key: dict[str, str] = {}

    # Keys this deployment actually serves. The catalog covers thousands of
    # models most deployments never touch: its capabilities are still wanted,
    # both as a base for the models we DO serve and as family evidence, but
    # writing a fact for every catalog entry would bloat the sidecar with
    # models that have no route and make "N models known" mean something other
    # than it reads as.
    local_keys: set[str] = set()

    def _observe(raw_id: str, caps: set[str]) -> None:
        key = normalize_model_id(raw_id)
        if not key:
            return
        local_keys.add(key)
        # A provider's own spelling wins over the catalog's for the same key,
        # so inference runs on the id this deployment actually calls.
        raw_for_key[key] = raw_id
        if caps:
            observed.setdefault(key, set()).update(caps)

    # Base layer: the catalog. Reuses the fetch the flagship refresh already
    # makes. Until now this read a `capabilities` key that fetch_openrouter_
    # profiles never set, so the whole layer was dead and models whose gateway
    # publishes a bare OpenAI object could never earn a tag.
    try:
        for key, profile in (fetch_openrouter_profiles() or {}).items():
            caps = set(profile.get("capabilities") or ())
            raw_for_key.setdefault(key, profile.get("model_id") or key)
            if caps:
                observed.setdefault(key, set()).update(caps)
        # Deliberately no local_keys update: the catalog says what a model can
        # do, not that this deployment has a route to it.
    except Exception as exc:  # noqa: BLE001 — a dead catalog degrades, never fails
        logger.warning("[routing-metadata] catalog fetch failed: %s", exc)

    # Overlay: each provider's own listing. Unioned with the catalog rather than
    # replacing it, and unioned across providers serving the same weights.
    for qualified, caps in _get_model_capability_snapshot().items():
        upstream = qualified.split("/", 1)[1] if "/" in qualified else qualified
        _observe(upstream, set(caps or ()))

    # Every distinct route, not just the ones carrying capabilities — a model
    # with no capability data is exactly the one that needs a tier inferred.
    routes: list[tuple[str, str]] = []
    try:
        for provider_name, upstream_id in _yielding(_get_distinct_routes()):
            routes.append((provider_name, upstream_id))
            _observe(upstream_id, set())
    except Exception as exc:  # noqa: BLE001
        logger.warning("[routing-metadata] route enumeration failed: %s", exc)

    learned: dict[str, dict] = {}
    for key, caps in observed.items():
        if key in local_keys:
            learned[key] = {"capabilities": sorted(caps),
                            "capabilities_source": "observed"}

    # Family layer: lend a family's unanimous capabilities to a member that has
    # none of its own. Never to one that does — a reading always beats a guess.
    n_family = 0
    if infer_family:
        # Families are computed over EVERY observation, catalog included, so a
        # deployment serving three members of a family still benefits from what
        # the catalog knows about the other twenty.
        by_gen, by_bare = _family_capability_profiles(observed, raw_for_key, min_members)
        for key in local_keys:
            raw_id = raw_for_key.get(key) or key
            if observed.get(key):
                continue
            shared, _fam = _family_capabilities_for(key, raw_id, by_gen, by_bare)
            if shared:
                learned.setdefault(key, {}).update(
                    {"capabilities": sorted(shared), "capabilities_source": "family"})
                n_family += 1

    # Tier layer: inferred from the raw id. Weakest grade, so a curated or
    # migrated tier already in the sidecar survives untouched.
    n_tier = 0
    if infer_tiers:
        for key in local_keys:
            raw_id = raw_for_key.get(key) or key
            tier = infer_reasoning_level(raw_id)
            if tier:
                learned.setdefault(key, {}).update(
                    {"reasoning": tier, "reasoning_source": "inferred"})
                n_tier += 1

    if not learned:
        logger.warning(
            "[routing-metadata] learned nothing this pass; keeping the previous state"
        )
        return None

    # Everything above is network work, done before the lock is taken so a slow
    # catalog fetch cannot hold it against a cost observation.
    with _routing_sidecar_txn(config_path) as state:
        merged, counts = _merge_model_facts(state.get("by_model") or {}, learned)
        state["last_refresh_at"] = datetime.datetime.now(datetime.UTC).isoformat()
        state["by_model"] = merged
        state["models_considered"] = len(routes)
        # by_provider and curated are left exactly as found: this pass relearns
        # nothing about free status, quota, or anything a person set by hand.
    logger.info(
        "[routing-metadata] %d model(s) served, %d in the sidecar: %d observed, "
        "%d by family, %d tiers inferred; %d fact(s) written, %d refused to a "
        "stronger source, %d carried forward, from %d route(s)",
        len(local_keys), len(merged), len(set(observed) & local_keys),
        n_family, n_tier, counts["written"], counts["refused"], counts["kept"],
        len(routes),
    )
    return state



def _maybe_fire_routing_metadata_refresh(
    config: dict, meta_cfg: dict, config_path: str | None
) -> None:
    """Relearn routing metadata in the background when its cadence is due."""
    if not _routing_metadata_due(meta_cfg, config_path):
        return
    token = _claim_job("routing-metadata")
    if token is None:
        return

    def _run() -> None:
        try:
            logger.info("[routing-metadata] refresh interval due — relearning")
            _recompute_routing_metadata(load_config(), config_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[routing-metadata] refresh failed: %s", exc)
        finally:
            _release_job("routing-metadata", token)

    threading.Thread(target=_run, daemon=True, name="routing-metadata-refresh").start()


def _maybe_fire_flagship_refresh(
    config: dict, tier_cfg: dict, config_path: str | None
) -> None:
    """Recompute flagship membership in the background when its cadence is due.

    Modelled on _maybe_fire_free_models_update: the tier has to maintain itself
    without anyone running anything, since the whole point is that models enter
    as they ship and leave as the field moves past them.
    """
    if not _flagship_refresh_due(tier_cfg, config_path, config):
        return

    token = _claim_job("flagship-refresh")
    if token is None:
        return
    global _flagship_new_routes_pending
    _flagship_new_routes_pending = False

    def _run() -> None:
        try:
            logger.info("[flagship] refresh interval due — recomputing membership")
            if _recompute_flagship_members(load_config(), config_path):
                with _models_list_cache_lock:
                    global _models_list_cache
                    _models_list_cache = None
                    get_backend().bump_cache_epoch()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[flagship] refresh failed: %s", exc)
        finally:
            _release_job("flagship-refresh", token)

    threading.Thread(target=_run, daemon=True, name="flagship-refresh").start()


def _maybe_fire_free_models_update(
    config: dict, free_tier: dict, config_path: str | None
) -> None:
    """Run the full free-models refresh in the background when its cadence is due.

    This is the scheduled sweep: it re-scrapes every default source, so new free
    models (including unsuffixed cloaked ones, which are detected by $0 pricing
    rather than by a ":free" suffix) are picked up, repriced models lose the free
    tag, and models withdrawn upstream are dropped. The cadence is
    free_tier.update_frequency_days, default 7. Sources run as part of the sweep
    and so cannot run more often than it does; the cost probe throttles itself
    further via free_tier.cost_probe.frequency_days, because it spends real
    quota, while the endpoint probe simply runs every sweep.
    """
    if not _free_update_due(free_tier, config_path):
        return

    token = _claim_job("free-models-update")
    if token is None:
        return

    def _run() -> None:
        try:
            logger.info("[free-update] refresh interval due — running free-models update")
            _run_free_models_update(load_config(), config_path)
            with _models_list_cache_lock:
                global _models_list_cache
                _models_list_cache = None
                get_backend().bump_cache_epoch()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[free-update] failed: %s", exc)
        finally:
            _release_job("free-models-update", token)

    threading.Thread(target=_run, daemon=True, name="free-models-update-interval").start()


def _maybe_fire_cost_probe(
    config: dict, free_tier: dict, config_path: str | None
) -> None:
    cost_probe_cfg = free_tier.get("cost_probe", {})
    freq_days = cost_probe_cfg.get("frequency_days", 0)
    try:
        import os as _os
        import sys
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from llmproxy.config import load_cost_probe_state
        from scripts.update_free_models import _probe_due
    except Exception:  # noqa: BLE001
        return
    state = load_cost_probe_state(config_path)
    due, _ = _probe_due(state.get("last_probe_at"), freq_days)
    if not due:
        return

    token = _claim_job("cost-probe")
    if token is None:
        return

    def _run() -> None:
        try:
            logger.info("[cost-probe] interval due — running cost probe")
            _run_free_models_update(load_config(), config_path)
            with _models_list_cache_lock:
                global _models_list_cache
                _models_list_cache = None
                get_backend().bump_cache_epoch()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[cost-probe] failed: %s", exc)
        finally:
            _release_job("cost-probe", token)

    threading.Thread(target=_run, daemon=True, name="cost-probe-interval").start()


def _maybe_fire_pr_if_due(config: dict, config_path: str | None) -> None:
    """Open a providers PR if providers_pr.frequency_days has elapsed since last PR."""
    pr_cfg = config.get("providers_pr", {})
    if pr_cfg.get("enabled") is not True:
        return
    freq_days = pr_cfg.get("frequency_days", 0)
    if not freq_days or freq_days <= 0:
        return  # no throttle configured — PR is opened immediately after updates
    try:
        import os as _os
        import sys
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from llmproxy.config import load_pr_state
        from llmproxy.providers import DATA_PATH as _DATA_PATH
        from scripts.update_free_models import _probe_due
    except Exception:  # noqa: BLE001
        return
    pr_state = load_pr_state(config_path)
    due, days_since = _probe_due(pr_state.get("last_pr_at"), freq_days)
    if not due:
        return
    # Read current sidecar to pass to _maybe_open_providers_pr.
    try:
        providers_text = _DATA_PATH.read_text(encoding="utf-8") if _DATA_PATH.exists() else None
    except Exception:  # noqa: BLE001
        providers_text = None
    if providers_text is None:
        return
    logger.info("[providers-pr] frequency_days interval elapsed — checking for PR")

    token = _claim_job("providers-pr")
    if token is None:
        return

    def _run() -> None:
        try:
            _maybe_open_providers_pr(config, providers_text)
        except Exception as exc:  # noqa: BLE001 — background best-effort
            logger.warning("[providers-pr] failed: %s", exc)
        finally:
            _release_job("providers-pr", token)

    # On a background thread, like the three refreshes that share this interval
    # check. _maybe_fire_interval_probes is called from before_request, and
    # opening a PR is six to eight sequential GitHub round-trips at a 20-second
    # read timeout each; run inline it holds a gthread worker thread for the
    # duration and can outlast gunicorn's own request timeout.
    threading.Thread(target=_run, daemon=True, name="providers-pr").start()


# At most one providers PR round-trip at a time, by lease, matching the three
# interval refreshes above. N workers each opening a pull request was the most
# visible thing a per-process flag failed to prevent.

_config_migration_done: bool = False
_config_migration_lock = threading.Lock()


# One lock for every read-modify-write of routing_metadata.json. Before this
# the refresh took none at all and _persist_cost_observed took a different one,
# so the two could interleave and lose an update; and neither took a FILE lock,
# so under gunicorn nothing serialised the workers against each other.
_routing_sidecar_write_lock = threading.Lock()


class RoutingSidecarWriteError(RuntimeError):
    """The sidecar could not be persisted during a ``require_persist`` txn.

    Most writes to the sidecar are best-effort: a cost observation that cannot
    be saved is worth a warning, not a failed request. A caller that is about to
    DESTROY the only other copy of the data it just wrote, though, must know
    whether the write landed, and that is what ``require_persist`` is for.
    """


@contextlib.contextmanager
def _routing_sidecar_txn(config_path: str | None = None, require_persist: bool = False):
    """Exclusive read-modify-write of the sidecar, yielding the state to mutate.

    Saves and invalidates the read cache on a clean exit; an exception leaves
    the file untouched. Callers must do their NETWORK work before entering, so a
    slow catalog fetch cannot hold the lock against a cost observation.

    Mirrors ``admin._locked``: a thread lock for this process and an advisory
    file lock for the others, degrading to the thread lock alone where fcntl is
    unavailable rather than blocking every write.

    ``require_persist`` raises RoutingSidecarWriteError when the save did not
    reach disk. It is off by default because the save is best-effort for almost
    every caller; turn it on when the next step is irreversible.
    """
    with _routing_sidecar_write_lock:
        handle = None
        try:
            if fcntl is not None:
                lock_path = str(get_routing_metadata_path(config_path)) + ".lock"
                try:
                    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
                    handle = open(lock_path, "w")
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                except OSError as e:  # noqa: BLE001 — degrade, never block writes
                    print(f"[server:_routing_sidecar_txn] {e}")
                    traceback.print_exc()
                    if handle is not None:
                        handle.close()
                        handle = None
            state = load_routing_metadata(config_path)
            yield state
            persisted = save_routing_metadata(state, config_path)
            _reset_routing_sidecar_cache()
            if require_persist and not persisted:
                raise RoutingSidecarWriteError(
                    f"could not persist {get_routing_metadata_path(config_path)}"
                )
        finally:
            if handle is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()


def _curated_facts(state: dict) -> dict:
    """The sidecar's hand-set section, created if absent."""
    curated = state.setdefault("curated", {})
    if not isinstance(curated, dict):
        curated = state["curated"] = {}
    return curated


def _migrate_config_routing_keys(config_path: str | None = None) -> dict | None:
    """Move the five routing keys out of config.json into the sidecar.

    config.json stopped being a routing layer because it could not be a stable
    record of intent: it is the file a person hand edits, and machine processes
    were writing it too — the local-model sync tags every model a local provider
    serves and saves the file back. Anything already there is intent, though, so
    it is carried over rather than dropped, landing in the sidecar's `curated`
    section at the same precedence it had.

    The shape is preserved exactly, so the migrated data resolves through the
    same lookup it always did and moving it cannot change a routing decision.

    Existing curated entries WIN over the incoming config, so running this again
    after someone has edited a fact in the admin UI cannot resurrect the older
    config.json value over their correction.

    Backs up config.json first. Returns a report of what moved, or None when
    there was nothing to move.
    """
    config = load_config(config_path, force_reload=True)
    present = {k: config.get(k) for k in _ROUTING_CONFIG_KEYS if config.get(k)}
    if not present:
        return None

    try:
        cfg_file = get_config_path(config_path)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = cfg_file.with_name(f"{cfg_file.name}.backup-{stamp}")
        shutil.copy2(cfg_file, backup)
    except Exception as e:  # noqa: BLE001 — never migrate without a way back
        print(f"[server:_migrate_config_routing_keys] {e}")
        traceback.print_exc()
        logger.warning("[config-migration] could not back up %s — not migrating", config_path)
        return None

    report: dict[str, int] = {}
    # require_persist, because the next step deletes these keys from config.json.
    # If the sidecar write does not reach disk, the drain below would destroy the
    # only remaining copy of the operator's hand-set routing facts.
    try:
        with _routing_sidecar_txn(config_path, require_persist=True) as state:
            curated = _curated_facts(state)
            for key, value in present.items():
                if key in _ROUTING_LIST_KEYS and isinstance(value, list):
                    existing = curated.get(key)
                    existing = list(existing) if isinstance(existing, list) else []
                    seen = dict.fromkeys(e.lower() for e in existing if isinstance(e, str))
                    added = 0
                    for entry in value:
                        if isinstance(entry, str) and entry.lower() not in seen:
                            seen[entry.lower()] = None
                            added += 1
                    curated[key] = list(seen)
                    report[key] = added
                elif key in _ROUTING_DICT_KEYS and isinstance(value, dict):
                    existing = curated.get(key)
                    target = dict(existing) if isinstance(existing, dict) else {}
                    added = 0
                    for k, v in value.items():
                        if isinstance(k, str) and k.lower() not in target:
                            target[k.lower()] = v      # an existing curated fact wins
                            added += 1
                    curated[key] = target
                    report[key] = added
    except RoutingSidecarWriteError as e:
        print(f"[server:_migrate_config_routing_keys] {e}")
        traceback.print_exc()
        logger.warning(
            "[config-migration] could not persist the curated section to %s; "
            "leaving the five routing keys in config.json rather than draining "
            "them into a file that did not save. They are still read as the "
            "curated layer, so routing is unaffected; the migration will retry "
            "once the state directory is writable.",
            get_routing_metadata_path(config_path),
        )
        return None

    # Drain config.json only now that the sidecar is known to hold the data.
    # Mutate a copy: load_config returns its module-level cache object itself,
    # so popping keys off `config` would strip the snapshot every other reader in
    # this process sees, whether or not the save below succeeds.
    drained = dict(config)
    for key in present:
        drained.pop(key, None)
    if not save_config(drained, config_path):
        logger.warning(
            "[config-migration] wrote the curated section but could not rewrite "
            "%s; the five routing keys remain in config.json and will be "
            "migrated again on the next start. Nothing was lost.",
            get_config_path(config_path),
        )
        return report

    logger.info(
        "[config-migration] moved %s from config.json into the sidecar's curated "
        "section (backup: %s)",
        ", ".join(f"{k}={n}" for k, n in sorted(report.items()) if n) or "nothing new",
        backup.name,
    )
    return report


def _apply_usage_timezone(config: dict) -> None:
    """Pin which midnight the daily usage windows roll at.

    ``server.usage_timezone`` takes an IANA name; unset means the process's
    local zone, which is what this has always used. It exists because two
    components resolving "today" independently can straddle a boundary and split
    a day's counter in half, which reads as a quota reset that never happened —
    and because a container's local zone is usually UTC while the provider's
    quota resets somewhere else.

    A bad name is logged and ignored rather than raised: a typo in an optional
    field must not stop the proxy from routing.
    """
    raw = (config.get("server") or {}).get("usage_timezone")
    if not raw:
        return
    try:
        from zoneinfo import ZoneInfo

        from .usage import set_default_timezone
        set_default_timezone(ZoneInfo(str(raw)))
        logger.info("[usage] daily windows roll at midnight in %s", raw)
    except Exception as exc:  # noqa: BLE001 — never fail startup over a tz name
        logger.warning(
            "server.usage_timezone=%r is not a usable IANA zone (%s); "
            "falling back to this process's local time.", raw, exc,
        )


def _run_startup_tasks_once(config_path: str | None = None) -> None:
    """Run the one-time per-worker startup tasks in a background daemon thread.

    The thread never blocks request handling and is guarded so it fires at most
    once per worker process. It:

      1. Warms the virtual-model route cache immediately, so GET /v1/models (and
         virtual-model routing) work from the very first request rather than only
         after a client has happened to hit /v1/models.
      2. Unless config['sync_believed_free_on_startup'] is false, reconciles the
         live config.json's free-tier sections from the bundled providers.json
         sidecar (no network, safe on a read-only sidecar).
      3. When config['update_believed_free_on_startup'] is true, additionally runs
         the full free-models updater (streaming its progress to the log), as
         long as free_tier.update_frequency_days has elapsed since the last run.
      4. Invalidates the cached /v1/models list after either step changes the
         config, so the synthetic 'free' virtual models are rebuilt from the
         updated believed_free data instead of the pre-update snapshot. (The route
         cache maps proxy id -> upstream model and does not depend on
         believed_free, so it does not need rebuilding here.)
    """
    global _startup_update_done
    with _startup_update_lock:
        if _startup_update_done:
            return
        _startup_update_done = True

    # Synchronous, and before the background work: until this has run, a
    # config.json written against the old layering is the only record of the
    # user's hand-set facts, and nothing reads it any more.
    global _config_migration_done
    with _config_migration_lock:
        run_migration = not _config_migration_done
        _config_migration_done = True
    if run_migration:
        # Once per worker is not enough: the migration copies config.json to a
        # timestamped backup BEFORE taking the file lock that guards the write,
        # so N workers booting together produce N backups and race to rename
        # them within the same second. The lease makes it once per deployment.
        # A worker that does not get it simply skips: the holder is doing the
        # work, and the sidecar transaction inside protects the write itself.
        token = _claim_job("config-routing-migration")
        if token is not None:
            try:
                _migrate_config_routing_keys(config_path)
            except Exception as e:  # noqa: BLE001 — never fail startup over it
                print(f"[server:_run_startup_tasks_once] {e}")
                traceback.print_exc()
            finally:
                _release_job("config-routing-migration", token)

    def _run() -> None:
        # 1. Warm immediately so virtual models exist before the first request.
        logger.info("[startup] warming virtual-model route cache…")
        _warm_route_cache_if_empty()

        config = load_config()
        _apply_usage_timezone(config)

        # 1b. Say plainly, once, when there is nothing to route to. Without this
        #     the only signal is a "_warning" on /v1/models, which a client that
        #     only calls /v1/chat/completions never sees — so a server reading an
        #     empty or wrong config looks healthy in the log while every request
        #     503s. force_reload confirms on-disk truth before accusing the
        #     config, matching the check in list_models.
        if not _enabled_providers(config):
            recheck = load_config(force_reload=True)
            if not _enabled_providers(recheck):
                try:
                    from .config import get_config_path
                    where = str(get_config_path(config_path))
                except Exception:  # noqa: BLE001 — never fail startup over it
                    where = "unknown"
                logger.warning(
                    "[startup] NO PROVIDERS CONFIGURED — every virtual model "
                    "pool is empty and every request will 503. Config read from "
                    "%s. Check that this is the file you edited (in Docker, that "
                    "the bind mount still resolves), then run 'llmproxy --setup'.",
                    where,
                )

        # 2. Lightweight live-config sync from the bundled sidecar (no network,
        #    safe on a read-only sidecar). The reconcile it once performed is now
        #    a no-op — providers.json is read directly as the defaults layer — so
        #    this always reports False and never invalidates the models cache.
        #    The step is kept because the flag is documented and still honoured.
        synced = False
        if config.get("free_tier", {}).get("sync_on_startup", True) is not False:
            synced = _sync_believed_free_from_sidecar(config_path)

        # 3. Optionally run the full network updater (refreshes + persists the
        #    sidecar, then syncs the live config from the freshly-scraped data).
        #    Throttled by update_frequency_days so a restart-heavy deployment
        #    re-scrapes on its configured cadence rather than on every boot.
        ran = False
        startup_free_tier = config.get("free_tier", {})
        if startup_free_tier.get("update_on_startup") is True:
            if _free_update_due(startup_free_tier, config_path):
                ran = _run_free_models_update(config, config_path)
            else:
                logger.info(
                    "[startup] free-models update not due yet "
                    "(free_tier.update_frequency_days); skipping"
                )

        # 4. Drop the cached /v1/models list so the synthetic 'free' set is rebuilt
        #    from the updated believed_free on the next request.
        if synced or ran:
            global _models_list_cache
            with _models_list_cache_lock:
                _models_list_cache = None
                get_backend().bump_cache_epoch()
            logger.info("[startup] virtual-model list cache invalidated after update")

        # 5. Pre-build the full /v1/models response so the first external request is
        #    a cache HIT rather than a MISS that re-fetches every provider. Reloads
        #    config so it reflects any believed_free changes from steps 2–3. Runs
        #    per-worker; best-effort, never blocks or crashes the worker.
        try:
            warm_cfg = load_config()
            warm_providers = _enabled_providers(warm_cfg)
            if warm_providers:
                server_cfg = warm_cfg.get("server", {})
                models_ttl = server_cfg.get("models_cache_ttl", _DEFAULT_MODELS_CACHE_TTL)
                if models_ttl > 0:
                    logger.info("[startup] pre-building /v1/models response cache…")
                    _build_models_list(
                        warm_providers,
                        warm_cfg,
                        server_cfg.get("request_timeout", 120),
                        models_ttl,
                        only_if_empty=True,
                    )
        except Exception as exc:  # noqa: BLE001 — warming must never crash the worker
            logger.warning("[startup] /v1/models cache warm failed: %s", exc)

        # 6. Check frequency intervals for the free-models refresh, the
        #    flagship recompute, cost probe, and PR creation. Fires background
        #    threads for any that are due. The flagship pass runs here rather
        #    than earlier because it reads the route cache, which steps 1 and 5
        #    have just warmed — a fresh deployment would otherwise compute
        #    membership from an empty candidate pool.
        _maybe_fire_interval_probes(config_path)

    threading.Thread(target=_run, daemon=True, name="startup-tasks").start()


def _promote_sidecar_to_providers(
    providers_text: str, config_path: str | None = None
) -> tuple[str, dict]:
    """Fold what this deployment learned into the providers.json about to be PR'd.

    The sidecar is per deployment and never committed; providers.json is the
    shipped default every deployment inherits. Promotion is how one deployment's
    observations become everyone's starting point, which is the whole reason the
    PR flow exists.

    Facts are carried WITH their provenance so a reviewer can tell a reading
    from a guess. That matters more here than anywhere else: a wrong capability
    tag in providers.json makes every deployment route a request to a model that
    cannot serve it, where a wrong one in a local sidecar costs one deployment a
    retry.

    Only providers already present in providers.json are touched. A provider
    someone added locally is theirs, not a default for everyone, and inventing a
    catalog entry for it from one deployment's config would be a bigger claim
    than the data supports.

    Returns ``(text, report)``; the text is unchanged when nothing was promoted.
    """
    from .flagship import normalize_model_id
    from .providers import DEFAULT_FACT_SOURCE

    report: dict = {"providers": {}, "skipped_providers": [], "total": 0}
    try:
        data = json.loads(providers_text)
    except Exception as e:  # noqa: BLE001 — never break the PR over a parse
        print(f"[server:_promote_sidecar_to_providers] {e}")
        traceback.print_exc()
        return providers_text, report
    known = data.get("providers")
    if not isinstance(known, dict):
        return providers_text, report

    state = _load_routing_sidecar(config_path)
    by_model = state.get("by_model") or {}
    curated = state.get("curated") or {}
    by_provider = state.get("by_provider") or {}

    # Curated facts are keyed however the user keyed them; index them by the
    # same three forms the router resolves so they can be matched to a route.
    curated_caps = {k.lower(): v for k, v in (curated.get("model_capabilities") or {}).items()
                    if isinstance(k, str)}
    curated_tier = {k.lower(): v for k, v in (curated.get("model_reasoning") or {}).items()
                    if isinstance(k, str)}

    def _curated_for(list_key: str, provider_name: str) -> list[str]:
        """Curated list entries that name *provider_name* explicitly.

        The dict keys above are matched by LOOKUP, qualified form first, so a
        curated capability finds its route whichever way it was written. A list
        has to go the other way -- the entries are the input -- and prefixing a
        curated entry that is already qualified is exactly the mistake that once
        produced "google/google/..." for 603 entries.

        So only an entry already qualified with this provider is promoted. A
        BARE curated entry deliberately means "this model wherever I have it"
        (see the free-tier provenance rules), which is a statement about one
        deployment rather than about one provider, and filing it under a single
        provider block in the shipped catalog would be a larger claim than the
        data supports. Those stay local.
        """
        prefix = f"{provider_name.lower()}/"
        return [e.lower() for e in (curated.get(list_key) or [])
                if isinstance(e, str) and e.lower().startswith(prefix)]

    def _bump(provider: str, grade: str) -> None:
        report["providers"].setdefault(provider, {})
        report["providers"][provider][grade] = \
            report["providers"][provider].get(grade, 0) + 1
        report["total"] += 1

    changed = False
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        if provider_name not in known:
            if provider_name not in report["skipped_providers"]:
                report["skipped_providers"].append(provider_name)
            continue
        entry = known[provider_name]
        if not isinstance(entry, dict):
            continue
        qualified = f"{provider_name}/{upstream_id}".lower()
        key = normalize_model_id(upstream_id)
        facts = by_model.get(key) if isinstance(by_model.get(key), dict) else {}

        caps = curated_caps.get(qualified) or curated_caps.get(upstream_id.lower())
        grade = "curated"
        if caps is None:
            caps = facts.get("capabilities")
            grade = facts.get("capabilities_source") or DEFAULT_FACT_SOURCE
        if isinstance(caps, list) and caps:
            target = entry.setdefault("model_capabilities", {})
            if target.get(qualified) != sorted(caps):
                target[qualified] = sorted(caps)
                changed = True
                _bump(provider_name, grade)

        tier = curated_tier.get(qualified) or curated_tier.get(upstream_id.lower())
        tgrade = "curated"
        if tier is None:
            tier = facts.get("reasoning")
            tgrade = facts.get("reasoning_source") or DEFAULT_FACT_SOURCE
        if isinstance(tier, str) and tier:
            target = entry.setdefault("model_reasoning", {})
            if target.get(qualified) != tier:
                target[qualified] = tier
                changed = True
                _bump(provider_name, tgrade)

    # Free status and quota belong to the provider, so they promote directly.
    # Every provider the sidecar has anything to say about. Walking
    # by_provider alone would miss one whose facts are ALL hand-set -- which is
    # the common shape for a cost observation someone typed into config.json
    # after being billed, rather than one the runtime flagger caught.
    _curated_providers = {
        e.split("/", 1)[0].lower()
        for list_key in ("believed_free", "cost_observed_free_tier")
        for e in (curated.get(list_key) or [])
        if isinstance(e, str) and "/" in e
    }
    for provider_name in sorted(set(by_provider) | _curated_providers):
        if provider_name not in known:
            if provider_name not in report["skipped_providers"]:
                report["skipped_providers"].append(provider_name)
            continue
        info = by_provider.get(provider_name)
        if not isinstance(info, dict):
            info = {}
        entry = known[provider_name]
        if not isinstance(entry, dict):
            continue
        # Both list keys promote the same way, and they are a PAIR: one adds a
        # model to the free pool, the other takes it back out. Promoting only
        # the first would ship the claim without the correction.
        #
        # The sidecar stores these BARE and providers.json stores them
        # QUALIFIED, so they are prefixed exactly once on the way across.
        # Prefixing unconditionally on both sides is what once produced
        # "google/google/..." for 603 entries; see the note above
        # _defaults_layer.
        for list_key in ("believed_free", "cost_observed_free_tier"):
            # by_provider is BARE and carries no *_source field: these are
            # measurements this deployment made, graded "observed". Curated
            # entries are already qualified and graded "curated".
            learned = [f"{provider_name}/{m}".lower()
                       for m in info.get(list_key) or [] if isinstance(m, str)]
            hand_set = _curated_for(list_key, provider_name)
            if not learned and not hand_set:
                continue
            existing = entry.setdefault(list_key, [])
            promoted = learned + hand_set
            added = [m for m in promoted if m not in existing]
            if added:
                entry[list_key] = sorted(set(existing) | set(promoted))
                changed = True
                hand_set_ids = set(hand_set)
                for mid in added:
                    _bump(provider_name,
                          "curated" if mid in hand_set_ids else "observed")
        for model, limits in (info.get("free_limits") or {}).items():
            if not isinstance(model, str) or not isinstance(limits, dict):
                continue
            target = entry.setdefault("free_limits", {})
            qualified = f"{provider_name}/{model}".lower()
            if target.get(qualified) != limits:
                target[qualified] = limits
                changed = True
                _bump(provider_name, "observed")

    # Reviewed corrections win over anything promoted above. Without this, a
    # deployment re-proposes a fact a reviewer already rejected on every PR, and
    # CI (tests/test_providers_data.py) fails it after the fact.
    try:
        from scripts.update_free_models import apply_review_overrides
        corrections = apply_review_overrides(data)
    except Exception as e:  # noqa: BLE001 — never break the PR over the overrides
        print(f"[server:_promote_sidecar_to_providers] {e}")
        traceback.print_exc()
        corrections = {}
    if any(corrections.values()):
        report["review_overrides"] = corrections
        changed = True

    if not changed:
        return providers_text, report
    try:
        # dump_sidecar canonicalizes internally; canonicalize_sidecar mutates in
        # place and returns None, so nesting the two fed it None and silently
        # fell through to the un-canonicalized fallback below.
        from scripts.update_free_models import dump_sidecar
        return dump_sidecar(data), report
    except Exception as e:  # noqa: BLE001 — fall back to plain json
        print(f"[server:_promote_sidecar_to_providers] {e}")
        traceback.print_exc()
        return json.dumps(data, indent=2) + "\n", report


def _promotion_body(report: dict) -> str:
    """The PR body's provenance summary.

    The body was a fixed two sentences with no diff summary at all. Since
    inferred facts are promoted alongside observed ones, a reviewer needs to see
    at a glance which is which — that visibility is what makes promoting a guess
    reasonable rather than reckless.
    """
    overrides = report.get("review_overrides") or {}
    override_lines: list[str] = []
    if any(overrides.values()):
        override_lines += ["", "### Held back by review overrides", "",
                           "These facts contradict a correction recorded in "
                           "`llmproxy/review_overrides.json` and were not proposed. "
                           "Clear them in this deployment's routing metadata, or "
                           "retire the override with evidence."]
        for provider, ids in sorted((overrides.get("held_back") or {}).items()):
            for mid in ids:
                override_lines.append(f"* `{mid}`: kept out of "
                                      f"`{provider}.cost_observed_free_tier`.")
        for _provider, models in sorted((overrides.get("restored") or {}).items()):
            for mid, tags in sorted(models.items()):
                override_lines.append(f"* `{mid}`: restored "
                                      + ", ".join(f"`{t}`" for t in tags) + ".")
        for ids in sorted((overrides.get("retired") or {}).values()):
            for mid in ids:
                override_lines.append(f"* `{mid}`: removed because the provider retired it.")
    if not report.get("total"):
        unpriced = report.get("unpriced_first_party") or []
        if unpriced:
            override_lines += [
                "", "### Paid first-party models with no price", "",
                *(f"* `{mid}`" for mid in unpriced),
            ]
        return "\n".join(override_lines)
    order = ("curated", "observed", "family", "inferred")
    meaning = {
        "curated": "set by hand in the admin UI",
        "observed": "published by the provider or the OpenRouter catalog",
        "family": "unanimous across the model's family, not stated by the provider",
        "inferred": "derived from the model's name, not stated by the provider",
    }
    totals: dict[str, int] = {}
    for grades in report["providers"].values():
        for grade, n in grades.items():
            totals[grade] = totals.get(grade, 0) + n

    lines = ["", "### Where these facts came from", ""]
    lines.append(f"{report['total']} fact(s) promoted from a running deployment:")
    lines.append("")
    for grade in order:
        if totals.get(grade):
            lines.append(f"* **{grade}** — {totals[grade]}, {meaning[grade]}.")
    extra = sorted(set(totals) - set(order))
    for grade in extra:
        lines.append(f"* **{grade}** — {totals[grade]}.")
    lines.append("")
    lines.append("`family` and `inferred` entries are llmproxy's guesses rather than "
                 "anything a provider published. They are worth more scrutiny than the "
                 "rest, because a wrong capability tag here routes every deployment's "
                 "request to a model that cannot serve it.")
    lines.append("")
    # Billing is the most deployment-specific fact of the five: trial credits,
    # promotional tiers and per-account pricing all make one deployment's 402 a
    # poor default for everyone. It is worth proposing anyway -- it is a real
    # measurement, and it is how a provider that bills for a "free" model gets
    # corrected for everybody -- but the reviewer should know which kind of
    # claim they are merging.
    lines.append("Any `cost_observed_free_tier` entries are **one deployment's billing "
                 "observation**, not a catalog reading. Trial credits and promotional "
                 "tiers differ per account, and merging one removes the model from "
                 "every deployment's free pool.")
    lines.append("")
    lines.append("| provider | " + " | ".join(order) + " |")
    lines.append("|---|" + "---|" * len(order))
    for provider in sorted(report["providers"]):
        grades = report["providers"][provider]
        lines.append(f"| `{provider}` | "
                     + " | ".join(str(grades.get(g, 0)) for g in order) + " |")
    if report.get("skipped_providers"):
        lines.append("")
        lines.append("Not promoted, because they are not providers this repo ships: "
                     + ", ".join(f"`{p}`" for p in sorted(report["skipped_providers"]))
                     + ".")
    if report.get("unpriced_first_party"):
        lines.append("")
        lines.append("### Paid first-party models with no price")
        lines.append("")
        lines.append(
            "These `openai/` / `anthropic/` models had no matching entry in "
            "`pricing` or `pricing_overrides`:"
        )
        lines.append("")
        for mid in report["unpriced_first_party"]:
            lines.append(f"* `{mid}`")
    return "\n".join(lines + override_lines)


def _maybe_open_providers_pr(config: dict, providers_text: str, example_text: str | None = None) -> None:
    """When config['providers_pr']['enabled'] is true, open a PR with the refreshed
    providers.json (+ config.example.json) against the configured base branch.

    *providers_text* / *example_text* are the computed file contents — passed in
    rather than read from disk, so a read-only deployment that couldn't persist
    the bundled copies can still open the PR from the in-memory/mirrored result.

    Uses the GitHub API directly (see github_pr.py) — it never touches the local
    git checkout. Requires a token (GITHUB_TOKEN / GH_TOKEN env, or
    config['providers_pr']['token'] which may be a ${VAR} ref) and the target repo
    as config['providers_pr']['repo'] = "owner/repo". Base branch defaults to
    "main" (config['providers_pr']['base']); branch name to "llmproxy-auto/providers"
    (config['providers_pr']['branch']). Best-effort: every missing prerequisite or
    API error is logged and skipped, never raised.
    """
    if config.get("providers_pr", {}).get("enabled") is not True:
        return

    # Throttle PR creation to at most once every providers_pr.frequency_days.
    pr_cfg = config.get("providers_pr", {})
    freq_days = pr_cfg.get("frequency_days", 0)
    if freq_days and freq_days > 0:
        try:
            import os as _os2
            import sys as _sys
            repo_root = _os2.path.dirname(_os2.path.dirname(_os2.path.abspath(__file__)))
            if repo_root not in _sys.path:
                _sys.path.insert(0, repo_root)
            from scripts.update_free_models import _probe_due

            from .config import load_pr_state
        except Exception:  # noqa: BLE001
            _probe_due = None  # type: ignore[assignment]
        if _probe_due is not None:
            pr_state = load_pr_state()
            due, days_since = _probe_due(pr_state.get("last_pr_at"), freq_days)
            if not due:
                logger.info(
                    "[providers-pr] throttled — %.1f day(s) since last PR "
                    "(frequency_days=%s); skipping.",
                    days_since, freq_days,
                )
                return

    import os

    from .github_pr import create_or_update_pr

    token = (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("GH_TOKEN")
        or resolve_env_refs(config.get("providers_pr", {}).get("token"))
        or ""
    )
    if not token:
        logger.warning(
            "[providers-pr] providers_pr.enabled is on but no token found "
            "(set GITHUB_TOKEN / GH_TOKEN env or config['providers_pr']['token']); skipping PR."
        )
        return
    slug = config.get("providers_pr", {}).get("repo")
    if not (isinstance(slug, str) and "/" in slug):
        logger.warning(
            "[providers-pr] set config['providers_pr']['repo'] to \"owner/repo\" to open a PR; skipping."
        )
        return
    owner, repo = slug.split("/", 1)
    base = config.get("providers_pr", {}).get("base", "main")
    branch = config.get("providers_pr", {}).get("branch", "llmproxy-auto/providers")

    # Fold in what this deployment learned, so the PR carries observations and
    # not just whatever the scraper happened to see this run.
    promotion: dict = {}
    try:
        providers_text, promotion = _promote_sidecar_to_providers(providers_text)
        if promotion.get("total"):
            logger.info("[providers-pr] promoted %d learned fact(s) from the sidecar",
                        promotion["total"])
    except Exception as exc:  # noqa: BLE001 — a PR without promotion beats no PR
        logger.warning("[providers-pr] could not promote sidecar facts: %s", exc)

    try:
        from scripts.update_free_models import (
            FIRST_PARTY_PROVIDERS,
            find_unpriced_first_party_models,
        )
        observed_fp: dict[str, set[str]] = {}
        for row_key, _snap in get_backend().usage_rows():
            prov_name, _, mid = _split_usage_key(row_key)
            if prov_name in FIRST_PARTY_PROVIDERS and mid:
                observed_fp.setdefault(prov_name, set()).add(mid)
        unpriced_fp = find_unpriced_first_party_models(
            json.loads(providers_text), observed_models=observed_fp
        )
        if unpriced_fp:
            promotion["unpriced_first_party"] = unpriced_fp
            logger.warning(
                "[providers-pr] %d paid first-party model(s) have no pricing: %s",
                len(unpriced_fp), ", ".join(unpriced_fp),
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[providers-pr] unpriced first-party check skipped: %s", exc)

    files = {"llmproxy/providers.json": providers_text}
    if example_text is not None:
        files["config.example.json"] = example_text

    logger.info("[providers-pr] opening PR against %s/%s (%s)…", owner, repo, base)
    try:
        url = create_or_update_pr(
            token=token, owner=owner, repo=repo, base=base, branch=branch,
            files=files,
            title="chore: automated providers.json refresh (llmproxy)",
            body=(
                "Automated `providers.json` refresh opened by a running llmproxy "
                "deployment (`providers_pr.enabled`). Free-tier status is best-effort, "
                "so review the diff before merging."
                + _promotion_body(promotion)
            ),
            # config.example.json is derived from providers.json; only a real
            # providers.json change should open/refresh a PR. This stops a
            # regenerated-but-equivalent (or version-skewed) example from churning
            # a fresh PR on every startup.
            decisive_paths=["llmproxy/providers.json"],
        )
        if url:
            logger.info("[providers-pr] %s", url)
            try:
                from datetime import UTC as _UTC
                from datetime import datetime as _datetime

                from .config import save_pr_state as _save_pr_state2
                _save_pr_state2({"last_pr_at": _datetime.now(_UTC).isoformat()})
            except Exception as _exc:  # noqa: BLE001
                logger.warning("[providers-pr] could not save pr_state: %s", _exc)
    except Exception as exc:  # noqa: BLE001 — PR creation is best-effort
        logger.warning("[providers-pr] failed to open PR: %s", exc)


def _infer_reasoning_level(model_id: str) -> str:
    """
    Infer exploratory / standard / deep from a model id/name alone.

    Used both during startup sync for locally-served models and as a fallback
    "sophistication" signal for untagged models when ordering loadbalanced
    candidates (see _quality_key).
    """
    import re as _re
    s = model_id.lower()
    if any(p in s for p in ["qwq", "deepseek-r1", "deepseek-r2", "magistral",
                              ":r1", "-r1", "o1-", "o3-", "reasoning"]):
        return "deep"
    m = _re.search(r'(\d+(?:\.\d+)?)\s*b\b', s)
    if m:
        params = float(m.group(1))
        if params >= 100:
            return "deep"
        if params >= 15:
            return "standard"
        return "exploratory"
    if any(p in s for p in ["large", "medium", "mixtral", "70", "72", "32"]):
        return "standard"
    return "exploratory"


def _infer_local_reasoning_level(model_id: str) -> str:
    """Back-compat alias used by the startup sync for Ollama / OpenWebUI models."""
    return _infer_reasoning_level(model_id)


def _advertise_virtual_context(vmodel: dict, config: dict | None = None) -> None:
    """Give a virtual model the ``context_length`` of its pool (see ``_virtual_context_length``).

    Clients such as omp, pi and opencode size their own history compaction from
    this field; without it they fell back to a local guess. Fusion is skipped:
    it fans one prompt out to a whole panel, so no single window describes it.
    Never raises: a listing must not fail over one pool's metadata.
    """
    try:
        if _is_fusion_model(vmodel["id"]):
            return
        # Never trigger a discovery fetch from here: with an empty route cache
        # each lookup below would rebuild it, once per virtual model.
        with _model_route_cache_lock:
            if not _model_route_cache:
                return
        window = _virtual_context_length(
            _get_virtual_candidates(vmodel["id"]), config, model_id=vmodel["id"])
        if window is not None:
            vmodel.setdefault("context_length", window)
            vmodel.setdefault("max_model_len", window)
    except Exception as e:  # noqa: BLE001
        logger.debug("[server:_advertise_virtual_context] %s: %s", vmodel.get("id"), e)


def _advertise_model_context(model: dict) -> None:
    input_limit = model.get("max_input_tokens")
    if type(input_limit) is int or (type(input_limit) is float and math.isfinite(input_limit)):
        model.setdefault("context_length", input_limit)
        model.setdefault("max_model_len", input_limit)


@app.route("/v1/models", methods=["GET"])
@app.route("/models", methods=["GET"])
def list_models() -> Response:
    """
    Aggregate model listings from all configured providers.

    Also served bare at ``/models``, for the same reason ``/version`` is: clients
    configured with a base URL that already ends in the API root probe it there,
    and without the rule Flask returns 404 — the ``/v1/<path>`` pass-through only
    covers ``/v1/*``. It costs nothing, since it is the same view.

    That one rule covers two cases, because ``_StripApiPrefix`` runs first: a
    client pointed at the bare root, and one pointed at ``/api``, whose
    ``/api/models`` is rewritten to ``/models`` before routing.

    Each provider is queried concurrently.  Providers that fail are logged as
    warnings and omitted rather than causing an overall failure.  The route
    cache is rebuilt atomically on each call so stale entries do not linger.

    Two synthetic virtual models are prepended when their backing candidates
    exist: 'free' (cycles through models whose ID contains 'free' or appears
    in config['believed_free']) and 'local' (cycles through models on localhost
    providers).

    Results are cached for models_cache_ttl seconds (default 60) to avoid
    redundant upstream fetches when clients issue multiple requests in quick
    succession (e.g. at startup).
    """
    _sync_local_provider_models_once()
    config = load_config()
    providers = _enabled_providers(config)
    server_cfg: dict = config.get("server", {})
    timeout: int = server_cfg.get("request_timeout", 120)
    models_ttl: int = server_cfg.get("models_cache_ttl", _DEFAULT_MODELS_CACHE_TTL)

    if not providers:
        # Re-read from disk before declaring the config empty. A stale in-process
        # cache (or a config still being written at startup) can momentarily yield
        # zero providers; force_reload confirms the on-disk truth so this warning
        # only ever fires when the config genuinely has no providers.
        config = load_config(force_reload=True)
        providers = _enabled_providers(config)
    if not providers:
        return jsonify({
            "object": "list",
            "data": [],
            "_warning": "No providers configured. Run 'llmproxy --setup'.",
        })

    # Return cached model list if still fresh. When the cache is present but stale,
    # serve it immediately and refresh in the background (stale-while-revalidate)
    # so only the very first request after a TTL window ever waits.
    if models_ttl > 0:
        with _models_list_cache_lock:
            cached = _models_list_cache
        if cached is not None:
            cached_data, cached_ts, cached_epoch = cached
            age = time.monotonic() - cached_ts
            # A background refresh runs on ONE worker now, so the others never
            # see it null their own copy. The epoch is how they find out.
            if cached_epoch != get_backend().cache_epoch():
                logger.info("  [models cache] STALE (another worker refreshed) — rebuilding")
                _spawn_models_list_refresh()
            elif age < models_ttl:
                logger.info("  [models cache] HIT (%.0fs old)", age)
                return _models_list_response(cached)
            logger.info("  [models cache] STALE (%.0fs old) — serving stale, refreshing", age)
            _spawn_models_list_refresh()
            return _models_list_response(cached)

    full_list = _build_models_list(providers, config, timeout, models_ttl)
    with _models_list_cache_lock:
        built = _models_list_cache
    if built is not None and built[0] is full_list:
        return _models_list_response(built)
    return jsonify({"object": "list", "data": full_list})


def _enabled_providers(config: dict) -> dict:
    """Return config['providers'] with reserved names stripped.

    Reserved names are removed before any presence check so a config that
    contains only reserved providers triggers the "no providers configured"
    warning rather than returning a silently empty model list.
    """
    return {
        k: v for k, v in config.get("providers", {}).items()
        if k not in RESERVED_PROVIDER_NAMES
    }


def _spawn_models_list_refresh() -> None:
    """Rebuild the cached /v1/models list in a daemon thread (at most one at a time).

    Used by the stale-while-revalidate path so an expired cache is refreshed off
    the request's critical path. Reloads config fresh so the rebuild reflects the
    latest on-disk providers/believed_free rather than a captured snapshot.
    """
    global _models_refresh_active
    with _models_refresh_lock:
        if _models_refresh_active:
            return
        _models_refresh_active = True

    def _run() -> None:
        global _models_refresh_active
        try:
            cfg = load_config()
            providers = _enabled_providers(cfg)
            if providers:
                server_cfg = cfg.get("server", {})
                _build_models_list(
                    providers,
                    cfg,
                    server_cfg.get("request_timeout", 120),
                    server_cfg.get("models_cache_ttl", _DEFAULT_MODELS_CACHE_TTL),
                )
        except Exception as exc:  # noqa: BLE001 — background refresh must never crash
            logger.warning("[models cache] background refresh failed: %s", exc)
        finally:
            with _models_refresh_lock:
                _models_refresh_active = False

    threading.Thread(target=_run, daemon=True, name="models-list-refresh").start()


def _build_models_list(providers: dict, config: dict, timeout: int, models_ttl: int,
                       only_if_empty: bool = False) -> list[dict]:
    """Build the full GET /v1/models data list and populate _models_list_cache.

    Aggregates each provider's models (rebuilding the route cache), prepends the
    synthetic virtual models whose backing candidates exist, annotates real models
    with classification fields, and rewrites virtual ids to display form. The
    result is cached (when models_ttl > 0) and returned. Called both on a cache
    miss in list_models() and from the startup warmup so the first external
    request is served from cache.

    ``only_if_empty`` is forwarded to _rebuild_route_cache: the startup warmup
    sets it so a route cache already populated by a concurrent request (or a test
    seed) is preserved rather than clobbered by the warm fetch.
    """
    global _models_list_cache

    all_models = _rebuild_route_cache(providers, timeout, only_if_empty=only_if_empty)

    # Prepend synthetic virtual models when their backing candidates exist.
    with _model_route_cache_lock:
        snapshot = dict(_model_route_cache)
    synthetic: list[dict] = []
    # The cost-tiered default: advertised whenever any virtual-eligible model
    # exists, since it spans the whole pool (free → local → paid).
    if any(
        _provider_exposes_to_virtual_models(cfg)
        for pn, _ in snapshot.values()
        if (cfg := get_provider(config, pn))
    ):
        synthetic.append({
            "id": "llmproxy__loadbalanced",
            "object": "model",
            "owned_by": "llmproxy",
            "name": "llmproxy__loadbalanced",
            "_note": "Virtual model: cost-tiered waterfall — prefers free-tier "
                     "(with session capacity), then local, then the cheapest "
                     "capable paid model, optimized per request. Fails over "
                     "silently to keep cost near zero.",
        })
    believed_free = _normalized_believed_free(config)
    cost_observed = _normalized_cost_observed(config)
    provider_scoped = _provider_scoped_ids(config)
    paid_providers = _free_excluded_providers(config)
    has_free = any(
        _is_model_free_with(pn, uid, believed_free, cost_observed,
                            provider_scoped, paid_providers)
        for pn, uid in snapshot.values()
    )
    if has_free:
        synthetic.append({
            "id": "llmproxy__free",
            "object": "model",
            "owned_by": "llmproxy",
            "name": "llmproxy__free",
            "_note": "Virtual model: cycles through all models whose ID contains 'free' (or appears in config['believed_free']) until one succeeds.",
        })
    if any(
        is_local_provider(cfg)
        for pn, _ in snapshot.values()
        if (cfg := get_provider(config, pn))
    ):
        synthetic.append({
            "id": "llmproxy__local",
            "object": "model",
            "owned_by": "llmproxy",
            "name": "llmproxy__local",
            "_note": "Virtual model: cycles through all models served by local providers (localhost base_url or \"local\": true) until one succeeds.",
        })

    for level in _REASONING_LEVELS:
        if _get_reasoning_model_candidates(level):
            synthetic.append({
                "id": f"llmproxy__{level}",
                "object": "model",
                "owned_by": "llmproxy",
                "name": f"llmproxy__{level}",
                "_note": f"Virtual model: cycles through all models tagged '{level}' reasoning until one succeeds.",
            })
        if _get_reasoning_free_candidates(level):
            synthetic.append({
                "id": f"llmproxy__{level}/free",
                "object": "model",
                "owned_by": "llmproxy",
                "name": f"llmproxy__{level}/free",
                "_note": f"Virtual model: cycles through free-tier models tagged '{level}' reasoning.",
            })
        if _get_reasoning_local_candidates(level):
            synthetic.append({
                "id": f"llmproxy__{level}/local",
                "object": "model",
                "owned_by": "llmproxy",
                "name": f"llmproxy__{level}/local",
                "_note": f"Virtual model: cycles through local models tagged '{level}' reasoning.",
            })

    for cap in _CAPABILITY_VIRTUALS:
        if _get_capability_model_candidates(cap):
            synthetic.append({
                "id": f"llmproxy__{cap}",
                "object": "model",
                "owned_by": "llmproxy",
                "name": f"llmproxy__{cap}",
                "_note": f"Virtual model: cycles through all models tagged '{cap}' in config['model_capabilities'], failing over until one succeeds.",
            })
        if _get_capability_free_candidates(cap):
            synthetic.append({
                "id": f"llmproxy__{cap}/free",
                "object": "model",
                "owned_by": "llmproxy",
                "name": f"llmproxy__{cap}/free",
                "_note": f"Virtual model: cycles through free-tier models tagged '{cap}' in config['model_capabilities'].",
            })

    # Fusion (multi-model deliberation) virtual models. Advertised when fusion is
    # enabled and at least MIN_PANEL eligible models back the variant: the full
    # non-local pool (or an explicit fusion.panel) for bare fusion, and the free
    # pool for fusion/free.
    fcfg = _fusion.get_fusion_config(config)
    if fcfg.get("enabled") is not False:
        if fcfg.get("panel"):
            bare_pool = _resolve_panel_list(fcfg["panel"], config)
        else:
            bare_pool = _get_all_model_candidates()
            if not fcfg.get("allow_paid", True):
                bare_pool = [c for c in bare_pool if _is_model_free(c[0], c[2], config)]
        if len(bare_pool) >= _fusion.MIN_PANEL:
            synthetic.append({
                "id": "llmproxy__fusion",
                "object": "model",
                "owned_by": "llmproxy",
                "name": "llmproxy__fusion",
                "_note": (
                    "Virtual model: fans the prompt out to a panel of models, a judge "
                    "compares their answers, and a synthesizer writes the final reply "
                    "(reported in the llmproxy_fusion field / X-LLMProxy-Fusion header)."
                ),
            })
        if len(_get_free_model_candidates()) >= _fusion.MIN_PANEL:
            synthetic.append({
                "id": "llmproxy__fusion/free",
                "object": "model",
                "owned_by": "llmproxy",
                "name": "llmproxy__fusion/free",
                "_note": (
                    "Virtual model: fusion deliberation drawn entirely from the "
                    "capacity-ordered free-tier pool (panel, judge, and synthesizer)."
                ),
            })

    # Per-provider virtual models: llmproxy__<provider> (cycles all of the
    # provider's models) and llmproxy__<provider>/<dimension>.  Advertised only
    # for enabled, non-local, virtual-exposing providers, and only when the
    # provider actually has a backing model for that dimension.  Ids that collide
    # with a global virtual name are skipped (global form takes precedence).
    for provider_name in sorted(providers):
        provider_cfg = providers[provider_name]
        if is_local_provider(provider_cfg):
            continue
        if not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        for dim in ("",) + _PER_PROVIDER_DIMENSIONS:
            vid = f"llmproxy__{provider_name}" + (f"/{dim}" if dim else "")
            if vid in _VIRTUAL_MODELS:
                continue  # global virtual of the same name takes precedence
            if _get_provider_virtual_candidates(provider_name, dim):
                scope = "all" if dim == "" else f"'{dim}'"
                synthetic.append({
                    "id": vid,
                    "object": "model",
                    "owned_by": "llmproxy",
                    "name": vid,
                    "_note": (
                        f"Virtual model: cycles through {scope} of provider "
                        f"'{provider_name}'s models until one succeeds."
                    ),
                })

    # Annotate real models with (believed_free) and/or (local) suffixes in name,
    # and with OpenRouter-style supported_parameters so clients can classify them.
    cap_map = _model_capabilities(config)
    for model in all_models:
        _maybe_yield_to_hub()
        route = snapshot.get(model["id"])
        if not route:
            continue
        provider_name, upstream_id = route
        suffixes: list[str] = []
        if _is_model_free_with(provider_name, upstream_id, believed_free,
                               cost_observed, provider_scoped, paid_providers):
            suffixes.append("believed_free")
        provider_cfg = get_provider(config, provider_name)
        if provider_cfg and is_local_provider(provider_cfg):
            suffixes.append("local")
        if suffixes:
            model["name"] = model["name"] + " (" + ", ".join(suffixes) + ")"
        params = _supported_parameters(
            provider_name, upstream_id, config, cap_map=cap_map,
        )
        if params:
            model["supported_parameters"] = params
            _advertise_reasoning(model, params)

    # Enrich synthetic virtual models with the same classification fields so
    # clients can type them too (these are the entries clients most want to
    # classify, e.g. llmproxy__tools / llmproxy__vision).
    for vmodel in synthetic:
        tokens = set(re.split(r"[^a-z0-9]+", vmodel["id"].lower()))
        vmodel.setdefault("created", _SERVER_EPOCH)
        vmodel["architecture"] = _architecture_block(
            ["text", "image"] if "vision" in tokens else ["text"], ["text"],
        )
        vparams: list[str] = []
        if "tools" in tokens:
            vparams += ["tools", "tool_choice"]
        if tokens & set(_REASONING_LEVELS):
            vparams.append("reasoning")
        if vparams:
            vmodel["supported_parameters"] = vparams
            _advertise_reasoning(vmodel, vparams)
        _advertise_virtual_context(vmodel, config)

    full_list = synthetic + all_models

    # Advertise virtual models in "llmproxy/model" slash form so opencode's
    # model picker shows a distinct, readable label for each virtual. opencode
    # groups entries by the segment before the first "/" — using "llmproxy/" as
    # the prefix puts all virtuals in one group with unique suffixes like
    # "deep__free", "loadbalanced", "free". Internal "/" in the model part
    # becomes "__" so the suffix is unambiguous (e.g. "llmproxy/deep__free").
    # The friendly `name` field is also set for clients that use it.
    # Internal state (route cache, frozensets) stays canonical; only the
    # outbound `id` and `name` fields are rewritten here.
    for model in full_list:
        _maybe_yield_to_hub()
        _advertise_model_context(model)
        if _is_virtual_model(model["id"]):
            model["name"] = _virtual_display_name(model["id"])
            model["id"] = _display_id(model["id"])

    if models_ttl > 0:
        with _models_list_cache_lock:
            # When called as a startup warmup (only_if_empty=True), skip the write
            # if something already populated the cache — a concurrent request or a
            # cross-test daemon thread from a previous test beat us here.
            if not only_if_empty or _models_list_cache is None:
                _models_list_cache = (full_list, time.monotonic(),
                                      get_backend().cache_epoch())

    return full_list


@app.route("/v1/models/<path:model_id>", methods=["GET"])
@app.route("/models/<path:model_id>", methods=["GET"])
def get_model(model_id: str) -> Response:
    """
    Return metadata for a single proxy model ID.

    Aliased bare at ``/models/<id>`` alongside the listing, so a client that
    found a model through ``/models`` does not hit a 404 on the very next call.

    Accepts the display format returned by /v1/models ("provider__model"),
    two legacy display formats kept for backward compatibility
    ("model__provider" from PR #27 and "model (provider)" from before that),
    and the canonical slash format ("provider/upstream_model").  The route
    cache is checked first so display-format IDs resolve correctly without
    parsing.

    All virtual models (e.g. "llmproxy__free", "llmproxy__standard/local",
    plus the legacy "llmproxy/free" forms) are
    handled here via the _VIRTUAL_MODELS membership check.
    """
    model_id = _canonicalize_model_id(model_id, load_config())
    if _is_virtual_model(model_id):
        candidates = _get_virtual_candidates(model_id)
        # A flagship pool is walked in benchmark order, so report it in that
        # order too: _candidates is the documented way to inspect a pool, and a
        # list that did not match the actual failover sequence would be worse
        # than none. Other virtuals order per request (capacity, request fit,
        # rotation), so there is no single order to show for them.
        if _is_flagship_virtual_model(model_id):
            candidates = _flagship_ordered_candidates(
                candidates, _get_flagship_scores(),
                _get_normalized_free_limits(load_config()))
        body = {
            "id": _display_id(model_id),
            "object": "model",
            "owned_by": "llmproxy",
            "name": _virtual_display_name(model_id),
            "_note": f"Virtual model: '{model_id}' cycles through matching candidates until one succeeds.",
            "_candidates": [f"{pn}/{um}" for pn, _, um in candidates],
        }
        if not _is_fusion_model(model_id):
            window = _virtual_context_length(candidates, model_id=model_id)
            if window is not None:
                body["context_length"] = window
                body["max_model_len"] = window
        return jsonify(body)

    # Prefer the route cache so clients can use the display ID they got from
    # /v1/models directly.  Fall back to parse_model_string for slash format.
    with _model_route_cache_lock:
        cached = _model_route_cache.get(model_id)
    if cached:
        provider_name, upstream_model = cached
    else:
        try:
            provider_name, upstream_model = parse_model_string(model_id)
        except ValueError as e:
            return _error(str(e), status=400)

    config = load_config()
    provider_cfg = get_provider(config, provider_name)
    if not provider_cfg:
        return _error(f"Unknown provider: '{provider_name}'", status=404)

    if not model_is_allowed(provider_cfg, upstream_model):
        return _error(
            f"Model '{upstream_model}' is not in the allowed list for provider '{provider_name}'.",
            status=404,
        )

    timeout = config.get("server", {}).get("request_timeout", 120)

    # Fetch this provider's models and merge new route entries into the cache.
    provider_models = _fetch_provider_models(provider_name, provider_cfg, timeout)
    new_routes: dict[str, tuple[str, str]] = {}
    for m in provider_models:
        if "_route" in m:
            r = m.pop("_route")
            new_routes[m["id"]] = r
            new_routes[_display_id(m["id"])] = r
    with _model_route_cache_lock:
        _model_route_cache.update(new_routes)

    # Match by proxy display ID or by upstream model ID (clients may use either).
    for m in provider_models:
        if m.get("id") == model_id or m.get("_upstream_id") == upstream_model:
            params = _supported_parameters(provider_name, upstream_model, config)
            if params:
                m["supported_parameters"] = params
                _advertise_reasoning(m, params)
            _advertise_model_context(m)
            return jsonify(m)

    # The model passed the filter check but was not returned by the upstream
    # /models listing (e.g. a free-tier model that only appears after a
    # request).  Return a minimal valid object rather than a 404.
    fallback = {
        "id": model_id,
        "object": "model",
        "owned_by": provider_name,
        "_upstream_id": upstream_model,
        "_provider": provider_name,
        "_note": "Model not returned by upstream /models listing; filter check passed.",
    }
    return jsonify(fallback)


# ---------------------------------------------------------------------------
# Generic upstream proxy (non-streaming)
# ---------------------------------------------------------------------------

def _proxy_request(
    endpoint: str,
    provider_name: str,
    provider_cfg: dict,
    payload: dict,
    timeout: int,
    *,
    outbound=None,
    forwarded_headers: dict | None = None,
) -> Response:
    """
    Forward a non-streaming request to the upstream provider and return the
    response in the **canonical OpenAI** representation (status code, body,
    content-type).

    The provider's ``protocol`` selects an outbound dialect adapter that builds
    the native request and translates the native response back to canonical
    OpenAI form. For the default ``openai`` protocol the adapter is the identity,
    so the body is forwarded and returned verbatim — behavior is unchanged.

    Parameters
    ----------
    endpoint : str
        The API path suffix, e.g. 'chat/completions'.
    provider_name : str
        Used only for error message attribution.
    provider_cfg : dict
        Provider configuration (base_url, api_key, optional protocol).
    payload : dict
        Canonical OpenAI request body (with the upstream model ID already set).
    timeout : int
        Request timeout in seconds.
    outbound : OutboundAdapter, optional
        Override the adapter resolved from ``provider_cfg['protocol']``.
    forwarded_headers : dict, optional
        Pre-captured client headers to relay upstream. When omitted they are read
        from the active request via ``_forwarded_client_headers()``. Callers that
        dispatch off the request thread (e.g. the fusion panel fan-out on worker
        threads) must capture these on the request thread and pass them in, since
        Flask's ``request`` is not available — and not safe to reach for — there.
    """
    base_url = provider_base_url(provider_cfg)
    outbound = outbound or get_outbound(provider_cfg.get("protocol"))
    if forwarded_headers is None:
        forwarded_headers = _forwarded_client_headers()
    url, headers, body = _build_upstream_request(
        outbound, endpoint, base_url, provider_cfg, payload,
        stream=False, forwarded_headers=forwarded_headers,
    )

    logger.info("  upstream POST %s  model=%s", url, payload.get("model", "?"))
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
        logger.info("  upstream %d  %.0fms", resp.status_code, resp.elapsed.total_seconds() * 1000)
        if outbound.is_identity:
            content = resp.content
            content_type = resp.headers.get("Content-Type", "application/json")
        else:
            # Translate native success bodies to canonical OpenAI; leave upstream
            # error bodies (4xx/5xx) intact so the client sees the real diagnostic.
            content = (
                outbound.translate_response(resp.content)
                if 200 <= resp.status_code < 300 else resp.content
            )
            content_type = "application/json"
        out = Response(content, status=resp.status_code, content_type=content_type)
        # Preserve Retry-After on quota/rate-limit responses so the cycling loop
        # can cool the candidate for exactly as long as the upstream asks.
        if resp.status_code in _QUOTA_STATUSES:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                out.headers["Retry-After"] = retry_after
        return out
    except requests.exceptions.Timeout:
        return _mark_timeout(_error(
            f"Upstream provider '{provider_name}' timed out after {timeout}s.",
            status=504,
            code="timeout",
        ))
    except requests.exceptions.ConnectionError as e:
        # urllib3 re-raises a read timeout as a ConnectionError rather than a
        # ReadTimeout, so the string is the only thing that separates "the
        # upstream went quiet" from "the socket broke". Both are the candidate
        # failing to produce bytes, but only the former is a timeout for the
        # purposes of cooling it, so check before falling through to 502.
        if _looks_like_timeout(e):
            return _mark_timeout(_error(
                f"Upstream provider '{provider_name}' timed out after {timeout}s.",
                status=504,
                code="timeout",
            ))
        return _upstream_error(provider_name, e)
    except Exception as e:
        return _upstream_error(provider_name, e)


# ---------------------------------------------------------------------------
# Generic upstream proxy (streaming / SSE)
# ---------------------------------------------------------------------------

class _DeltaMeter:
    """Measure the output a stream relayed, for a stream that ends without usage.

    Fed raw SSE bytes (identity relays) or canonical chunk dicts (translated
    relays); counts deltas and the characters of generated text and tool-call
    arguments in them. ``tokens`` is ``billing.output_tokens_from_chars``.

    A measurement exists only once generated content, or a finished response
    (a finish reason or a completion event), was actually recognized. Bytes
    alone (a keep-alive comment, a role-only opener, half an event) are not
    evidence of how much was generated, so they leave ``tokens`` at None and
    the estimate falls back to the request's ``max_tokens``.
    """

    _DONE_EVENTS = frozenset({"message_stop", "response.completed", "response.done"})

    def __init__(self) -> None:
        self.deltas = 0
        self.chars = 0
        self.measured = False  # generated content or a completion was recognized
        self._buf = b""

    def feed_chunk(self, chunk: dict) -> None:
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if isinstance(choices, list) and choices:
            self.deltas += 1
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                n = _billing._choice_text_len(ch)
                self.chars += n
                if n > 0 or ch.get("finish_reason"):
                    self.measured = True

    def feed_bytes(self, data: bytes) -> None:
        """Meter relayed bytes. Never raises: metering must not break the relay."""
        try:
            self._feed_bytes(data)
        except Exception:  # noqa: BLE001 -- an odd event is skipped, the stream goes on
            self._buf = b""

    def _feed_bytes(self, data: bytes) -> None:
        self._buf += data
        if len(self._buf) > 4 * 1024 * 1024:  # a runaway line: keep counting by bytes
            self.chars += len(self._buf) // 2
            self.measured = True
            self._buf = b""
            return
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == b"[DONE]":
                if self.deltas:
                    self.measured = True  # finished after output we counted
                continue
            try:
                obj = json.loads(payload)
            except ValueError:
                continue  # unreadable: not evidence either way
            if isinstance(obj, dict) and isinstance(obj.get("choices"), list):
                self.feed_chunk(obj)
            elif isinstance(obj, dict):
                # Responses / Anthropic native events: size their text deltas
                etype = obj.get("type")
                if isinstance(etype, str) and etype in self._DONE_EVENTS:
                    self._completion(obj)
                d = obj.get("delta")
                if isinstance(d, str) and d:
                    self.deltas += 1
                    self.chars += len(d)
                    self.measured = True
                elif isinstance(d, dict):
                    t = d.get("text") or d.get("partial_json") or d.get("thinking") or ""
                    if isinstance(t, str) and t:
                        self.deltas += 1
                        self.chars += len(t)
                        self.measured = True

    def _completion(self, obj: dict) -> None:
        """A completion event: measured if output was counted, or its body has some.

        A usage-less ``response.completed`` can carry the whole output nested
        in it; when no deltas were counted it is sized from that (never added
        to deltas already counted). A completion with no countable output is
        not a reliable measurement, so the full-cap fallback stays.
        """
        if self.deltas:
            self.measured = True
            return
        body = obj.get("response") if isinstance(obj.get("response"), dict) else obj
        tokens = _billing.estimate_output_tokens_from_body(body)
        if tokens:
            self.chars += tokens * 3
            self.deltas += 1
            self.measured = True

    def feed_chunk_safe(self, chunk) -> None:
        try:
            self.feed_chunk(chunk)
        except Exception:  # noqa: BLE001 -- metering must not break the relay
            pass

    @property
    def tokens(self) -> int | None:
        """Output tokens relayed, or None when nothing measurable was seen."""
        if not self.measured:
            return None
        return _billing.output_tokens_from_chars(self.chars, self.deltas)


class _OnceFinalizer:
    """Run a stream's close-and-account step exactly once.

    Called from the body generator's ``finally`` (normal end, error, client
    disconnect mid-stream) and registered with ``Response.call_on_close`` for
    a response that is closed before its body was ever iterated, which never
    enters the generator at all. Whichever comes first does the work.
    """

    def __init__(self, fn) -> None:
        self._fn = fn
        self._done = False
        self._lock = threading.Lock()

    def __call__(self) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        try:
            self._fn()
        except Exception as exc:  # noqa: BLE001 -- teardown must never raise
            logger.error("[stream] finalizer failed: %s: %s", type(exc).__name__, exc)


# The header families providers actually use for limits, and the one delay
# header. A fixed list, matched case-insensitively, so a provider's own header
# text never reaches storage: only these names, and only a number or a date.
_RATE_LIMIT_HEADER_SUFFIXES = (
    "ratelimit-limit", "ratelimit-remaining", "ratelimit-reset",
    "ratelimit-requests-limit", "ratelimit-requests-remaining",
    "ratelimit-tokens-limit", "ratelimit-tokens-remaining",
    "ratelimit-retries-remaining", "ratelimit-requests-reset",
    "ratelimit-tokens-reset",
)
_RATE_LIMIT_HEADER_NAMES = frozenset(
    f"{prefix}{suffix}"
    for prefix in ("", "x-", "anthropic-")
    for suffix in _RATE_LIMIT_HEADER_SUFFIXES
) | {"retry-after"}


def _record_rate_limits(provider_name: str, account_id: str | None, headers) -> None:
    """Keep the newest limit / remaining / reset the provider reported.

    Stored per provider and account label, with the time it was seen. Never
    raises, and never keeps anything but a number or an HTTP date: the header
    set is provider text, and this is a usage ledger.
    """
    if headers is None:
        return
    try:
        found: dict[str, float | int] = {}
        for name, value in headers.items():
            key = str(name).strip().lower()
            if key not in _RATE_LIMIT_HEADER_NAMES:
                continue
            text = str(value).strip()
            if not text:
                continue
            if text.isdigit():
                found[key] = int(text)
                continue
            seconds = _parse_retry_after(text)
            if seconds is not None:
                found[key] = round(time.time() + seconds, 3)
        if found:
            get_backend().record_rate_limits(provider_name, account_id, found)
    except Exception as exc:  # noqa: BLE001 -- a header must never fail a request
        logger.warning("[usage] could not read rate-limit headers: %s", type(exc).__name__)


def _translated_stream_response(
    upstream_resp,
    outbound,
    inbound,
    provider_name: str,
    upstream_model: str,
    config: dict | None,
    prefix: bytes = b"",
    account_id: str | None = None,
    request_payload: dict | None = None,
    usage_model: str | None = None,
    charge_missing_usage: bool = True,
    toolcall=None,
    toolcall_count: bool = True,
    toolcall_consolidate: bool = False,
) -> Response:
    """Pipe a *non-identity* upstream SSE stream through the dialect adapters.

    ``prefix`` carries any first chunk already pulled off the wire by a peek
    (see ``_peek_stream``); it is replayed ahead of the remaining stream so no
    bytes are lost.

    ``outbound.parse_stream`` turns the provider-native event stream into
    canonical OpenAI chunk dicts; usage is tee'd off those canonical chunks; then
    ``inbound.render_stream`` renders them into the client's dialect. The
    canonical-in-the-middle design means any inbound × upstream combination works.
    """
    captured: dict = {}
    meter = _DeltaMeter()  # output relayed, sizing a usage-less stream's estimate

    # Rate-limit headers, kept per provider and account so /v1/usage can say
    # what headroom the provider reported. Numbers and times only: nothing else
    # from the header set is stored, and the provider's own text never is.
    _record_rate_limits(provider_name, account_id, upstream_resp.headers)

    def _finish() -> None:
        with contextlib.suppress(Exception):
            upstream_resp.close()
        # Spend is keyed by the model, or by the caller's accounting label
        # (a passthrough routed by ?provider= with no model in the body).
        record_model = upstream_model or usage_model or ""
        if config is not None and record_model:
            # No captured usage still closes the accounting: a paid stream
            # that never sent a usage chunk is charged conservatively. The
            # request itself was already counted when the stream was opened.
            _record_usage(provider_name, record_model, usage=captured or None,
                          config=config, account_id=account_id,
                          count_request=False,
                          request_payload=request_payload,
                          streamed_output_tokens=meter.tokens,
                          final=charge_missing_usage)

    finish = _OnceFinalizer(_finish)

    @stream_with_context
    def generate(r=upstream_resp):
        try:
            with r:
                def raw():
                    if prefix:
                        yield prefix
                    for chunk in r.iter_content(chunk_size=None):
                        if chunk:
                            yield chunk

                norm = (
                    _stream_normalize.ChunkNormalizer(model=upstream_model)
                    if outbound.is_identity and _stream_normalize_enabled(config)
                    else None
                )

                def teed(canon):
                    for c in canon:
                        if norm is not None and isinstance(c, dict) and (
                            isinstance(c.get("choices"), list) or isinstance(c.get("usage"), dict)
                        ):
                            norm.normalize(c)
                        if isinstance(c, dict) and c.get("usage"):
                            captured.update(c["usage"])
                        if isinstance(c, dict):
                            meter.feed_chunk_safe(c)
                        yield c

                canon = outbound.parse_stream(raw())
                if toolcall is not None and (
                    toolcall.repair or (toolcall_count and toolcall.validate)
                ):
                    # Recover tool calls written as text markup before the
                    # inbound dialect renders them (see toolcall_repair).
                    canon = _toolcall_relay_canonical(
                        canon, toolcall, provider_name, upstream_model, config,
                        count=toolcall_count, consolidate=toolcall_consolidate,
                    )
                yield from inbound.render_stream(teed(canon))
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            logger.error("[server:_translated_stream] provider=%s timed out", provider_name)
            _demote_on_mid_stream_failure(provider_name, upstream_model, e, account_id)
            for frame in _mid_stream_frames(
                "Upstream stream timed out.", upstream_model, inbound,
            ):
                yield frame
        except Exception as e:  # noqa: BLE001
            logger.error("[server:_translated_stream] provider=%s: %s", provider_name, e)
            traceback.print_exc()
            _demote_on_mid_stream_failure(provider_name, upstream_model, e, account_id)
            msg = str(e).replace('"', "'")
            for frame in _mid_stream_frames(
                f"Upstream error: {msg}", upstream_model, inbound,
            ):
                yield frame
        finally:
            finish()

    resp = Response(generate(), content_type="text/event-stream")
    resp.call_on_close(finish)
    return resp


# Terminal SSE frames for a stream that dies *after* llmproxy has committed to
# relaying it. Until now such a stream simply stopped: no ``finish_reason``, no
# ``[DONE]`` sentinel. A client cannot distinguish that from a slow upstream, so
# the OpenAI SDKs either hang until their own read timeout or raise a generic
# "stream ended unexpectedly", and an agent that was mid-tool-call is left
# holding a truncated ``arguments`` string it will try to parse. Emitting a real
# terminating sequence turns a corrupt stream into a cleanly short one.
#
# ``length`` is deliberate: it is the only standard finish_reason meaning "this
# turn was cut off", and clients already treat it as incomplete. ``stop`` would
# claim the turn finished normally, which is exactly the wrong thing to tell an
# agent holding half a tool call.
_STREAM_TRUNCATED_FINISH_REASON = "length"


def _stream_error_frames(message: str, model: str = "") -> list[bytes]:
    """SSE frames that terminate a committed stream after an upstream failure.

    Returns, in order: an ``error`` frame carrying *message*, a final
    chat-completion chunk whose one choice has an empty delta and a concrete
    ``finish_reason``, and the ``[DONE]`` sentinel.

    The finish chunk matters more than the error frame for agentic clients: it
    is what tells a delta accumulator that a partially-streamed ``tool_calls``
    argument string will receive no further fragments, so the client discards the
    incomplete call instead of invoking a tool with truncated JSON.
    """
    try:
        err = json.dumps({"error": {"message": message, "type": "upstream_error"}})
        final = json.dumps({
            "object": "chat.completion.chunk",
            "model": model or "",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": _STREAM_TRUNCATED_FINISH_REASON,
            }],
        })
        return [
            f"data: {err}\n\n".encode(),
            f"data: {final}\n\n".encode(),
            b"data: [DONE]\n\n",
        ]
    except Exception as e:  # noqa: BLE001
        # Serialization must never be what prevents a stream from terminating.
        print(f"[server:_stream_error_frames] {e}")
        traceback.print_exc()
        return [b'data: {"error":{"message":"Upstream error."}}\n\n', b"data: [DONE]\n\n"]


def _mid_stream_frames(message: str, model: str, inbound) -> list[bytes]:
    """Terminal frames for a committed stream, in the *client's* dialect.

    The full OpenAI terminating sequence (error frame, finish chunk, ``[DONE]``)
    is only meaningful to an OpenAI-dialect client. Injecting a
    ``chat.completion.chunk`` into a native Anthropic or Gemini event stream
    would hand the client a frame its parser has no case for, so a non-identity
    inbound gets the bare error frame it has always received — still an
    improvement over silence, without inventing events for a dialect we would be
    guessing at.
    """
    if getattr(inbound, "is_identity", False):
        return _stream_error_frames(message, model)
    try:
        err = json.dumps({"error": {"message": message, "type": "upstream_error"}})
        return [f"data: {err}\n\n".encode()]
    except Exception as e:  # noqa: BLE001
        print(f"[server:_mid_stream_frames] {e}")
        traceback.print_exc()
        return [b'data: {"error":{"message":"Upstream error."}}\n\n']


def _cool_on_timeout(
    exc: BaseException,
    label: str,
    provider_name: str,
    provider_cfg: dict | None,
    upstream_model: str,
    account_id: str | None = None,
) -> None:
    """Cool a candidate that timed out, exactly as a 429 would.

    A timeout and a rate limit say the same thing to the *next* request: this
    candidate is not answering right now. Without a cooldown a timing-out model
    keeps its place in the ordering and is picked first again, so every request
    pays the full timeout before failing over. Health does not cover this on its
    own — ``_health_score`` needs several samples before it moves at all, which
    is several more wasted timeouts.

    Only genuine timeouts are cooled. A connection reset or a DNS failure is a
    different fault and already fails over on its own; cooling it too would take
    a candidate out of rotation for a transient blip that cost nothing.
    """
    try:
        if not _looks_like_timeout(exc):
            return
        logger.warning(
            "  [%s] %s/%s timed out mid-stream (%s) — cooling it like a 429",
            label, provider_name, upstream_model, exc,
        )
        if provider_cfg is not None:
            _record_quota_saturation(provider_name, provider_cfg, upstream_model, None)
        else:
            # Post-commit teardown has no provider_cfg in scope. Cool the
            # candidate itself; the provider-wide circuit needs the config to
            # know whether a shared free allowance exists, and guessing wrong
            # there would take every model of the provider out of rotation.
            _mark_saturated(_usage_key(provider_name, upstream_model, account_id))
    except Exception as e:  # noqa: BLE001 — never break a teardown over accounting
        print(f"[server:_cool_on_timeout] {e}")
        traceback.print_exc()


def _demote_on_mid_stream_failure(
    provider_name: str,
    upstream_model: str,
    exc: BaseException,
    account_id: str | None = None,
    label: str = "stream",
) -> None:
    """Count a post-commit stream failure against the provider's health.

    A streamed candidate is recorded as a success the moment its stream survives
    the pre-commit check, because that is the last point at which the request can
    still fail over. Nothing ever revisited that verdict, so a provider that
    reliably accepts a request and then dies four fifths of the way through a
    generation kept a perfect health score and kept being ranked first — the one
    failure mode the ordering could not see.

    ``_is_upstream_failure`` does the discrimination that makes this safe: a
    client disconnect, a closed generator, or llmproxy's own stream teardown are
    not provider faults (see ``_CLIENT_ABORT_MARKERS``), so a user pressing
    Ctrl-C still cannot demote a healthy upstream.
    """
    try:
        if upstream_model and _is_upstream_failure(exc):
            _record_outcome(provider_name, upstream_model, False, account_id=account_id)
            # A stream that went quiet is the failure this cannot otherwise
            # reach. The request itself is already lost — bytes have shipped, so
            # there is nothing to fail over to — but cooling the candidate keeps
            # the NEXT request off it, which is the only repair available here.
            _cool_on_timeout(exc, label, provider_name, None, upstream_model, account_id)
    except Exception as e:  # noqa: BLE001
        # Health accounting must never be what breaks a stream's teardown.
        print(f"[server:_demote_on_mid_stream_failure] {e}")
        traceback.print_exc()


def _proxy_streaming(
    endpoint: str,
    provider_name: str,
    provider_cfg: dict,
    payload: dict,
    timeout: int,
    config: dict | None = None,
    *,
    outbound=None,
    inbound=None,
    usage_model: str | None = None,
    charge_missing_usage: bool = True,
) -> Response:
    """
    Forward a streaming request to the upstream and relay the SSE stream back to
    the client.

    When the outbound (provider protocol) and inbound (client dialect) adapters
    are both identities — the common openai→openai case — the raw upstream bytes
    are relayed without buffering or parsing, exactly as before. Otherwise the
    stream is piped through the dialect adapters (canonical OpenAI in the middle).

    When *config* is provided, the request is counted up front and usage is
    recorded post-stream.
    """
    base_url = provider_base_url(provider_cfg)
    outbound = outbound or get_outbound(provider_cfg.get("protocol"))
    inbound = inbound or get_inbound("openai")
    url, headers, body = _build_upstream_request(
        outbound, endpoint, base_url, provider_cfg, payload,
        stream=True, forwarded_headers=_forwarded_client_headers(),
    )
    upstream_model = payload.get("model", "")
    toolcall = _toolcall_policy(payload, endpoint, config)
    # The key usage and spend are recorded under: the model, or (for a
    # passthrough routed by ?provider= with no model) a label for the endpoint.
    record_model = upstream_model or usage_model or ""

    if config is not None and record_model:
        _record_usage(provider_name, record_model, usage=None, config=config, final=False)

    logger.info("  upstream POST %s  model=%s  [streaming]", url, payload.get("model", "?"))

    # Translation path: open eagerly so a pre-stream upstream error surfaces as a
    # normal response, then pipe through the adapters.
    if not (outbound.is_identity and inbound.is_identity):
        try:
            upstream_resp = requests.post(url, headers=headers, json=body, stream=True, timeout=timeout)
        except requests.exceptions.Timeout:
            return _error(f"Upstream provider '{provider_name}' timed out after {timeout}s.",
                          status=504, code="timeout")
        except Exception as e:  # noqa: BLE001
            return _upstream_error(provider_name, e)
        if upstream_resp.status_code >= 400:
            content = upstream_resp.content
            ct = upstream_resp.headers.get("Content-Type", "application/json")
            upstream_resp.close()
            return Response(content, status=upstream_resp.status_code, content_type=ct)
        return _translated_stream_response(
            upstream_resp, outbound, inbound, provider_name, upstream_model, config,
            request_payload=payload, usage_model=record_model,
            charge_missing_usage=charge_missing_usage, toolcall=toolcall,
        )

    # Identity fast path: raw passthrough. The upstream is opened *eagerly*, as
    # on the translation path above, so a pre-stream error (429, 5xx, auth) comes
    # back as a real response with its real status instead of being wrapped in a
    # 200 text/event-stream carrying the provider's JSON error as its only
    # "chunk". Clients (and fusion's streaming-degradation branch, which tests
    # status_code < 400) cannot recognize the latter as a failure at all.
    try:
        upstream_resp = requests.post(url, headers=headers, json=body, stream=True, timeout=timeout)
    except requests.exceptions.Timeout:
        return _error(f"Upstream provider '{provider_name}' timed out after {timeout}s.",
                      status=504, code="timeout")
    except Exception as e:  # noqa: BLE001
        return _upstream_error(provider_name, e)
    if upstream_resp.status_code >= 400:
        content = upstream_resp.content
        status = upstream_resp.status_code
        ct = upstream_resp.headers.get("Content-Type", "application/json")
        upstream_resp.close()
        logger.warning(
            "[server:_proxy_streaming] provider=%s -> %d before any stream bytes",
            provider_name, status,
        )
        return Response(content, status=status, content_type=ct)

    tail = bytearray()
    meter = _DeltaMeter()  # output relayed, sizing a usage-less stream's estimate

    def _finish() -> None:
        with contextlib.suppress(Exception):
            upstream_resp.close()
        if config is not None and record_model:
            _record_stream_usage(provider_name, record_model, bytes(tail), config,
                                 request_payload=payload, streamed_output_tokens=meter.tokens,
                                 final=charge_missing_usage)

    finish = _OnceFinalizer(_finish)

    @stream_with_context
    def generate(r=upstream_resp):
        try:
            with r:
                first = True
                for chunk in _maybe_toolcall_relay(
                    _normalized_relay(
                        r.iter_content(chunk_size=None), endpoint, upstream_model, config,
                    ),
                    endpoint, toolcall, provider_name, upstream_model, config,
                ):
                    if chunk:
                        meter.feed_bytes(chunk)
                        if first:
                            logger.info(
                                "  upstream %d  first chunk: %s",
                                r.status_code,
                                chunk[:200],
                            )
                            first = False
                        yield chunk
                        tail.extend(chunk)
                        if len(tail) > _STREAM_TAIL_BYTES:
                            del tail[:-_STREAM_TAIL_BYTES]
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            logger.error(
                "[server:_proxy_streaming] provider=%s timed out mid-stream", provider_name
            )
            _demote_on_mid_stream_failure(provider_name, upstream_model, e)
            for frame in _stream_error_frames("Upstream stream timed out.", upstream_model):
                yield frame
        except Exception as e:
            logger.error(
                "[server:_proxy_streaming] provider=%s: %s", provider_name, e
            )
            traceback.print_exc()
            _demote_on_mid_stream_failure(provider_name, upstream_model, e)
            msg = str(e).replace('"', "'")
            for frame in _stream_error_frames(f"Upstream error: {msg}", upstream_model):
                yield frame
        finally:
            finish()

    resp = Response(generate(), content_type="text/event-stream")
    resp.call_on_close(finish)
    return resp


# ---------------------------------------------------------------------------
# Capability detection — what a request needs and whether a response delivered
# ---------------------------------------------------------------------------
# llmproxy can route around models that don't support a requested capability.
# Each capability has up to three pure detectors:
#   request-detector  : does this request need the capability?
#   strict-detector   : was the capability *mandatory* (so a 200 that ignores it
#                       is a genuine failure worth failing over)?  May be None.
#   response-validator: did a non-streaming 200 actually deliver it?  May be None.
# Capabilities without a response-validator rely on the upstream returning an
# HTTP error (which already triggers virtual-model failover) — there is no
# reliable 200-body signal that e.g. a non-vision model silently ignored an image.


def _request_has_tools(payload: dict) -> bool:
    """True when the request carries a non-empty ``tools`` array."""
    tools = payload.get("tools")
    return isinstance(tools, list) and len(tools) > 0


def _tool_use_forced(payload: dict) -> bool:
    """True when the request both provides tools and *forces* a tool call.

    Per the OpenAI spec a tool call is mandatory when ``tool_choice`` is the
    string ``"required"`` or an object selecting a specific function.  Under
    ``"auto"``/``"none"``/absent the model may legitimately answer without a
    tool call, so those are never treated as forced.
    """
    if not _request_has_tools(payload):
        return False
    tc = payload.get("tool_choice")
    if tc == "required":
        return True
    return isinstance(tc, dict) and tc.get("type") == "function"


def _response_has_tool_call(body_bytes: bytes) -> bool:
    """Whether a non-streaming chat completion body contains a tool/function call.

    Safe default is ``True`` (i.e. "can't confirm a failure"): malformed JSON or
    an unexpected shape must never trigger a spurious failover that discards a
    possibly-valid 200.  Returns ``False`` only when the body is well-formed and
    definitively has no tool call.
    """
    try:
        data = json.loads(body_bytes)
    except Exception:
        return True
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list):
        return True
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message") or ch.get("delta") or {}
        if isinstance(msg, dict) and (msg.get("tool_calls") or msg.get("function_call")):
            return True
    return False


def _request_has_image(payload: dict) -> bool:
    """True when any message includes an image content part (vision request)."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and (
                part.get("type") == "image_url" or "image_url" in part
            ):
                return True
    return False


def _request_wants_reasoning(payload: dict) -> bool:
    """True when the request asks for reasoning (``reasoning_effort``/``reasoning``)."""
    return payload.get("reasoning_effort") is not None or payload.get("reasoning") is not None


def _request_wants_json(payload: dict) -> bool:
    """True when the request forces a JSON response via ``response_format``."""
    rf = payload.get("response_format")
    return isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")


def _response_is_json(body_bytes: bytes) -> bool:
    """Whether the assistant message content of a 200 parses as JSON.

    Safe default ``True`` on any uncertainty (malformed/odd shape) so we never
    fail over a response we can't actually prove is non-JSON.
    """
    try:
        data = json.loads(body_bytes)
    except Exception:
        return True
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        return True
    first = choices[0]
    if not isinstance(first, dict):
        return True
    content = (first.get("message") or {}).get("content")
    if not isinstance(content, str):
        return True
    try:
        json.loads(content)
        return True
    except Exception:
        return False


# capability -> (request_detector, strict_detector | None, response_validator | None)
_CAPABILITIES: dict[str, tuple] = {
    "tools": (_request_has_tools, _tool_use_forced, _response_has_tool_call),
    "vision": (_request_has_image, None, None),
    "reasoning": (_request_wants_reasoning, None, None),
    "json": (_request_wants_json, _request_wants_json, _response_is_json),
}


# Normalized maps derived from the merged routing config. The merge itself
# is cached, so the same merged object means the same inputs: keying on its
# identity shares one normalization across every virtual-model scan of a big
# listing instead of re-lowercasing thousands of entries per scan.
_norm_maps_cache: dict[str, dict] = {}


def _normalized_from_merged(kind: str, config: dict, build) -> dict:
    """Build (or reuse) a map derived from the merged routing config."""
    merged = _merged_routing_config(config)
    slot = _norm_maps_cache.get(kind)
    if slot is not None and slot.get("ref") is merged:
        return slot["value"]
    value = build(merged)
    _norm_maps_cache[kind] = {"ref": merged, "value": value}
    return value


def _model_capabilities(config: dict) -> dict[str, set[str]]:
    """Return config['model_capabilities'] as a lowercased map key -> set of caps.

    Defensive against user-edited config: missing/None/non-dict → {}, and any
    malformed entry is logged once and skipped rather than raising.
    """
    return _normalized_from_merged("capabilities", config, _build_capability_map)


def _build_capability_map(merged: dict) -> dict[str, set[str]]:
    raw = merged.get("model_capabilities")
    if not isinstance(raw, dict):
        if raw is not None:
            logger.warning(
                "config['model_capabilities'] must be a dict; got %s — ignoring.",
                type(raw).__name__,
            )
        return {}
    result: dict[str, set[str]] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, list):
            logger.warning(
                "config['model_capabilities']: invalid entry %r: %r — skipping.", key, val
            )
            continue
        caps = {c.lower() for c in val if isinstance(c, str) and c.lower() in _CAPABILITIES}
        result[key.lower()] = caps
    return result


@cache
def _model_fact_keys(provider_name: str, upstream_id: str) -> tuple[str, ...]:
    """The id forms a per-model fact may be filed under, most specific first.

    Qualified and bare are how an override or a provider listing keys things;
    normalized is how the LEARNED layer keys what belongs to the weights rather
    than to one provider, so a single entry answers for every spelling.

    Pure in its arguments; a listing build re-derives the same few thousand
    key tuples tens of thousands of times, so they are shared process-wide.
    """
    forms = [f"{provider_name}/{upstream_id}".lower(), upstream_id.lower()]
    try:
        from .flagship import normalize_model_id
        forms.append(normalize_model_id(upstream_id))
    except Exception as e:  # noqa: BLE001 — a lookup must never fail a request
        print(f"[server:_model_fact_keys] {e}")
        traceback.print_exc()
    return tuple(dict.fromkeys(f for f in forms if f))


def _is_variant_id(upstream_id: str) -> bool:
    """Whether this id names a billing/routing variant of another model.

    Thin wrapper so a lookup can never fail a request on an import or a regex:
    an unknown answer here simply means "treat it as an ordinary id", which is
    the pre-existing behaviour.
    """
    try:
        from .flagship import has_variant_suffix
        return has_variant_suffix(upstream_id)
    except Exception as e:  # noqa: BLE001 — a lookup must never fail a request
        print(f"[server:_is_variant_id] {e}")
        traceback.print_exc()
        return False


def _lookup_model_fact(mapping: dict, provider_name: str, upstream_id: str):
    """Find a per-model fact by qualified id, bare id, then normalized model.

    The first two are how a hand-written override or a provider listing keys
    things. The third is how the LEARNED layer keys what belongs to the weights
    rather than to a provider: one entry under ``glm53flash`` answers for
    ``z-ai/glm-5.3-flash``, ``zai/glm-5.3-flash``, ``zai-org/glm-5.3-flash`` and
    the bare spelling alike. Without this last form those entries would be
    written and never read, since none of them is a literal id anyone uses.

    Tried last, so an explicit entry for this exact model on this exact provider
    always beats a fact inherited from the same weights elsewhere.
    """
    if not mapping:
        return None
    for form in _model_fact_keys(provider_name, upstream_id):
        hit = mapping.get(form)
        if hit is not None:
            return hit
    return None


def _lookup_capabilities(
    cap_map: dict[str, set[str]], provider_name: str, upstream_id: str
) -> set[str]:
    """Every capability known for this model, across all three id forms.

    Unlike ``_lookup_model_fact``, which stops at the first hit, this UNIONS the
    qualified, bare and normalized entries. A capability set is evidence rather
    than a setting: the per-provider listing says what this gateway documents,
    the normalized entry says what these weights are known to do anywhere, and
    neither retracts the other.

    First-match-wins was wrong here in a way that actively hurt. A gateway
    publishing a partial ``supported_parameters`` shadowed the joined entry, so
    ``_capability_state`` returned KNOWN_INCAPABLE — ranking the model BELOW an
    untagged one for a capability it demonstrably has.

    ONE EXCEPTION, for ids naming a billing or routing variant. When the id
    carries a variant suffix (``:free``, ``:batch``, ...) and this map holds an
    exact entry for it, that entry is returned alone rather than unioned with
    the normalized key. A provider listing both ``z-ai/glm-5.2`` and
    ``z-ai/glm-5.2:free`` is discriminating between two routing targets, not
    being terse about one, so the union would hand the free variant its paid
    sibling's tool support — which is how a model that cannot call tools
    reached the flagship tier and then 404'd at request time. Every
    non-variant id keeps the union, so the regression described above stays
    prevented: terseness still cannot retract what another provider asserted.
    """
    if not cap_map:
        return set()
    if _is_variant_id(upstream_id):
        # Name the exact forms rather than slicing _model_fact_keys, whose
        # ordering and de-duplication are not this function's to depend on.
        for form in (f"{provider_name}/{upstream_id}".lower(), upstream_id.lower()):
            hit = cap_map.get(form)
            if hit:
                return set(hit)
    out: set[str] = set()
    for form in _model_fact_keys(provider_name, upstream_id):
        hit = cap_map.get(form)
        if hit:
            out |= set(hit)
    return out


def _model_has_capability(provider_name: str, upstream_id: str, cap: str, cap_map: dict[str, set[str]]) -> bool:
    """Whether this model is known to support *cap*, across all three id forms.

    A capability this target has been observed refusing is never reported, so a
    model that 404'd on a tool call drops out of ``llmproxy/tools`` as well as
    out of the ordering.
    """
    if cap in _learned_capability_gaps(provider_name, upstream_id):
        return False
    return cap in _lookup_capabilities(cap_map, provider_name, upstream_id)


def _needed_capabilities(payload: dict) -> set[str]:
    """The set of capabilities this request needs, per the request-detectors."""
    return {cap for cap, (detect, _s, _v) in _CAPABILITIES.items() if detect(payload)}


# Capability metadata is sparse: the shipped sidecar tags a minority of the
# believed-free pool, and the untagged remainder includes some of the strongest
# tool-callers available. Scoring "no entry" the same as "entry that omits this
# capability" would bury those models behind weaker tagged ones on exactly the
# requests they are best at, so the three states are kept distinct.
_CAP_KNOWN_CAPABLE = 1
_CAP_UNKNOWN = 0
_CAP_KNOWN_INCAPABLE = -1


def _capability_state(
    provider_name: str, upstream_id: str, cap: str, cap_map: dict[str, set[str]]
) -> int:
    """Three-valued capability lookup for one model and one capability.

    Returns ``_CAP_KNOWN_CAPABLE`` when the model is tagged with *cap*,
    ``_CAP_KNOWN_INCAPABLE`` when it carries capability metadata that omits
    *cap*, and ``_CAP_UNKNOWN`` when it carries no metadata at all.

    The middle case is the point. ``_model_has_capability`` collapses "unknown"
    and "known to lack it" into one False, which is correct for the places that
    need a yes/no answer (advertising ``supported_parameters``, building the
    explicitly capability-scoped ``llmproxy/<cap>`` pools) but wrong for
    *ordering*, where an untagged model deserves to sit between a confirmed
    match and a confirmed mismatch rather than tied with the mismatch.
    """
    # An observed refusal outranks every listing. A provider saying it supports
    # tools and then refusing to route one is not ambiguous evidence: the
    # request already failed against this exact target.
    if cap in _learned_capability_gaps(provider_name, upstream_id):
        return _CAP_KNOWN_INCAPABLE
    # A target that keeps producing invalid tool calls is treated as unable to
    # do tools for its cooldown (see _note_toolcall_result): dropped from the
    # ranked pool on tool requests and walked last by the virtual dispatcher.
    if cap == "tools" and _toolcall_demoted(provider_name, upstream_id):
        return _CAP_KNOWN_INCAPABLE
    caps = _lookup_capabilities(cap_map, provider_name, upstream_id)
    if not caps:
        return _CAP_UNKNOWN
    return _CAP_KNOWN_CAPABLE if cap in caps else _CAP_KNOWN_INCAPABLE


def _drop_known_incapable(
    candidates: list[tuple[str, dict, str]],
    needed: set[str],
    cap_map: dict[str, set[str]],
) -> tuple[list[tuple[str, dict, str]], int]:
    """Remove candidates KNOWN to lack a needed capability. Never empties the pool.

    Ordering alone cannot express a hard requirement: ``_order_by_capability``
    only sorts, so a model that cannot call tools stays selectable and any later
    pass that re-sorts — affinity, favourites — can put it back in front. A
    model that positively cannot do the job should not be *selected* at all, in
    any virtual pool, free or otherwise.

    What makes that safe is the three-valued state. Only ``KNOWN_INCAPABLE`` is
    dropped: there is evidence the model lacks the capability. ``UNKNOWN`` is
    kept, because capability metadata is sparse and untagged models include some
    of the strongest tool-callers available — dropping those is what would turn
    a thin pool into a hard 503.

    The virtual-model dispatcher does not discard what this removes: it walks
    the dropped candidates last, after the pool and its fallback tail, so the
    later reordering passes cannot promote them but they are still tried
    before the request fails.

    Returns ``(survivors, dropped_count)``. When EVERY candidate is known
    incapable the pool is returned unchanged: a request that is attempted and
    fails over is strictly better than a 503 with no upstream call made, and a
    capability map can be wrong. A no-op when *needed* is empty.
    """
    if not needed or not candidates:
        return candidates, 0
    survivors = [
        c for c in candidates
        if not any(
            _capability_state(c[0], c[2], cap, cap_map) == _CAP_KNOWN_INCAPABLE
            for cap in needed
        )
    ]
    if not survivors:
        return candidates, 0
    return survivors, len(candidates) - len(survivors)


def _apply_capability_gate(
    candidates: list[tuple[str, dict, str]],
    needed: set[str],
    cap_map: dict[str, set[str]],
    label: str,
) -> tuple[list[tuple[str, dict, str]], int]:
    """Drop known-incapable candidates, then order the survivors capable-first.

    The two passes belong together at every call site, so they are wrapped here
    rather than repeated. Logs the drop: a pool that silently shrank is hard to
    debug, and this is the pass most likely to be blamed for a 503 it did not
    cause.
    """
    kept, dropped = _drop_known_incapable(candidates, needed, cap_map)
    if dropped:
        logger.info(
            "  [%s] capability gate dropped %d candidate(s) known to lack %s",
            label, dropped, "+".join(sorted(needed)),
        )
    return _order_by_capability(kept, needed, cap_map), dropped


def _order_by_capability(
    candidates: list[tuple[str, dict, str]],
    needed: set[str],
    cap_map: dict[str, set[str]],
) -> list[tuple[str, dict, str]]:
    """Stable-sort candidates so those satisfying the most needed caps come first.

    Ranks on the summed three-valued state across *needed* (see
    ``_capability_state``), so the order is: models tagged for every needed
    capability, then untagged models, then models whose metadata says they lack
    one.  Python's ``sorted`` is stable, so candidates on equal footing keep the
    order the earlier passes gave them.

    Never drops candidates — incomplete capability metadata must not turn a
    request into a hard 503.  A no-op when *needed* is empty.
    """
    if not needed:
        return candidates

    def satisfied(c: tuple[str, dict, str]) -> int:
        pn, _cfg, uid = c
        return sum(_capability_state(pn, uid, cap, cap_map) for cap in needed)

    return sorted(candidates, key=satisfied, reverse=True)


# ---------------------------------------------------------------------------
# Context-window fit
# ---------------------------------------------------------------------------
# Until now nothing in routing knew how big a model's context window was:
# ``context_length`` was normalized for the /v1/models listing and thrown away.
# An agentic conversation that outgrew a candidate got a 400
# ``context_length_exceeded``, which is non-transient, so it failed straight over
# to the next candidate — chosen with no regard for context, and so 400-ing too.
# A long session walked the whole pool and ended on the last 400 or a 503,
# precisely when the work was most valuable.

# The ~4-chars/token estimate runs low on agent traffic: code, JSON tool schemas
# and diffs tokenize nearer 3 chars/token, and the estimate ignores per-message
# role framing. Inflate before comparing against an advertised window.
_CONTEXT_SAFETY_FACTOR: float = 1.30
# Output tokens reserved when a request does not cap itself, so a model that
# "just barely fits" the prompt does not 400 on the completion. Sized for a
# tool-calling agent's turn (a call plus a short rationale), not for prose.
_CONTEXT_OUTPUT_RESERVE: int = 4096

# Built-in context windows for free routing targets whose provider publishes
# none in its /models listing. These are the models that actually serve the
# free virtuals (llmproxy/flagship__free, llmproxy/free) in practice, so without
# an entry here context-aware routing was blind for nearly all free traffic.
# Each value is the window the same weights are listed with by the providers
# that do report one (the consensus value, read from a live /v1/models listing
# on 2026-12-04). A free variant can be capped below its parent; that errs on
# the side of keeping a candidate, which is the safe direction because context
# fit drops only models KNOWN to be too small. ``config['model_context']``
# overrides any entry here, and a provider that starts reporting its own window
# wins over this table too.
_DEFAULT_MODEL_CONTEXT: dict[str, int] = {
    "tokenrouter/deepseek/deepseek-v4.1-flash-1017-free": 1048576,
    "opencode-console/deepseek-v4.1-flash-free": 1048576,
    "tokenharbor/deepseek-v4.1-flash:free": 1048576,
    "aihubmix/coding-glm-5.3-free": 1048576,
    "aihubmix/coding-kimi-k3-free": 1048576,
    "teamorouter/gemini-4-hydrogen-free": 1048576,
}


def _get_model_context(config: dict) -> dict[str, int]:
    """Return ``config['model_context']`` as a lowercased map of id -> positive int.

    Keys take either form used elsewhere in the config: a bare upstream id
    (``"llama-3.3-70b"``) or a qualified one (``"groq/llama-3.3-70b"``).
    Defensive against a hand-edited config: a missing, None or non-dict value
    yields ``{}``, and a malformed entry is logged once and skipped rather than
    raising.
    """
    raw = config.get("model_context")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning(
            "config['model_context'] must be a dict; got %s — ignoring.",
            type(raw).__name__,
        )
        return {}
    out: dict[str, int] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or key.startswith("_"):
            continue
        window = _coerce_context_length(value)
        if window is None:
            logger.warning(
                "config['model_context'][%r] must be a positive integer; got %r — ignoring.",
                key, value,
            )
            continue
        out[key.lower()] = window
    return out


def _model_context_window(
    provider_name: str,
    upstream_id: str,
    ctx_map: dict[str, int],
    discovered: dict[str, int],
    inferred: dict[str, int] | None = None,
) -> int | None:
    """One model's context window, most authoritative source first.

    1. ``config['model_context']`` (bare or qualified id). Config wins
       deliberately: several OpenAI-compatible gateways report their *output*
       cap in ``context_length``, so this exists to correct one that misreports.
    2. The provider's own /models listing (*discovered*).
    3. The built-in ``_DEFAULT_MODEL_CONTEXT`` table for known free targets.
    4. A window borrowed from other providers listing the same weights
       (*inferred*, defaulting to the live ``_model_context_inferred`` map).

    Returns None when nothing is known, which callers must treat as neutral.
    """
    return _model_context_window_source(
        provider_name, upstream_id, ctx_map, discovered, inferred)[0]


# Where a context window came from (see _model_context_window_source).
CONTEXT_SOURCE_CONFIG = "config"
CONTEXT_SOURCE_PROVIDER = "provider"
CONTEXT_SOURCE_TABLE = "table"
CONTEXT_SOURCE_INFERRED = "inferred"

# A reported window below this is as likely to be an output cap misreported as
# ``context_length`` (8192 and 4096 are the usual culprits) as a real window.
# Such a value, and any borrowed one, may DEMOTE a candidate but never drop it
# or justify a context_length_exceeded 400.
_SUSPECT_CONTEXT_WINDOW: int = 16384


def _model_context_window_source(
    provider_name: str,
    upstream_id: str,
    ctx_map: dict[str, int],
    discovered: dict[str, int],
    inferred: dict[str, int] | None = None,
) -> tuple[int | None, str | None]:
    """``(window, source)`` for one model; ``(None, None)`` when unknown.

    Same precedence as ``_model_context_window``. *source* is one of the
    ``CONTEXT_SOURCE_*`` names, which context fit uses to decide whether a
    window is trustworthy enough to drop a candidate on.
    """
    bare = ctx_map.get(upstream_id.lower())
    if bare is not None:
        return bare, CONTEXT_SOURCE_CONFIG
    qualified = f"{provider_name}/{upstream_id}".lower()
    if qualified in ctx_map:
        return ctx_map[qualified], CONTEXT_SOURCE_CONFIG
    found = discovered.get(qualified)
    if found is not None:
        return found, CONTEXT_SOURCE_PROVIDER
    found = _DEFAULT_MODEL_CONTEXT.get(qualified)
    if found is not None:
        return found, CONTEXT_SOURCE_TABLE
    if inferred is None:
        inferred = _model_context_inferred
    found = inferred.get(qualified)
    if found is not None:
        return found, CONTEXT_SOURCE_INFERRED
    return None, None


def _context_window_droppable(window: int, source: str | None) -> bool:
    """Whether a window is trusted enough to DROP a candidate (or 400) on.

    Config always is: it is the operator's correction. A provider-reported or
    built-in-table window is, unless it is small enough to be a misreported
    output cap. A borrowed window never is: the free variant it was borrowed for
    may differ, so it may only demote.
    """
    if source == CONTEXT_SOURCE_CONFIG:
        return True
    if source in (CONTEXT_SOURCE_PROVIDER, CONTEXT_SOURCE_TABLE):
        return window >= _SUSPECT_CONTEXT_WINDOW
    return False


def _estimate_context_tokens(payload: dict) -> int:
    """Rough token estimate for everything that occupies the context window.

    Builds on ``_estimate_payload_tokens`` (message text) and adds what an
    agentic request actually spends its window on: the serialized ``tools``
    array, assistant ``tool_calls`` arguments, and ``tool``-role result bodies.

    Deliberately separate from ``_estimate_payload_tokens`` rather than an
    extension of it: that function drives reasoning-tier triage and its
    thresholds are calibrated against message text alone, so widening it in
    place would silently re-tier every request in the proxy.
    """
    base = _estimate_payload_tokens(payload)
    try:
        extra = 0
        tools = payload.get("tools")
        if isinstance(tools, list) and tools:
            extra += len(json.dumps(tools, separators=(",", ":")))
        for msg in payload.get("messages", []):
            if not isinstance(msg, dict):
                continue
            for call in msg.get("tool_calls") or []:
                if isinstance(call, dict):
                    extra += len(json.dumps(call, separators=(",", ":")))
        return base + extra // 4
    except Exception as e:  # noqa: BLE001 — a size hint must never fail a request
        print(f"[server:_estimate_context_tokens] {e}")
        traceback.print_exc()
        return base


def _required_context_tokens(payload: dict, config: dict | None = None) -> int:
    """Tokens this request needs a candidate's window to hold, with headroom.

    The comparison is conservative in one direction only, because the costs are
    asymmetric: overestimating demotes a model that would have fit, which costs
    one suboptimal but *working* pick, while underestimating relays a request
    that 400s and walks the pool. An asymmetric margin is the right answer to
    asymmetric costs.
    """
    factor = _config_float("context_safety_factor", _CONTEXT_SAFETY_FACTOR, config)
    reserve = _config_int("context_output_reserve", _CONTEXT_OUTPUT_RESERVE, config)
    budget = payload.get("max_completion_tokens") or payload.get("max_tokens")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        budget = 0
    return int(_estimate_context_tokens(payload) * max(1.0, factor)) + max(budget, reserve)


def _hard_context_tokens(payload: dict, config: dict | None = None) -> int:
    """The UNBUFFERED tokens a request needs: its prompt plus a modest output reserve.

    ``_required_context_tokens`` inflates the prompt by the safety factor and
    reserves the client's whole ``max_tokens``, which is right for choosing
    between candidates (a wrong guess there costs one suboptimal pick) and wrong
    for refusing one outright: a 96k-token prompt against a 128k window, or a
    50k prompt with ``max_tokens: 65536``, would be rejected though it fits.
    Dropping a candidate and the context_length_exceeded 400 use this figure
    instead: the raw estimate plus at most ``context_output_reserve`` tokens of
    output (less when the client caps itself lower).
    """
    reserve = _config_int("context_output_reserve", _CONTEXT_OUTPUT_RESERVE, config)
    budget = payload.get("max_completion_tokens") or payload.get("max_tokens")
    if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
        reserve = min(reserve, budget)
    return _estimate_context_tokens(payload) + max(0, reserve)


def _order_by_context_fit(
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    ctx_map: dict[str, int],
    discovered: dict[str, int],
    config: dict | None = None,
) -> list[tuple[str, dict, str]]:
    """Stable-sort candidates so models *known* to be too small sort last.

    Structurally identical to ``_order_by_capability``: it reorders and never
    drops, because a model with a wrong or missing ``context_length`` must not be
    able to turn a request into a hard 503. Three-valued rather than a score — a
    candidate is demoted only when its window is *known* and smaller than the
    request needs, and an unknown window is neutral and keeps its incoming
    position.

    Returns *candidates* unchanged (the same object) when nothing is known to
    overflow, which is the common case. That identity is what lets the pass run
    last, after favorites, without disturbing any other pass's ranking.
    """
    if not candidates or len(candidates) < 2:
        return candidates
    needed = _required_context_tokens(payload, config)

    def too_small(c: tuple[str, dict, str]) -> bool:
        window = _model_context_window(c[0], c[2], ctx_map, discovered)
        return window is not None and window < needed

    if not any(too_small(c) for c in candidates):
        return candidates
    return sorted(candidates, key=too_small)


def _context_aware_routing_enabled(config: dict | None = None) -> bool:
    """Whether virtual-model routing filters candidates by context window.

    On by default since the free routes gained known windows: a conversation
    that has outgrown a model used to be sent to it anyway, 400, and walk the
    whole pool. ``server.context_aware_routing: false`` in the config still
    turns it off.
    """
    return _config_bool("context_aware_routing", True, config)


def _apply_context_fit(
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    ctx_map: dict[str, int],
    discovered: dict[str, int],
    config: dict | None = None,
    inferred: dict[str, int] | None = None,
    prefer_known: bool = False,
    stats: dict | None = None,
) -> tuple[list[tuple[str, dict, str]], list[tuple[str, dict, str]], int]:
    """Split candidates into ``(kept, dropped, demoted_count)`` by context window.

    Two thresholds, because the two outcomes have very different costs:

    - **Dropped**: a candidate whose window is trusted (``_context_window_droppable``)
      and smaller than the UNBUFFERED need (``_hard_context_tokens``). It could
      only answer with a non-transient 400, so trying it costs a round trip.
    - **Demoted**: a candidate smaller than the BUFFERED need
      (``_required_context_tokens``: safety factor plus the full output budget),
      or one below the unbuffered need whose window is only borrowed or looks
      like a misreported output cap. It is still tried, after the rest.

    - **Tight**: a trusted window that holds the raw prompt but not the output
      reserve. Kept, behind the demoted ones, in its own cost tier; counted in
      ``stats["tight"]`` when *stats* is given. Only a window smaller than the
      raw prompt itself is dropped.

    Kept order: known to fit, then unknown windows (a gamble once a request is
    big enough to overflow something), then demoted, then tight. Order within
    each band is preserved, so the earlier ranking passes still decide among
    the models that fit.

    Returns *candidates* itself (with no drops and no demotions) when nothing
    overflows, which is the common case, so the pass costs the earlier passes
    nothing on ordinary requests. *prefer_known* still moves unknown windows
    behind known fits in that case; the caller sets it for a fallback tail once
    the primary pool has shown the request is big.
    """
    if not candidates:
        return candidates, [], 0
    needed = _required_context_tokens(payload, config)
    hard = _hard_context_tokens(payload, config)
    raw = _estimate_context_tokens(payload)
    fits: list[tuple[str, dict, str]] = []
    unknown: list[tuple[str, dict, str]] = []
    demoted: list[tuple[str, dict, str]] = []
    tight: list[tuple[str, dict, str]] = []
    dropped: list[tuple[str, dict, str]] = []
    for c in candidates:
        window, source = _model_context_window_source(
            c[0], c[2], ctx_map, discovered, inferred)
        if window is None:
            unknown.append(c)
        elif window < hard and _context_window_droppable(window, source):
            # Holds the raw prompt but not the output reserve: room for a short
            # answer only. Kept as a last resort INSIDE its own band and cost
            # tier, so a tight free route is still tried before any paid route
            # (and a tight primary before the fallback tail).
            if window >= raw:
                tight.append(c)
            else:
                dropped.append(c)
        elif window < needed or window < hard:
            demoted.append(c)
        else:
            fits.append(c)
    if stats is not None:
        stats["tight"] = stats.get("tight", 0) + len(tight)
    if not dropped and not demoted and not tight and not (prefer_known and fits and unknown):
        return candidates, [], 0
    dropped_ids = {id(c) for c in dropped}
    kept = [c for c in candidates if id(c) not in dropped_ids]
    return (_context_band_order(kept, fits, unknown, config, tight=tight),
            dropped, len(demoted))


def _context_band_order(
    kept: list[tuple[str, dict, str]],
    fits: list[tuple[str, dict, str]],
    unknown: list[tuple[str, dict, str]],
    config: dict | None,
    tight: list[tuple[str, dict, str]] | None = None,
) -> list[tuple[str, dict, str]]:
    """Fits, then unknown, then demoted, then tight, WITHIN each run of one cost tier.

    Context confidence must never outrank cost: in the loadbalanced waterfall
    (free, then local, then opt-in paid) a paid model known to fit must not jump
    ahead of a free one whose window is merely unknown, because the paid one
    would succeed and bill while the free one went untried. So *kept* (already
    in ranking order) is cut into contiguous runs of the same ``_cost_tier`` and
    only reordered inside each run.
    """
    cfg = config if config is not None else load_config()
    fit_ids = {id(c) for c in fits}
    unknown_ids = {id(c) for c in unknown}
    tight_ids = {id(c) for c in tight or ()}

    def band(c) -> int:
        if id(c) in fit_ids:
            return 0
        if id(c) in unknown_ids:
            return 1
        return 3 if id(c) in tight_ids else 2

    def tier(c) -> int:
        try:
            return _cost_tier(c[0], c[2], c[1], cfg)
        except Exception as e:  # noqa: BLE001 - ordering must never fail a request
            logger.debug("[server:_context_band_order] %s", e)
            return _TIER_FREE

    out: list[tuple[str, dict, str]] = []
    run: list[tuple[str, dict, str]] = []
    run_tier = None
    for c in kept:
        t = tier(c)
        if run and t != run_tier:
            out.extend(sorted(run, key=band))
            run = []
        run_tier = t
        run.append(c)
    out.extend(sorted(run, key=band))
    return out


def _context_overflows_any(
    pools: list[list[tuple[str, dict, str]]],
    payload: dict,
    ctx_map: dict[str, int],
    discovered: dict[str, int],
    config: dict | None = None,
) -> bool:
    """Whether the request exceeds some known window anywhere in *pools*.

    Decides once, for the primary pool and both fallback tails alike, whether
    the request is big enough that an unknown window should go behind the
    known fits in every band (``prefer_known``).
    """
    needed = _required_context_tokens(payload, config)
    for pool in pools:
        for pn, _pc, um in pool:
            window = _model_context_window(pn, um, ctx_map, discovered)
            if window is not None and window < needed:
                return True
    return False


def _context_length_exceeded(model_full: str, needed: int, largest: int | None) -> Response:
    """One OpenAI-style ``context_length_exceeded`` 400 for a request nothing can hold.

    Sent instead of walking the pool when every candidate's window is known
    and too small, so the client gets a clean signal to compact its history
    rather than a string of upstream 400s ending in a 503.
    """
    limit = f" The largest window in the pool is {largest} tokens." if largest else ""
    body = {
        "error": {
            "message": (
                f"This request needs about {needed} tokens of context (estimate, "
                f"including output room), more than any '{_display_id(model_full)}' "
                f"candidate can hold.{limit} Shorten or compact the conversation."
            ),
            "type": "invalid_request_error",
            "param": "messages",
            "code": "context_length_exceeded",
        }
    }
    return _error_body_response(body, 400)


def _virtual_context_length(
    candidates: list[tuple[str, dict, str]],
    config: dict | None = None,
    model_id: str | None = None,
) -> int | None:
    """The context window to advertise for a virtual model's pool.

    The LARGEST known window among the pool's eligible members while
    context-aware routing is on (the default): a request that needs more than a
    smaller member holds is routed only to members that can take it, so the
    client can use the pool's full capacity, and a request whose raw prompt is
    beyond even the largest gets a clean ``context_length_exceeded``. With
    routing turned off a big request may land on any member, the fallback tail
    included, so the SMALLEST known window is the only honest answer then.
    None when no member's window is known.

    *model_id* (the virtual's id) makes the pool match what routing would
    actually walk: paid members of ``loadbalanced`` are left out unless
    ``server.allow_implicit_paid`` is on, and the fallback tail
    (``_virtual_fallback_candidates``) counts toward the minimum when routing
    is off. With routing on, the tail is left out of the maximum on purpose:
    advertising less than the router can reach only makes a client compact a
    little early, while advertising a window that only some last-resort tail
    member has would invite prompts the endpoint's own pool cannot serve.

    Only windows the operator configured or a provider reported (and that do
    not look like a misreported output cap) count when any exist. A built-in
    table or borrowed window is a best guess for a free variant that may be
    capped lower, and one such member must not raise the figure a client
    compacts against above what the rest of the pool really holds. When no
    member has a reported window, the guesses are all there is, so they are
    used.
    """
    cfg = config if config is not None else load_config()
    ctx_map = _get_model_context(cfg)
    discovered = _get_model_context_snapshot()
    routing_on = _context_aware_routing_enabled(cfg)
    primary = list(candidates)
    tail: list[tuple[str, dict, str]] = []
    if model_id:
        try:
            if _is_loadbalanced_model(model_id) and not _allow_implicit_paid(cfg):
                primary = [c for c in primary
                           if _cost_tier(c[0], c[2], c[1], cfg) != _TIER_PAID]
            if not routing_on or not primary:
                f_free, f_local = _virtual_fallback_candidates(model_id)
                seen = {(pn, um) for pn, _pc, um in primary}
                tail = [c for c in f_free + f_local if (c[0], c[2]) not in seen]
        except Exception as e:  # noqa: BLE001 - metadata must never fail a listing
            logger.debug("[server:_virtual_context_length] %s: %s", model_id, e)

    def windows(pool) -> tuple[list[int], list[int]]:
        reported: list[int] = []
        guessed: list[int] = []
        for pn, _cfg, um in pool:
            window, source = _model_context_window_source(pn, um, ctx_map, discovered)
            if window is None:
                continue
            if source == CONTEXT_SOURCE_CONFIG or (
                source == CONTEXT_SOURCE_PROVIDER and window >= _SUSPECT_CONTEXT_WINDOW
            ):
                reported.append(window)
            else:
                guessed.append(window)
        return reported, guessed

    if not routing_on:
        # Any member may receive any prompt: the smallest known window is the
        # only safe figure, whatever its source.
        reported, guessed = windows(primary + tail)
        known = reported + guessed
        return min(known) if known else None
    reported, guessed = windows(primary)
    if not reported and not guessed:
        reported, guessed = windows(tail)
    if not reported and not guessed:
        return None
    return max(reported or guessed)


# Token thresholds for mapping a request's estimated input size to a reasoning
# tier when routing the GENERAL virtuals (llmproxy__free / llmproxy__local).
# Small, quick prompts prefer fast (exploratory) models; long or deliberately
# "thinking" requests prefer deep models. Configurable here rather than in JSON
# because they are routing heuristics, not per-deployment policy.
_TIER_SMALL_MAX_TOKENS: int = 1500
_TIER_MEDIUM_MAX_TOKENS: int = 8000


def _estimate_payload_tokens(payload: dict) -> int:
    """Rough token estimate (~4 chars/token) over a canonical request's text."""
    chars = 0
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(p.get("text", "")) for p in content if isinstance(p, dict))
    return chars // 4


def _wants_thinking(payload: dict) -> bool:
    """True when the request explicitly asks for extra reasoning effort.

    Recognizes the OpenAI-style ``reasoning_effort`` ("medium"/"high") and a
    truthy ``reasoning`` field. A request that wants thinking is routed toward
    deep-tier models regardless of its size.
    """
    eff = payload.get("reasoning_effort")
    if isinstance(eff, str) and eff.lower() in ("medium", "high"):
        return True
    return bool(payload.get("reasoning"))


# Routing decision sources. The tier sources explain *which reasoning tier* a
# request was aimed at; the route sources explain *which ordering passes* moved
# the pool before a candidate was picked. Both are reported on the response so a
# pick can be explained after the fact instead of reverse-engineered from logs.
ROUTE_SOURCE_CAPACITY = "capacity"
ROUTE_SOURCE_LOADBALANCED = "loadbalanced"
ROUTE_SOURCE_CYCLING = "cycling"
ROUTE_SOURCE_FLAGSHIP_RANK = "flagship_scored"
ROUTE_SOURCE_REQUEST_FIT = "request_fit"
ROUTE_SOURCE_CAPABILITY = "capability"
ROUTE_SOURCE_FAVORITE = "favorite"
ROUTE_SOURCE_AFFINITY = "cache_affinity"
ROUTE_SOURCE_CONTEXT_FIT = "context_fit"
ROUTE_SOURCE_OVERSIZE = "oversize"
ROUTE_SOURCE_FAILOVER = "failover"

TIER_SOURCE_EXPLICIT = "explicit_reasoning_effort"
TIER_SOURCE_PROMPT_SIZE = "prompt_size"
TIER_SOURCE_TOOL_SIGNALS = "tool_signals"


def _tool_signal_routing_enabled(config: dict | None = None) -> bool:
    """Whether tool-result signals may adjust the prompt-size tier.

    Operators who want strictly size-based triage can set
    ``server.tool_signal_routing`` to false; the default is on.
    """
    try:
        cfg = config if config is not None else load_config()
        return bool(cfg.get("server", {}).get("tool_signal_routing", True))
    except Exception:  # noqa: BLE001 — routing must never fail on config shape
        return True


# — configuration accessors for the routing and streaming hardening knobs —
#
# All of these read through ``server.*`` with a default that reproduces the
# behavior llmproxy had before the knob existed, so an untouched config is
# bit-for-bit unchanged. They follow ``_tool_signal_routing_enabled`` above:
# tolerant of a hand-edited config, and never able to fail a request on a
# malformed value.

# Overall wall-clock budget for one virtual-model request's candidate walk.
# ``_VIRTUAL_CANDIDATE_TIMEOUT`` is per *candidate*, so a pool of N slow
# upstreams can currently burn N x 60s before the client sees anything. 0
# disables the deadline, which is the default and today's behavior.
_DEFAULT_CYCLE_DEADLINE_S: float = 0.0
# Below this much remaining budget, starting another candidate is pointless — a
# two-second window buys a TCP connect and nothing else — so the loop stops.
_MIN_CANDIDATE_TIMEOUT_S: float = 5.0
# Ceilings on the pre-commit buffer (see ``_open_stream_window``). Both are
# small: the window exists to see past a role preamble, not to buffer an answer.
_DEFAULT_PRECOMMIT_MAX_BYTES: int = 8192
_DEFAULT_PRECOMMIT_MAX_SECONDS: float = 2.0
# One patience setting for every virtual-model pool: how long a candidate may go
# without producing bytes before it is abandoned and cooled. 0 disables it, which
# is the default and today's behavior (the ordinary request/stream timeouts still
# apply). See ``_virtual_timeout``.
_DEFAULT_VIRTUAL_TIMEOUT_S: float = 0.0
# Per-request audit records. "off" is the default, matching every other knob
# here: an untouched config behaves exactly as it did before the knob existed.
_REQUEST_LOG_MODES: tuple[str, ...] = ("off", "metadata", "full")
_DEFAULT_REQUEST_LOG: str = "off"
# 0 = no cap, which is what "full" means. A cap is offered because a record
# holds the whole body in memory until the response completes, and a streamed
# answer has no size known in advance.
_DEFAULT_REQUEST_LOG_MAX_BODY: int = 0


def _config_float(key: str, default: float, config: dict | None = None) -> float:
    """Read ``server.<key>`` as a float, falling back to *default* on any problem."""
    try:
        cfg = config if config is not None else load_config()
        raw = cfg.get("server", {}).get(key, default)
        if isinstance(raw, bool) or raw is None:
            return default
        return float(raw)
    except Exception:  # noqa: BLE001 — routing must never fail on config shape
        return default


def _config_int(key: str, default: int, config: dict | None = None) -> int:
    """Read ``server.<key>`` as an int, falling back to *default* on any problem."""
    try:
        cfg = config if config is not None else load_config()
        raw = cfg.get("server", {}).get(key, default)
        if isinstance(raw, bool) or raw is None:
            return default
        return int(raw)
    except Exception:  # noqa: BLE001
        return default


def _config_bool(key: str, default: bool, config: dict | None = None) -> bool:
    """Read ``server.<key>`` as a bool, falling back to *default* on any problem."""
    try:
        cfg = config if config is not None else load_config()
        return bool(cfg.get("server", {}).get(key, default))
    except Exception:  # noqa: BLE001
        return default


def _request_log_mode(config: dict | None = None) -> str:
    """How much of each request to record: ``off``, ``metadata`` or ``full``.

    ``off`` (the default) emits nothing, leaving only the human ``→``/``←``
    lines. ``metadata`` emits one JSON object per request carrying everything
    llmproxy knows *about* the request — which model was asked for, which
    candidate answered, why it was ranked first, status, tokens, cost, timing —
    and no message content. ``full`` adds the request and response bodies.

    An unrecognised value reads as ``off`` rather than as an error: this decides
    whether user content is written down, so a typo must fail closed.
    """
    try:
        cfg = config if config is not None else load_config()
        raw = cfg.get("server", {}).get("request_log", _DEFAULT_REQUEST_LOG)
        if isinstance(raw, bool):
            # `true` is the obvious thing to write when you just want records.
            return "full" if raw else "off"
        mode = str(raw).strip().lower()
        return mode if mode in _REQUEST_LOG_MODES else _DEFAULT_REQUEST_LOG
    except Exception:  # noqa: BLE001 — auditing must never fail a request
        return _DEFAULT_REQUEST_LOG


def _virtual_timeout(config: dict | None = None) -> float | None:
    """Seconds of silence a virtual-model candidate is allowed, or None when off.

    This is the one patience setting that covers every virtual pool —
    ``llmproxy/free``, the reasoning tiers, flagship, loadbalanced, the
    per-provider slices — rather than a per-endpoint knob, because "how long am I
    willing to wait for an answer" is a property of the caller, not of the pool.

    It is an **idle** bound, not a total one: it limits how long a candidate may
    go without sending anything, at every stage of a request. Before a stream
    commits that means connect and first byte; after it commits it means the gap
    between chunks, which is the only bound that can catch a stream that starts
    normally and then stops. A long but steadily-producing generation is never
    cut off, however long it runs, which a total budget would get wrong.

    Default 0 (disabled), so an untouched config keeps the existing
    ``request_timeout``/``stream_timeout`` behavior exactly. A negative value is
    treated as disabled rather than as an instant timeout, since that is the
    harmless reading of a typo.
    """
    budget = _config_float("virtual_timeout_seconds", _DEFAULT_VIRTUAL_TIMEOUT_S, config)
    return budget if budget > 0 else None


def _cycle_deadline(config: dict | None = None) -> float | None:
    """Monotonic instant this request's candidate walk must stop by, or None.

    Returns ``time.monotonic() + budget`` so callers compare against a fixed
    instant instead of re-reading config inside the loop. A budget of zero or
    less disables the deadline entirely, which is the default.
    """
    budget = _config_float("cycle_deadline_seconds", _DEFAULT_CYCLE_DEADLINE_S, config)
    if budget <= 0:
        return None
    return time.monotonic() + budget


def _remaining_budget(deadline: float | None) -> float | None:
    """Seconds left before *deadline*, or None when no deadline is set."""
    if deadline is None:
        return None
    return deadline - time.monotonic()


def _timeout_for_candidate(deadline: float | None, candidate_timeout: float) -> float | None:
    """Per-candidate timeout shrunk to the remaining budget.

    Returns *candidate_timeout* unchanged when no deadline is set, and None when
    the budget is gone or too small to be worth spending (see
    ``_MIN_CANDIDATE_TIMEOUT_S``) — which the cycling loops read as "stop here".
    """
    remaining = _remaining_budget(deadline)
    if remaining is None:
        return candidate_timeout
    if remaining < _MIN_CANDIDATE_TIMEOUT_S:
        return None
    return min(candidate_timeout, remaining)


def _free_tier_cache_affinity_enabled(config: dict | None = None) -> bool:
    """Whether prompt-cache affinity also pins *model* choice in free-tier pools.

    Off by default, and that default is deliberate rather than accidental: the
    free tier's ordering exists to spread load across quotas, and pinning a
    conversation to one model spends one model's allowance instead of the
    pool's.

    It is the wrong default for a single-user coding agent. There, consecutive
    turns landing on different models means different tool-calling conventions
    and different instruction-following inside one task, and the load being
    spread is one person's. Turning this on makes a conversation stick to one
    model for as long as that model keeps answering, and failover is unaffected
    because this only reorders.
    """
    return _config_bool("free_tier_cache_affinity", False, config)


def _precommit_window_enabled(config: dict | None = None) -> bool:
    """Whether the pre-commit window widens past the first non-empty chunk.

    Off by default, because turning it on can add up to
    ``stream_precommit_max_seconds`` to time-to-first-token for a healthy but
    slow upstream. On, llmproxy waits for a chunk that actually carries output
    before committing, which converts the common free-tier failure "accept the
    request, emit a role preamble, then die" from an unrecoverable mid-stream
    corruption into a clean, invisible failover.
    """
    return _config_bool("stream_commit_on_content", False, config)


def _precommit_max_seconds(deadline: float | None, config: dict | None = None) -> float:
    """Seconds the pre-commit window may buffer, clamped to the cycle budget.

    Without the clamp the two budgets could disagree: a request whose wall-clock
    deadline has nearly expired would still sit buffering for the full window.
    """
    configured = _config_float(
        "stream_precommit_max_seconds", _DEFAULT_PRECOMMIT_MAX_SECONDS, config
    )
    remaining = _remaining_budget(deadline)
    if remaining is None:
        return max(0.0, configured)
    return max(0.0, min(configured, remaining))


# Ceiling on the whole-response buffer used by ``server.stream_buffer_full``.
# Past this the response is committed and the remainder streamed incrementally:
# a reply this large is one the client wants to start seeing, and an unbounded
# buffer is a memory footgun on a threaded server.
_DEFAULT_STREAM_BUFFER_MAX_BYTES: int = 8 * 1024 * 1024


def _stream_buffer_full_enabled(config: dict | None = None) -> bool:
    """Whether a streamed virtual-model request is buffered whole before relay.

    Off by default. When on, ``_proxy_cycling_streaming`` reads each candidate's
    entire response before sending the client a byte, which is the only way to
    get genuine end-to-end failover on a streamed request: a provider that dies
    four fifths of the way through a generation can then be failed over exactly
    like one that returned a 500, because nothing has been committed yet.

    The cost is real and should be stated plainly rather than buried:
    time-to-first-token becomes time-to-*last*-token. For a tool-calling agent
    that cannot act on half a tool call anyway this is often the right trade; for
    an interactive chat UI it is not.
    """
    return _config_bool("stream_buffer_full", False, config)


def _stream_normalize_enabled(config: dict | None = None) -> bool:
    """Whether relayed chat-completion stream chunks are normalized (default on).

    See ``llmproxy.stream_normalize``: an upstream whose chunks are almost but
    not quite OpenAI-shaped (Cloudflare Workers AI omits ``choices[].index`` and
    can send tool-call arguments as an object) aborts strict clients such as the
    Vercel AI SDK. Already-valid chunks are relayed byte-for-byte either way.
    """
    return _config_bool("stream_normalize", True, config)


def _normalized_relay(chunks, endpoint: str, model: str, config: dict | None):
    """Wrap an identity relay's byte chunks in the chunk normalizer when it applies.

    Only ``chat/completions`` streams are normalized; any other endpoint (the
    generic passthrough, legacy completions) is relayed untouched.
    """
    if endpoint.strip("/") != "chat/completions" or not _stream_normalize_enabled(config):
        return chunks
    return _stream_normalize.normalize_sse_stream(chunks, model=model)


# ---------------------------------------------------------------------------
# Tool-call repair, validation and health (see llmproxy/toolcall_repair.py)
# ---------------------------------------------------------------------------
# A model that writes its tool calls as text markup (DeepSeek DSML, Qwen
# <tool_call>, Mistral [TOOL_CALLS], Llama <|python_tag|>) or sends empty or
# mis-encoded arguments makes a strict agent client fail every call. The
# normalizer turns recognised markup into real tool_calls; the validator checks
# each call against the request's schema so an invalid one can be retried or
# failed over before the client sees it; the health counter demotes a model
# that keeps producing invalid calls from tool-carrying requests for a while.

ROUTE_SOURCE_TOOLCALL = "toolcall_invalid"
_TOOLCALL_HEALTH = _toolcall.ToolCallHealth()
_DEFAULT_TOOLCALL_DEMOTE_THRESHOLD: int = 3
_DEFAULT_TOOLCALL_DEMOTE_WINDOW_S: float = 600.0
_DEFAULT_TOOLCALL_DEMOTE_COOLDOWN_S: float = 900.0
_DEFAULT_TOOLCALL_HOLD_MAX_SECONDS: float = 60.0
_DEFAULT_TOOLCALL_SAME_ROUTE_RETRIES: int = 1


def _toolcall_repair_enabled(config: dict | None = None) -> bool:
    """Whether in-text tool-call markup and argument encoding are repaired (default on)."""
    return _config_bool("toolcall_repair", True, config)


def _toolcall_validate_enabled(config: dict | None = None) -> bool:
    """Whether tool calls are validated (and retried or failed over) before commit (default on)."""
    return _config_bool("toolcall_validate", True, config)


class _ToolcallPolicy:
    """The tool-call handling one request gets (see ``_toolcall_policy``).

    ``tools`` are the declared tools (name -> schema), used for validation;
    ``recover`` the tools text markup may become (``tool_choice`` aware, empty
    when repair is off); ``repair`` and ``validate`` are the two independent
    switches ``server.toolcall_repair`` and ``server.toolcall_validate``.
    """

    __slots__ = ("tools", "recover", "repair", "validate")

    def __init__(self, tools: dict, recover: dict, repair: bool, validate: bool) -> None:
        self.tools = tools
        self.recover = recover
        self.repair = repair
        self.validate = validate


def _toolcall_policy(payload: dict, endpoint: str, config: dict | None = None) -> _ToolcallPolicy | None:
    """Tool-call handling for a request, or None when it gets none.

    None when the endpoint is not chat completions, the request declares no
    function tools, or both ``toolcall_repair`` and ``toolcall_validate`` are
    off. The declared tools are extracted independently of either switch, so
    turning repair off leaves validation working and vice versa.
    """
    if endpoint.strip("/") != "chat/completions":
        return None
    repair = _toolcall_repair_enabled(config)
    validate = _toolcall_validate_enabled(config)
    if not (repair or validate):
        return None
    try:
        tools = _toolcall.declared_tools(payload)
        recover = _toolcall.recovery_tools(payload, tools) if repair else {}
    except Exception as e:  # noqa: BLE001 - never fail a request over this
        print(f"[server:_toolcall_policy] {e}")
        traceback.print_exc()
        return None
    if not tools:
        return None
    return _ToolcallPolicy(tools, recover, repair, validate)


def _toolcall_key(provider_name: str, upstream_model: str) -> str:
    """Saturation-registry key for a target's tool-call demotion.

    Prefixed so it can never collide with (or be mistaken for) the usage key
    that general cooling uses: a model demoted for bad tool calls still serves
    every request that carries no tools.
    """
    return "toolcall:" + _oversize_key(provider_name, upstream_model)


def _toolcall_demoted(provider_name: str, upstream_model: str) -> bool:
    """True while this target is demoted from tool-carrying requests."""
    try:
        return _is_saturated(_toolcall_key(provider_name, upstream_model))
    except Exception as e:  # noqa: BLE001
        print(f"[server:_toolcall_demoted] {e}")
        return False


def _toolcall_hold_seconds(deadline: float | None, config: dict | None = None) -> float:
    """Seconds a streamed tool call may be held for validation, clamped to the cycle budget."""
    configured = _config_float(
        "toolcall_hold_max_seconds", _DEFAULT_TOOLCALL_HOLD_MAX_SECONDS, config
    )
    remaining = _remaining_budget(deadline)
    if remaining is None:
        return max(0.0, configured)
    return max(0.0, min(configured, remaining))


def _toolcall_same_route_retries(config: dict | None = None) -> int:
    return max(0, _config_int("toolcall_same_route_retries", _DEFAULT_TOOLCALL_SAME_ROUTE_RETRIES, config))


def _note_toolcall_result(
    provider_name: str, upstream_model: str, problems: list[str], config: dict | None = None
) -> bool:
    """Count invalid tool calls; demote the target after repeated failures.

    Returns True when this call demoted the target. The demotion rides the
    shared saturation registry under ``_toolcall_key``, so every worker sees
    it, and ``_capability_state`` reads it as "known not to do tools" for the
    cooldown. On tool requests ``_drop_known_incapable`` then removes it from
    the ranked pool (``capability_dropped``) whenever another candidate
    remains; the virtual-model dispatcher walks such dropped candidates last,
    after the pool and its fallback tail. A pool of only demoted targets is
    left unchanged, so the demotion never by itself turns a request into a 503.
    """
    if not problems:
        return False
    logger.warning(
        "  [toolcall] %s/%s produced invalid tool call(s): %s",
        provider_name, upstream_model, "; ".join(problems[:3]),
    )
    threshold = _config_int("toolcall_demote_threshold", _DEFAULT_TOOLCALL_DEMOTE_THRESHOLD, config)
    if threshold <= 0:
        return False
    window = _config_float("toolcall_demote_window_seconds", _DEFAULT_TOOLCALL_DEMOTE_WINDOW_S, config)
    key = _toolcall_key(provider_name, upstream_model)
    if not _TOOLCALL_HEALTH.note_invalid(key, threshold, window):
        return False
    cooldown = _config_float("toolcall_demote_cooldown_seconds", _DEFAULT_TOOLCALL_DEMOTE_COOLDOWN_S, config)
    if cooldown <= 0:
        return False
    get_backend().mark_saturated(key, min(cooldown, _MAX_SATURATION_COOLDOWN_S))
    _invalidate_snapshot()
    logger.warning(
        "  [toolcall] %s/%s demoted from tool requests for %.0fs after %d invalid tool call(s) in %.0fs",
        provider_name, upstream_model, cooldown, threshold, window,
    )
    return True


def _reset_toolcall_health() -> None:
    """Forget invalid-tool-call counts. For tests."""
    _TOOLCALL_HEALTH.reset()


def _repair_completion_body(body: bytes, policy: _ToolcallPolicy | None) -> tuple[bytes, list[str], list[str]]:
    """Normalize and validate a canonical non-streaming completion.

    Returns ``(body, notes, problems)``: the (possibly rewritten) body, what the
    normalizer changed (only when repair is on), and what the validator found
    wrong (only when validation is on).
    """
    if policy is None:
        return body, [], []
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return body, [], []
    notes: list[str] = []
    if policy.repair:
        try:
            notes = _toolcall.normalize_completion(data, policy.tools, policy.recover)
        except Exception as e:  # noqa: BLE001 - a repair bug must never fail a reply
            print(f"[server:_repair_completion_body] {e}")
            traceback.print_exc()
            # Serve the original body, but still validate it: a repair error
            # must not wave an invalid call through retry and failover.
            notes = []
            data = json.loads(body)
    problems: list[str] = []
    if policy.validate:
        try:
            problems = _toolcall.validate_completion(data, policy.tools)
        except Exception as e:  # noqa: BLE001
            print(f"[server:_repair_completion_body] {e}")
            traceback.print_exc()
            problems = ["tool call could not be validated"]
    if notes:
        logger.info("  [toolcall] repaired completion: %s", ",".join(sorted(set(notes))))
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return body, notes, problems


def _toolcall_rewriter(policy: _ToolcallPolicy, consolidate: bool = False):
    return _toolcall.ToolCallStreamRewriter(
        policy.tools, recover_tools=policy.recover, repair=policy.repair,
        consolidate_native=consolidate,
    )


def _toolcall_relay_bytes(chunks, policy: _ToolcallPolicy, provider_name: str, upstream_model: str,
                          config: dict | None, *, count: bool = True, consolidate: bool = False):
    """Wrap an identity SSE byte relay in the tool-call rewriter.

    Invalid calls seen by the end of a completed stream are only counted: the
    bytes already belong to the client. *count* is False for a stream that
    was already validated (and counted) while it was held, so one response
    is counted once. *consolidate* sends each native call's arguments once,
    repaired, for a held stream whose native arguments needed repair.
    """
    rewriter = _toolcall_rewriter(policy, consolidate)
    yield from _toolcall.rewrite_sse_stream(chunks, rewriter)
    if count and policy.validate:
        _note_toolcall_result(provider_name, upstream_model, rewriter.problems(consolidate), config)


def _toolcall_relay_canonical(chunks, policy: _ToolcallPolicy, provider_name: str,
                              upstream_model: str, config: dict | None, *, count: bool = True,
                              consolidate: bool = False):
    """Wrap a canonical chunk iterator (translated relay) in the tool-call rewriter."""
    rewriter = _toolcall_rewriter(policy, consolidate)
    yield from _toolcall.rewrite_canonical_stream(chunks, rewriter)
    if count and policy.validate:
        _note_toolcall_result(provider_name, upstream_model, rewriter.problems(consolidate), config)


def _maybe_toolcall_relay(chunks, endpoint: str, policy: _ToolcallPolicy | None, provider_name: str,
                          upstream_model: str, config: dict | None, *, count: bool = True,
                          consolidate: bool = False):
    if policy is None or endpoint.strip("/") != "chat/completions":
        return chunks
    if not policy.repair and not (count and policy.validate):
        return chunks
    return _toolcall_relay_bytes(chunks, policy, provider_name, upstream_model, config,
                                 count=count, consolidate=consolidate)


def _window_tool_decision(buffered: list[bytes], outbound, recover: bool = True) -> str:
    """Classify the opening of a buffered stream for the tool-call hold.

    ``"tool"`` when the first output is a native tool call, a recognised
    tool-call marker, or a whole-message JSON shape (object, array of objects,
    fenced JSON; see ``toolcall_repair.opening_kind``); ``"text"`` when it is
    ordinary prose; ``"undecided"`` while it is only whitespace or a possible
    partial marker. With *recover* False (repair off, or ``tool_choice:
    "none"``) text is never a call, so only a native call counts.
    """
    text = ""
    try:
        for chunk in outbound.parse_stream(iter(list(buffered))):
            if not isinstance(chunk, dict):
                continue
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") if isinstance(choice, dict) else None
                if not isinstance(delta, dict):
                    continue
                if delta.get("tool_calls") or delta.get("function_call"):
                    if not text.strip():
                        return "tool"
                content = delta.get("content")
                if isinstance(content, str):
                    text += content
    except Exception as e:  # noqa: BLE001
        print(f"[server:_window_tool_decision] {e}")
        return "text"
    s = text.lstrip()
    if not s:
        return "undecided"
    if not recover:
        return "text"
    kind = _toolcall.opening_kind(s)
    if kind == "json":
        return "tool"
    if kind == "undecided":
        return "undecided"
    found = _toolcall._earliest_marker(s)
    if found is not None and found[0].start() == 0:
        return "tool"
    if _toolcall._partial_marker_len(s) == len(s):
        return "undecided"
    return "text"


def _stream_toolcall_problems(buffered: list[bytes], outbound,
                              policy: _ToolcallPolicy) -> tuple[list[str], bool]:
    """Validate every tool call in a fully buffered stream.

    Returns ``(problems, consolidate)``. ``consolidate`` is True when repair is
    on and some native call's arguments need repair (double-encoded, trailing
    text, an object); the relay then sends them repaired (see
    ``ToolCallStreamRewriter``), and the problems are those of the repaired
    calls, i.e. of what the client will receive.
    """
    rewriter = _toolcall_rewriter(policy)
    try:
        for chunk in outbound.parse_stream(iter(list(buffered))):
            rewriter.feed(chunk)
        rewriter.close()
    except Exception as e:  # noqa: BLE001
        print(f"[server:_stream_toolcall_problems] {e}")
        return [], False
    consolidate = policy.repair and rewriter.native_needs_repair()
    return rewriter.problems(consolidate), consolidate


def _charge_discarded_stream(provider_name: str, upstream_model: str, buffered: list[bytes],
                             outbound, config: dict | None, *, account_id: str | None = None,
                             request_payload: dict | None = None) -> None:
    """Charge a fully read stream that routing discarded (an invalid tool call).

    The streaming counterpart of ``_charge_discarded_response``: the attempt
    was a finished, billed upstream call, so its usage (from the buffered
    events, or a conservative estimate when it sent none) is recorded before
    the next attempt is budget-checked. Called exactly once per discarded
    attempt, at the point it is discarded.
    """
    captured: dict = {}
    meter = _DeltaMeter()
    try:
        for chunk in outbound.parse_stream(iter(list(buffered))):
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("usage"), dict):
                captured.update(chunk["usage"])
            meter.feed_chunk_safe(chunk)
    except Exception as e:  # noqa: BLE001 - accounting must not break routing
        print(f"[server:_charge_discarded_stream] {e}")
    _record_usage(provider_name, upstream_model, usage=captured or None, config=config,
                  account_id=account_id, request_payload=request_payload,
                  streamed_output_tokens=meter.tokens, final=True)


class _StreamEndWatch:
    """Track whether a buffered stream has semantically ended.

    ``terminal`` once the stream's own end marker arrived: ``[DONE]`` on an
    OpenAI-shaped stream, or a native completion event (Anthropic
    ``message_stop``, Responses ``response.completed``). ``finished`` once
    every choice seen has really finished (an OpenAI ``finish_reason``, an
    Anthropic ``message_delta`` with a ``stop_reason``, a Gemini
    ``finishReason``); a usage chunk and the end marker may still follow, so
    the hold then waits only a short grace period.

    Both are decided from complete, parsed SSE events only: an end-marker
    name inside argument text is data, and an ``event:`` line whose data line
    has not arrived yet ends nothing. A native adapter's ``parse_stream`` is
    not used for this, because it synthesizes a finish when its input runs
    out, which for a partial copy is not the end of the stream. Fed
    incrementally, so watching a long stream costs one parse per event.
    """

    _NATIVE_END = frozenset({"message_stop", "response.completed", "response.incomplete",
                             "response.failed", "response.done"})

    def __init__(self, outbound, buffered: list[bytes], choices: int = 1) -> None:
        self._outbound = outbound
        self._identity = bool(getattr(outbound, "is_identity", False))
        self._buf = bytearray()
        self._seen: set = set()
        self._finished: set = set()
        # Choices the request asked for (OpenAI ``n``): until each of them has
        # appeared and finished, a finished choice 0 is not the end.
        self._expected = frozenset(range(max(1, choices)))
        self.terminal = False
        for chunk in buffered:
            self.feed(chunk)

    @property
    def finished(self) -> bool:
        if self.terminal:
            return True
        seen = self._seen | self._expected
        return bool(self._seen) and seen <= self._finished

    @property
    def pending(self) -> bool:
        """Part of an event has arrived but not yet its end.

        That half event may open a choice (a split event for a later choice),
        so until it completes nothing can be called finished.
        """
        return not self.terminal and bool(bytes(self._buf).strip())

    def _note(self, chunk) -> None:
        if not isinstance(chunk, dict):
            return
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            index = choice.get("index") if isinstance(choice.get("index"), int) else 0
            self._seen.add(index)
            if choice.get("finish_reason"):
                self._finished.add(index)

    def _identity_event(self, event: bytes) -> None:
        try:
            for parsed in self._outbound.parse_stream(iter([event])):
                if parsed is None:
                    self.terminal = True
                else:
                    self._note(parsed)
        except Exception:  # noqa: BLE001 - an odd event is not an end
            return

    def _native_event(self, event: bytes) -> None:
        for name, data in iter_sse_events([event]):
            if data.strip() == "[DONE]":
                self.terminal = True
                continue
            try:
                obj = json.loads(data)
            except (ValueError, TypeError):
                continue
            if not isinstance(obj, dict):
                continue
            otype = obj.get("type") if isinstance(obj.get("type"), str) else None
            kinds = {name, otype}
            if kinds & self._NATIVE_END:
                self.terminal = True
                continue
            if "message_delta" in kinds:
                delta = obj.get("delta")
                if isinstance(delta, dict) and delta.get("stop_reason"):
                    self._seen.add(0)
                    self._finished.add(0)
                continue
            cands = obj.get("candidates")
            if isinstance(cands, list):
                for i, cand in enumerate(cands):
                    if not isinstance(cand, dict):
                        continue
                    index = cand.get("index") if isinstance(cand.get("index"), int) else i
                    self._seen.add(index)
                    if cand.get("finishReason"):
                        self._finished.add(index)
            feedback = obj.get("promptFeedback")
            if isinstance(feedback, dict) and feedback.get("blockReason"):
                self._seen.add(0)
                self._finished.add(0)

    def feed(self, chunk: bytes) -> None:
        if self.terminal or not chunk:
            return
        self._buf += chunk
        for event in _stream_normalize._split_events(self._buf):
            if self._identity:
                self._identity_event(event)
            else:
                self._native_event(event)
            if self.terminal:
                return


class _PrefetchIter:
    """Read an upstream byte iterator on a helper thread, so waits can be bounded.

    The tool-call hold must honor ``toolcall_hold_max_seconds`` as a wall-clock
    bound even while the upstream socket is silent (its read timeout can be
    the whole ``stream_timeout``). ``get(timeout)`` waits at most *timeout*;
    afterwards the same object is iterated by the relay, so no chunk is lost
    and the iterator is never driven from two threads. ``stop()`` (through
    ``_HeldUpstream.close``) lets the helper thread exit.
    """

    def __init__(self, source, end_watch: "_StreamEndWatch | None" = None,
                 maxsize: int = 256) -> None:
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._done = False
        # The helper's own end watch (never shared with the consumer): once a
        # chunk completes the stream's end marker, nothing valid follows, so
        # the helper ends instead of starting another socket read.
        self._watch = end_watch
        self._thread = threading.Thread(
            target=self._run, args=(source,), name="llmproxy-toolcall-hold", daemon=True,
        )
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, source) -> None:
        try:
            for chunk in source:
                if not self._put(("chunk", chunk)):
                    return
                if self._watch is not None and chunk:
                    try:
                        self._watch.feed(chunk)
                    except Exception:  # noqa: BLE001 - watching must not break the read
                        self._watch = None
                    else:
                        if self._watch.terminal:
                            break
            self._put(("end", None))
        except BaseException as e:  # noqa: BLE001 - handed to the reader
            self._put(("error", e))

    def get(self, timeout: float):
        """``(kind, item)``: kind is chunk, end, error or timeout."""
        if self._done:
            return "end", None
        try:
            kind, item = self._q.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return "timeout", None
        if kind != "chunk":
            self._done = True
        return kind, item

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        kind, item = self._q.get()
        if kind == "chunk":
            return item
        self._done = True
        if kind == "error":
            raise item
        raise StopIteration

    def stop(self) -> None:
        self._stop.set()

    def queued(self) -> int:
        """How many items are queued right now (a snapshot; more may follow)."""
        return self._q.qsize()

    @property
    def reading(self) -> bool:
        """True while the helper thread may be inside an upstream read."""
        return self._thread.is_alive()


_HELD_CLOSE_WAIT_S: float = 1.0


def _shutdown_response_socket(resp) -> None:
    """Shut down the socket under a streaming ``requests`` response.

    Closing the response from another thread waits for the lock its reader
    holds while blocked in ``recv``; ``shutdown`` needs no such lock and
    wakes that read at once (it returns end of file), so the reader ends and
    releases the connection. Best effort: anything that is not a live
    socket is left alone.
    """
    raw = getattr(resp, "raw", None)
    if raw is None or getattr(raw, "_connection", None) is None:
        # Released (fully read) or never a urllib3 stream: the connection may
        # already be back in the pool, serving someone else. Leave it alone.
        return
    with contextlib.suppress(Exception):
        if raw.isclosed():
            return
    candidates = [getattr(getattr(raw, "_connection", None), "sock", None)]
    fp = getattr(getattr(raw, "_fp", None), "fp", None)
    candidates.append(getattr(getattr(fp, "raw", None), "_sock", None))
    for sock in candidates:
        if isinstance(sock, socket.socket):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)


class _DrainedReader:
    """An empty rest that still owns the hold's stopped reader.

    Returned when the hold decided the stream is over: the relay reads
    nothing more, and ``_HeldUpstream.close`` still sees the helper (``stop``,
    ``reading``) so it shuts the socket rather than waiting on a read.
    """

    def __init__(self, reader) -> None:
        self._reader = reader

    def __iter__(self):
        return iter(())

    def stop(self) -> None:
        self._reader.stop()

    @property
    def reading(self) -> bool:
        return bool(getattr(self._reader, "reading", False))


class _HeldUpstream:
    """An upstream response whose remaining bytes come from *rest*.

    After the tool-call hold the real response has been partly (or fully)
    read, possibly by a ``_PrefetchIter``. Both relay paths read the rest from
    this one source: the identity path iterates the same *rest*, and the
    dialect translator's ``iter_content`` yields from it, so it never calls
    ``iter_content`` on an exhausted ``requests.Response``.
    """

    def __init__(self, resp, rest) -> None:
        self._resp = resp
        self._rest = rest
        self.status_code = getattr(resp, "status_code", 200)
        self.headers = getattr(resp, "headers", None) or {"Content-Type": "text/event-stream"}

    def iter_content(self, chunk_size=None):  # noqa: ANN001 - requests' signature
        yield from self._rest

    def _close_resp(self) -> None:
        with contextlib.suppress(Exception):
            self._resp.close()

    def close(self) -> None:
        """Close without ever blocking on a reader stuck in a socket read.

        When a ``_PrefetchIter`` helper may still be inside ``recv`` (the
        hold stopped reading a connection the upstream left open), a plain
        ``close`` waits for that read to return, which on a silent upstream
        is the whole socket timeout. So the socket is shut down first, which
        ends the read, and the close itself runs on a helper thread that is
        waited on for at most ``_HELD_CLOSE_WAIT_S``.
        """
        stop = getattr(self._rest, "stop", None)
        if stop is not None:
            stop()
        if not getattr(self._rest, "reading", False):
            self._close_resp()
            return
        _shutdown_response_socket(self._resp)
        closer = threading.Thread(target=self._close_resp, name="llmproxy-held-close",
                                  daemon=True)
        closer.start()
        closer.join(_HELD_CLOSE_WAIT_S)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:  # noqa: ANN002
        self.close()
        return False


_TOOLCALL_FINISH_GRACE_S: float = 2.0

# The final look once every requested choice has finished (the grace ran out,
# or the hold deadline came first): it takes only items that were already
# queued when it began, at most this long. It is not part of the hold's
# deadline, and it never waits for more data.
_TOOLCALL_FINAL_LOOK_S: float = 0.25


def _requested_choices(payload) -> int:
    """How many choices the request asked for (OpenAI ``n``; 1 when absent or odd)."""
    n = payload.get("n") if isinstance(payload, dict) else None
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return 1
    return min(n, 128)


def _hold_tool_stream(rest, buffered: list[bytes], outbound, *, max_bytes: int,
                      max_seconds: float, recover: bool = True, choices: int = 1):
    """Read on while the stream opens with a tool call, so it can be validated.

    Returns ``(decision, detail, rest)``. ``decision`` is ``"text"`` (commit
    now; prose streams as usual) or ``"tool"``. ``detail`` is ``"complete"``
    when the stream has semantically ended (its end marker, the end of the
    upstream, or every choice finished plus a short grace for a trailing usage
    chunk), ``"partial"`` when a byte or wall-clock budget stopped the read
    (commit what we have and stream the rest), or ``"error:<kind>"`` when the
    upstream died while being read. ``rest`` is the iterator the relay must
    continue from (a ``_PrefetchIter`` once the hold had to wait, or an empty
    one once the stream's end marker arrived, so a connection left open after
    ``[DONE]`` is never waited on).

    ``max_seconds`` is a wall-clock bound: reads happen on a helper thread, so
    a silent upstream cannot hold the request past it, whatever the socket's
    read timeout. A zero budget reads nothing more.

    ``choices`` is the number of choices the request asked for (OpenAI
    ``n``): the finish grace starts only once each of them has finished (and
    no event is half received), and it is cancelled whenever a choice is open
    again. While a requested choice is missing the hold never ends as
    complete: at the deadline it returns partial with the live reader. Once
    every requested choice has finished, a final look (``_final_look``) takes
    only the items already queued, bounded by that snapshot, by
    ``_TOOLCALL_FINAL_LOOK_S`` and by the byte cap, separate from the
    deadline.
    """
    started = time.monotonic()
    total = sum(len(c) for c in buffered)
    decision = _window_tool_decision(buffered, outbound, recover)
    if decision == "text":
        return "text", "partial", rest

    def _as(d: str) -> str:
        return "tool" if d == "tool" else "text"

    watch = _StreamEndWatch(outbound, buffered, choices)
    if watch.terminal:
        # Nothing valid follows the end marker: do not wait for the upstream
        # to close the connection.
        return _as(decision), "complete", iter(())
    if max_seconds <= 0 or total >= max_bytes:
        return _as(decision), "partial", rest
    deadline = started + max_seconds
    grace_until = (time.monotonic() + _TOOLCALL_FINISH_GRACE_S
                   if watch.finished and not watch.pending else None)
    if isinstance(rest, _PrefetchIter):
        reader = rest
    else:
        reader = _PrefetchIter(rest, _StreamEndWatch(outbound, buffered, choices))

    def _final_look():
        """End the hold once every requested choice has finished.

        Takes only what was already queued when it began: at most that many
        items (an empty chunk uses one like any other), for at most
        ``_TOOLCALL_FINAL_LOOK_S``, within the byte cap, never waiting for
        more. Returns the hold's result, or None when a choice is open again
        or an event is half received, so the stream is not over after all.
        """
        nonlocal total, decision
        budget = reader.queued()
        look_until = time.monotonic() + _TOOLCALL_FINAL_LOOK_S
        while budget > 0 and time.monotonic() < look_until:
            budget -= 1
            kind, chunk = reader.get(0)
            if kind == "timeout":
                break
            if kind == "end":
                if decision == "undecided":
                    decision = _window_tool_decision(buffered, outbound, recover)
                return _as(decision), "complete", reader
            if kind == "error":
                raise chunk
            if not chunk:
                continue
            buffered.append(chunk)
            total += len(chunk)
            if decision == "undecided":
                decision = _window_tool_decision(buffered, outbound, recover)
                if decision == "text":
                    return "text", "partial", reader
            watch.feed(chunk)
            if watch.terminal:
                break
            if total >= max_bytes:
                return _as(decision), "partial", reader
            if not watch.finished:
                return None
        if watch.pending:
            return None
        reader.stop()
        return _as(decision), "complete", _DrainedReader(reader)

    try:
        while True:
            now = time.monotonic()
            if now >= deadline:
                # The hard deadline. Only a stream whose every requested
                # choice has finished gets the bounded final look; while a
                # requested choice is missing (or an event is half received)
                # the hold commits what it has and the relay streams on from
                # the same reader. An upstream that ignores ``n`` therefore
                # streams until it closes or its read timeout, never "complete"
                # by inference.
                if watch.finished and not watch.pending:
                    result = _final_look()
                    if result is not None:
                        return result
                return _as(decision), "partial", reader
            if grace_until is not None and now >= grace_until:
                # Every requested choice finished and the grace for a trailing
                # usage chunk ran out: take what already arrived and end even
                # though the upstream left the connection open.
                result = _final_look()
                if result is not None:
                    return result
                grace_until = None  # not over after all: hold on to the deadline
                continue
            wait = deadline - now
            if grace_until is not None:
                wait = min(wait, grace_until - now)
            kind, chunk = reader.get(wait)
            if kind == "timeout":
                continue
            if kind == "end":
                if decision == "undecided":
                    decision = _window_tool_decision(buffered, outbound, recover)
                return _as(decision), "complete", reader
            if kind == "error":
                raise chunk
            if not chunk:
                continue
            buffered.append(chunk)
            total += len(chunk)
            if decision == "undecided":
                decision = _window_tool_decision(buffered, outbound, recover)
                if decision == "text":
                    return "text", "partial", reader
            watch.feed(chunk)
            if watch.terminal:
                reader.stop()
                return _as(decision), "complete", _DrainedReader(reader)
            if not watch.finished or watch.pending:
                # A choice is open again, a new one began, or an event is half
                # received (it may open a choice): no grace.
                grace_until = None
            elif grace_until is None:
                grace_until = time.monotonic() + _TOOLCALL_FINISH_GRACE_S
            if total >= max_bytes:
                return _as(decision), "partial", reader
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
        return "tool", f"error:{type(e).__name__}", reader
    except Exception as e:  # noqa: BLE001
        print(f"[server:_hold_tool_stream] {e}")
        traceback.print_exc()
        return "tool", f"error:{type(e).__name__}", reader


def _target_reasoning_tier_explained(payload: dict) -> tuple[str, str]:
    """Choose the reasoning tier for a request and say why.

    Explicit thinking requests go to ``deep``; otherwise the estimated input
    size buckets the request into ``exploratory`` (small/fast), ``standard``, or
    ``deep`` (large).

    Prompt size alone misreads agentic traffic, where a short request can carry
    a long, failing task. So when the message list contains tool results, the
    size-derived tier is nudged one step by ``signals.tier_adjustment`` — up when
    the agent is erroring or spinning, down when it has just finished cleanly.
    The adjustment is bounded to a single step in either direction, which keeps
    it a correction to the size heuristic rather than a replacement for it.

    This drives the first-pick order for the general virtuals; failover still
    walks the rest of the candidates, so the choice is only a preference, never
    a restriction.
    """
    if _wants_thinking(payload):
        return "deep", TIER_SOURCE_EXPLICIT

    tokens = _estimate_payload_tokens(payload)
    if tokens <= _TIER_SMALL_MAX_TOKENS:
        base = "exploratory"
    elif tokens <= _TIER_MEDIUM_MAX_TOKENS:
        base = "standard"
    else:
        base = "deep"

    if not _tool_signal_routing_enabled():
        return base, TIER_SOURCE_PROMPT_SIZE

    try:
        delta, signal_source = tier_adjustment(payload)
    except Exception:  # noqa: BLE001 — a heuristic must never fail a request
        logger.debug("tool-signal tiering failed; falling back to prompt size", exc_info=True)
        return base, TIER_SOURCE_PROMPT_SIZE

    if not delta or signal_source == SOURCE_NEUTRAL:
        return base, TIER_SOURCE_PROMPT_SIZE

    # Clamp to the strongest *inferable* tier, not to the end of the tuple.
    # Overlay tiers such as flagship sit above deep and are opt-in by name only
    # (llmproxy/flagship), so no prompt size or tool signal may drift into them.
    idx = _REASONING_LEVELS.index(base)
    shifted = min(_MAX_INFERRED_LEVEL_INDEX, max(0, idx + delta))
    if shifted == idx:
        return base, TIER_SOURCE_PROMPT_SIZE
    return _REASONING_LEVELS[shifted], f"{TIER_SOURCE_TOOL_SIGNALS}:{signal_source}"


def _target_reasoning_tier(payload: dict) -> str:
    """Reasoning tier for *payload* — see ``_target_reasoning_tier_explained``."""
    return _target_reasoning_tier_explained(payload)[0]


def _order_by_request_fit(
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    reasoning_map: dict[str, str],
) -> list[tuple[str, dict, str]]:
    """Stable-sort *candidates* so the best fit for *payload* comes first.

    Triages within a single tier (free or local): the candidate pool is already
    constrained to its tier by the selector, and this only **reorders** it — it
    never adds, drops, or substitutes a candidate, so failover behavior and tier
    containment are preserved. Sorts by a two-part key:

    1. **tier distance** — distance from the candidate's ``model_reasoning`` tier
       to the request's target tier along exploratory(0) < standard(1) < deep(2):
       an exact match sorts first, adjacent next, far last; untagged models sort
       neutral (1.5) so incomplete metadata never buries a usable model.
    2. **size fit** — within an equal-tier band, prefer the right-*sized* model
       for the job: a deep/thinking request prefers the **largest** model, a small
       (exploratory) request prefers the **smallest**, and a standard request is
       neutral (base order preserved). This is what lets even a constrained
       sub-virtual like ``deep/free`` pick the right-sized model from what's
       available.

    Stable, so the base ordering (capacity headroom for /free, random rotation
    for /local) is preserved within each fit band. A no-op on an empty pool.
    """
    if not candidates:
        return candidates
    target_tier = _target_reasoning_tier(payload)
    order = {lvl: i for i, lvl in enumerate(_REASONING_LEVELS)}
    target_idx = order.get(target_tier, 1)
    # Within an equal-tier band, bias toward the size the request warrants:
    # +1 prefer larger params, -1 prefer smaller, 0 neutral (keep base order).
    if target_idx >= order.get("deep", 2) or _wants_thinking(payload):
        size_pref = 1
    elif target_idx <= order.get("exploratory", 0):
        size_pref = -1
    else:
        size_pref = 0

    def rank(c: tuple[str, dict, str]) -> tuple[float, float]:
        pn, _cfg, uid = c
        lvl = reasoning_map.get(uid.lower()) or reasoning_map.get(f"{pn}/{uid}".lower())
        if lvl is None or lvl not in order:
            tier_d = 1.5  # untagged: neutral — after exact/adjacent, before far
        else:
            tier_d = float(abs(order[lvl] - target_idx))
        # -size_pref so prefer-large (+1) sorts bigger params first and
        # prefer-small (-1) sorts smaller params first; neutral (0) is a no-op.
        size_d = -size_pref * _param_count(uid)
        return (tier_d, size_d)

    return sorted(candidates, key=rank)


def _demote_oversize_candidates(
    candidates: list[tuple[str, dict, str]],
    payload: dict,
) -> tuple[list[tuple[str, dict, str]], int]:
    """Move candidates that have refused a request this large to the back.

    Returns ``(ordered, demoted_count)``. Demote rather than drop, matching the
    discipline the saturation path already keeps: a pool where every candidate
    has 413'd still serves, and the client gets the upstream's real 413 instead
    of a 503 this proxy invented. It is also what makes the watermark
    self-correcting, since a demoted candidate reached as a last resort can
    still prove the limit wrong by succeeding.

    Stable within each group, so every ordering decision made before this one —
    benchmark rank, capacity, request fit — survives among the candidates that
    are still plausible.

    Costs nothing until a 413 has actually happened: with an empty registry it
    returns immediately, without serializing the payload.
    """
    if not candidates:
        return candidates, 0
    if not get_backend().has_oversize():
        return candidates, 0
    size = _payload_size_bytes(payload)
    if size <= 0:
        return candidates, 0
    fits = [c for c in candidates if not _is_oversize_for(c[0], c[2], size)]
    too_big = [c for c in candidates if _is_oversize_for(c[0], c[2], size)]
    if not too_big:
        return candidates, 0
    return fits + too_big, len(too_big)


def _capability_failed(payload: dict, body_bytes: bytes) -> bool:
    """True when a non-streaming 200 failed to deliver a *forced* capability.

    Only capabilities whose strict-detector fires and that have a response
    validator can trigger this (today: tools, json).  Capabilities without a
    validator (vision, reasoning) rely on HTTP-error failover instead.
    """
    for _cap, (_detect, strict, validate) in _CAPABILITIES.items():
        if strict is None or validate is None:
            continue
        if strict(payload) and not validate(body_bytes):
            return True
    return False


def _is_transient_status(status: int) -> bool:
    """True for statuses worth retrying on the *same* candidate.

    HTTP 429 (rate limited) and any 5xx are transient — including the 502/504
    that ``_proxy_request`` synthesizes for connection errors and timeouts.
    Other 4xx (bad request, auth, not-found) won't improve on retry, so the
    cycling loop fails straight over to the next candidate instead.
    """
    return status == 429 or status >= 500


def _choice_yields_output(choice: dict) -> bool:
    """True when a completion choice carries something usable for the client.

    "Usable" means visible text content, a tool/function call, or a refusal —
    anything the caller can act on.  A choice whose only signal is reasoning
    ("thinking") tokens with empty content is *not* usable: the caller asked for
    an answer, not the model's scratch work.  This is what lets the waterfall
    fail over a model that spends a small ``max_tokens`` budget entirely on
    reasoning and returns an empty final message, so a lighter model that can
    answer inside the budget serves the request instead.
    """
    if not isinstance(choice, dict):
        return False
    message = choice.get("message")
    if not isinstance(message, dict):
        # A non-dict, non-null message is an unexpected shape; treat it as usable
        # rather than risk dropping a real answer we simply don't recognize.
        return message is not None
    if message.get("tool_calls") or message.get("function_call"):
        return True
    if message.get("refusal"):
        return True
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        # Multimodal content parts: usable if any part has non-empty text.
        for part in content:
            if isinstance(part, str) and part.strip():
                return True
            if isinstance(part, dict) and (part.get("text") or "").strip():
                return True
        return False
    # content is None or an unexpected type — no visible text.
    return False


def _is_budget_truncated_empty(body_bytes: bytes) -> bool:
    """True when a 200 delivered no visible output *only* because it ran out of
    token budget: every choice is empty (no text, no tool call) and at least one
    was cut off with ``finish_reason`` "length".

    This is the signature of a reasoning model that spent its whole ``max_tokens``
    budget on thinking and had nothing left for the answer. Retrying the same
    model with a larger budget can recover a real reply, so the cycling loop
    escalates the budget before failing over (see ``_escalate_budget_if_starved``).
    A body that already carries usable output, or that was truncated for any other
    reason, is left alone.
    """
    try:
        data = json.loads(body_bytes)
    except (ValueError, TypeError):
        return False
    if not isinstance(data, dict):
        return False
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        return False
    saw_length = False
    for choice in choices:
        if _choice_yields_output(choice):
            return False
        finish = choice.get("finish_reason") if isinstance(choice, dict) else None
        if finish in ("length", "max_tokens"):
            saw_length = True
    return saw_length


def _budget_escalation_enabled(config: dict | None = None) -> bool:
    """Whether a budget-starved 200 is retried with more room. Default on."""
    return _config_bool("budget_escalation", True, config)


def _budget_bump_factor(config: dict | None = None) -> int:
    """Multiplier applied to the token budget on each retry."""
    return _config_int("budget_escalation_factor", _BUDGET_BUMP_FACTOR, config)


def _budget_bump_ceiling(config: dict | None = None) -> int:
    """Hard upper bound on an escalated budget, before the per-model clamp."""
    return _config_int("budget_escalation_ceiling", _BUDGET_BUMP_CEILING, config)


def _budget_bump_max_retries(config: dict | None = None) -> int:
    """How many times one candidate may be retried with a larger budget."""
    return _config_int("budget_escalation_max_retries",
                       _BUDGET_BUMP_MAX_RETRIES, config)


def _budget_ceiling_for(provider_name: str | None, upstream_id: str | None,
                        config: dict | None = None) -> int:
    """The escalation ceiling for one model: configured, clamped to its window.

    The configured ceiling alone was safe while it was 4096, which is below
    almost every model's output cap. It is 65535 now, which is above what most
    models will accept, and asking for more than a model can give comes back as
    a 400 — degrading safely, since 4xx walks to the next candidate, but
    spending a round trip and losing the very answer the escalation exists to
    recover.

    So a KNOWN context window caps the bump. An unknown one is neutral and the
    configured ceiling stands, matching how ``_order_by_context_fit`` treats a
    missing ``context_length``: absent metadata must never make things worse.

    The window is the whole context, prompt included, so capping the OUTPUT
    budget at it is deliberately loose — it is a backstop against asking for
    obvious nonsense, not a context-fit calculation. ``_order_by_context_fit``
    is what actually reasons about fit.
    """
    ceiling = _budget_bump_ceiling(config)
    if not provider_name or not upstream_id:
        return ceiling
    try:
        cfg = config if config is not None else load_config()
        window = _model_context_window(
            provider_name, upstream_id,
            _get_model_context(cfg), _get_model_context_snapshot(),
        )
    except Exception as e:  # noqa: BLE001 — a clamp must never fail a retry
        print(f"[server:_budget_ceiling_for] {e}")
        traceback.print_exc()
        return ceiling
    if window and window > 0:
        return min(ceiling, window)
    return ceiling


def _bumped_budget(payload: dict, provider_name: str | None = None,
                   config: dict | None = None) -> dict | None:
    """Return a copy of *payload* with its token budget multiplied, or ``None``.

    Recognizes the OpenAI ``max_completion_tokens`` and legacy ``max_tokens``
    fields. Returns ``None`` when neither is set to a positive int (nothing to
    bump — an uncapped request would never truncate) or the budget is already at
    the ceiling (further bumps refused so cost stays bounded).

    The ceiling comes from ``server.budget_escalation_ceiling``, clamped to the
    model's known context window — see ``_budget_ceiling_for``. ``provider_name``
    is optional so existing callers and tests keep working unclamped.
    """
    ceiling = _budget_ceiling_for(provider_name, payload.get("model"), config)
    factor = _budget_bump_factor(config)
    for field in ("max_completion_tokens", "max_tokens"):
        current = payload.get(field)
        if isinstance(current, int) and not isinstance(current, bool) and current > 0:
            if current >= ceiling:
                return None
            bumped = min(current * factor, ceiling)
            # Covers a factor of 1 or less, which would otherwise spin through
            # every retry making no progress.
            if bumped <= current:
                return None
            return {**payload, field: bumped}
    return None


def _response_unusable(body_bytes: bytes) -> bool:
    """True when a non-streaming HTTP 200 isn't actually a usable completion.

    Some upstreams answer ``200 OK`` while the body carries an error object, an
    empty result (no ``choices``), or a choice with no visible output.  Treating
    these as failures lets the cycling loop fail over instead of handing the
    client a dead response.

    A body is usable when at least one choice yields output — visible text, a
    tool/function call, or a refusal (see ``_choice_yields_output``).  An empty
    ``content`` string alone is *not* usable unless it is paired with a tool
    call; this is what a reasoning model returns when a tight ``max_tokens``
    budget is consumed entirely by thinking, and failing over lets a lighter
    candidate answer.  A body that isn't JSON at all is treated as unusable,
    since every cycled endpoint speaks JSON chat/completions.
    """
    try:
        data = json.loads(body_bytes)
    except (ValueError, TypeError):
        return True
    if not isinstance(data, dict):
        return True
    if data.get("error"):
        return True
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        return True
    if not any(_choice_yields_output(c) for c in choices):
        return True
    return False


def _peek_stream(resp) -> tuple[bytes | None, bytes, "Iterator[bytes]"]:
    """Read the first non-empty chunk of a streamed response without losing it.

    Returns ``(error_body, prefix, rest)`` where:

    * ``error_body`` is the upstream bytes when the opening of the stream is an
      SSE error event (a ``data:`` payload whose JSON carries an ``error``),
      else ``None``.
    * ``prefix`` is the first non-empty chunk already pulled off the wire.
    * ``rest`` is an iterator over the remaining chunks.

    Streaming the buffered ``prefix`` first means the first token is never
    dropped, while the peek lets the caller fail over when a provider returns
    ``200`` and then immediately errors inside the stream.
    """
    chunks = resp.iter_content(chunk_size=None)
    prefix = b""
    for chunk in chunks:
        if chunk:
            prefix = chunk
            break
    error_body = prefix if (prefix and _sse_prefix_is_error(prefix)) else None
    return error_body, prefix, chunks


def _delta_yields_output(delta) -> bool:
    """True when a streamed delta carries something the client can act on.

    The streaming analogue of ``_choice_yields_output``: visible text, a
    tool-call or function-call fragment, or a refusal. A role-only preamble
    (``{"role": "assistant"}``) and a reasoning-only delta are deliberately NOT
    output — they are exactly what a first-chunk peek mistakes for a working
    generation, which is the whole reason the window below exists.
    """
    if not isinstance(delta, dict):
        return False
    if delta.get("tool_calls") or delta.get("function_call"):
        return True
    if delta.get("refusal"):
        return True
    content = delta.get("content")
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str) and part:
                return True
            if isinstance(part, dict) and (part.get("text") or ""):
                return True
    return False


def _sse_window_has_output(buffered: list[bytes], outbound) -> bool:
    """True when the buffered SSE bytes already contain an output-bearing delta.

    Parses with the provider's own ``outbound.parse_stream``, so this is correct
    for native Anthropic and Gemini event streams as well as the OpenAI case
    (whose adapter inherits the canonical ``data: {json}`` parser).

    The parse runs over a throwaway iterator built from a copy of the buffer and
    its result is discarded; on commit the caller replays the buffer from the
    start through a *fresh* ``parse_stream``, so no adapter state machine is ever
    left half-advanced. Do not "optimize" that replay away.

    Defensive by design: any parse failure reads as "no output yet" rather than
    as a stream failure, so a dialect quirk can only cost a little buffering.
    """
    try:
        for chunk in outbound.parse_stream(iter(list(buffered))):
            if chunk is None:  # [DONE] sentinel
                continue
            if not isinstance(chunk, dict):
                continue
            for choice in chunk.get("choices") or []:
                if isinstance(choice, dict) and _delta_yields_output(choice.get("delta")):
                    return True
    except Exception as e:  # noqa: BLE001
        print(f"[server:_sse_window_has_output] {e}")
        traceback.print_exc()
    return False


def _open_stream_window(
    resp,
    outbound,
    *,
    max_bytes: int,
    max_seconds: float,
    bounded: bool = False,
) -> tuple[bytes | None, list[bytes], "Iterator[bytes]", str]:
    """Buffer the opening of a streamed response until it is safe to commit.

    Generalizes ``_peek_stream``. Pulls chunks until the first of:

    * an SSE error event appears in the buffer      -> ``"error"`` (fail over)
    * an output-bearing delta appears               -> ``"content"`` (commit)
    * ``max_bytes`` or ``max_seconds`` is exhausted -> ``"budget"`` (commit)
    * the upstream ends the stream                  -> ``"content"`` or ``"empty"``

    Returns ``(error_body, buffered, rest, reason)``. ``buffered`` holds every
    chunk pulled, in order, for verbatim replay: no byte is ever dropped, so the
    client still receives the first token.

    A stream that *ends* inside the window having produced no output-bearing
    delta returns ``"empty"``, which the caller fails over. That is the streaming
    counterpart of ``_response_unusable``'s empty-completion check, and it is
    precisely the case a first-chunk peek cannot see: a provider that accepts the
    request, emits a role preamble, and then closes.

    With *bounded* (tool-carrying requests) reads run on a ``_PrefetchIter``,
    so once the first chunk is in, ``max_seconds`` is a wall-clock bound even
    while the upstream is silent; ``rest`` is then that reader, and the caller
    must relay through it (``_HeldUpstream``).
    """
    chunks = resp.iter_content(chunk_size=None)
    if bounded:
        return _open_stream_window_bounded(chunks, outbound, max_bytes, max_seconds)
    buffered: list[bytes] = []
    total = 0
    started = time.monotonic()
    for chunk in chunks:
        if not chunk:
            continue
        buffered.append(chunk)
        total += len(chunk)
        joined = b"".join(buffered)
        if _sse_prefix_is_error(joined):
            return joined, buffered, chunks, "error"
        if _sse_window_has_output(buffered, outbound):
            return None, buffered, chunks, "content"
        if total >= max_bytes or (time.monotonic() - started) >= max_seconds:
            return None, buffered, chunks, "budget"
    # The upstream closed while we were still inside the window.
    if not buffered:
        return None, buffered, chunks, "empty"
    joined = b"".join(buffered)
    if _sse_prefix_is_error(joined):
        return joined, buffered, chunks, "error"
    if _sse_window_has_output(buffered, outbound):
        return None, buffered, chunks, "content"
    return None, buffered, chunks, "empty"


def _window_verdict(buffered: list[bytes], outbound, rest, ended: bool):
    """The window's verdict for *buffered*: an error, output, or (at EOF) empty."""
    if not buffered:
        return (None, buffered, rest, "empty") if ended else None
    joined = b"".join(buffered)
    if _sse_prefix_is_error(joined):
        return joined, buffered, rest, "error"
    if _sse_window_has_output(buffered, outbound):
        return None, buffered, rest, "content"
    return (None, buffered, rest, "empty") if ended else None


def _open_stream_window_bounded(chunks, outbound, max_bytes: int, max_seconds: float):
    """``_open_stream_window`` with a wall-clock budget (see its *bounded*)."""
    reader = _PrefetchIter(chunks, _StreamEndWatch(outbound, []))
    buffered: list[bytes] = []
    total = 0
    started = time.monotonic()
    while True:
        if buffered:
            wait = max_seconds - (time.monotonic() - started)
            if wait <= 0:
                return None, buffered, reader, "budget"
        else:
            # Before the first chunk the window waits as an unbounded one
            # would (the connect/read timeouts govern that wait).
            wait = 1.0
        kind, chunk = reader.get(wait)
        if kind == "timeout":
            continue
        if kind == "error":
            raise chunk
        if kind == "end":
            return _window_verdict(buffered, outbound, reader, True)
        if not chunk:
            continue
        buffered.append(chunk)
        total += len(chunk)
        verdict = _window_verdict(buffered, outbound, reader, False)
        if verdict is not None:
            return verdict
        if total >= max_bytes or (time.monotonic() - started) >= max_seconds:
            return None, buffered, reader, "budget"


class _ReplayUpstream:
    """A already-consumed upstream stream, re-served from memory.

    ``server.stream_buffer_full`` reads a candidate's whole response before
    committing, which means the real ``requests.Response`` is exhausted by the
    time the relay code runs. Both relay paths (identity passthrough and the
    dialect translator) expect an object they can iterate and close, so the
    buffered bytes are handed back wearing the same shape. Only the members
    those paths actually touch are implemented.
    """

    def __init__(self, status_code: int, chunks: list[bytes]) -> None:
        self.status_code = status_code
        self.headers: dict = {"Content-Type": "text/event-stream"}
        self._chunks = chunks

    def iter_content(self, chunk_size=None):  # noqa: ANN001 — requests' signature
        yield from self._chunks

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:  # noqa: ANN002
        return False


def _drain_stream(
    rest, buffered: list[bytes], max_bytes: int
) -> tuple[bool, str]:
    """Read the remainder of a stream into *buffered*.

    Returns ``(ok, detail)``. ``ok`` is False when the upstream died partway,
    which — because nothing has been sent to the client yet — the caller can
    still treat as an ordinary candidate failure and fail over from.

    Stops early once *max_bytes* is buffered. A response that large is being
    relayed to a client that asked for a stream, so the right move is to commit
    what we have and hand the rest over incrementally rather than grow the
    buffer without bound.
    """
    total = sum(len(c) for c in buffered)
    try:
        for chunk in rest:
            if not chunk:
                continue
            buffered.append(chunk)
            total += len(chunk)
            if total >= max_bytes:
                return True, "truncated"
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
        return False, f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        print(f"[server:_drain_stream] {e}")
        traceback.print_exc()
        return False, f"{type(e).__name__}: {e}"
    return True, "complete"


def _sse_prefix_is_error(prefix: bytes) -> bool:
    """True when the opening SSE bytes encode a JSON object carrying an error."""
    for line in prefix.split(b"\n"):
        line = line.strip()
        if line.startswith(b"data:"):
            line = line[len(b"data:"):].strip()
        if not line or line == b"[DONE]":
            continue
        try:
            data = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and data.get("error"):
            return True
    return False


# ---------------------------------------------------------------------------
# Virtual models — shared cycling logic + per-model candidate selectors
# ---------------------------------------------------------------------------

def _candidate_max_attempts(idx: int, total: int) -> int:
    """How many times to try one candidate before failing over.

    While alternatives remain (not the last candidate) a transient failure
    (429/5xx/timeout) fails over *immediately* — one attempt, no backoff — so a
    rate-limited or flaky upstream never stalls the pipeline when another (often
    free or local) model could answer now. The last candidate, having no
    fallback, gets the full ``_VIRTUAL_MAX_RETRIES`` same-candidate retries.
    """
    return (_VIRTUAL_MAX_RETRIES + 1) if idx == total - 1 else 1


def _record_quota_saturation(provider_name: str, provider_cfg: dict, upstream_model: str, retry_after) -> None:
    """Cool a candidate (and, for allowance-backed providers, its circuit) on a quota error.

    Marks the specific account/model saturated so it drops to the back of the
    pool until its reset. When the provider carries a shared ``free_allowance``
    the whole provider/account circuit is opened too, so concurrent in-flight
    requests stop hammering an allowance that's already depleted.
    """
    account_id = provider_account_id(provider_cfg)
    _mark_saturated(_usage_key(provider_name, upstream_model, account_id), retry_after)
    if _provider_free_allowance(provider_cfg):
        _mark_provider_circuit(provider_name, account_id, retry_after)


def _call_with_account_failover(
    endpoint: str,
    provider_name: str,
    provider_cfg: dict,
    payload: dict,
    timeout: int,
    *,
    forwarded_headers: dict | None = None,
    config: dict | None = None,
) -> tuple["Response | None", str | None]:
    """Call one model, rotating across the provider's accounts on quota errors.

    Tries the provider's accounts fresh-first (cooling ones last), cooling any
    that return a 402/429 or quota-shaped body so the rotation is sticky. Returns
    early on the first usable response or on a non-quota hard error (which another
    account would hit the same way). Returns ``(resp, account_id)`` of the winning
    — or last — attempt. Usage is NOT recorded here; the caller records it under
    the returned account_id. This is fusion's per-model equivalent of the plain
    cycling engine's account rotation, used by the panel, judge, and synthesizer.
    """
    upstream_model = payload.get("model")
    cfg_for_budget = config if config is not None else load_config()
    accounts = provider_accounts(provider_cfg)
    fresh = [a for a in accounts if not _is_candidate_saturated(provider_name, upstream_model, a.id)]
    cooling = [a for a in accounts if _is_candidate_saturated(provider_name, upstream_model, a.id)]
    last_resp: Response | None = None
    last_acct: str | None = None
    for acct in fresh + cooling:
        # Every fusion upstream call (panel, reserve backfill, retries, judge,
        # synthesizer) passes through here, and each account rotation is a new
        # paid attempt: re-check the budget (and ledger) before every one, so a
        # charge that just crossed the limit stops the next attempt.
        budget_err = _enforce_provider_budget(
            provider_name, provider_cfg, upstream_model, cfg_for_budget,
        )
        if budget_err is not None:
            return budget_err, None
        bound = account_bound_cfg(provider_cfg, acct)
        resp = _proxy_request(endpoint, provider_name, bound, payload, timeout,
                              forwarded_headers=forwarded_headers)
        last_resp, last_acct = resp, acct.id
        if resp.status_code < 400:
            if not _response_unusable(resp.get_data()):
                return resp, acct.id
            if _is_quota_error(200, resp.get_data()):
                _record_quota_saturation(provider_name, bound, upstream_model, None)
                _charge_discarded_response(provider_name, upstream_model, resp,
                                           config, account_id=acct.id, request_payload=payload)
                continue
            return resp, acct.id  # unusable but not quota — let the caller decide
        if _is_quota_error(resp.status_code, resp.get_data()):
            _record_quota_saturation(provider_name, bound, upstream_model, resp.headers.get("Retry-After"))
            continue
        return resp, acct.id  # non-quota hard error — another account won't help
    return last_resp, last_acct


def _bind_freshest_account(provider_name: str, provider_cfg: dict, upstream_model: str) -> tuple[dict, str | None]:
    """Return ``(cfg, account_id)`` bound to the freshest non-cooling account.

    A single-credential provider returns its cfg unchanged. Used by the streaming
    synthesizer, which cannot rotate mid-stream, to at least avoid a credential
    already known to be rate-limited.
    """
    accounts = provider_accounts(provider_cfg)
    if len(accounts) <= 1:
        return provider_cfg, provider_account_id(provider_cfg)
    fresh = [a for a in accounts if not _is_candidate_saturated(provider_name, upstream_model, a.id)]
    chosen = (fresh or accounts)[0]
    return account_bound_cfg(provider_cfg, chosen), chosen.id


def _escalate_budget_if_starved(
    endpoint: str,
    provider_name: str,
    provider_cfg: dict,
    upstream_payload: dict,
    resp: "Response",
    timeout: int,
    label: str,
    *,
    deadline: float | None = None,
) -> "Response":
    """Retry a budget-starved 200 on the *same* candidate with a larger budget.

    When *resp* is an empty completion truncated on ``max_tokens`` (see
    ``_is_budget_truncated_empty``), the model spent its whole budget thinking and
    had nothing left to say. Rather than failing over — the strongest model is
    usually the one that reasons this hard — give it more room: multiply the
    budget and retry, up to ``server.budget_escalation_max_retries`` times or
    until the budget hits the ceiling (see ``_budget_ceiling_for``). Returns the
    first usable response, or the last attempt (which the caller's normal
    failover path then handles — a still-empty body is caught by
    ``_response_unusable`` and walks to the next candidate, so this escalates and
    then fails rather than handing back an empty 200).

    ``server.budget_escalation: false`` skips the whole thing, returning the
    empty body immediately for ordinary failover to handle.

    ``deadline`` is the caller's wall-clock budget. This is the one place that
    spends *several* full timeouts on a single candidate, so without the check a
    240-second cycle budget could still be overrun by two more 60-second calls.
    Keyword-only with a None default, so callers that do not set a deadline (and
    every existing test) behave exactly as before.
    """
    if not _budget_escalation_enabled():
        return resp
    payload = upstream_payload
    for _ in range(max(0, _budget_bump_max_retries())):
        if resp.status_code >= 400 or not _is_budget_truncated_empty(resp.get_data()):
            return resp
        bumped = _bumped_budget(payload, provider_name)
        if bumped is None:
            return resp
        attempt_timeout = _timeout_for_candidate(deadline, timeout)
        if attempt_timeout is None:
            logger.warning(
                "  [%s] %s/%s was budget-starved but the cycle deadline leaves no "
                "room to retry it; returning the empty body",
                label, provider_name, upstream_payload.get("model"),
            )
            return resp
        new_budget = bumped.get("max_completion_tokens") or bumped.get("max_tokens")
        logger.warning(
            "  [%s] %s/%s returned an empty, budget-truncated body; "
            "retrying with a larger token budget (%s)",
            label, provider_name, upstream_payload.get("model"), new_budget,
        )
        # The starved reply was a completed, billed call even though it is
        # discarded for a retry with more room.
        _charge_discarded_response(provider_name, upstream_payload.get("model") or "",
                                   resp, None, request_payload=payload)
        # The retry is another paid call: re-check the budget (and the ledger)
        # now that the starved reply is charged. Refused -> hand back the
        # starved reply, which the caller fails over from like any empty body.
        if _enforce_provider_budget(provider_name, provider_cfg,
                                    upstream_payload.get("model"), load_config()) is not None:
            logger.warning(
                "  [%s] %s/%s: not retrying the budget-starved reply, monthly budget "
                "reached or spend ledger unavailable", label, provider_name,
                upstream_payload.get("model"),
            )
            return resp
        payload = bumped
        resp = _proxy_request(endpoint, provider_name, provider_cfg, payload, attempt_timeout)
    return resp


ROUTE_HEADER_SELECTED_MODEL = "X-LLMProxy-Selected-Model"
ROUTE_HEADER_ROUTE_REASON = "X-LLMProxy-Route-Reason"
# Short alias of the selected upstream, same value as X-LLMProxy-Selected-Model.
ROUTE_HEADER_MODEL = "X-LLMProxy-Model"
# Whether this turn stayed on the model its conversation was pinned to:
# hit (served by the pinned model), moved (pinned elsewhere, served by another),
# miss (keyed conversation with no live pin yet), none (no conversation key).
# Only sent when model pinning is active for the request (a free pool with
# server.free_tier_cache_affinity on).
ROUTE_HEADER_AFFINITY = "X-LLMProxy-Affinity"
# Every provenance header shares this prefix, which is what lets a response
# rebuild copy them forward without having to know their individual names.
ROUTE_HEADER_PREFIX = "x-llmproxy-"


def _route_reason_with_attempt(route_reason: str, attempt_index: int) -> str:
    """Append the failover marker when *attempt_index* is not the ranked pick.

    ``attempt_index`` is 0 for the first-ranked candidate; anything higher means
    the ranked pick failed and this is a failover, which is appended to the
    reason so the provenance alone distinguishes "chosen" from "settled for".
    """
    if attempt_index > 0:
        return f"{route_reason},{ROUTE_SOURCE_FAILOVER}#{attempt_index}"
    return route_reason


def _note_selected_model(
    provider_name: str,
    upstream_model: str,
    *,
    route_reason: str | None = None,
    attempt_index: int = 0,
) -> None:
    """Record which candidate served this request, for the after_request stamp.

    Callers record at the moment of selection; ``_stamp_route_provenance`` then
    applies the headers to whatever ``Response`` finally leaves the app. The two
    halves together are what make the guarantee hold. A response object is
    rebuilt several times downstream of selection — dialect rendering, error
    wrapping, cache replay — and any rebuild that does not deliberately copy
    headers drops them silently, which is exactly how the route headers came to
    be missing from /v1/messages and /v1/responses. Stamping at the single exit
    point all replies pass through means a future rebuild cannot reintroduce
    that.

    A no-op outside a request context, so the cycling engines remain directly
    callable from unit tests.
    """
    if not has_request_context():
        return
    try:
        g.llmproxy_selected_model = f"{provider_name}/{upstream_model}"
        if route_reason is not None:
            g.llmproxy_route_reason = _route_reason_with_attempt(route_reason, attempt_index)
    except Exception as e:  # noqa: BLE001 - never fail a request over provenance
        print(f"[server:_note_selected_model] {e}")
        traceback.print_exc()


def _note_affinity_pin(affinity_key: str | None) -> None:
    """Remember, for the response headers, which model this conversation was pinned to.

    Read BEFORE the turn runs, because a success re-pins to whatever served it.
    A no-op outside a request context.
    """
    if not has_request_context():
        return
    try:
        target = _affinity_pinned_target(affinity_key) if affinity_key else None
        g.llmproxy_affinity = {
            "keyed": bool(affinity_key),
            "pin": f"{target[0]}/{target[1]}" if target else None,
        }
    except Exception as e:  # noqa: BLE001 - never fail a request over provenance
        logger.debug("[server:_note_affinity_pin] %s", e)


def _note_affinity_commit(provider_name: str, upstream_model: str) -> None:
    """Record that *provider_name/upstream_model* actually served this request.

    Called by the cycling engines at the point a candidate's reply is accepted
    (the same point ``on_success`` re-pins), never before trying a candidate.
    ``_note_selected_model`` runs before each attempt, so the "selected" model
    of a request whose every candidate failed, including a final HTTP 200
    that failed the forced-capability or usable-body check, is merely the last
    one tried; only this record says a reply was committed.
    """
    if not has_request_context():
        return
    try:
        state = g.get("llmproxy_affinity")
        if isinstance(state, dict):
            state["committed"] = f"{provider_name}/{upstream_model}"
    except Exception as e:  # noqa: BLE001 - never fail a request over provenance
        logger.debug("[server:_note_affinity_commit] %s", e)


def _affinity_outcome(selected: str | None) -> str | None:
    """``hit``/``moved``/``miss``/``none`` for this request, or None when not tracked.

    None as well when no model served the request: a pin cannot have been hit
    or moved by a reply nobody produced. "Served" means committed by the
    cycling engine (``_note_affinity_commit``); *selected* must match it, so a
    rejected final 200 (selected but never committed) reports nothing.
    """
    if not selected:
        return None
    state = g.get("llmproxy_affinity")
    if not isinstance(state, dict):
        return None
    if state.get("committed") != selected:
        return None
    if not state.get("keyed"):
        return "none"
    pin = state.get("pin")
    if not pin:
        return "miss"
    return "hit" if selected == pin else "moved"


def _stamp_route_provenance(resp: "Response") -> "Response":
    """Apply the recorded route provenance to *resp* if it is not already there.

    Called from the ``after_request`` hook, so it sees the final response object
    however many times it was rebuilt on the way. Values already present win:
    ``_stamp_route_headers`` stamps at the point of selection so a response
    carries them the moment it is built, and this pass only fills the gaps.

    Flask finalizes the response — running ``after_request`` — before the WSGI
    server iterates the body, so streamed replies get their headers before any
    bytes flow.
    """
    try:
        selected = g.get("llmproxy_selected_model")
        if selected and ROUTE_HEADER_SELECTED_MODEL not in resp.headers:
            resp.headers[ROUTE_HEADER_SELECTED_MODEL] = selected
        reason = g.get("llmproxy_route_reason")
        if reason and ROUTE_HEADER_ROUTE_REASON not in resp.headers:
            resp.headers[ROUTE_HEADER_ROUTE_REASON] = reason
        served = resp.headers.get(ROUTE_HEADER_SELECTED_MODEL) or selected
        if served and ROUTE_HEADER_MODEL not in resp.headers:
            resp.headers[ROUTE_HEADER_MODEL] = served
        # Only a successful reply says anything about the pin: a 400 from
        # context fit or a 5xx after every candidate failed served nothing, and
        # on_success (which moves the pin) never ran.
        outcome = _affinity_outcome(served) if 200 <= resp.status_code < 300 else None
        if outcome and ROUTE_HEADER_AFFINITY not in resp.headers:
            resp.headers[ROUTE_HEADER_AFFINITY] = outcome
    except Exception as e:  # noqa: BLE001 — never fail a served response over a header
        print(f"[server:_stamp_route_provenance] {e}")
        traceback.print_exc()
    return resp


def _carry_route_headers(src: "Response", dst: "Response") -> "Response":
    """Copy the ``X-LLMProxy-*`` headers from *src* onto *dst*.

    For the places that deliberately rebuild a response and must not lose the
    provenance stamped upstream of them. Only this prefix is copied: the rebuilt
    body has its own length and content type, so carrying everything across
    would hand the client a wrong ``Content-Length``.
    """
    try:
        for key, value in src.headers.items():
            if key.lower().startswith(ROUTE_HEADER_PREFIX):
                dst.headers[key] = value
    except Exception as e:  # noqa: BLE001 — never fail a served response over a header
        print(f"[server:_carry_route_headers] {e}")
        traceback.print_exc()
    return dst


def _report_route_enabled(config: dict | None = None) -> bool:
    """Whether to attach the additive ``llmproxy_route`` body block.

    On by default: strict OpenAI clients ignore unknown top-level keys, which is
    the same bet ``llmproxy_fusion`` already makes. The switch exists for a
    client that validates its response schema strictly enough to reject one.
    Turning it off leaves the response headers in place.
    """
    return _config_bool("report_route", True, config)


def _build_route_report(
    virtual_model: str,
    provider_name: str,
    upstream_model: str,
    route_reason: str | None,
    attempt_index: int,
) -> dict:
    """Assemble the ``llmproxy_route`` block for the candidate that answered."""
    return _route_report.build_route_report(
        virtual=virtual_model,
        provider=provider_name,
        model=upstream_model,
        route_reason=_route_reason_with_attempt(route_reason, attempt_index)
        if route_reason is not None else None,
        attempt_index=attempt_index,
    )


def _stamp_route_headers(
    resp: "Response",
    route_reason: str | None,
    provider_name: str,
    upstream_model: str,
    attempt_index: int,
    *,
    virtual_model: str | None = None,
    config: dict | None = None,
) -> "Response":
    """Record on *resp* which candidate served it and why it was ranked first.

    ``attempt_index`` is 0 for the first-ranked candidate; anything higher means
    the ranked pick failed and this is a failover, which is appended to the
    reason so a header alone distinguishes "chosen" from "settled for".

    Also records the selection on the request context, so the after_request
    stamp can restore the headers if a later rebuild drops them, and — when the
    request named a virtual model — attaches the same facts to the JSON body,
    since most SDK clients never expose response headers to their callers.
    """
    _note_selected_model(
        provider_name, upstream_model,
        route_reason=route_reason, attempt_index=attempt_index,
    )
    if route_reason is None:
        return resp
    reason = _route_reason_with_attempt(route_reason, attempt_index)
    try:
        resp.headers[ROUTE_HEADER_ROUTE_REASON] = reason
        resp.headers[ROUTE_HEADER_SELECTED_MODEL] = f"{provider_name}/{upstream_model}"
    except Exception:  # noqa: BLE001 — never fail a served response over a header
        logger.debug("could not stamp route headers", exc_info=True)
    if virtual_model is None or not _report_route_enabled(config):
        return resp
    # Only JSON bodies: a streamed response carries its provenance in a leading
    # SSE frame instead, and an error body is left exactly as the upstream sent
    # it so the client still sees the real diagnostic.
    try:
        if not (200 <= resp.status_code < 300):
            return resp
        if not (resp.content_type or "").startswith("application/json"):
            return resp
        report = _build_route_report(
            virtual_model, provider_name, upstream_model, route_reason, attempt_index,
        )
        injected = _route_report.inject_route_report(resp.get_data(), report)
        return _carry_route_headers(resp, Response(
            injected, status=resp.status_code, content_type=resp.content_type,
        ))
    except Exception as e:  # noqa: BLE001 — never fail a served response over provenance
        print(f"[server:_stamp_route_headers] {e}")
        traceback.print_exc()
        return resp


def _proxy_cycling_non_streaming(
    endpoint: str,
    label: str,
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    timeout: int,
    on_success: Callable[..., None] | None = None,
    route_reason: str | None = None,
    virtual_model: str | None = None,
    config: dict | None = None,
) -> Response:
    """Try each candidate in order, returning the first success.

    Failover is triggered by any of: an HTTP error, a 200 that fails to deliver
    a *forced* capability (e.g. ``tool_choice`` forced a tool call but the body
    has none), or a 200 whose body is unusable (an error object or no
    ``choices``).  A *transient* failure (HTTP 429/5xx, which also covers the
    502/504 ``_proxy_request`` synthesizes for connection errors and timeouts)
    fails over to the next candidate immediately while alternatives remain, and
    is only retried on the same candidate (up to ``_VIRTUAL_MAX_RETRIES`` times
    with a short backoff) when it is the last candidate — see
    ``_candidate_max_attempts``.  When every candidate is exhausted the last
    response is returned so the client still receives the real upstream body
    rather than a synthesized error.

    Before failing over a 200, a candidate that answered with an empty completion
    truncated on ``max_tokens`` (a reasoning model that spent the whole budget
    thinking) is retried on the *same* candidate with a larger token budget — see
    ``_escalate_budget_if_starved`` — so the strongest model still answers instead
    of being skipped for an avoidable empty body.

    ``on_success`` is invoked as ``on_success(provider, model, body)`` with the
    successful response bytes so the caller can record token + cost usage.
    """
    candidate_timeout = min(timeout, _virtual_timeout(config) or _VIRTUAL_CANDIDATE_TIMEOUT)
    deadline = _cycle_deadline(config)
    total = len(candidates)
    last: Response | None = None
    _attempted: list[tuple[str, str, int | None]] = []
    budget_blocked: list[dict] = []
    cfg_for_budget = config if config is not None else load_config()
    tried_idx = 0
    toolcall = _toolcall_policy(payload, endpoint, config)
    validate_tools = toolcall is not None and toolcall.validate
    # A work queue rather than a plain enumerate, so a candidate whose tool
    # calls fail validation can be retried in place (same rank, so the retry
    # is not reported as a failover) before the loop moves on.
    cand_queue: list[tuple[int, tuple[str, dict, str], int]] = [
        (i, c, 0) for i, c in enumerate(candidates)
    ]
    qpos = 0
    # Whether a candidate other than the current one had already failed when
    # the current one was first tried: only the ranked pick of a clean walk
    # gets same-route tool-call retries (see toolcall_same_route_retries).
    cand_prior_failed = False
    while qpos < len(cand_queue):
        idx, (provider_name, provider_cfg, upstream_model), toolcall_tries = cand_queue[qpos]
        qpos += 1
        if toolcall_tries == 0:
            cand_prior_failed = bool(_attempted) or last is not None
        if _is_paid_call(provider_name, provider_cfg, upstream_model, cfg_for_budget):
            b_status = _check_provider_budget(provider_name, provider_cfg)
            if b_status is not None and b_status["exceeded"]:
                _maybe_log_budget_alert(b_status)
                budget_blocked.append(b_status)
                logger.warning(
                    "  [%s] skipping %s/%s: monthly budget exceeded ($%.4f / $%.2f)",
                    label, provider_name, upstream_model, b_status["spend_usd"] or 0.0, b_status["limit_usd"] or 0.0,
                )
                continue
        # The first candidate always gets its attempt: an already-tight budget
        # must never produce a 503 with zero upstream calls made.
        attempt_timeout = candidate_timeout if tried_idx == 0 else _timeout_for_candidate(
            deadline, candidate_timeout
        )
        tried_idx += 1
        if attempt_timeout is None:
            logger.warning(
                "  [%s] cycle deadline reached after %d candidate(s); returning the last error",
                label, idx,
            )
            break
        account_id = provider_account_id(provider_cfg)
        upstream_payload = {**payload, "model": upstream_model}
        # Record the candidate before trying it, not only on success. When every
        # candidate fails, the reply that says so is exactly the one where
        # knowing the last model tried is most useful, and it has no other way
        # to say. A success overwrites this with the same value.
        _note_selected_model(
            provider_name, upstream_model, route_reason=route_reason, attempt_index=idx,
        )
        max_attempts = _candidate_max_attempts(idx, total)
        for attempt in range(max_attempts):
            logger.info("  [%s] trying candidate %d/%d: %s/%s",
                        label, idx + 1, total, provider_name, upstream_model)
            _started = time.monotonic()
            resp = _proxy_request(endpoint, provider_name, provider_cfg, upstream_payload, attempt_timeout)
            _elapsed_ms = (time.monotonic() - _started) * 1000.0
            if resp.status_code < 400 or not _is_transient_status(resp.status_code):
                break
            if attempt < max_attempts - 1:
                # Same-candidate retries only happen on the last candidate, so an
                # exhausted budget here means there is nowhere left to go anyway;
                # spending the backoff would be pure added latency.
                retry_timeout = _timeout_for_candidate(deadline, candidate_timeout)
                if retry_timeout is None:
                    logger.warning(
                        "  [%s] %s/%s returned %d but the cycle deadline leaves no room to retry",
                        label, provider_name, upstream_model, resp.status_code,
                    )
                    break
                logger.warning(
                    "  [%s] %s/%s returned %d, retrying (%d/%d)",
                    label, provider_name, upstream_model, resp.status_code,
                    attempt + 1, max_attempts - 1,
                )
                attempt_timeout = retry_timeout
                time.sleep(_VIRTUAL_RETRY_BACKOFF)
        # A 200 that emitted no visible content only because it ran out of token
        # budget gets a larger budget on this same candidate before we fail over.
        if resp.status_code < 400:
            resp = _escalate_budget_if_starved(
                endpoint, provider_name, provider_cfg, upstream_payload,
                resp, attempt_timeout, label, deadline=deadline,
            )
        if resp.status_code < 400:
            body = resp.get_data()
            if toolcall is not None:
                body, _tc_notes, _tc_problems = _repair_completion_body(body, toolcall)
                if _tc_notes:
                    resp.set_data(body)
                if _tc_problems:
                    # The single counting point for this response.
                    _note_toolcall_result(provider_name, upstream_model, _tc_problems, config)
                if _tc_problems and validate_tools:
                    # The same-route retry is for the ranked pick only: once any
                    # other candidate has failed in this request (a
                    # forced-capability miss, an error, an invalid call) the walk
                    # is already a failover, and retrying would try one upstream
                    # twice. The ranked pick may be retried up to
                    # toolcall_same_route_retries times.
                    retry_same = (
                        not cand_prior_failed
                        and toolcall_tries < _toolcall_same_route_retries(config)
                    )
                    if retry_same or qpos < len(cand_queue):
                        _record_outcome(provider_name, upstream_model, True,
                                        latency_ms=_elapsed_ms, account_id=account_id)
                        _charge_discarded_response(provider_name, upstream_model, resp, config,
                                                   account_id=account_id,
                                                   request_payload=upstream_payload)
                        _note_candidate_failure(
                            _attempted, provider_name, upstream_model,
                            status=resp.status_code, kind="toolcall",
                            detail="; ".join(_tc_problems), virtual_model=virtual_model,
                            duration_ms=_elapsed_ms,
                        )
                        if route_reason is not None:
                            route_reason = (
                                f"{route_reason},{ROUTE_SOURCE_TOOLCALL}="
                                f"{provider_name}/{upstream_model}"
                            )
                        if retry_same:
                            cand_queue.insert(qpos, (idx, candidates[idx], toolcall_tries + 1))
                        logger.warning(
                            "  [%s] %s/%s returned invalid tool call(s) (%s), %s",
                            label, provider_name, upstream_model, _tc_problems[0],
                            "retrying it" if retry_same else "trying next",
                        )
                        last = resp
                        continue
            if _capability_failed(payload, body):
                # Not a provider fault: the model answered, it just lacks the
                # capability this request forced. Ordering by capability is what
                # fixes that, not demoting the provider's health.
                _record_outcome(provider_name, upstream_model, True,
                                latency_ms=_elapsed_ms, account_id=account_id)
                _charge_discarded_response(provider_name, upstream_model, resp, config,
                                           account_id=account_id, request_payload=upstream_payload)
                logger.warning(
                    "  [%s] %s/%s returned 200 but did not honor a forced capability, trying next",
                    label, provider_name, upstream_model,
                )
                last = resp
                continue
            if _response_unusable(body):
                # Some providers report quota exhaustion as a 200 with an error
                # body — cool it so the rotation is sticky across requests.
                if _is_quota_error(200, body):
                    _record_quota_saturation(provider_name, provider_cfg, upstream_model, None)
                _charge_discarded_response(provider_name, upstream_model, resp, config,
                                           account_id=account_id, request_payload=upstream_payload)
                _record_outcome(provider_name, upstream_model, False,
                                latency_ms=_elapsed_ms, account_id=account_id)
                logger.warning(
                    "  [%s] %s/%s returned 200 with an unusable body (error/empty), trying next",
                    label, provider_name, upstream_model,
                )
                last = resp
                continue
            _record_outcome(provider_name, upstream_model, True,
                            latency_ms=_elapsed_ms, account_id=account_id)
            # A success at or above a recorded size limit disproves it.
            _note_accepted_size(provider_name, upstream_model,
                                _payload_size_bytes(payload))
            _note_affinity_commit(provider_name, upstream_model)
            if on_success is not None:
                on_success(provider_name, upstream_model, body, account_id)
            return _stamp_route_headers(
                resp, route_reason, provider_name, upstream_model, idx,
                virtual_model=virtual_model, config=config,
            )
        # A timeout is cooled exactly like a 429. Both mean the same thing to the
        # next request — this candidate is not currently answering — and without
        # a cooldown a timing-out model keeps its place in the order and is
        # picked first again, costing another full timeout every time. Health
        # alone does not cover it: it needs several samples to move, so a model
        # that has started timing out stays ranked first for the several requests
        # it takes to notice.
        if resp.status_code == 413:
            # Not cooled and not counted against health: the candidate is fine,
            # this request was simply too big for it. Remember the size so the
            # ordering can route requests at least that large around it, and
            # leave everything smaller untouched.
            _oversize = _payload_size_bytes(payload)
            _record_oversize(provider_name, upstream_model, _oversize)
            logger.warning(
                "  [%s] %s/%s rejected a %d-byte request as too large; "
                "requests at least that size will route around it",
                label, provider_name, upstream_model, _oversize,
            )
        if _is_timeout_response(resp):
            logger.warning(
                "  [%s] %s/%s timed out after %ss — cooling it like a 429",
                label, provider_name, upstream_model, attempt_timeout,
            )
            _record_quota_saturation(provider_name, provider_cfg, upstream_model, None)
        elif _is_quota_error(resp.status_code, resp.get_data()):
            _record_quota_saturation(
                provider_name, provider_cfg, upstream_model, resp.headers.get("Retry-After")
            )
        if _is_upstream_failure(status=resp.status_code):
            _record_outcome(provider_name, upstream_model, False,
                            latency_ms=_elapsed_ms, account_id=account_id)
        _body = resp.get_data()
        _cap = _note_capability_rejection(
            provider_name, upstream_model, resp.status_code, _body
        )
        _note_candidate_failure(
            _attempted, provider_name, upstream_model,
            status=resp.status_code,
            kind=_classify_failure(resp.status_code, _body, capability=_cap,
                                   timed_out=_is_timeout_response(resp)),
            detail=_body,
            virtual_model=virtual_model,
            duration_ms=_elapsed_ms,
        )
        logger.warning(
            "  [%s] %s/%s returned %d, trying next", label, provider_name, upstream_model, resp.status_code
        )
        last = resp

    if last is None:
        if budget_blocked:
            return _error_body_response(_billing.budget_exceeded_error_body(budget_blocked[0]),
                                        _billing.budget_refusal_status_code(budget_blocked[0]))
        return _error(f"No '{label}' models available.", status=503)
    if last.status_code < 400:
        # A 200 that failed a content check (a forced tool call that never came,
        # an unusable body). There is no upstream error status to sanitize, and
        # handing the client the real body is deliberate — see the docstring.
        return last
    status = _exhausted_pool_status(_attempted)
    if status == last.status_code:
        # Unanimous and meaningful to the client — relay it untouched, headers
        # and all, so a Retry-After on a 429 survives.
        return last
    logger.warning(
        "  [%s] every candidate failed (%s); returning %d rather than relaying %d",
        label, ", ".join(f"{pn}/{um}={st}" for pn, um, st in _attempted),
        status, last.status_code,
    )
    return _error_body_response(
        _exhausted_pool_body(label, _attempted, _failure_detail(last.get_data())), status
    )


def _proxy_cycling_streaming(
    endpoint: str,
    label: str,
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    timeout: int,
    on_success: Callable[..., None] | None = None,
    config: dict | None = None,
    *,
    inbound=None,
    route_reason: str | None = None,
    virtual_model: str | None = None,
) -> Response:
    """
    Try each candidate in order.  Checks the HTTP status code — and peeks at the
    first streamed chunk — before committing to stream the response, so failed
    upstreams (including a 200 that immediately errors inside the stream) are
    skipped transparently.  A *transient* failure (HTTP 429/5xx, timeout, or
    connection error) fails over to the next candidate immediately while
    alternatives remain, and is retried on the same candidate (up to
    ``_VIRTUAL_MAX_RETRIES`` times with a short backoff) only when it is the last
    candidate — see ``_candidate_max_attempts``.  When all candidates fail the
    last upstream error body is returned so clients receive the same diagnostic
    information as the non-streaming path.

    Each candidate's ``protocol`` selects its outbound adapter; ``inbound`` (the
    client dialect, default openai) renders the canonical stream. When both are
    identities the raw passthrough below is used unchanged.

    ``on_success`` is invoked (pre-stream) as ``on_success(provider, model)`` to
    count the request for load balancing; token + cost totals are recorded
    post-stream.
    """
    virtual_timeout = _virtual_timeout(config)
    candidate_timeout = min(timeout, virtual_timeout or _VIRTUAL_CANDIDATE_TIMEOUT)
    deadline = _cycle_deadline(config)
    inbound = inbound or get_inbound("openai")
    total = len(candidates)
    last_error: tuple[bytes, int, str] | None = None
    _attempted: list[tuple[str, str, int | None]] = []
    _last_detail: str = ""
    budget_blocked: list[dict] = []
    cfg_for_budget = config if config is not None else load_config()
    tried_idx = 0
    toolcall = _toolcall_policy(payload, endpoint, config)
    validate_tools = toolcall is not None and toolcall.validate
    # See _proxy_cycling_non_streaming: a queue so a candidate whose opening
    # tool calls fail validation can be retried in place before failing over.
    cand_queue: list[tuple[int, tuple[str, dict, str], int]] = [
        (i, c, 0) for i, c in enumerate(candidates)
    ]
    qpos = 0
    # Whether a candidate other than the current one had already failed when
    # the current one was first tried: only the ranked pick of a clean walk
    # gets same-route tool-call retries (see toolcall_same_route_retries).
    cand_prior_failed = False

    while qpos < len(cand_queue):
        idx, (provider_name, provider_cfg, upstream_model), toolcall_tries = cand_queue[qpos]
        qpos += 1
        if toolcall_tries == 0:
            cand_prior_failed = bool(_attempted) or last_error is not None
        if _is_paid_call(provider_name, provider_cfg, upstream_model, cfg_for_budget):
            b_status = _check_provider_budget(provider_name, provider_cfg)
            if b_status is not None and b_status["exceeded"]:
                _maybe_log_budget_alert(b_status)
                budget_blocked.append(b_status)
                logger.warning(
                    "  [%s] skipping %s/%s: monthly budget exceeded ($%.4f / $%.2f)",
                    label, provider_name, upstream_model, b_status["spend_usd"] or 0.0, b_status["limit_usd"] or 0.0,
                )
                continue
        # As on the non-streaming path, candidate 0 always gets its attempt.
        # Note the deadline bounds time-to-*commit*, not stream duration: once a
        # stream is committed below, the generator runs for as long as the model
        # talks. A twenty-minute legitimate generation must not be killed by a
        # routing budget.
        attempt_timeout = candidate_timeout if tried_idx == 0 else _timeout_for_candidate(
            deadline, candidate_timeout
        )
        tried_idx += 1
        if attempt_timeout is None:
            logger.warning(
                "  [%s] cycle deadline reached after %d candidate(s); returning the last error",
                label, idx,
            )
            break
        account_id = provider_account_id(provider_cfg)
        upstream_payload = {**payload, "model": upstream_model}
        # Record the candidate before trying it, not only on success. When every
        # candidate fails, the reply that says so is exactly the one where
        # knowing the last model tried is most useful, and it has no other way
        # to say. A success overwrites this with the same value.
        _note_selected_model(
            provider_name, upstream_model, route_reason=route_reason, attempt_index=idx,
        )
        max_attempts = _candidate_max_attempts(idx, total)
        base_url = provider_base_url(provider_cfg)
        outbound = get_outbound(provider_cfg.get("protocol"))
        url, headers, body = _build_upstream_request(
            outbound, endpoint, base_url, provider_cfg, upstream_payload,
            stream=True, forwarded_headers=_forwarded_client_headers(),
        )
        # Shrink the read timeout too. It governs how long we wait for bytes
        # *before committing*; left at the full stream_timeout, one silent
        # upstream could eat the entire deadline inside a single post().
        read_timeout = timeout if deadline is None else min(timeout, max(attempt_timeout, 1.0))
        if virtual_timeout is not None:
            # This is a socket-level read timeout, so it stays in force for the
            # life of the connection — including inside iter_content, after the
            # stream has committed. That is deliberate and is the only thing that
            # can catch a stream which starts normally and then goes quiet: by
            # then the bytes belong to the client and no failover is possible, so
            # a bound on the gap between chunks is all that is left. It measures
            # silence, never total duration, so a long steady generation is safe.
            read_timeout = min(read_timeout, virtual_timeout)

        # Open the upstream. Transient failures fail over to the next candidate
        # immediately unless this is the last one (then same-candidate retries).
        resp = None
        _open_started = time.monotonic()
        for attempt in range(max_attempts):
            logger.info("  [%s] trying candidate %d/%d: %s/%s  [streaming]",
                        label, idx + 1, total, provider_name, upstream_model)
            try:
                resp = requests.post(url, headers=headers, json=body, stream=True,
                                     timeout=(attempt_timeout, read_timeout))
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                if attempt < max_attempts - 1 and _timeout_for_candidate(
                    deadline, candidate_timeout
                ) is not None:
                    logger.warning("  [%s] %s/%s connect error: %s, retrying (%d/%d)",
                                   label, provider_name, upstream_model, e, attempt + 1, max_attempts - 1)
                    time.sleep(_VIRTUAL_RETRY_BACKOFF)
                    continue
                logger.warning("  [%s] %s/%s error: %s, trying next", label, provider_name, upstream_model, e)
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _cool_on_timeout(e, label, provider_name, provider_cfg, upstream_model)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    kind=_exception_failure_kind(e), detail=str(e),
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                resp = None
                break
            except Exception as e:
                if _is_upstream_failure(e):
                    _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                logger.warning("  [%s] %s/%s error: %s, trying next", label, provider_name, upstream_model, e)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    kind=_exception_failure_kind(e), detail=str(e),
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                resp = None
                break
            if resp.status_code < 400 or not _is_transient_status(resp.status_code):
                break
            if attempt < max_attempts - 1 and _timeout_for_candidate(
                deadline, candidate_timeout
            ) is not None:
                logger.warning("  [%s] %s/%s -> %d, retrying (%d/%d)",
                               label, provider_name, upstream_model, resp.status_code, attempt + 1, max_attempts - 1)
                resp.close()
                time.sleep(_VIRTUAL_RETRY_BACKOFF)

        if resp is None:
            continue
        if resp.status_code >= 400:
            if resp.status_code == 413:
                # As on the non-streaming path: remember the size rather than
                # cooling the candidate, so only requests at least this large
                # route around it. See the oversize registry.
                _oversize = _payload_size_bytes(payload)
                _record_oversize(provider_name, upstream_model, _oversize)
                logger.warning(
                    "  [%s] %s/%s rejected a %d-byte request as too large; "
                    "requests at least that size will route around it",
                    label, provider_name, upstream_model, _oversize,
                )
            if _is_quota_error(resp.status_code, resp.content):
                _record_quota_saturation(
                    provider_name, provider_cfg, upstream_model, resp.headers.get("Retry-After")
                )
            last_error = (
                resp.content,
                resp.status_code,
                resp.headers.get("Content-Type", "application/json"),
            )
            if _is_upstream_failure(status=resp.status_code):
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
            _body = resp.content
            _cap = _note_capability_rejection(
                provider_name, upstream_model, resp.status_code, _body
            )
            _last_detail = _note_candidate_failure(
                _attempted, provider_name, upstream_model,
                status=resp.status_code,
                kind=_classify_failure(resp.status_code, _body, capability=_cap),
                detail=_body,
                virtual_model=virtual_model,
                duration_ms=(time.monotonic() - _open_started) * 1000.0,
            )
            resp.close()
            logger.warning(
                "  [%s] %s/%s -> %d, trying next", label, provider_name, upstream_model, resp.status_code
            )
            continue

        try:
            # Inspect the opening of the stream so a 200 that immediately emits
            # an SSE error event fails over like an HTTP error instead of being
            # handed to the client.  Everything read here is replayed verbatim,
            # so the first token is never dropped.
            #
            # With ``server.stream_commit_on_content`` the inspection widens from
            # the first non-empty chunk to the first chunk carrying real output
            # (see ``_open_stream_window``): many providers emit a role preamble
            # before anything else, so surviving a one-chunk peek does not mean
            # the generation works.
            if _precommit_window_enabled(config) or validate_tools:
                # A tool-carrying request always waits for the first output, so
                # the tool-call hold below can see whether it is a call.
                _window_seconds = _precommit_max_seconds(deadline, config)
                if validate_tools:
                    _window_seconds = max(_window_seconds, _toolcall_hold_seconds(deadline, config))
                error_body, buffered, rest, window_reason = _open_stream_window(
                    resp, outbound,
                    max_bytes=_config_int(
                        "stream_precommit_max_bytes", _DEFAULT_PRECOMMIT_MAX_BYTES, config
                    ),
                    max_seconds=_window_seconds,
                    bounded=validate_tools,
                )
                if isinstance(rest, _PrefetchIter):
                    # The helper thread may already hold chunks: from here the
                    # upstream is read through ``rest`` only.
                    resp = _HeldUpstream(resp, rest)
            else:
                error_body, prefix, rest = _peek_stream(resp)
                buffered = [prefix] if prefix else []
                window_reason = "peek" if prefix else "empty"
            if error_body is not None:
                # A stream that opens with a quota error cools the candidate too.
                if _is_quota_error(None, error_body):
                    _record_quota_saturation(provider_name, provider_cfg, upstream_model, None)
                last_error = (error_body, 502, "text/event-stream")
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200,
                    kind=("quota" if _is_quota_error(None, error_body) else "stream"),
                    detail=error_body, virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                resp.close()
                logger.warning(
                    "  [%s] %s/%s -> 200 then stream error, trying next",
                    label, provider_name, upstream_model,
                )
                continue
            if window_reason == "empty":
                # The upstream accepted the request, said nothing usable, and
                # closed. Non-streaming calls this an unusable body and fails
                # over; streaming could not see it until the window existed.
                last_error = (
                    b'data: {"error":{"message":"Upstream stream produced no output."}}\n\n',
                    502,
                    "text/event-stream",
                )
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200, kind="stream",
                    detail="Upstream stream produced no output.",
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                resp.close()
                logger.warning(
                    "  [%s] %s/%s -> 200 but the stream produced no output, trying next",
                    label, provider_name, upstream_model,
                )
                continue
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            _record_outcome(provider_name, upstream_model, False, account_id=account_id)
            _cool_on_timeout(e, label, provider_name, provider_cfg, upstream_model)
            _last_detail = _note_candidate_failure(
                _attempted, provider_name, upstream_model,
                kind=_exception_failure_kind(e), detail=str(e),
                virtual_model=virtual_model,
                duration_ms=(time.monotonic() - _open_started) * 1000.0,
            )
            logger.warning("  [%s] %s/%s error mid-peek: %s, trying next", label, provider_name, upstream_model, e)
            resp.close()
            continue

        # Tool-call hold. When a tool-carrying request's stream opens with a tool
        # call (native, or recognised markup such as DeepSeek DSML), read the
        # rest of it before committing, so an invalid or empty call can be
        # retried on this candidate and then failed over, exactly like a 500. A
        # stream that opens with prose commits at once and streams as usual; its
        # calls are still repaired in the relay and only counted there.
        #
        # ``_tc_validated`` marks a stream whose calls were validated (and
        # counted) here, so the relay neither counts them again nor needs to;
        # ``_tc_consolidate`` asks the relay to send native arguments repaired.
        _tc_validated = False
        _tc_consolidate = False
        _tc_problems: list[str] = []
        if validate_tools and window_reason == "content" and not _stream_buffer_full_enabled(config):
            _decision, _hold_detail, rest = _hold_tool_stream(
                rest, buffered, outbound,
                max_bytes=_config_int(
                    "stream_buffer_max_bytes", _DEFAULT_STREAM_BUFFER_MAX_BYTES, config
                ),
                max_seconds=_toolcall_hold_seconds(deadline, config),
                recover=bool(toolcall.recover),
                choices=_requested_choices(payload),
            )
            # From here the rest of the upstream comes from ``rest`` only, for
            # both relay paths (see _HeldUpstream): never from a second
            # iter_content on a response the hold already read.
            resp = _HeldUpstream(resp, rest)
            if _decision == "tool" and _hold_detail.startswith("error"):
                resp.close()
                last_error = (
                    b'data: {"error":{"message":"Upstream stream failed before completion."}}\n\n',
                    502,
                    "text/event-stream",
                )
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200, kind="stream",
                    detail=f"Upstream stream failed while holding a tool call ({_hold_detail}).",
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                logger.warning(
                    "  [%s] %s/%s died while its tool call was held (%s), trying next",
                    label, provider_name, upstream_model, _hold_detail,
                )
                continue
            if _decision == "tool" and _hold_detail == "complete":
                _tc_problems, _tc_consolidate = _stream_toolcall_problems(
                    buffered, outbound, toolcall
                )
                _tc_validated = True
                window_reason = "toolcall_held"

        # Optional whole-response buffering. This is the only configuration in
        # which a streamed request gets *genuine* end-to-end failover: a provider
        # that dies four fifths of the way through a generation has still sent
        # the client nothing, so it can be failed over exactly like a 500. The
        # price is that time-to-first-token becomes time-to-last-token, which is
        # why it is opt-in rather than the default.
        if _stream_buffer_full_enabled(config):
            ok, detail = _drain_stream(
                rest, buffered,
                _config_int(
                    "stream_buffer_max_bytes", _DEFAULT_STREAM_BUFFER_MAX_BYTES, config
                ),
            )
            whole = b"".join(buffered)
            if not ok:
                resp.close()
                last_error = (
                    b'data: {"error":{"message":"Upstream stream failed before completion."}}\n\n',
                    502,
                    "text/event-stream",
                )
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200, kind="stream",
                    detail=f"Upstream stream failed before completion ({detail}).",
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                logger.warning(
                    "  [%s] %s/%s died mid-stream (%s); buffering let us fail over, trying next",
                    label, provider_name, upstream_model, detail,
                )
                continue
            if _sse_prefix_is_error(whole) or not _sse_window_has_output(buffered, outbound):
                resp.close()
                if _is_quota_error(None, whole):
                    _record_quota_saturation(provider_name, provider_cfg, upstream_model, None)
                last_error = (
                    whole or b'data: {"error":{"message":"Upstream stream produced no output."}}\n\n',
                    502,
                    "text/event-stream",
                )
                _record_outcome(provider_name, upstream_model, False, account_id=account_id)
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200,
                    kind=("quota" if _is_quota_error(None, whole) else "stream"),
                    detail=whole or "Upstream stream produced no output.",
                    virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                logger.warning(
                    "  [%s] %s/%s buffered stream was unusable, trying next",
                    label, provider_name, upstream_model,
                )
                continue
            if validate_tools and detail == "complete":
                # The whole response is in hand: validate its tool calls before
                # committing, exactly like the hold above.
                _tc_problems, _tc_consolidate = _stream_toolcall_problems(
                    buffered, outbound, toolcall
                )
                _tc_validated = True
            # Sound and complete: re-serve it from memory. ``buffered`` is the
            # single replay source: both relay paths replay it as their prefix,
            # so the replay object itself yields nothing (a non-empty one made
            # the translated relay send every buffered byte twice).
            if detail == "truncated":
                # The byte cap stopped the read before the end: commit the
                # buffer as the prefix and relay the live remainder after it
                # (never drop the rest of a call and its finish).
                if not isinstance(resp, _HeldUpstream):
                    resp = _HeldUpstream(resp, rest)
            else:
                resp.close()
                resp = _ReplayUpstream(200, [])
                rest = iter(())
            window_reason = f"buffered:{detail}"

        if _tc_problems:
            # The single counting point for a validated stream (the relay is
            # told not to count it again).
            _note_toolcall_result(provider_name, upstream_model, _tc_problems, config)
            # As on the non-streaming path: only the ranked pick of a clean walk
            # gets same-route retries.
            retry_same = (
                not cand_prior_failed
                and toolcall_tries < _toolcall_same_route_retries(config)
            )
            if retry_same or qpos < len(cand_queue):
                resp.close()
                # The discarded attempt was a finished, billed call: charge it
                # once, here, before the next attempt is budget-checked.
                _charge_discarded_stream(
                    provider_name, upstream_model, buffered, outbound, config,
                    account_id=account_id, request_payload=upstream_payload,
                )
                last_error = (b"".join(buffered), 502, "text/event-stream")
                _last_detail = _note_candidate_failure(
                    _attempted, provider_name, upstream_model,
                    status=200, kind="toolcall",
                    detail="; ".join(_tc_problems), virtual_model=virtual_model,
                    duration_ms=(time.monotonic() - _open_started) * 1000.0,
                )
                if route_reason is not None:
                    route_reason = (
                        f"{route_reason},{ROUTE_SOURCE_TOOLCALL}="
                        f"{provider_name}/{upstream_model}"
                    )
                if retry_same:
                    cand_queue.insert(qpos, (idx, candidates[idx], toolcall_tries + 1))
                logger.warning(
                    "  [%s] %s/%s streamed invalid tool call(s) (%s), %s",
                    label, provider_name, upstream_model, _tc_problems[0],
                    "retrying it" if retry_same else "trying next",
                )
                continue

        # Reactive capability detection (forced-tool/json 200-body checks) is
        # intentionally NOT applied beyond the pre-commit window: validating
        # delta.tool_calls would require buffering the whole SSE stream, which is
        # what ``server.stream_buffer_full`` is for.  Proactive capability
        # ordering still steers streaming requests to capable models.
        #
        # The stream survived the pre-commit window. That is the last moment this
        # path can still fail over: from here the bytes belong to the client.
        # Health is credited here rather than at connect, so "healthy" means the
        # candidate produced output (or exhausted the window) rather than merely
        # having returned a byte. A failure *after* this point is caught by the
        # generator below and demoted through ``_demote_on_mid_stream_failure``.
        _record_outcome(provider_name, upstream_model, True, account_id=account_id)
        # A stream that survived the pre-commit window was accepted, so a size
        # limit recorded for this target at or below this request is wrong.
        _note_accepted_size(provider_name, upstream_model, _payload_size_bytes(payload))
        _note_affinity_commit(provider_name, upstream_model)
        if on_success is not None:
            on_success(provider_name, upstream_model, None, account_id)
        logger.info(
            "  [%s] %s/%s committed (%s)", label, provider_name, upstream_model, window_reason
        )

        # Translation path: pipe the native stream through the adapters.
        if not (outbound.is_identity and inbound.is_identity):
            return _stamp_route_headers(
                _translated_stream_response(
                    resp, outbound, inbound, provider_name, upstream_model, config,
                    prefix=b"".join(buffered), account_id=account_id,
                    request_payload=upstream_payload, toolcall=toolcall,
                    toolcall_count=not _tc_validated, toolcall_consolidate=_tc_consolidate,
                ),
                route_reason, provider_name, upstream_model, idx,
            )

        captured_resp = resp
        captured_provider = provider_name
        captured_model = upstream_model
        captured_prefix = list(buffered)
        captured_rest = rest
        # A stream has no body to inject into, and rewriting the upstream's own
        # chunks would forfeit the byte-for-byte relay the buffered prefix
        # depends on. So the provenance rides one synthetic frame in front.
        captured_lead = (
            _route_report.route_chunk(
                _build_route_report(
                    virtual_model, provider_name, upstream_model, route_reason, idx,
                ),
                upstream_model,
            )
            if virtual_model is not None and _report_route_enabled(config)
            else b""
        )

        tail = bytearray()
        meter = _DeltaMeter()  # output relayed, sizing a usage-less stream's estimate

        def _finish(r=captured_resp, pn=captured_provider, um=captured_model,
                    acct=account_id, tail=tail, meter=meter,
                    sent=upstream_payload) -> None:
            with contextlib.suppress(Exception):
                r.close()
            # The payload is passed explicitly: when the response is closed
            # before its first read, no request context is left to size it.
            _record_stream_usage(pn, um, bytes(tail), config, account_id=acct,
                                 streamed_output_tokens=meter.tokens,
                                 request_payload=sent)

        finish = _OnceFinalizer(_finish)

        @stream_with_context
        def generate(r=captured_resp, pn=captured_provider, um=captured_model,
                     pfx=captured_prefix, rst=captured_rest, acct=account_id,
                     lead=captured_lead, tail=tail, meter=meter, finish=finish,
                     tc_validated=_tc_validated, tc_consolidate=_tc_consolidate):
            try:
                if lead:
                    yield lead
                with r:
                    first = True
                    for chunk in _maybe_toolcall_relay(
                        _normalized_relay(itertools.chain(pfx, rst), endpoint, um, config),
                        endpoint, toolcall, pn, um, config,
                        count=not tc_validated, consolidate=tc_consolidate,
                    ):
                        if chunk:
                            meter.feed_bytes(chunk)
                            if first:
                                logger.info("  upstream %d  first chunk: %s", r.status_code, chunk[:200])
                                first = False
                            yield chunk
                            tail.extend(chunk)
                            if len(tail) > _STREAM_TAIL_BYTES:
                                del tail[:-_STREAM_TAIL_BYTES]
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                logger.error("[%s] provider=%s timed out mid-stream", label, pn)
                _demote_on_mid_stream_failure(pn, um, e, acct)
                for frame in _stream_error_frames("Upstream stream timed out.", um):
                    yield frame
            except Exception as e:
                logger.error("[%s] provider=%s mid-stream error: %s", label, pn, e)
                traceback.print_exc()
                _demote_on_mid_stream_failure(pn, um, e, acct)
                msg = str(e).replace('"', "'")
                for frame in _stream_error_frames(f"Upstream error: {msg}", um):
                    yield frame
            finally:
                finish()

        stream_resp = Response(generate(), content_type="text/event-stream")
        stream_resp.call_on_close(finish)
        return _stamp_route_headers(
            stream_resp, route_reason, provider_name, upstream_model, idx,
        )

    if last_error:
        body, status, ct = last_error
        # Same sanitising as the non-streaming path: a relayed 404 tells an
        # OpenAI-compatible client the model does not exist, which is terminal,
        # so a pool outage silently disables the client's own retry. See
        # _exhausted_pool_status. Synthesized SSE errors (status 502, already
        # ours) carry no upstream status and pass straight through.
        if _attempted:
            sanitized = _exhausted_pool_status(_attempted)
            if sanitized != status:
                logger.warning(
                    "  [%s] every candidate failed (%s); returning %d rather than relaying %d",
                    label, ", ".join(f"{pn}/{um}={st}" for pn, um, st in _attempted),
                    sanitized, status,
                )
                return _error_body_response(
                    _exhausted_pool_body(label, _attempted, _failure_detail(body)), sanitized
                )
        return Response(body, status=status, content_type=ct)
    if _attempted:
        # Every candidate died before producing a response body at all — the
        # classic all-timeouts walk. There is no upstream reply to relay, but
        # candidates WERE tried, so this is an exhausted pool rather than an
        # empty one and must say so with the same roll-call: a bare 503 here
        # told the caller nothing about which models it had just spent minutes
        # on, and read as "nothing to try" when five things had been tried.
        logger.warning(
            "  [%s] every candidate failed without answering (%s); returning 502",
            label, ", ".join(
                f"{pn}/{um}={'-' if st is None else st}" for pn, um, st in _attempted
            ),
        )
        return _error_body_response(
            _exhausted_pool_body(label, _attempted, _last_detail), 502
        )
    if budget_blocked:
        return _error_body_response(_billing.budget_exceeded_error_body(budget_blocked[0]),
                                    _billing.budget_refusal_status_code(budget_blocked[0]))
    return _error(f"All '{label}' model candidates failed or are unavailable.", status=503)


def _cycling_candidates(
    candidates: list[tuple[str, dict, str]],
) -> list[tuple[str, dict, str]]:
    """Rotate candidates to a random starting position for load spreading.

    Also demotes any candidate currently cooling in the saturation registry to
    the back so non-free/non-loadbalanced virtuals (per-provider, reasoning,
    capability families) still rotate off a recently rate-limited model/account
    on the next request, while keeping it reachable as a last resort.
    """
    if not candidates:
        return candidates
    start = random.randrange(len(candidates))
    rotated = candidates[start:] + candidates[:start]
    fresh = [c for c in rotated if not _is_candidate_saturated(c[0], c[2], provider_account_id(c[1]))]
    cooling = [c for c in rotated if _is_candidate_saturated(c[0], c[2], provider_account_id(c[1]))]
    return fresh + cooling if cooling else rotated


# — prompt-cache affinity —
#
# Providers that cache prompt prefixes (Anthropic, OpenAI, DeepSeek) only pay off
# if successive requests in a conversation land on the same upstream *and* the
# same credential. Spreading load defeats that. So affinity is applied narrowly:
# to credential choice within a provider, and to the paid tier of the cost
# waterfall — never to free-tier capacity ordering, where spreading is the point.
#
# Selection is rendezvous (highest-random-weight) hashing rather than a modulo
# ring, so adding or losing an account reshuffles only that account's share
# instead of remapping everything. HRW is Thaler & Ravishankar (1996); see
# THIRD_PARTY_NOTICES.md.

# Cap on a client-supplied cache key, matching the largest value providers accept.
_AFFINITY_KEY_MAX_CHARS = 4096
# A system prompt shorter than this is not worth pinning a conversation for.
_AFFINITY_MIN_SYSTEM_CHARS = 200


# Request headers a client may use to name its conversation. Checked in this
# order after an explicit ``prompt_cache_key``. Werkzeug folds ``_`` and ``-``
# together, so on the development server ``Session-Id`` also matches the
# ``session_id`` header Codex sends; Gunicorn 22+ (the stock entrypoint) drops
# underscore headers before the app sees them, so there Codex is matched by the
# ``prompt_cache_key`` it also sends. ``server.affinity_session_headers`` (a
# list) replaces the default set.
_DEFAULT_SESSION_HEADERS: tuple[str, ...] = (
    "X-Session-Id",
    "X-Conversation-Id",
    "Session-Id",
    "Conversation-Id",
    "X-Claude-Code-Session-Id",
)


def _session_affinity_header() -> str | None:
    """The client's own session id from a request header, or None.

    A no-op outside a request context, so routing helpers stay directly
    callable from unit tests and from code that runs after the request ended.
    """
    if not has_request_context():
        return None
    try:
        names = _config_list("affinity_session_headers", None)
        if names is None:
            names = list(_DEFAULT_SESSION_HEADERS)
        for name in names:
            if not isinstance(name, str) or not name.strip():
                continue
            value = request.headers.get(name.strip())
            if isinstance(value, str) and value.strip():
                return value.strip()[:_AFFINITY_KEY_MAX_CHARS]
    except Exception as e:  # noqa: BLE001 - a routing hint must never fail a request
        logger.debug("[server:_session_affinity_header] %s", e)
    return None


def _scoped_affinity_key(source: str, value: str, payload: dict) -> str:
    """``<source>:<hash>`` of a client-named key, scoped by caller and model.

    The caller is the pair (``Authorization`` header, client address). The
    header alone is not an identity: llmproxy does not authenticate callers,
    so many clients send no header or the same placeholder or shared gateway
    key, and two of them reusing a session id ("default") would read and
    overwrite each other's pin. The client address (``request.remote_addr``,
    the TCP peer, never a spoofable forwarding header) separates them. A
    caller keeps its pin while its key and address stay the same; callers
    behind one reverse proxy share an address, so there the header and the
    session id must tell them apart. The requested model is in the hash too,
    so one client's session in two pools keeps two pins. Opaque on purpose:
    the affinity store, which may be SQLite on disk, never holds the raw
    session id or cache key.
    """
    auth = ""
    addr = ""
    if has_request_context():
        try:
            auth = request.headers.get("Authorization", "") or ""
            addr = request.remote_addr or ""
        except Exception:  # noqa: BLE001
            auth = auth or ""
    model = payload.get("model") if isinstance(payload, dict) else None
    raw = "\x00".join((auth, addr, model if isinstance(model, str) else "", value))
    return f"{source}:{hashlib.sha256(raw.encode('utf-8', 'ignore')).hexdigest()[:32]}"


def _config_list(key: str, default, config: dict | None = None):
    """Read ``server.<key>`` as a list, or *default* when absent or not a list."""
    try:
        cfg = config if config is not None else load_config()
        value = cfg.get("server", {}).get(key)
        return value if isinstance(value, list) else default
    except Exception:  # noqa: BLE001
        return default


def _affinity_key(payload: dict) -> str | None:
    """Return a stable key identifying this CONVERSATION, or None.

    Prefers a client-supplied ``prompt_cache_key`` (top-level or under
    ``metadata``), then a client session header (``X-Session-Id`` and the others
    in ``_DEFAULT_SESSION_HEADERS``); those are the only sources that know what
    the client considers one conversation. Otherwise the key is derived from the conversation's
    **root**: every system turn, plus the first non-system turn. Those are the
    only messages an agentic client does not rewrite, so the key is identical on
    turn 1 and on turn 40.

    This used to key on the whole cacheable prefix — everything before the
    trailing user turn — which is a correct description of what the upstream has
    cached and completely wrong as an identity. An agent loop appends an
    assistant turn and a tool result on every iteration, so the prefix, and
    therefore the key, was different on every single request. Nothing that
    remembers a choice under that key could ever read it back: the sticky pin
    was written 40 times and looked up 0 times, and the conversation restarted
    from the top of the ranking every turn, paying the 429s of every model above
    its own before reaching the one that had just worked. Keying on the root
    fixes both users of this key, since an upstream prompt cache is keyed by
    prefix and the root is a prefix of every turn.

    Returns None for a bare first user turn with no substantial system prompt:
    there is nothing durable to identify the conversation by, so pinning would
    cost load spreading and buy no cache hit. A later turn of that same
    conversation does get a key, because by then the first user turn is a
    settled part of the transcript.

    A client that rewrites its system prompt every turn (injecting a timestamp,
    say) defeats any derived key. ``prompt_cache_key`` is the escape hatch, and
    is what an agent framework should send.
    """
    if not isinstance(payload, dict):
        return None

    explicit = payload.get("prompt_cache_key")
    if not isinstance(explicit, str) or not explicit.strip():
        meta = payload.get("metadata")
        explicit = meta.get("prompt_cache_key") if isinstance(meta, dict) else None
    # Client-named keys (an explicit prompt_cache_key or a session header) are
    # short and often guessable ("default"), so each is stored as an opaque
    # hash scoped by the caller (Authorization plus client address, see
    # _scoped_affinity_key) and the requested model: two
    # clients, or one client in two pools, cannot share or overwrite each
    # other's pin, and the raw value never reaches the affinity store. The
    # "pck:"/"session:" source prefix keeps the two namespaces, and the derived
    # "conv:" one, from ever colliding.
    if isinstance(explicit, str) and explicit.strip():
        return _scoped_affinity_key(
            "pck", explicit.strip()[:_AFFINITY_KEY_MAX_CHARS], payload)

    # Next, a session id the client sends as a header (X-Session-Id and the
    # like, see _DEFAULT_SESSION_HEADERS). It survives a rewritten system
    # prompt, which the derived root hash below does not.
    session = _session_affinity_header()
    if session:
        return _scoped_affinity_key("session", session, payload)

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None

    def _content(msg) -> str:
        if not isinstance(msg, dict):
            return ""
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return ""

    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    system_text = "".join(
        _content(m) for m in messages
        if isinstance(m, dict) and m.get("role") == "system"
    )
    is_continuation = any(r in ("assistant", "tool") for r in roles)

    # Worth pinning only once the conversation has something durable to be
    # identified by: a substantial system prompt, or a transcript that has
    # already progressed past its opening turn.
    if not is_continuation and len(system_text) < _AFFINITY_MIN_SYSTEM_CHARS:
        return None

    # The root: system turns, then the first non-system turn. Everything after
    # it is rewritten as the conversation grows and must not enter the key.
    first_turn = next(
        (m for m in messages if isinstance(m, dict) and m.get("role") != "system"),
        None,
    )
    if first_turn is None and not system_text:
        return None

    digest = hashlib.sha256()
    digest.update(system_text.encode("utf-8", "ignore"))
    digest.update(b"\x01")
    if first_turn is not None:
        digest.update(f"{first_turn.get('role')}\x00".encode())
        digest.update(_content(first_turn).encode("utf-8", "ignore"))
    return f"conv:{digest.hexdigest()}"


def _rendezvous_rank(key: str, identity: str) -> int:
    """Score one candidate identity for *key*; the highest score wins.

    The NUL separator keeps ``("ab", "c")`` from colliding with ``("a", "bc")``.
    """
    digest = hashlib.sha256(f"{key}\x00{identity}".encode("utf-8", "ignore")).hexdigest()
    return int(digest[:32], 16)


# affinity key -> (target, last_touched). Model-level stickiness for free
# pools, opt-in via server.free_tier_cache_affinity.
#
# Rendezvous hashing was the previous mechanism and is the wrong shape for a
# RANKED pool. It is stateless: it remembers no choice, it derives one, and the
# winner is uncorrelated with rank. On an unranked free pool that is invisible,
# because no candidate was better than another to begin with. On
# flagship__free, whose whole premise is strict best-first, it would hand most
# conversations a hash-chosen member from their very first turn.
#
# Sticky-until-failure is what the flag is understood to mean and works on both
# kinds of pool: the first turn gets whatever the ordering says is best, the
# pin records what actually WORKED, and later turns keep it until it stops
# working. Best-first and stickiness stop being in tension, because the pin is
# set by the ordering rather than competing with it.
def _record_affinity_success(affinity_key: str | None, provider_name: str, upstream_model: str) -> None:
    """Pin this conversation to the target that just served it successfully.

    Pinned on SUCCESS rather than on selection, so the pin always names a model
    that demonstrably worked for this conversation rather than one that was
    merely tried first.
    """
    if not affinity_key:
        return
    get_backend().record_affinity(affinity_key, provider_name, upstream_model)


def _affinity_pinned_target(affinity_key: str | None) -> tuple[str, str] | None:
    """The target this conversation is pinned to, if the pin is still live."""
    if not affinity_key:
        return None
    return get_backend().affinity_target(affinity_key)


def _reset_affinity_pins() -> None:
    """Clear every pin. Used by tests.

    Deliberately NOT part of a usage reset, despite what this docstring used to
    claim: a pin is routing state, not accounting, and clearing the counters is
    no reason to scatter every in-flight conversation across the pool.
    """
    get_backend().reset_affinity()


def _order_by_sticky_affinity(
    candidates: list[tuple[str, dict, str]],
    affinity_key: str | None,
) -> list[tuple[str, dict, str]]:
    """Move this conversation's pinned target to the front, if it is still here.

    Never drops and never reorders anything else, so failover is unaffected and
    an unpinned conversation keeps exactly the order the earlier passes built.
    A pin for a target that is no longer a candidate is simply ignored, and the
    next success re-pins.

    A pinned target that is currently COOLING is deliberately not promoted. The
    orderings demote a candidate cooling after a 402/429 to the back, and
    hoisting it straight back to the front would spend the conversation's next
    turn on the one model already known to be rate limited — turning stickiness
    into a guaranteed wasted attempt every turn until the window cleared.

    No explicit unpin is needed on failure. The pin is written on SUCCESS, so a
    turn whose pinned model fails and which is then served by another candidate
    re-pins to that candidate as part of the same request: the pin always names
    the last model that actually worked, and corrects itself in one turn.
    """
    target = _affinity_pinned_target(affinity_key)
    if not target or len(candidates) < 2:
        return candidates
    if _is_candidate_saturated(target[0], target[1]):
        return candidates
    for idx, (pn, _cfg, um) in enumerate(candidates):
        if (pn, um) == target:
            if idx == 0:
                return candidates
            return [candidates[idx]] + candidates[:idx] + candidates[idx + 1:]
    return candidates


def _order_by_cache_affinity(
    candidates: list[tuple[str, dict, str]],
    affinity_key: str | None,
) -> list[tuple[str, dict, str]]:
    """Stable-sort *candidates* so the HRW winner for *affinity_key* comes first.

    A no-op without a key or with fewer than two candidates. Never drops a
    candidate — like every other ordering pass here, it only reorders, so a
    pinned upstream that is down still fails over normally.
    """
    if not affinity_key or len(candidates) < 2:
        return candidates
    ranked = sorted(
        enumerate(candidates),
        key=lambda item: (
            -_rendezvous_rank(affinity_key, f"{item[1][0]}/{item[1][2]}"),
            item[0],
        ),
    )
    return [c for _, c in ranked]


def _cache_affinity_applies(
    candidates: list[tuple[str, dict, str]],
    config: dict,
    is_loadbalanced: bool,
) -> bool:
    """True when affinity could actually reorder *candidates*.

    Affinity only has somewhere to bite in two places: choosing between a
    provider's several credentials, and the paid tier of the cost waterfall.
    Everywhere else — a single-credential provider, a free-tier route — the pass
    runs and changes nothing, and reporting it as a reason would overstate what
    happened. The route header is only worth having if it is accurate.
    """
    for _pn, pc, _um in candidates:
        if len(provider_accounts(pc)) > 1 and provider_account_strategy(pc) == "round_robin":
            return True
    if is_loadbalanced and _allow_implicit_paid(config):
        paid = sum(1 for pn, pc, um in candidates if _cost_tier(pn, um, pc, config) == _TIER_PAID)
        if paid > 1:
            return True
    return False


def _expand_accounts(
    candidates: list[tuple[str, dict, str]],
    payload: dict | None = None,
) -> list[tuple[str, dict, str]]:
    """Fan each candidate out into one per configured account, expanded LAST.

    Ordering upstream runs at model granularity; this final pass replaces each
    ``(provider, cfg, model)`` with one candidate per credential, bound to that
    account's key via :func:`account_bound_cfg`. A model's accounts stay
    **adjacent, in the model's ranked slot**, so the cycling walk tries every
    credential of a model (accounts-first) before moving to the next model —
    same model, fresh quota is always the cheapest way to keep serving.

    Within a model, accounts that are not currently cooling come first (rotated
    to a random start for ``round_robin``, kept in priority order otherwise);
    accounts cooling after a recent 402/429 are appended last but still
    reachable. A single-account provider (the common case) expands to exactly
    one candidate with the original cfg untouched, so keys/headers/behavior are
    byte-identical to before.

    When *payload* carries a cacheable prefix (see :func:`_affinity_key`), the
    ``round_robin`` rotation is replaced by a rendezvous-hash ordering keyed on
    that prefix, so successive requests in one conversation keep landing on the
    same credential and the upstream's prompt cache actually hits. Priority
    strategies are left alone — an operator who ranked their accounts meant it.
    """
    if not candidates:
        return candidates
    affinity_key = _affinity_key(payload) if payload else None
    expanded: list[tuple[str, dict, str]] = []
    for pn, pc, um in candidates:
        accounts = provider_accounts(pc)
        if len(accounts) <= 1:
            expanded.append((pn, pc, um))  # lone credential — leave cfg as-is
            continue
        fresh = [a for a in accounts if not _is_candidate_saturated(pn, um, a.id)]
        cooling = [a for a in accounts if _is_candidate_saturated(pn, um, a.id)]
        if provider_account_strategy(pc) == "round_robin" and len(fresh) > 1:
            if affinity_key:
                # Deterministic per conversation, so the prompt cache survives
                # the next request; still spread across conversations.
                fresh = sorted(
                    fresh,
                    key=lambda a: -_rendezvous_rank(affinity_key, f"{pn}#{a.id}/{um}"),
                )
            else:
                start = random.randrange(len(fresh))
                fresh = fresh[start:] + fresh[:start]
        for acct in fresh + cooling:
            expanded.append((pn, account_bound_cfg(pc, acct), um))
    return expanded


def _order_fallback_pool(
    free_pool: list[tuple[str, dict, str]],
    local_pool: list[tuple[str, dict, str]],
    payload: dict,
    config: dict,
    needed: set[str],
    label: str,
) -> tuple[list[tuple[str, dict, str]], list[tuple[str, dict, str]]]:
    """Order a virtual's fallback tail (see ``_virtual_fallback_candidates``).

    Free before local, each part ordered the way its own virtual orders it:
    capacity-weighted for free, rotated for local, then request fit, the
    capability gate and the oversize demotion. Favorites, affinity and the
    flagship ranking are deliberately not applied — those express a preference
    *within* the endpoint's own pool, which the tail only extends.

    Returns ``(tail, gate_dropped)`` at model granularity (accounts not yet
    expanded). ``gate_dropped`` holds the candidates known to lack a needed
    capability; the caller puts them at the very end of the walk rather than
    discarding them, so a wrong capability map can never cost the request.
    """
    reasoning = _get_model_reasoning(config)
    free_limits = _get_normalized_free_limits(config)
    tail: list[tuple[str, dict, str]] = []
    dropped: list[tuple[str, dict, str]] = []
    for part in (_capacity_ordered_candidates(free_pool, free_limits),
                 _cycling_candidates(local_pool)):
        if not part:
            continue
        part = _order_by_request_fit(part, payload, reasoning)
        if needed:
            before = part
            part, n = _apply_capability_gate(part, needed, _model_capabilities(config), label)
            if n:
                kept = {(pn, um) for pn, _pc, um in part}
                dropped.extend(c for c in before if (c[0], c[2]) not in kept)
        part, _ = _demote_oversize_candidates(part, payload)
        tail.extend(part)
    return tail, dropped


def _capacity_ordered_candidates(
    candidates: list[tuple[str, dict, str]],
    free_limits: dict[str, dict],
) -> list[tuple[str, dict, str]]:
    """
    Order candidates by remaining free-tier capacity using weighted sampling.

    Algorithm:
    - Each candidate is scored via _capacity_score() using its RPM/RPD usage.
    - Candidates with no configured limits score 1.0 (treated as unlimited).
    - A candidate currently cooling in the saturation registry (recent 402/429)
      is forced to score 0.0, so a just-rate-limited account/model drops to the
      back on the *next* request too — the "transparent rotation" the free
      virtual promises — rather than being re-picked first every time.
    - Candidates with score > 0 are drawn via weighted reservoir sampling so
      higher-capacity models are preferred while load is still distributed.
    - Candidates with score == 0 (at limit or cooling) are appended as
      last-resort fallbacks; they still get tried so a saturated model doesn't
      cause an avoidable 503.
    - Every non-zero score is scaled by ``_health_score``, so a candidate whose
      recent attempts have been failing or crawling sinks in the rotation. It is
      a multiplier rather than a filter: quota says what a provider will still
      *accept*, health says whether it currently *works*, and a degraded provider
      that answers still beats a 503.
    - Falls back to random rotation when no candidate has any configured limits
      and none is currently cooling.

    Usage/saturation are keyed per account (see _usage_key), so with several
    accounts on a provider each meters and cools independently.

    Note: tracking is per-worker-process; gunicorn multi-worker deployments
    may undercount usage relative to the provider's actual view.
    """
    if not candidates:
        return candidates

    def _acct(pc):
        return provider_account_id(pc)

    any_limits = any(
        _usage_key(pn, um, _acct(pc)) in free_limits or f"{pn}/{um}".lower() in free_limits
        for pn, pc, um in candidates
    )
    any_saturated = any(
        _is_candidate_saturated(pn, um, _acct(pc)) for pn, pc, um in candidates
    )
    if not any_limits and not any_saturated:
        start = random.randrange(len(candidates))
        return candidates[start:] + candidates[:start]

    scored: list[tuple[tuple[str, dict, str], float]] = []
    for pn, pc, um in candidates:
        account_id = _acct(pc)
        key = _usage_key(pn, um, account_id)
        limits = free_limits.get(key, {}) or free_limits.get(f"{pn}/{um}".lower(), {})
        if _is_candidate_saturated(pn, um, account_id):
            score = 0.0  # recently rate-limited — cool it off, keep it reachable
        else:
            used_min, used_day = _get_usage_snapshot(key)
            used_tok_min, used_tok_day = _get_token_snapshot(key)
            score = _capacity_score(used_min, used_day, limits, used_tok_min, used_tok_day)
            score *= _health_score(pn, um, account_id)
        logger.debug("[capacity] %s  score=%.3f", key, score)
        scored.append(((pn, pc, um), score))

    viable = [(c, s) for c, s in scored if s > 0.0]
    exhausted = [c for c, s in scored if s == 0.0]

    result: list[tuple[str, dict, str]] = []
    remaining = list(viable)
    while remaining:
        total = sum(s for _, s in remaining)
        if total == 0.0:
            result.extend(c for c, _ in remaining)
            break
        r = random.uniform(0.0, total)
        cumulative = 0.0
        picked = len(remaining) - 1
        for i, (_c, s) in enumerate(remaining):
            cumulative += s
            if r <= cumulative:
                picked = i
                break
        result.append(remaining[picked][0])
        remaining.pop(picked)

    result.extend(exhausted)
    return result


@cache
def _exposes_to_virtual_models_cached(base_url_raw, expose_flag) -> bool:
    """Share one answer per distinct (raw base_url, expose flag) pair.

    A listing build asks this per route (tens of thousands of times) for a
    few dozen providers. Pure in its arguments within a process lifetime
    (environment refs resolve from fixed process env), like the helpers
    beneath it.
    """
    if expose_flag is False:
        return False
    return not direct_catalog(provider_base_url(
        {"base_url": base_url_raw} if base_url_raw is not None else {}))


def _provider_exposes_to_virtual_models(provider_cfg: dict) -> bool:
    """Direct-only catalogs never participate, even in hand-written configs."""
    try:
        return _exposes_to_virtual_models_cached(
            provider_cfg.get("base_url"),
            provider_cfg.get("expose_to_virtual_models", True),
        )
    except TypeError:  # unhashable config values: answer without sharing
        return (provider_cfg.get("expose_to_virtual_models", True) is not False
                and not direct_catalog(provider_base_url(provider_cfg)))


def _allow_implicit_paid(config: dict) -> bool:
    """True when virtual routing may fall back to paid models implicitly.

    Default False: cost-avoiding virtuals (loadbalanced) stop at the free/local
    tiers and surface a clear 429/503 when they are exhausted, so a paid model is
    only ever reached by direct ``provider/model`` name. Set
    ``server.allow_implicit_paid: true`` to restore the free→local→paid waterfall.
    """
    return bool(config.get("server", {}).get("allow_implicit_paid", False))


def _apply_favorite_free_ordering(
    candidates: list[tuple[str, dict, str]],
    config: dict,
) -> list[tuple[str, dict, str]]:
    """Promote favorite_free_models to the front in ranked order.

    Only candidates already present in the pool are promoted — favorites not in
    the pool (e.g. cost-observed, not believed_free) are silently skipped.
    Non-matching candidates retain their existing order after the favorites.

    Matching is case-insensitive and ignores :variant suffixes (e.g. :free,
    :nitro) so that "x/y" matches both "x/y" and "x/y:free".
    """
    favorites = config.get("favorite_free_models", [])
    if not favorites:
        return candidates
    remaining = list(candidates)
    front: list[tuple[str, dict, str]] = []
    for fav in favorites:
        fav_lower = fav.lower()
        for i, (pname, _pcfg, umodel) in enumerate(remaining):
            umodel_lower = umodel.lower()
            umodel_base = umodel_lower.split(":")[0]  # strip :variant suffix
            qualified = f"{pname}/{umodel}".lower()
            qualified_base = f"{pname}/{umodel_base}"
            if fav_lower in (umodel_lower, umodel_base, qualified, qualified_base):
                front.append(remaining.pop(i))
                break
    return front + remaining


def _param_count(model_id: str) -> float:
    """Best-effort parameter count (in billions) parsed from a model id.

    Returns 0.0 when the id carries no "<n>b" hint, so untagged small models
    sort below any model with a known size. Used as the secondary key in
    _quality_key.
    """
    import re as _re
    m = _re.search(r'(\d+(?:\.\d+)?)\s*b\b', model_id.lower())
    return float(m.group(1)) if m else 0.0


def _quality_key(provider_name: str, upstream_id: str,
                 reasoning_map: dict[str, str],
                 flagship_models: set[str] | None = None) -> tuple[int, float]:
    """Sophistication sort key for a candidate — higher is more capable.

    ``(reasoning_rank, param_count)`` where ``reasoning_rank`` is the index of
    the model's tier in _REASONING_LEVELS (flagship > deep > standard >
    exploratory), and ``param_count`` is the inferred size in billions. Sorting
    candidates by this key descending puts the most sophisticated model first.

    Flagship is an overlay: membership is looked up separately rather than read
    from ``model_reasoning``, so a flagship model keeps whatever tier tag it
    carries there and simply outranks it here.

    An unrecognised explicit tag falls back to the name-inferred tier, never to
    rank 0. A config written by a newer build (or a tier this build has since
    renamed) would otherwise sort as the *weakest* candidate rather than the
    strongest, which is the worst possible direction to fail in.
    """
    qualified = f"{provider_name}/{upstream_id}".lower()
    if flagship_models and (qualified in flagship_models
                            or upstream_id.lower() in flagship_models):
        return (_REASONING_LEVELS.index("flagship"), _param_count(upstream_id))
    lvl = (_lookup_model_fact(reasoning_map, provider_name, upstream_id)
           or _infer_reasoning_level(upstream_id))
    if lvl not in _REASONING_LEVELS:
        lvl = _infer_reasoning_level(upstream_id)
    rank = _REASONING_LEVELS.index(lvl) if lvl in _REASONING_LEVELS else 0
    return (rank, _param_count(upstream_id))


def _quality_ordered_candidates(
    candidates: list[tuple[str, dict, str]],
    free_limits: dict[str, dict],
    reasoning_map: dict[str, str],
    flagship_models: set[str] | None = None,
) -> list[tuple[str, dict, str]]:
    """Order free candidates best-first: most sophisticated model with headroom.

    Among candidates that still have free-tier capacity (``_capacity_score`` > 0)
    the most capable model (see _quality_key) is tried first, with remaining
    capacity as a tiebreak among equally-capable models. Saturated candidates
    (score == 0) are appended last — still reachable as a failover so a maxed-out
    model never causes an avoidable 503 — also ordered best-first.

    Deterministic (no random sampling): loadbalanced wants the strongest free
    model each time, and failover handles a rate-limited top pick by moving to
    the next-best on its own.
    """
    if not candidates:
        return candidates

    scored: list[tuple[tuple[str, dict, str], float]] = []
    for pn, pc, um in candidates:
        account_id = provider_account_id(pc)
        key = _usage_key(pn, um, account_id)
        limits = free_limits.get(key, {}) or free_limits.get(f"{pn}/{um}".lower(), {})
        if _is_candidate_saturated(pn, um, account_id):
            score = 0.0  # cooling after a recent 402/429 — demote, keep reachable
        else:
            used_min, used_day = _get_usage_snapshot(key)
            used_tok_min, used_tok_day = _get_token_snapshot(key)
            score = _capacity_score(used_min, used_day, limits, used_tok_min, used_tok_day)
            score *= _health_score(pn, um, account_id)
        scored.append(((pn, pc, um), score))

    def _key(item: tuple[tuple[str, dict, str], float]):
        (pn, _pc, um), score = item
        rank, params = _quality_key(pn, um, reasoning_map, flagship_models)
        return (rank, params, score)

    viable = sorted((it for it in scored if it[1] > 0.0), key=_key, reverse=True)
    exhausted = sorted((it for it in scored if it[1] == 0.0), key=_key, reverse=True)
    return [c for c, _ in viable] + [c for c, _ in exhausted]


# — flagship (benchmark-ranked) ordering —
#
# Flagship is the one tier whose membership is decided by a measured score, so
# it is also the one tier that can be ORDERED by one. Everywhere else the router
# spreads load (free) or rotates (the rest), because it has no basis to call one
# member better than another. Here it does, so the pool is walked strongest-first
# and failover descends it in rank order.


def _flagship_candidate_score(
    provider_name: str, upstream_id: str, scores: dict[str, float]
) -> float | None:
    """This candidate's combined benchmark percentile, or None if nothing scores it.

    Tries the provider's own entry first, then the normalised model key, because
    a score describes the weights rather than the provider serving them: a pinned
    provider that no leaderboard names still ranks correctly when the same model
    was scored under another provider's listing.
    """
    from .flagship import normalize_model_id

    qualified = f"{provider_name}/{upstream_id}".lower()
    if qualified in scores:
        return scores[qualified]
    return scores.get(normalize_model_id(upstream_id))


# Sorts below every real percentile (which live in [0, 1]), so an unscored
# candidate follows every scored one instead of being guessed at.
_FLAGSHIP_UNSCORED: float = -1.0


def _flagship_ordered_candidates(
    candidates: list[tuple[str, dict, str]],
    scores: dict[str, float],
    free_limits: dict[str, dict],
) -> list[tuple[str, dict, str]]:
    """Order a flagship pool strictly best-first by combined benchmark percentile.

    The tier exists to reach the strongest model available, so the highest-ranked
    candidate is tried first and failover walks the rest in descending order. The
    score is the *primary* key and nothing continuous is folded into it: capacity
    and health only break ties, since letting them scale the score would quietly
    turn a strict ranking back into a weighted preference.

    Two departures from a pure sort, both deliberate:

    * A candidate cooling after a recent 402/429, or one with no headroom left,
      is demoted to the back of the list — still reachable, so a saturated top
      pick never causes an avoidable 503, but not re-attempted first on every
      request until its window clears.
    * An unscored candidate (an unscraped pin, or a model whose weights no source
      covers) sorts after every scored one. Nothing can rank it on evidence, and
      promoting it would let one pin preempt a measured top-of-the-field model on
      every request.

    Ties are common — cross-provider duplicates share one model key and therefore
    one score — so remaining capacity breaks them first and the model name breaks
    what is left, which keeps the order deterministic rather than dependent on
    route-cache iteration order. The model leads that last tiebreak so a tied
    block interleaves by model rather than clustering by provider; instances of
    one model still land together, ordered among themselves by provider.

    Returns *candidates* unchanged when nothing in the pool carries a score, so a
    cache written before scores were persisted keeps today's behaviour instead of
    collapsing into an arbitrary order.
    """
    if not candidates:
        return candidates
    if not any(_flagship_candidate_score(pn, um, scores) is not None
               for pn, _pc, um in candidates):
        return candidates

    scored: list[tuple[tuple[str, dict, str], float, float]] = []
    for pn, pc, um in candidates:
        account_id = provider_account_id(pc)
        key = _usage_key(pn, um, account_id)
        limits = free_limits.get(key, {}) or free_limits.get(f"{pn}/{um}".lower(), {})
        if _is_candidate_saturated(pn, um, account_id):
            viability = 0.0  # cooling after a recent 402/429 — demote, keep reachable
        else:
            used_min, used_day = _get_usage_snapshot(key)
            used_tok_min, used_tok_day = _get_token_snapshot(key)
            viability = _capacity_score(
                used_min, used_day, limits, used_tok_min, used_tok_day)
            viability *= _health_score(pn, um, account_id)
        rank = _flagship_candidate_score(pn, um, scores)
        scored.append(((pn, pc, um), rank if rank is not None else _FLAGSHIP_UNSCORED,
                       viability))

    def _key(item: tuple[tuple[str, dict, str], float, float]):
        (pn, _pc, um), rank, viability = item
        # Model before provider in the final tiebreak. Two DISTINCT models that
        # happen to tie should interleave by model rather than cluster by whose
        # provider name sorts first — the tier is meant to be walked model by
        # model. Leading with the provider would group a tied block by provider,
        # which is exactly the shape this ordering exists to get away from. The
        # same weights on several providers share one model id, so they still
        # sort adjacently and order among themselves by provider.
        return (-rank, -viability, um.lower(), pn.lower())

    viable = sorted((it for it in scored if it[2] > 0.0), key=_key)
    exhausted = sorted((it for it in scored if it[2] == 0.0), key=_key)
    return [c for c, _r, _v in viable] + [c for c, _r, _v in exhausted]


# — "free" candidate selector —

# ---------------------------------------------------------------------------
# Routing metadata: three layers, resolved once per request
# ---------------------------------------------------------------------------
#
#   config.json           overrides — yours and the admin UI's, always win
#   routing_metadata.json learned   — rewritten by the refresh cadence
#   providers.json        defaults  — shipped with the repo, PR-able
#
# Five keys resolve this way: believed_free, cost_observed_free_tier,
# model_reasoning, model_capabilities, free_limits. Everything downstream keeps
# reading them off a plain config dict, so the five accessors below change by
# one line each and keep every one of their defensive checks.
#
# List-shaped keys UNION across layers; dict-shaped keys merge per entry with
# the higher layer winning. Union is right for the lists because they are a
# pair: believed_free adds a model to the free pool and cost_observed_free_tier
# removes it again, so additive layers still give complete control. Replacing
# would mean one hand-added free model silently discarded everything the
# refresh had learned.

_ROUTING_LIST_KEYS = ("believed_free", "cost_observed_free_tier")
_ROUTING_DICT_KEYS = ("model_reasoning", "model_capabilities", "free_limits")
# Of those, the ones whose value is a SET OF FACTS rather than a single value,
# so layers and lookup forms combine instead of shadowing one another.
_ROUTING_UNION_KEYS = frozenset({"model_capabilities"})

# Every routing-metadata key that used to live in config.json. Named once so the
# migration, the admin editors and the layer builders cannot disagree about what
# "the five keys" means.
_ROUTING_CONFIG_KEYS = _ROUTING_LIST_KEYS + _ROUTING_DICT_KEYS

# Entries in the two list keys that a PROVIDER declared, rather than a person.
#
# A provider template's believed_free is scoped to that provider: Google's own
# API really does serve google/gemini-3.8-flash free, and that says nothing
# about a gateway which re-serves the identical upstream id and bills for it.
# The two spellings are indistinguishable — Google's QUALIFIED id is character
# for character the gateway's BARE upstream id — so the only thing that can tell
# them apart is where the claim came from.
#
# Deliberately NOT part of _ROUTING_CONFIG_KEYS: it is provenance about those
# keys, not a sixth routing key, and every consumer that enumerates the five
# (the admin editors, the config-shape report) must keep seeing exactly five.
_ROUTING_PROVIDER_SCOPED = "_provider_scoped_ids"

# The sidecar is re-read when it changes on disk. providers.py caches its own
# data for the process lifetime, which is right for a shipped default and wrong
# here: the refresh rewrites this file while the server runs, and a cache that
# outlived the write would pin the router to metadata it had already replaced.
# Keyed by (path, mtime), not mtime alone. One global slot keyed on a float
# meant two sidecars whose mtimes happened to coincide served each other's
# state — and under gunicorn, where a worker may resolve a different
# LLMPROXY_CONFIG, it was the process-wide memo rather than the file that
# decided what routing saw.
_routing_sidecar_cache: tuple[str, float, dict] | None = None
_routing_sidecar_lock = threading.Lock()

# Memoized output of _merged_routing_config.
#
# The merge rebuilds four layers and copies the whole per-provider capability
# snapshot, so it costs milliseconds — and the per-route helpers call it once
# each, twice per model. On a deployment serving a few thousand models that is
# several thousand merges to assemble ONE candidate list, tens of seconds of
# pure CPU, holding the GIL against every other worker thread. It is also
# entirely redundant: every input is identical across those calls.
#
# Invalidation is by generation counter rather than by timestamp, so a change
# is never merely *probably* picked up. The counter is bumped wherever an input
# changes: the capability/context snapshot (a route-cache rebuild) and the
# sidecar (a refresh or an admin write). The sidecar's own path+mtime is folded
# into the key as well, which catches an edit made outside this process.
_routing_merge_cache: dict[tuple, dict] = {}
_routing_merge_lock = threading.Lock()
_routing_layer_generation: int = 0


def _bump_routing_generation() -> None:
    """Invalidate every memoized routing merge. Cheap; call it liberally."""
    global _routing_layer_generation
    with _routing_merge_lock:
        _routing_layer_generation += 1
        _routing_merge_cache.clear()


def _routing_sidecar_key(config_path: str | None = None) -> tuple:
    """(path, mtime) for the sidecar, so an out-of-process edit invalidates."""
    try:
        path = get_routing_metadata_path(config_path)
        return (str(path), path.stat().st_mtime if path.exists() else 0.0)
    except Exception:  # noqa: BLE001 — routing must never fail on a stat
        return ("", 0.0)


def _config_routing_fingerprint(config: dict) -> tuple:
    """A stable key for the routing keys carried by *config* itself.

    config.json is an inbox that ``_migrate_config_routing_keys`` drains at
    startup, so after the first boot these keys are normally absent and this
    returns a constant — which is what keeps the common path free. Only a
    deployment that has not migrated, or one that had keys hand-added since,
    pays for serialising them.
    """
    parts = []
    for key in (*_ROUTING_LIST_KEYS, *_ROUTING_DICT_KEYS):
        val = config.get(key)
        if not val:
            continue
        try:
            parts.append((key, json.dumps(val, sort_keys=True, default=str)))
        except Exception:  # noqa: BLE001 — an unserialisable shape must not fail routing
            parts.append((key, repr(val)))
    return tuple(parts)


def _load_routing_sidecar(config_path: str | None = None) -> dict:
    """The learned layer, re-read whenever the file's mtime changes."""
    global _routing_sidecar_cache
    try:
        path = get_routing_metadata_path(config_path)
        mtime = path.stat().st_mtime if path.exists() else 0.0
    except Exception:  # noqa: BLE001 — routing must never fail on a stat
        return {}
    key = str(path)
    with _routing_sidecar_lock:
        cached = _routing_sidecar_cache
        if cached is not None and cached[0] == key and cached[1] == mtime:
            return cached[2]
    state = load_routing_metadata(config_path) if mtime else {}
    if not isinstance(state, dict):
        state = {}
    with _routing_sidecar_lock:
        _routing_sidecar_cache = (key, mtime, state)
    return state


def _reset_routing_sidecar_cache() -> None:
    """Drop the memoized sidecar. For tests and for post-refresh invalidation.

    Also invalidates the merged-config memo, which is derived from it: dropping
    one without the other would leave the merge serving the old sidecar's facts.
    """
    global _routing_sidecar_cache
    with _routing_sidecar_lock:
        _routing_sidecar_cache = None
    _bump_routing_generation()


# The two nested sources disagree about qualification, and always have.
# providers.json stores ids ALREADY qualified ("google/gemini-2.0-flash"), while
# the sidecar's by_provider stores them bare ("gemini-2.0-flash"). Prepending
# unconditionally — which is what both layers did — produced
# "google/google/gemini-2.0-flash" for every one of providers.json's 603
# entries, so the entire defaults layer matched nothing and the shipped data,
# the very thing the providers PR exists to maintain, never reached a routing
# decision.
#
# This is deliberately NOT solved by sniffing whether an id already starts with
# its provider name. Groq's own model ids carry a "groq/" vendor namespace, so
# providers.json holds "groq/groq/compound" while the sidecar holds
# "groq/compound" — the same string is qualified in one file and bare in the
# other, and no heuristic can tell them apart. Each layer states its own
# convention instead.


def _defaults_layer() -> dict:
    """The five keys as providers.json ships them, flattened to qualified ids.

    providers.json nests per provider; everything downstream keys on
    ``provider/model`` or a bare upstream id, so the nesting is flattened here
    once rather than at every lookup.
    """
    out: dict = {k: [] for k in _ROUTING_LIST_KEYS}
    out.update({k: {} for k in _ROUTING_DICT_KEYS})
    out[_ROUTING_PROVIDER_SCOPED] = set()
    try:
        for _provider, info in get_provider_free_info().items():
            # Already qualified in this file — used verbatim. An entry that is
            # not still resolves, because _lookup_model_fact tries the bare form
            # too; over-prefixing is the failure that matches nothing.
            #
            # Recorded as provider-scoped: this provider vouched for these ids,
            # and no other provider may inherit the claim by happening to serve
            # an upstream id that spells the same.
            for list_key in ("believed_free", "cost_observed_free_tier"):
                for entry in info.get(list_key) or []:
                    if isinstance(entry, str):
                        out[list_key].append(entry.lower())
                        out[_ROUTING_PROVIDER_SCOPED].add(entry.lower())
            for key in ("model_reasoning", "model_capabilities", "free_limits"):
                for model, val in (info.get(key) or {}).items():
                    if isinstance(model, str):
                        out[key][model.lower()] = val
    except Exception as e:  # noqa: BLE001 — a bad sidecar must not break routing
        print(f"[server:_defaults_layer] {e}")
        traceback.print_exc()
    return out


def _learned_layer(config_path: str | None = None) -> dict:
    """The five keys as the refresh learned them.

    ``by_provider`` flattens like the defaults. ``by_model`` is keyed by
    normalized model, and its keys are carried through AS normalized keys rather
    than expanded to every provider id: one entry then answers for every
    provider serving those weights, which is the whole reason capabilities are
    keyed that way. The lookups below try the normalized form last.
    """
    out: dict = {k: [] for k in _ROUTING_LIST_KEYS}
    out.update({k: {} for k in _ROUTING_DICT_KEYS})
    out[_ROUTING_PROVIDER_SCOPED] = set()
    state = _load_routing_sidecar(config_path)
    try:
        for provider, info in (state.get("by_provider") or {}).items():
            if not isinstance(info, dict):
                continue
            # Bare in this file — always qualified with the provider that
            # observed them, which is what makes the same weights free on one
            # provider and metered on another.
            for key in _ROUTING_LIST_KEYS:
                for entry in info.get(key) or []:
                    if isinstance(entry, str):
                        qualified = f"{provider}/{entry}".lower()
                        out[key].append(qualified)
                        out[_ROUTING_PROVIDER_SCOPED].add(qualified)
            for model, val in (info.get("free_limits") or {}).items():
                out["free_limits"][f"{provider}/{model}".lower()] = val
        for model_key, facts in (state.get("by_model") or {}).items():
            if not isinstance(model_key, str) or not isinstance(facts, dict):
                continue
            caps = facts.get("capabilities")
            if isinstance(caps, list):
                out["model_capabilities"][model_key.lower()] = caps
            tier = facts.get("reasoning")
            if isinstance(tier, str):
                out["model_reasoning"][model_key.lower()] = tier
    except Exception as e:  # noqa: BLE001
        print(f"[server:_learned_layer] {e}")
        traceback.print_exc()
    return out


def _curated_layer(config: dict | None = None, config_path: str | None = None) -> dict:
    """The facts a person set by hand: the sidecar's curated section, over config.

    This is where config.json's five routing keys went. Their ORIGINAL shape is
    kept — flat lists and flat dicts, keyed however the user keyed them — rather
    than re-derived into per-provider buckets, so migrated data resolves through
    exactly the same lookup it always did and moving it cannot change a single
    routing decision.

    config.json is still READ, because a deployment that has not migrated yet
    has its intent recorded nowhere else and silently dropping it would be worse
    than the staleness this change set out to fix. It is an inbox rather than a
    layer: ``_migrate_config_routing_keys`` drains it into the curated section
    at startup, after which it holds none of these keys and contributes nothing.
    Anything added to it by hand afterwards is honoured until the next restart
    absorbs it. The curated section wins where both speak, so a correction made
    in the admin UI is never undone by a stale config.json.
    """
    layers: list[dict] = []
    if isinstance(config, dict):
        layers.append(config)
    state = _load_routing_sidecar(config_path)
    curated = state.get("curated")
    if isinstance(curated, dict):
        layers.append(curated)

    out: dict = {}
    for layer in layers:
        for key in _ROUTING_LIST_KEYS:
            val = layer.get(key)
            if isinstance(val, list):
                merged = dict.fromkeys(out.get(key) or [])
                merged.update(dict.fromkeys(v.lower() for v in val if isinstance(v, str)))
                out[key] = list(merged)
        for key in _ROUTING_DICT_KEYS:
            val = layer.get(key)
            if isinstance(val, dict):
                acc = dict(out.get(key) or {})
                acc.update({k.lower(): v for k, v in val.items() if isinstance(k, str)})
                out[key] = acc
    return out


def _listing_layer() -> dict:
    """What each provider currently says its own models can do.

    Above the learned layer because a gateway is authoritative about its own
    deployment, and below config because a hand correction outranks anything
    discovered. Capabilities only — a listing says nothing about price or quota.
    """
    caps = _get_model_capability_snapshot()
    return {"model_capabilities": {k: sorted(v) for k, v in caps.items() if v}}


# The layers, weakest first, named for display. The admin UI needs to answer
# "why is this model tagged that way", which a merged dict cannot: it keeps
# values and discards where each came from.
ROUTING_LAYER_NAMES = ("providers.json", "learned", "listing", "curated")


# Memoized routing layers. ``_routing_rows`` builds a row per known model,
# thousands of them, and each row asked for the four layers again through
# ``layers_for_ids``. Rebuilding ``providers.json``'s five flattened keys (about
# 5,800 reasoning entries alone) per row cost most of the listing's CPU.
#
# Same invalidation as ``_merged_routing_config``: a generation counter bumped
# wherever an input changes, plus the sidecar's path+mtime in the key so an edit
# made outside this process is picked up. The result is read-only downstream, so
# sharing one list across callers is safe.
_routing_layers_cache: tuple[tuple, list[tuple[str, dict]]] | None = None


def routing_layers(config: dict | None = None,
                   config_path: str | None = None) -> list[tuple[str, dict]]:
    """Each routing-metadata layer, weakest first, paired with its name.

    Memoized per generation + sidecar mtime; see ``_routing_layers_cache``.
    """
    global _routing_layers_cache
    key = (_routing_sidecar_key(config_path), _routing_layer_generation,
           _config_routing_fingerprint(config if config is not None else {}))
    with _routing_merge_lock:
        cached = _routing_layers_cache
        if cached is not None and cached[0] == key:
            return cached[1]
    layers = list(zip(ROUTING_LAYER_NAMES, (
        _defaults_layer(),
        _learned_layer(config_path),
        _listing_layer(),
        _curated_layer(config, config_path),
    ), strict=True))
    with _routing_merge_lock:
        _routing_layers_cache = (key, layers)
    return layers


def routing_layer_index(
    layers: list[tuple[str, dict]],
) -> dict[str, tuple]:
    """Per layer, which ids each fact key holds — computed once, not per row.

    ``routing_fact_sources`` answers "which layers mention this id?" for one id at
    a time, so it rebuilt ``{entry.lower() for entry in layer[key]}`` and
    ``set(layer[key])`` for all five keys on every call. At ~5,800 reasoning
    entries that is 5,800 string lowers per key, per row, to test a three-element
    id set — seconds of CPU for one page.

    The index turns each test into a set intersection against a set built once.

    Both sides of every intersection are lowered, so the comparison is the same
    case-insensitive one ``_model_fact_keys`` produces for a real lookup: an id
    is filed lowercase, and a hand-written mixed-case key still matches it. A
    non-list/non-dict value contributes nothing, exactly as the old per-row
    ``isinstance`` checks skipped it, so a string value cannot be iterated into
    single characters that false-positive on a short id.

    Derived only from the same layers, so the answer per row is unchanged.
    """
    index: dict[str, tuple] = {}
    for name, layer in layers:
        raw_lists = []
        for key in _ROUTING_LIST_KEYS:
            value = layer.get(key)
            raw_lists.append(frozenset(
                e.lower() for e in value if isinstance(e, str))
                if isinstance(value, list) else frozenset())
        lists = dict(zip(_ROUTING_LIST_KEYS, raw_lists, strict=True))
        raw_dicts = []
        for key in _ROUTING_DICT_KEYS:
            value = layer.get(key)
            raw_dicts.append(frozenset(
                k.lower() for k in value if isinstance(k, str) and k != "_note")
                if isinstance(value, dict) else frozenset())
        dicts = dict(zip(_ROUTING_DICT_KEYS, raw_dicts, strict=True))
        index[name] = (lists, dicts)
    return index


def routing_fact_sources(
    model_id: str, provider_name: str = "", config: dict | None = None,
    config_path: str | None = None,
    layers: list[tuple[str, dict]] | None = None,
    index: dict[str, tuple] | None = None,
) -> dict[str, list[str]]:
    """Which layers have something to say about *model_id*, per fact.

    Returns ``{fact_key: [layer_name, ...]}`` weakest first. For capabilities
    every contributing layer is listed, because they union; for the
    single-valued facts the LAST name is the one in effect.

    *layers* lets a caller building many rows assemble them once, and *index*
    (from ``routing_layer_index``) lets that caller also build the per-layer id
    sets once. Without *index* this rebuilds those sets per row, which at a few
    thousand rows is seconds of CPU for one page.
    """
    out: dict[str, list[str]] = {}
    upstream = model_id.split("/", 1)[1] if "/" in model_id and provider_name else model_id
    # Lowered here as well as in the index, so both sides of every intersection
    # are normalized: _model_fact_keys already lowers, but the model_id form did
    # not before it reached a lowered index.
    forms = {f.lower() for f in
             _model_fact_keys(provider_name or model_id.split("/", 1)[0], upstream)}
    forms.add(model_id.lower())
    chosen = layers if layers is not None else routing_layers(config, config_path)
    idx = index if index is not None else routing_layer_index(chosen)
    for name, _layer in chosen:
        lists, dicts = idx[name]
        for key, entries in lists.items():
            if forms & entries:
                out.setdefault(key, []).append(name)
        for key, ids in dicts.items():
            if forms & ids:
                out.setdefault(key, []).append(name)
    return out


def learned_fact_grades(model_key: str, config_path: str | None = None) -> dict[str, str]:
    """The provenance grade recorded beside each learned fact for *model_key*.

    ``{"capabilities": "family", "reasoning": "inferred"}`` and so on. This is
    what distinguishes a reading from a guess within the learned layer, which
    the layer name alone cannot express.
    """
    state = _load_routing_sidecar(config_path)
    facts = (state.get("by_model") or {}).get(model_key)
    if not isinstance(facts, dict):
        return {}
    return {
        fact: facts[f"{fact}_source"]
        for fact in ("capabilities", "reasoning")
        if isinstance(facts.get(f"{fact}_source"), str)
    }


def _merged_routing_config(config: dict, *, include_curated: bool = True) -> dict:
    """*config* with the five routing-metadata keys resolved across all layers.

    ``include_curated=False`` returns what every layer BELOW the hand-set one
    says. The admin editors need that to tell an edit from an unchanged value:
    a whole-section save would otherwise copy the entire learned layer into the
    curated one, freezing today's guesses as permanent hand corrections that no
    later refresh could improve.

    Returns a shallow copy carrying merged values for those five keys only, so
    every other consumer of the config dict is untouched. With no sidecar and no
    defaults this is exactly the config that was passed in, which is what makes
    an un-migrated deployment behave bit-for-bit as it did before.
    """
    cache_key = (
        include_curated,
        _routing_sidecar_key(),
        _routing_layer_generation,
        _config_routing_fingerprint(config),
    )
    with _routing_merge_lock:
        hit = _routing_merge_cache.get(cache_key)
    if hit is not None:
        return hit

    try:
        # config.json is deliberately NOT a layer. It is the file a person hand
        # edits, and machine processes were writing it too — the local-model
        # sync tagged every model a local provider served and saved it back —
        # so it could never be a stable record of intent. Hand-set facts live in
        # the sidecar's `curated` section instead, which occupies the same top
        # position and is what the admin UI writes.
        layers = [_defaults_layer(), _learned_layer(), _listing_layer()]
        if include_curated:
            layers.append(_curated_layer(config))
        layers = tuple(layers)
        merged = dict(config)
        # Provenance rides alongside the five keys rather than being one of
        # them. config.json is not a layer here, so anything a person wrote by
        # hand is absent from this set and keeps matching both ways.
        scoped: set[str] = set()
        for layer in layers:
            scoped |= layer.get(_ROUTING_PROVIDER_SCOPED) or set()
        merged[_ROUTING_PROVIDER_SCOPED] = scoped
        for key in _ROUTING_LIST_KEYS:
            seen: dict[str, None] = {}
            for layer in layers:
                for entry in layer.get(key) or []:
                    if isinstance(entry, str):
                        seen[entry.lower()] = None
            merged[key] = list(seen)
        for key in _ROUTING_DICT_KEYS:
            acc: dict = {}
            union = key in _ROUTING_UNION_KEYS
            for layer in layers:
                raw = layer.get(key)
                if not isinstance(raw, dict):
                    continue
                for k, v in raw.items():
                    if not isinstance(k, str):
                        continue
                    k = k.lower()
                    # Capabilities are a SET belonging to the weights, so layers
                    # add to each other. Replacing would let a gateway that
                    # publishes a thin `supported_parameters` retract what the
                    # catalog or another provider asserted about the same model.
                    # A reasoning tier and a rate limit are single-valued, so
                    # for those the higher layer rightly wins outright.
                    if union and isinstance(v, list) and isinstance(acc.get(k), list):
                        seen = dict.fromkeys(acc[k])
                        seen.update(dict.fromkeys(v))
                        acc[k] = list(seen)
                    else:
                        acc[k] = v
            merged[key] = acc
        with _routing_merge_lock:
            # Bounded purely by how many distinct inputs exist at once, which is
            # one per generation in practice; a stale generation's entries are
            # dropped wholesale by _bump_routing_generation.
            _routing_merge_cache[cache_key] = merged
        return merged
    except Exception as e:  # noqa: BLE001 — never fail a request over a merge
        print(f"[server:_merged_routing_config] {e}")
        traceback.print_exc()
        return config


def _normalized_believed_free(config: dict) -> set[str]:
    """
    Return a lowercased set of valid `believed_free` entries from *config*.

    Defensive against user-edited config.json: a missing field, ``None``,
    a non-list value, or non-string entries never raise — invalid shapes
    are logged once per call and silently dropped so a typo in config.json
    cannot turn /v1/models or /v1/chat/completions into a 500.
    """
    raw = _merged_routing_config(config).get("believed_free")
    if raw is None:
        return set()
    if not isinstance(raw, list):
        logger.warning(
            "config['believed_free'] must be a list of strings; got %s — ignoring.",
            type(raw).__name__,
        )
        return set()
    valid: set[str] = set()
    bad_summary: list[tuple[int, str]] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, str):
            valid.add(entry.lower())
        else:
            bad_summary.append((index, type(entry).__name__))
    if bad_summary:
        logger.warning(
            "config['believed_free'] contains %d non-string entr%s (ignored) at index/type: %s",
            len(bad_summary),
            "y" if len(bad_summary) == 1 else "ies",
            ", ".join(f"{i}:{t}" for i, t in bad_summary),
        )
    return valid


def _provider_scoped_ids(config: dict) -> set[str]:
    """Free-tier ids that a provider declared, rather than a person.

    Used to reject a BARE match on them: see ``_is_model_free_with``.
    """
    raw = _merged_routing_config(config).get(_ROUTING_PROVIDER_SCOPED)
    return raw if isinstance(raw, set) else set()


def _normalized_cost_observed(config: dict) -> set[str]:
    """Lowercased set of config['cost_observed_free_tier'] qualified ids.

    These are models that served a request reporting a real cost while marked
    free; they are treated as paid everywhere from that moment on. Defensive
    against malformed config in the same spirit as _normalized_believed_free.
    """
    raw = _merged_routing_config(config).get(COST_OBSERVED_KEY)
    if not isinstance(raw, list):
        return set()
    return {e.lower() for e in raw if isinstance(e, str)}


# An entry of this shape in `cost_observed_free_tier` marks the whole provider
# as paid rather than one model on it.
_COST_OBSERVED_WILDCARD = "/*"


def _cost_observed_providers(config: dict) -> set[str]:
    """Providers marked entirely paid, via a ``<provider>/*`` entry.

    Aggregators and resellers are the case this exists for. They re-serve other
    vendors' upstream ids, so a provider with no free tier of its own still
    collects free-tier beliefs written about those ids elsewhere, and listing
    its catalog model by model in ``cost_observed_free_tier`` is both tedious
    and permanently out of date. One entry covers the provider, including
    models it has not shipped yet.

    Only the explicit ``provider/*`` spelling is recognised. A bare provider
    name is not, because it is indistinguishable from an unqualified model id,
    which is a meaningful entry in these lists.
    """
    out: set[str] = set()
    for entry in _normalized_cost_observed(config):
        if entry.endswith(_COST_OBSERVED_WILDCARD):
            name = entry[: -len(_COST_OBSERVED_WILDCARD)]
            if name:
                out.add(name)
    return out


def _free_excluded_providers(config: dict) -> set[str]:
    excluded = _cost_observed_providers(config)
    # Bambooed bills every call, and so does Cheaper Inference, including ids
    # that end in "-free".
    # The other catalogs have no verified free API. Conditional tiers require the
    # operator to opt in for this deployment before a free pool can use them.
    excluded.update({"bambooed", "cheaper-inference", "llm7", "longcat", "mistral", "pollinations"})
    excluded.update({"droprouter", "trustedrouter", "martllm"})
    excluded.update(name.lower() for name, cfg in config.get("providers", {}).items()
                    if isinstance(cfg, dict) and direct_catalog(provider_base_url(cfg)))
    if (get_provider(config, "sambanova") or {}).get("free_tier_enabled") is not True:
        excluded.add("sambanova")
    return excluded


def _is_cost_observed(provider_name: str, upstream_id: str, config: dict) -> bool:
    """True when this model has been observed reporting a cost at runtime."""
    if provider_name.lower() in _cost_observed_providers(config):
        return True
    return f"{provider_name}/{upstream_id}".lower() in _normalized_cost_observed(config)


def _has_positive_price(qualified: str) -> bool:
    """Whether a price above zero is on record for *qualified* (provider/model).

    The policy for every provider: an id that literally contains "free" is NOT
    taken at its word when the pricing block (providers.json "pricing",
    written by the scraper from each provider's own catalog or the LiteLLM cost
    map) records a price above zero for it in any category. A recorded price of
    exactly zero is still free, and a model with no recorded price keeps the
    name-based rule. Gateways re-serve other vendors' ``:free`` ids at a real
    per-token price (AIHubMix's legacy ``meta-llama/...:free`` ids, for one), so
    the suffix alone says nothing about what THIS provider charges.
    """
    price = load_pricing_map().get(qualified.lower())
    return bool(price) and any(p > 0 for p in price)


def _is_model_free_with(
    provider_name: str,
    upstream_id: str,
    believed_free: set[str],
    cost_observed: set[str],
    provider_scoped: frozenset[str] | set[str] = frozenset(),
    cost_observed_providers: frozenset[str] | set[str] = frozenset(),
) -> bool:
    """``_is_model_free`` against sets the caller already has.

    The loops that walk every route need this. Deriving the two sets costs a
    full routing-config merge, and doing it per route turned assembling one
    candidate list into thousands of merges. The merge is memoized now, so this
    is no longer the difference between seconds and minutes — but a hot loop
    should not depend on a cache being warm to avoid being quadratic, and
    hoisting the invariant out is simply the right shape.
    """
    qualified = f"{provider_name}/{upstream_id}".lower()
    # A whole provider marked paid outranks every belief about its models,
    # including an id that literally spells "free". An aggregator that bills
    # for everything routinely re-serves ":free"-suffixed ids from upstreams
    # that really are free, and the suffix says nothing about what THIS
    # provider charges.
    if provider_name.lower() in cost_observed_providers:
        return False
    if qualified in cost_observed:
        return False
    uid = upstream_id.lower()
    if provider_name.lower() == "sambanova" and uid not in {
        "gpt-oss-120b", "gemma-4-31b-it",
    }:
        return False
    if qualified in believed_free:
        return True
    if "free" in uid:
        return not _has_positive_price(qualified)
    # A BARE match is only honoured when the entry was written by a person, who
    # meant "this model, wherever I have it". An entry a provider template
    # declared is scoped to that provider, and matching it bare is how one
    # vendor's free tier leaked onto a gateway that re-serves the identical
    # upstream id and bills for it. A qualified match above is unambiguous and
    # is always honoured.
    return uid in believed_free and uid not in provider_scoped


def _is_model_free(provider_name: str, upstream_id: str, config: dict) -> bool:
    """True when a model is treated as free-tier: its upstream id contains 'free'
    or it appears (bare or provider-qualified) in config['believed_free'].

    A model in config['cost_observed_free_tier'] is never free — a real cost was
    seen for it at runtime, so it is excluded here even if its id contains 'free'
    or it lingers in believed_free. This makes /free avoid it immediately.

    Shared by the /free candidate selector and the runtime cost flagger so both
    agree on what "free" means. A caller in a loop should hoist the two sets out
    and use ``_is_model_free_with`` instead.
    """
    return _is_model_free_with(
        provider_name, upstream_id,
        _normalized_believed_free(config), _normalized_cost_observed(config),
        _provider_scoped_ids(config), _free_excluded_providers(config),
    )


def _get_free_model_candidates() -> list[tuple[str, dict, str]]:
    """(provider_name, provider_cfg, upstream_model) for every model whose upstream ID contains 'free' or appears in config['believed_free'].

    Models served from a localhost / loopback URL are NEVER included — they
    route via the dedicated llmproxy__local family instead. This is a
    defence-in-depth guard against stale configs that still have local models
    in believed_free; the startup local-sync cleans those up too, but this
    runtime filter ensures /free never leaks a local model even before sync runs.
    """
    config = load_config()
    # Hoisted: both sets are invariant across the walk, and deriving either one
    # costs a full routing-config merge.
    believed_free = _normalized_believed_free(config)
    cost_observed = _normalized_cost_observed(config)
    provider_scoped = _provider_scoped_ids(config)
    paid_providers = _free_excluded_providers(config)
    candidates = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            continue
        if not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        # Skip local providers — they belong to the /local family, not /free.
        if is_local_provider(provider_cfg):
            continue
        if _is_model_free_with(provider_name, upstream_id, believed_free,
                               cost_observed, provider_scoped, paid_providers):
            candidates.append((provider_name, provider_cfg, upstream_id))
    return candidates


# — free-limits config parsing —

def _get_normalized_free_limits(config: dict) -> dict[str, dict]:
    """
    Return config['free_limits'] with all string keys lowercased.
    Ignores missing, non-dict, or malformed top-level values without raising.
    """
    raw = _merged_routing_config(config).get("free_limits")
    if not isinstance(raw, dict):
        if raw is not None:
            logger.warning(
                "config['free_limits'] must be a dict; got %s — ignoring.",
                type(raw).__name__,
            )
        return {}
    result: dict[str, dict] = {}
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, dict) and not key.startswith("_"):
            result[key.lower()] = val
    return result


def _capacity_score(
    used_minute: int,
    used_day: int,
    limits: dict,
    used_tokens_minute: int = 0,
    used_tokens_day: int = 0,
) -> float:
    """
    Return a capacity score in [0.0, 1.0]: higher = more remaining headroom.
    Returns 1.0 (neutral) when no rpm/rpd/tpm/tpd limit is configured.
    Returns 0.0 when any configured limit is at or exceeded.

    Token limits (tpm/tpd) are enforced the same way as request limits using
    the tokens consumed by prior requests in the sliding/day windows. Configs
    without token limits are unaffected (the token terms simply don't apply).
    """
    rpm = limits.get("requests_per_minute")
    rpd = limits.get("requests_per_day")
    tpm = limits.get("tokens_per_minute")
    tpd = limits.get("tokens_per_day")
    if not rpm and not rpd and not tpm and not tpd:
        return 1.0
    scores: list[float] = []
    if rpm and rpm > 0:
        scores.append(max(0.0, (rpm - used_minute) / rpm))
    if rpd and rpd > 0:
        scores.append(max(0.0, (rpd - used_day) / rpd))
    if tpm and tpm > 0:
        scores.append(max(0.0, (tpm - used_tokens_minute) / tpm))
    if tpd and tpd > 0:
        scores.append(max(0.0, (tpd - used_tokens_day) / tpd))
    return min(scores) if scores else 1.0


# — "local" candidate selector —

def _is_local_url(base_url: str) -> bool:
    """URL-only local detection. Kept for callers/tests; provider-level checks
    should use :func:`is_local_provider`, which also honours ``"local"``."""
    return is_local_url(base_url)


def _get_local_model_candidates() -> list[tuple[str, dict, str]]:
    """(provider_name, provider_cfg, upstream_model) for every model whose provider base_url is localhost."""
    config = load_config()
    candidates = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            continue
        if not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        if is_local_provider(provider_cfg):
            candidates.append((provider_name, provider_cfg, upstream_id))
    return candidates


# — reasoning-level candidate selectors —

def _get_model_reasoning(config: dict) -> dict[str, str]:
    """Return the model_reasoning map from config, with keys and values lowercased."""
    return _normalized_from_merged("reasoning", config, _build_reasoning_map)


def _build_reasoning_map(merged: dict) -> dict[str, str]:
    raw = merged.get("model_reasoning")
    if not isinstance(raw, dict):
        if raw is not None:
            logger.warning(
                "config['model_reasoning'] must be a dict; got %s — ignoring.",
                type(raw).__name__,
            )
        return {}
    result: dict[str, str] = {}
    assignable = [lvl for lvl in _REASONING_LEVELS
                  if lvl not in _OVERLAY_REASONING_LEVELS]
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, str) and val.lower() in assignable:
            result[key.lower()] = val.lower()
        elif isinstance(val, str) and val.lower() in _OVERLAY_REASONING_LEVELS:
            logger.warning(
                "config['model_reasoning']: %r is a computed tier and cannot be set by "
                "hand (entry %r) — skipping. Membership lives in config['flagship_models'].",
                val, key,
            )
        else:
            logger.warning(
                "config['model_reasoning']: invalid entry %r: %r (level must be one of %s) — skipping.",
                key, val, "/".join(assignable),
            )
    return result


def _get_flagship_models(config: dict | None = None,
                         config_path: str | None = None) -> set[str]:
    """Lowercased set of qualified ids in the flagship tier.

    Flagship is an overlay rather than a value in ``model_reasoning``: a member
    keeps whatever tier tag it carries there, so promoting a model does not
    remove it from ``llmproxy/deep``.

    Membership is never hardcoded and never committed. It depends on which
    providers this deployment has configured and what each currently serves, so
    it is computed locally and cached in ``flagship_models.json`` in the state
    directory, alongside the other machine-managed files. What lives in the
    user's config is only the policy: ``flagship_tier.pin`` and ``.exclude``.

    Pins are applied here rather than only at refresh time so that pinning a
    model takes effect immediately instead of on the next cadence tick, and
    excludes are applied last so they always win.

    Entries are qualified ``provider/model`` ids, because free-tier status and
    availability are per-provider: the same weights may be free on one provider
    and paid on another, and each provider's instance is its own routing target.
    """
    cfg = config if config is not None else load_config()
    members: set[str] = set()

    state = load_flagship_state(config_path)
    raw = state.get("members")
    if isinstance(raw, list):
        members |= {m.lower() for m in raw if isinstance(m, str)}
    elif raw is not None:
        logger.warning(
            "flagship_models.json: 'members' must be a list; got %s — ignoring.",
            type(raw).__name__,
        )

    tier_cfg = flagship_tier_cfg(cfg)
    # Entries may be bare strings or {"name": ..., "percentile": ...} objects,
    # freely mixed; parse_pins normalises both to names. Before it did, a dict
    # entry was silently dropped here, so a placed pin would not have joined the
    # tier at all.
    from .flagship import parse_pins
    members |= set(parse_pins(tier_cfg.get("pin")))
    exclude = tier_cfg.get("exclude")
    if isinstance(exclude, list):
        members -= {m.lower() for m in exclude if isinstance(m, str)}
    return members


def _warn_flagship_unranked(model_full: str) -> None:
    """Say once that a flagship pool is being served without its ranking.

    Serving unranked is a correct degradation, not a failure, so it must not
    warn per request. But it is also invisible: the only other signal is the
    route reason on the response, and an operator has no reason to look at that
    until something already seems wrong. One line naming the cause and the cure
    turns a silent week of the old ordering into something noticed on the first
    request.
    """
    global _flagship_unranked_warned
    if _flagship_unranked_warned:
        return
    _flagship_unranked_warned = True
    logger.warning(
        "[flagship] %s is being served UNRANKED: no benchmark scores in "
        "flagship_models.json yet, so the pool falls back to its previous "
        "ordering. The refresh recomputes them on its own cadence; set "
        "flagship_tier.refresh_frequency_days to 0 to force it now.",
        model_full,
    )


def _get_flagship_scores(config_path: str | None = None) -> dict[str, float]:
    """Combined benchmark percentile per flagship routing target, from the cache.

    Keyed by BOTH the lowercased qualified ``provider/model`` id and the
    normalised model key, mirroring the dual lookup ``_get_flagship_models``'
    callers already do. The two key spaces cannot collide: ``normalize_model_id``
    strips everything outside ``[a-z0-9]``, so a model key never contains a "/".

    The model-key entries are what let a pinned provider, or a routing target
    that appeared after the last refresh, inherit the score of the same weights
    scored elsewhere. A score is a property of the *model*, not of the provider
    serving it, so the same weights rank identically wherever they are served.

    Returns ``{}`` for a cache file written before scores were persisted, which
    is what makes a stale cache degrade to the previous ordering rather than
    sorting every candidate as unscored.
    """
    state = load_flagship_state(config_path)
    out: dict[str, float] = {}

    def _coerce(raw) -> float | None:
        # Two shapes are accepted per entry: the {"combined": float, ...} the
        # refresh writes, and a bare number, so a hand-edited or future cache
        # file costs an ordering rather than a request.
        if isinstance(raw, dict):
            raw = raw.get("combined")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        try:
            score = float(raw)
        except OverflowError:
            return None
        return score if math.isfinite(score) else None

    for key in ("model_scores", "scores"):
        block = state.get(key)
        if block is None:
            continue
        if not isinstance(block, dict):
            logger.warning(
                "flagship_models.json: %r must be a dict; got %s — ignoring.",
                key, type(block).__name__,
            )
            continue
        for ident, raw in block.items():
            if not isinstance(ident, str):
                continue
            value = _coerce(raw)
            if value is not None:
                out[ident.lower()] = value
    return _apply_pin_percentiles(out)


# Latched per (target, measured, pinned) so an override that displaces a real
# score is said once rather than on every request.
_pin_override_warned: set[tuple[str, float, float]] = set()


def _apply_pin_percentiles(scores: dict[str, float],
                           config: dict | None = None) -> dict[str, float]:
    """Overlay the placements named by ``flagship_tier.pin`` onto *scores*.

    Applied at READ time rather than only at refresh, so editing a pin's
    percentile takes effect on the next request instead of on the next cadence
    tick — matching how pins and excludes already behave in
    ``_get_flagship_models``.

    A pin wins over a measured score. That is what makes the field able to
    demote a model you distrust as well as promote one nothing has scored, and
    it matches pins already bypassing the bar and the spec veto. Because the
    override is otherwise invisible, displacing real evidence is logged once.

    Pins resolve against the LIVE route cache by the same precedence
    ``select_flagship`` uses — an exact qualified id first, a bare upstream id
    second — rather than by writing a normalised key and hoping. That is not a
    refinement: ``normalize_model_id`` strips the provider, so
    "atria-asi/Atria-Dawn-Preview" and "Atria-Dawn-Preview" normalise to the
    SAME key. Placing a qualified pin through that key would silently move
    every provider serving those weights, which is precisely what naming the
    provider was meant to prevent.
    """
    try:
        from .flagship import parse_pins
        cfg = config if config is not None else load_config()
        pins = parse_pins(flagship_tier_cfg(cfg).get("pin"))
    except Exception as e:  # noqa: BLE001 — a bad pin must not break routing
        print(f"[server:_apply_pin_percentiles] {e}")
        traceback.print_exc()
        return scores

    if not any(v is not None for v in pins.values()):
        return scores  # no placements: nothing to do, and no route walk

    known: set[str] = set()
    by_upstream: dict[str, set[str]] = {}
    try:
        for provider_name, upstream_id in _yielding(_get_distinct_routes()):
            qualified = f"{provider_name}/{upstream_id}".lower()
            known.add(qualified)
            by_upstream.setdefault(upstream_id.lower(), set()).add(qualified)
    except Exception as e:  # noqa: BLE001
        print(f"[server:_apply_pin_percentiles] route walk failed: {e}")
        traceback.print_exc()

    for name, percentile in pins.items():
        if percentile is None:
            continue  # a pin with no placement keeps today's behaviour
        if name in known:
            targets = {name}
        elif name in by_upstream:
            targets = by_upstream[name]
        else:
            # Unresolvable against anything this deployment serves — most often
            # a cold route cache on the first request after a restart. Honoured
            # literally, which is right for a qualified pin and a no-op for a
            # bare one until the cache warms.
            targets = {name}
        for target in targets:
            measured = scores.get(target)
            if measured is not None and measured != percentile:
                token = (target, measured, percentile)
                if token not in _pin_override_warned:
                    _pin_override_warned.add(token)
                    logger.info(
                        "[flagship] pin places %s at %.3f, overriding its "
                        "measured percentile of %.3f",
                        target, percentile, measured,
                    )
            scores[target] = percentile
    return scores


def _get_reasoning_model_candidates(level: str) -> list[tuple[str, dict, str]]:
    """(provider_name, provider_cfg, upstream_model) for every model in *level*.

    For the ordinary tiers this is an equality match on ``model_reasoning``. For
    an overlay tier (flagship) it is membership in the computed set instead, so
    the ordinary tiers keep every model they had.

    Either way the route cache is walked per provider, so a model served by
    several providers yields one candidate each — which is what gives failover
    something to fail over to.
    """
    config = load_config()
    overlay = level in _OVERLAY_REASONING_LEVELS
    flagship = _get_flagship_models(config) if overlay else set()
    reasoning = {} if overlay else _get_model_reasoning(config)
    candidates = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        qualified = f"{provider_name}/{upstream_id}".lower()
        if overlay:
            matched = qualified in flagship or upstream_id.lower() in flagship
        else:
            matched = _lookup_model_fact(
                reasoning, provider_name, upstream_id) == level
        if matched:
            provider_cfg = get_provider(config, provider_name)
            if not provider_cfg:
                continue
            if not _provider_exposes_to_virtual_models(provider_cfg):
                continue
            candidates.append((provider_name, provider_cfg, upstream_id))
    return candidates


def _get_reasoning_free_candidates(level: str) -> list[tuple[str, dict, str]]:
    """Candidates that are both tagged *level* AND qualify as free."""
    reasoning_set = {(pn, um) for pn, _, um in _get_reasoning_model_candidates(level)}
    return [(pn, pc, um) for pn, pc, um in _get_free_model_candidates() if (pn, um) in reasoning_set]


def _get_reasoning_local_candidates(level: str) -> list[tuple[str, dict, str]]:
    """Candidates that are both tagged *level* AND served from localhost."""
    reasoning_set = {(pn, um) for pn, _, um in _get_reasoning_model_candidates(level)}
    return [(pn, pc, um) for pn, pc, um in _get_local_model_candidates() if (pn, um) in reasoning_set]


# — capability candidate selectors —

def _get_capability_model_candidates(cap: str) -> list[tuple[str, dict, str]]:
    """(provider, cfg, upstream) for every model tagged with capability *cap*."""
    config = load_config()
    cap_map = _model_capabilities(config)
    candidates = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        if _model_has_capability(provider_name, upstream_id, cap, cap_map):
            provider_cfg = get_provider(config, provider_name)
            if not provider_cfg:
                continue
            if not _provider_exposes_to_virtual_models(provider_cfg):
                continue
            candidates.append((provider_name, provider_cfg, upstream_id))
    return candidates


def _get_capability_free_candidates(cap: str) -> list[tuple[str, dict, str]]:
    """Candidates that both have capability *cap* AND qualify as free-tier."""
    cap_set = {(pn, um) for pn, _, um in _get_capability_model_candidates(cap)}
    return [(pn, pc, um) for pn, pc, um in _get_free_model_candidates() if (pn, um) in cap_set]


# — loadbalanced (cost-tiered) candidate selector + ordering —

# Cost tiers, lowest = preferred. Free cloud is tried before local (also $0) so
# local compute is reserved for when no free cloud capacity is left; paid is the
# last resort.
_TIER_FREE, _TIER_LOCAL, _TIER_PAID = 0, 1, 2


def _is_loadbalanced_model(model_full: str) -> bool:
    """True when *model_full* is the cost-tiered loadbalanced virtual model."""
    return model_full in _LOADBALANCED_MODELS


def _get_loadbalanced_candidates() -> list[tuple[str, dict, str]]:
    """(provider, cfg, upstream) for every virtual-eligible model in the route cache.

    This is the FULL pool — free, local, and paid. Cost tiering happens at
    ordering time in _loadbalanced_ordered_candidates, not here, so a request can
    fail over down the waterfall when an upper tier is exhausted or unsuitable.
    """
    config = load_config()
    candidates = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            continue
        if not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        candidates.append((provider_name, provider_cfg, upstream_id))
    return candidates


def _provider_free_allowance(provider_cfg: dict) -> dict | None:
    """Return a provider's ``free_allowance`` as a {rpm,rpd,tpm,tpd} dict, or None.

    Best-effort: a provider MAY advertise a provider-wide free quota/session that
    applies on top of its explicitly-free models. Missing field, non-dict, or all
    malformed values → None (no provider-wide allowance to claim). Bools are
    rejected (``True`` is an int subclass) so a stray flag never becomes a limit.
    """
    raw = provider_cfg.get("free_allowance")
    if not isinstance(raw, dict):
        return None
    out: dict[str, int | None] = {}
    has_any = False
    for k in ("requests_per_minute", "requests_per_day", "tokens_per_minute", "tokens_per_day"):
        v = raw.get(k)
        if isinstance(v, bool):
            v = None
        if isinstance(v, int) and v >= 0:
            out[k] = v
            has_any = True
        else:
            out[k] = None
    return out if has_any else None


def _provider_free_headroom(provider_name: str, provider_cfg: dict) -> bool:
    """True when *provider_name* still has provider-wide free-tier headroom now.

    Aggregates this provider's recent request/token usage across all of its
    cached models and compares it to the configured ``free_allowance`` via
    _capacity_score. Returns False when no allowance is configured (nothing to
    claim as free) or when it is exhausted in the current window. Best-effort:
    counters are per-worker, so this is "as far as we can tell in the moment".
    """
    allowance = _provider_free_allowance(provider_cfg)
    if allowance is None:
        return False
    used_min = used_day = used_tok_min = used_tok_day = 0
    for pn, upstream_id in _yielding(_get_distinct_routes()):
        if pn != provider_name:
            continue
        key = f"{pn}/{upstream_id}".lower()
        m, d = _get_usage_snapshot(key)
        tm, td = _get_token_snapshot(key)
        used_min += m
        used_day += d
        used_tok_min += tm
        used_tok_day += td
    return _capacity_score(used_min, used_day, allowance, used_tok_min, used_tok_day) > 0.0


def _cost_tier(provider_name: str, upstream_id: str, provider_cfg: dict, config: dict) -> int:
    """Classify a model into a cost tier: 0=free, 1=local, 2=paid.

    Local models are $0 but kept in their own tier so free *cloud* models are
    preferred first (local compute is reserved for when free cloud is exhausted).
    A non-local, non-``believed_free`` model counts as free (0) only while its
    provider still has ``free_allowance`` headroom right now; once exhausted it
    falls back to paid (2).
    """
    if is_local_provider(provider_cfg):
        return _TIER_LOCAL
    # A model observed reporting a cost is paid, full stop — never let the
    # provider's free-allowance headroom pull it back into the free tier.
    if _is_cost_observed(provider_name, upstream_id, config):
        return _TIER_PAID
    if _is_model_free(provider_name, upstream_id, config):
        return _TIER_FREE
    if provider_name.lower() in _free_excluded_providers(config) | {"sambanova"}:
        return _TIER_PAID
    if _provider_free_headroom(provider_name, provider_cfg):
        return _TIER_FREE
    return _TIER_PAID


def _loadbalanced_ordered_candidates(
    candidates: list[tuple[str, dict, str]],
    payload: dict,
    config: dict,
) -> list[tuple[str, dict, str]]:
    """Order candidates as a cost waterfall: free → local → (paid, opt-in).

    Cost tier is the dominant (outer) key — a paid model is NEVER ordered before
    a free or local one, so cost-avoidance always wins. Within the $0 tiers
    candidates are ordered **best-first**: among free models that still have
    headroom the most sophisticated (see _quality_key) is tried first, with
    capacity as a tiebreak; local is likewise strongest-first. This keeps spend at
    ~$0 while elevating answer quality, rather than picking a weak free model just
    because the prompt is short. A final capability sort still pulls models that
    satisfy a *forced* tool/vision/JSON requirement to the front of each tier.

    **Paid is opt-in.** Paid models are dropped from the implicit waterfall unless
    ``server.allow_implicit_paid`` is true; they stay reachable only by direct
    ``provider/model`` name. With the gate off (the default) an exhausted free +
    local pool surfaces a clear 429/503 rather than silently spending money.
    """
    allow_paid = _allow_implicit_paid(config)
    tiers: dict[int, list[tuple[str, dict, str]]] = {
        _TIER_FREE: [], _TIER_LOCAL: [], _TIER_PAID: [],
    }
    for pn, pc, um in candidates:
        tiers[_cost_tier(pn, um, pc, config)].append((pn, pc, um))

    free_limits = _get_normalized_free_limits(config)
    pricing = load_pricing_map()
    needed = _needed_capabilities(payload)
    cap_map = _model_capabilities(config)
    reasoning_map = _get_model_reasoning(config)
    # Flagship is an overlay, so it is not in reasoning_map; fetch it once here
    # rather than per candidate.
    flagship_models = _get_flagship_models(config)

    def _price(c: tuple[str, dict, str]) -> float:
        pn, _pc, um = c
        prices = pricing.get(f"{pn}/{um}".lower()) or pricing.get(um.lower())
        if not prices:
            return float("inf")  # unknown price sorts last but is still tried
        return sum(prices)

    ordered: list[tuple[str, dict, str]] = []
    for tier in (_TIER_FREE, _TIER_LOCAL, _TIER_PAID):
        bucket = tiers[tier]
        if not bucket:
            continue
        if tier == _TIER_PAID and not allow_paid:
            continue  # paid never an implicit fallback unless explicitly enabled
        if tier == _TIER_FREE:
            bucket = _quality_ordered_candidates(
                bucket, free_limits, reasoning_map, flagship_models)
            bucket = _apply_favorite_free_ordering(bucket, config)
        elif tier == _TIER_LOCAL:
            # $0 like free — prefer the strongest local model (e.g. the larger
            # Ollama model) rather than rotating randomly.
            bucket = sorted(
                bucket,
                key=lambda c: _quality_key(c[0], c[2], reasoning_map, flagship_models),
                reverse=True,
            )
        else:
            # Paid: cost first, then sophistication as a tiebreak among equals.
            bucket = sorted(
                bucket,
                key=lambda c: (_price(c),
                               tuple(-x for x in _quality_key(
                                   c[0], c[2], reasoning_map, flagship_models))),
            )
            # Paid providers are the ones that actually bill prompt caching, so
            # this is where affinity pays for itself: keep a conversation on the
            # upstream that already holds its prefix. Applied only within the
            # paid bucket — the free tier wants spreading, not stickiness.
            bucket = _order_by_cache_affinity(bucket, _affinity_key(payload))
        if needed:
            bucket, _ = _apply_capability_gate(bucket, needed, cap_map, "loadbalanced")
        ordered.extend(bucket)
    return ordered


def _strip_virtual_prefix(model_full: str) -> str:
    """Strip the leading "llmproxy__" or legacy "llmproxy/" virtual-model prefix."""
    if model_full.startswith("llmproxy__"):
        return model_full[len("llmproxy__"):]
    if model_full.startswith("llmproxy/"):
        return model_full[len("llmproxy/"):]
    return model_full


# — per-provider virtual models —

def _split_per_provider_virtual(model_full: str) -> tuple[str, str] | None:
    """Recognise a per-provider virtual model "llmproxy__<provider>[/<dimension>]".

    Returns ``(provider_name, dimension)`` where *dimension* is "" for the bare
    aggregator form (llmproxy__<provider>) or one of ``_PER_PROVIDER_DIMENSIONS``,
    otherwise ``None``.

    Precedence rule: existing GLOBAL virtual names always win — if *model_full*
    is in ``_VIRTUAL_MODELS`` this returns ``None`` so the global selector handles
    it (100% backward compatible).  Only then is the leading token resolved as a
    provider, which must be configured, non-reserved, non-local, and not opted out
    of virtual exposure.
    """
    if not (model_full.startswith("llmproxy__") or model_full.startswith("llmproxy/")):
        return None
    # Existing global forms take precedence over any same-named provider.
    if model_full in _VIRTUAL_MODELS:
        return None
    name = _strip_virtual_prefix(model_full)
    if "/" in name:
        provider_name, dimension = name.split("/", 1)
        if dimension not in _PER_PROVIDER_DIMENSIONS:
            return None
    else:
        provider_name, dimension = name, ""
    if not provider_name or provider_name in RESERVED_PROVIDER_NAMES:
        return None
    config = load_config()
    provider_cfg = get_provider(config, provider_name)
    if not provider_cfg:
        return None
    if is_local_provider(provider_cfg):
        return None
    if not _provider_exposes_to_virtual_models(provider_cfg):
        return None
    return provider_name, dimension


def _is_per_provider_virtual(model_full: str) -> bool:
    """True when *model_full* is a recognised per-provider virtual model."""
    return _split_per_provider_virtual(model_full) is not None


def _is_virtual_model(model_full: str) -> bool:
    """True for any virtual model: a static global name OR a per-provider form."""
    return model_full in _VIRTUAL_MODELS or _is_per_provider_virtual(model_full)


def _is_fusion_model(model_full: str) -> bool:
    """True when *model_full* is a fusion virtual model (bare or /free)."""
    return model_full in _FUSION_VIRTUAL_MODELS


def _is_fusion_free_model(model_full: str) -> bool:
    """True when *model_full* is the free-pool fusion variant."""
    return model_full in ("llmproxy__fusion/free", "llmproxy/fusion/free")


def _is_free_virtual_model(model_full: str) -> bool:
    """True for capacity-aware free virtuals (global free set or <provider>/free)."""
    if model_full in _FREE_VIRTUAL_MODELS:
        return True
    split = _split_per_provider_virtual(model_full)
    return split is not None and split[1] == "free"


def _is_local_virtual_model(model_full: str) -> bool:
    """True for localhost-pool virtuals: the global local aggregator and the
    reasoning-level /local sub-virtuals.

    There is no per-provider <provider>/local form — "local" is not a per-provider
    dimension, and per-provider virtuals exclude localhost-backed providers — so
    membership in _LOCAL_VIRTUAL_MODELS is the complete test.
    """
    return model_full in _LOCAL_VIRTUAL_MODELS


def _is_flagship_virtual_model(model_full: str) -> bool:
    """True for any virtual backed by a benchmark-ranked overlay tier.

    Covers the global forms (``llmproxy__flagship`` and its ``/free`` and
    ``/local`` sub-virtuals, in both the new and legacy spellings) and the
    per-provider ``llmproxy__<provider>/flagship`` slice, which is a flagship
    pool narrowed to one provider and wants the same ordering.
    """
    if model_full in _FLAGSHIP_VIRTUAL_MODELS:
        return True
    split = _split_per_provider_virtual(model_full)
    return split is not None and split[1] in _OVERLAY_REASONING_LEVELS


def _get_provider_virtual_candidates(provider_name: str, dimension: str) -> list[tuple[str, dict, str]]:
    """Candidates for llmproxy__<provider>[/<dimension>], scoped to one provider.

    Reuses the matching global selector then filters to *provider_name*, so the
    local / expose / free guards inside each global selector are inherited.  The
    bare ("") form cycles through every cached model of the provider.
    """
    if dimension == "":
        config = load_config()
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            return []
        return [
            (provider_name, provider_cfg, upstream_id)
            for pn, upstream_id in _yielding(_get_distinct_routes())
            if pn == provider_name
        ]
    if dimension == "free":
        base = _get_free_model_candidates()
    elif dimension in _REASONING_LEVELS:
        base = _get_reasoning_model_candidates(dimension)
    elif dimension in _CAPABILITY_VIRTUALS:
        base = _get_capability_model_candidates(dimension)
    else:
        return []
    return [(pn, pc, um) for pn, pc, um in base if pn == provider_name]


def _get_virtual_candidates(model_full: str) -> list[tuple[str, dict, str]]:
    """Dispatch to the correct candidate selector for any virtual model name."""
    split = _split_per_provider_virtual(model_full)
    if split is not None:
        return _get_provider_virtual_candidates(*split)
    name = _strip_virtual_prefix(model_full)
    if name == "loadbalanced":
        return _get_loadbalanced_candidates()
    if name == "free":
        return _get_free_model_candidates()
    if name == "local":
        return _get_local_model_candidates()
    if name in _REASONING_LEVELS:
        return _get_reasoning_model_candidates(name)
    if name in _CAPABILITY_VIRTUALS:
        return _get_capability_model_candidates(name)
    for level in _REASONING_LEVELS:
        if name == f"{level}/free":
            return _get_reasoning_free_candidates(level)
        if name == f"{level}/local":
            return _get_reasoning_local_candidates(level)
    for cap in _CAPABILITY_VIRTUALS:
        if name == f"{cap}/free":
            return _get_capability_free_candidates(cap)
    return []


def _virtual_fallback_candidates(model_full: str) -> tuple[list[tuple[str, dict, str]], list[tuple[str, dict, str]]]:
    """The broader pools a virtual falls back to once its own pool is exhausted.

    Returns ``(free_tail, local_tail)``. A narrowed virtual (``flagship/free``,
    ``deep/free``, ``<provider>/free``, ``deep``, ...) used to walk only its own
    slice and 503 the moment that slice was empty or every member failed — even
    with dozens of other working free models configured. Every virtual now keeps
    going through the rest of its cost tier before giving up:

    * ``*/free``  → every free model
    * ``*/local`` → every local model
    * untiered (``flagship``, ``deep``, ``tools``, ``<provider>``, ...) → every
      free model, then every local model. Never paid: a fallback must not spend
      money the endpoint's own pool would not have spent.

    ``free``, ``local`` and ``loadbalanced`` already ARE the full pool, and
    fusion dispatches on its own path, so they get no tail. Overlap with the
    primary pool is removed by the caller.
    """
    if _is_loadbalanced_model(model_full) or _is_fusion_model(model_full):
        return [], []
    if _split_per_provider_virtual(model_full) is None:
        name = _strip_virtual_prefix(model_full)
        if name in ("free", "local"):
            return [], []
    if _is_free_virtual_model(model_full):
        return _get_free_model_candidates(), []
    if _is_local_virtual_model(model_full):
        return [], _get_local_model_candidates()
    return _get_free_model_candidates(), _get_local_model_candidates()


# ---------------------------------------------------------------------------
# Shared routing logic for all proxied endpoints
# ---------------------------------------------------------------------------

def _canonicalize_model_id(model_full: str, config: dict) -> str:
    """Map any client-supplied virtual or real-model id to the canonical ``provider__model`` form.

    **Virtual models** are advertised as ``llmproxy/model`` where any ``/`` inside the
    model part is encoded as ``__`` (e.g. ``llmproxy/deep__free``).  Inbound ids are
    accepted in all of these equivalent forms:

    * ``llmproxy/deep__free``   — new advertised form
    * ``llmproxy/deep/free``    — legacy slash form (pre-PR #88)
    * ``llmproxy__deep/free``   — canonical internal form
    * ``llmproxy__deep__free``  — ``__`` used everywhere (robust fuzzy match)

    All four resolve to the canonical ``llmproxy__deep/free`` that the virtual-model
    frozensets and routing use internally.

    **Real models** are advertised in canonical ``provider__model`` form.  The dual-keyed
    route cache means the raw id hits directly without any string manipulation.

    Resolution priority:
    1. Route cache hit → return unchanged (hot path, lossless for real models).
    2. ``/`` present and leading token is a provider or ``llmproxy`` → reverse the
       slash-form encoding (split on first ``/``, rewrite ``__`` → ``/`` in remainder).
    3. No ``/`` but starts with ``llmproxy__`` → fuzzy virtual match: compare each
       known virtual's suffix with ``__``/``/`` collapsed, return the match if found.
    4. Otherwise → return unchanged (foreign id or already canonical).
    """
    with _model_route_cache_lock:
        in_cache = model_full in _model_route_cache
    if in_cache:
        return model_full

    if "/" in model_full:
        left, _, rest = model_full.partition("/")
        if left == "llmproxy" or get_provider(config, left):
            return left + "__" + rest.replace("__", "/")
        return model_full

    # No "/" — check if it's an llmproxy virtual with "__" used where "/" is expected.
    if model_full.startswith("llmproxy__") and model_full not in _VIRTUAL_MODELS:
        suffix = model_full[len("llmproxy__"):]
        # Normalise: collapse "__" → "/" so we can compare against canonical suffixes.
        normalised = suffix.replace("__", "/")
        for vid in _VIRTUAL_MODELS:
            if not vid.startswith("llmproxy__"):
                continue
            vsuffix = vid[len("llmproxy__"):]
            if vsuffix.replace("__", "/") == normalised:
                return vid
    return model_full


def _resolve_provider(model_full: str) -> tuple[str | None, dict | None, str | None, Response | None]:
    """
    Parse *model_full* into (provider_name, provider_cfg, upstream_model).

    Returns a 4-tuple where the last element is an error Response if
    resolution fails, otherwise None.  Callers should check the last element
    before using the first three.
    """
    config = load_config()

    # Cache-first: display ID formats ("provider__model", and the legacy
    # "model__provider" / "model (provider)") are not parseable by
    # parse_model_string, so the cache (populated by /v1/models) is authoritative.
    with _model_route_cache_lock:
        cached_route = _model_route_cache.get(model_full)
    if not cached_route and "__" in model_full and "/" in model_full.partition("__")[2]:
        # Possible cold-cache flattened multi-slash display id
        # (e.g. "provider__sub_model/leaf"): the heuristic partition below cannot
        # losslessly recover the original upstream ("sub_model/leaf" vs the real
        # "sub/model/leaf"), because _flatten_display_model turned interior "/"
        # into "_". Rebuild the route cache once from the providers' /models
        # endpoints and retry the lookup, but only when the left token names a
        # configured provider so unknown/garbage ids never trigger upstream fetches.
        left_guess = model_full.partition("__")[0]
        if get_provider(config, left_guess):
            rebuild_providers = {
                k: v for k, v in config.get("providers", {}).items()
                if k not in RESERVED_PROVIDER_NAMES
            }
            rebuild_timeout = config.get("server", {}).get("request_timeout", 120)
            _rebuild_route_cache(rebuild_providers, rebuild_timeout)
            with _model_route_cache_lock:
                cached_route = _model_route_cache.get(model_full)
    if cached_route:
        provider_name, upstream_model = cached_route
    elif "__" in model_full:
        # Try the current "provider__model" form first (provider on the left).
        # If the left side isn't a configured provider, fall back to the legacy
        # "model__provider" form from PR #27 (provider on the right). If neither
        # side matches a known provider, keep the right-side-as-provider guess so
        # the downstream "Unknown provider" error message is unchanged.
        left, _, right = model_full.partition("__")
        if get_provider(config, left):
            provider_name, upstream_model = left, right
        else:
            left2, _, right2 = model_full.rpartition("__")
            provider_name, upstream_model = right2, left2
    elif model_full.endswith(")") and " (" in model_full:
        # Cold-cache fallback for legacy "model (provider)" format (backward compat).
        model_part, _, provider_name = model_full[:-1].rpartition(" (")
        upstream_model = model_part
    else:
        try:
            provider_name, upstream_model = parse_model_string(model_full)
        except ValueError as e:
            return None, None, None, _error(str(e), status=400)

    provider_cfg = get_provider(config, provider_name)
    if not provider_cfg:
        return None, None, None, _error(
            f"No provider named '{provider_name}' is configured. "
            f"Run 'llmproxy --setup' to add it.",
            status=404,
        )

    if not model_is_allowed(provider_cfg, upstream_model):
        return None, None, None, _error(
            f"Model '{upstream_model}' is not permitted by the filter "
            f"configured for provider '{provider_name}'.",
            status=403,
            code="model_not_allowed",
        )

    if direct_catalog(provider_base_url(provider_cfg)):
        # Cold direct IDs normally bypass discovery. Require the same positive
        # catalog evidence as /v1/models before permitting paid inference.
        key = provider_api_key(provider_cfg).strip()
        allowed = bool(key and key != "...")
        if allowed and not cached_route:
            timeout = config.get("server", {}).get("request_timeout", 120)
            allowed = any(m["_upstream_id"] == upstream_model for m in
                          _fetch_provider_models(provider_name, provider_cfg, timeout))
        if not allowed:
            return None, None, None, _error(
                "Direct model requires a configured key and an eligible catalog entry.",
                status=403, code="model_not_allowed",
            )
    return provider_name, provider_cfg, upstream_model, None


# Where a routing tag actually comes from. The hints used to name
# config['model_reasoning'] and config['model_capabilities'], which sent anyone
# hitting an empty pool to a file that is no longer a routing layer — and, once
# the refresh had wiped a tier, to the one place that could not explain why.
_WHERE_TAGS_LIVE = (
    "Tags are learned into routing_metadata.json on the "
    "routing_metadata.refresh_frequency_days cadence, seeded from "
    "llmproxy/providers.json, and can be set by hand in the admin UI "
    "(Models tab) which records them as curated so no refresh undoes them."
)


def _virtual_model_hint(model_full: str) -> str:
    """Return a one-sentence config hint for an unavailable virtual model.

    The no-providers case is tested first and names the resolved config path.
    Every pool is empty when the config has no providers, so the pool-shaped
    hints below would all describe a symptom while the cause went unnamed — and
    the cause is frequently that the server is reading a different file than the
    operator is editing (a stale container bind mount, a wrong LLMPROXY_CONFIG).
    Printing the path llmproxy actually loaded turns that into a one-step check.
    """
    if not _enabled_providers(load_config()):
        try:
            from .config import get_config_path
            where = str(get_config_path(None))
        except Exception:  # noqa: BLE001 — the hint must never raise
            where = "unknown"
        return (
            f"No providers are configured. llmproxy is reading its config from "
            f"{where} — check that this is the file you edited (in Docker, that "
            f"the bind mount still resolves), then run 'llmproxy --setup'."
        )
    split = _split_per_provider_virtual(model_full)
    if split is not None:
        provider_name, dim = split
        if dim == "":
            return f"Provider '{provider_name}' has no models in the route cache; check its base_url and api_key."
        if dim == "free":
            return (
                f"Provider '{provider_name}' has no free-tier model "
                f"(upstream ID contains 'free', or mark one free in the admin UI). "
                f"{_WHERE_TAGS_LIVE}"
            )
        if dim in _REASONING_LEVELS:
            return (f"No model of provider '{provider_name}' is tagged '{dim}'. "
                    f"{_WHERE_TAGS_LIVE}")
        return (f"No model of provider '{provider_name}' is known to support "
                f"'{dim}'. {_WHERE_TAGS_LIVE}")
    name = _strip_virtual_prefix(model_full)
    if name == "loadbalanced":
        return "Check that at least one provider exposes any model to virtual routing."
    if name == "free":
        return (
            "Check that at least one provider exposes a free-tier model "
            "(upstream ID contains 'free', or mark one free in the admin UI). "
            + _WHERE_TAGS_LIVE
        )
    if name == "local":
        return ('Check that at least one provider has a localhost base_url '
                'or is tagged "local": true.')
    for level in _REASONING_LEVELS:
        # Overlay tiers are computed, so "go tag a model" is the wrong advice.
        if level in _OVERLAY_REASONING_LEVELS:
            where = (f"config['{level}_models'], refreshed on "
                     f"config['{level}_tier'].refresh_frequency_days")
            if name == level:
                return (
                    f"No model currently qualifies for '{level}'. Membership is "
                    f"computed into {where}; pin one with "
                    f"config['{level}_tier'].pin to force it in."
                )
            if name == f"{level}/free":
                return (
                    f"No '{level}' model is currently free on any configured "
                    f"provider. Membership is computed into {where}; free status "
                    f"is per-provider, so the same model may be paid here and "
                    f"free elsewhere."
                )
            if name == f"{level}/local":
                return (
                    f"No '{level}' model is served by a local provider (localhost "
                    f"base_url or \"local\": true). "
                    f"Membership is computed into {where}."
                )
            continue
        if name == level:
            return (f"No model is tagged '{level}'. {_WHERE_TAGS_LIVE}")
        if name == f"{level}/free":
            return (
                f"Need a model tagged '{level}' in config['model_reasoning'] "
                f"that is also free-tier."
            )
        if name == f"{level}/local":
            return (
                f"Need a model tagged '{level}' in config['model_reasoning'] "
                f"that is also served by a local provider (localhost base_url "
                f"or \"local\": true)."
            )
    for cap in _CAPABILITY_VIRTUALS:
        if name == cap:
            return f"Tag at least one model with '{cap}' in config['model_capabilities']."
        if name == f"{cap}/free":
            return (
                f"Need a model tagged '{cap}' in config['model_capabilities'] "
                f"that is also free-tier."
            )
    return ""


# ---------------------------------------------------------------------------
# Fusion (multi-model deliberation) — see llmproxy/fusion.py for the pipeline
# ---------------------------------------------------------------------------

def _get_all_model_candidates() -> list[tuple[str, dict, str]]:
    """(provider_name, provider_cfg, upstream_model) for every non-local model
    from a virtual-exposing provider. The full pool a bare ``fusion`` panel
    draws from (subject to the allow_paid filter applied by the caller)."""
    config = load_config()
    out: list[tuple[str, dict, str]] = []
    for provider_name, upstream_id in _yielding(_get_distinct_routes()):
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            continue
        if not _provider_exposes_to_virtual_models(provider_cfg):
            continue
        if is_local_provider(provider_cfg):
            continue
        out.append((provider_name, provider_cfg, upstream_id))
    return out


def _resolve_panel_list(panel_ids: list, config: dict) -> list[tuple[str, dict, str]]:
    """Resolve an explicit fusion.panel list of model ids to candidate tuples.

    Unresolvable entries are logged and skipped rather than failing the request.
    """
    out: list[tuple[str, dict, str]] = []
    seen: set[str] = set()
    for mid in panel_ids:
        if not isinstance(mid, str):
            continue
        pn, pc, uid, err = _resolve_provider(mid)
        if err is not None or pc is None or direct_catalog(provider_base_url(pc)):
            logger.warning("[fusion] panel entry %r could not be resolved; skipping.", mid)
            continue
        key = f"{pn}/{uid}"
        if key not in seen:
            seen.add(key)
            out.append((pn, pc, uid))
    return out


def _strip_tool_keys(payload: dict) -> dict:
    """Drop forced-output keys so panel/judge calls return plain text.

    The synthesizer call re-attaches the original tools/tool_choice/
    response_format so the user's forced-capability contract is still honored on
    the final answer; the panel and judge deliberate in text.
    """
    return {k: v for k, v in payload.items() if k not in ("tools", "tool_choice", "response_format")}


def _completion_as_sse(body, inbound_adapter) -> Iterator[bytes]:
    """Render a finished chat.completion body as a short SSE stream.

    One content chunk, one finish chunk, then the terminator, through the
    client's inbound adapter, for a streaming client that is answered from an
    already-complete response.
    """
    try:
        obj = json.loads(body) if isinstance(body, (bytes, bytearray, str)) else dict(body)
    except (TypeError, ValueError):
        obj = {}
    choice = (obj.get("choices") or [{}])[0] if isinstance(obj, dict) else {}
    msg = choice.get("message") or {}
    base = {
        "id": obj.get("id") or "chatcmpl-fusion",
        "object": "chat.completion.chunk",
        "created": obj.get("created") or int(time.time()),
        "model": obj.get("model") or "",
    }
    chunks: list[dict | None] = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant",
                                                    "content": msg.get("content") or ""},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {},
                              "finish_reason": choice.get("finish_reason") or "stop"}]},
        None,
    ]
    return inbound_adapter.render_stream(iter(chunks))


def _fusion_pool(model_full: str, config: dict, fcfg: dict, payload: dict, free: bool) -> list[tuple[str, dict, str]]:
    """Build the ordered candidate pool a fusion panel is selected from.

    For the /free variant the pool is the capacity-ordered free pool; for bare
    fusion it is an explicit fusion.panel (if set) or the full non-local pool,
    filtered to free models when allow_paid is false. When the request forces a
    capability (tools/json) and forced_capability is "restrict", the pool is
    narrowed to models carrying every needed capability; under "bypass" the pool
    is merely reordered capable-first.
    """
    if free:
        pool = _get_free_model_candidates()
        pool = _capacity_ordered_candidates(pool, _get_normalized_free_limits(config))
    else:
        explicit = fcfg.get("panel")
        if explicit:
            pool = _resolve_panel_list(explicit, config)
        else:
            pool = _get_all_model_candidates()
            if not fcfg.get("allow_paid", True):
                pool = [c for c in pool if _is_model_free(c[0], c[2], config)]
            pool = _cycling_candidates(pool)

    needed = _needed_capabilities(payload)
    if needed:
        cap_map = _model_capabilities(config)
        if fcfg.get("forced_capability") == "restrict":
            # "restrict" is the stricter opt-in: it additionally excludes models
            # that are merely UNPROVEN, not just ones disproven. The non-empty
            # floor matters more here than anywhere, because sparse metadata
            # could otherwise leave a forced-tools request with no panel at all.
            strict = [
                c for c in pool
                if all(_model_has_capability(c[0], c[2], cap, cap_map) for cap in needed)
            ]
            if strict:
                pool = strict
            else:
                logger.warning(
                    "[fusion] forced_capability=restrict matched no model for %s; "
                    "falling back to the capability gate so the panel is not empty",
                    "+".join(sorted(needed)),
                )
                pool, _ = _apply_capability_gate(pool, needed, cap_map, "fusion")
        else:  # "bypass": drop the disproven, then order capable-first
            pool, _ = _apply_capability_gate(pool, needed, cap_map, "fusion")
    return [c for c in pool if not _over_budget(c[0], c[1], c[2], config)]


def _over_budget(provider_name: str, provider_cfg: dict | None, upstream_model: str | None,
                 config: dict) -> bool:
    """True when a paid call to this candidate would be refused by its monthly budget."""
    if not _is_paid_call(provider_name, provider_cfg, upstream_model, config):
        return False
    status = _check_provider_budget(provider_name, provider_cfg)
    if status is not None and status["exceeded"]:
        _maybe_log_budget_alert(status)
        return True
    return False


def _rank_aux_models(
    pool: list[tuple[str, dict, str]],
    explicit: str | None,
    config: dict,
    prefer_caps: frozenset[str] = frozenset(),
    exclude_first: tuple[str, dict, str] | None = None,
) -> list[tuple[str, dict, str]]:
    """Rank judge/synthesizer candidate models in preference order.

    An explicit configured model leads when it resolves. Otherwise *pool* models
    tagged with any of *prefer_caps* (e.g. reasoning) come first, then the rest,
    with *exclude_first* (the model already chosen for the other stage) pushed
    last so the judge and synthesizer differ where possible. Callers try each in
    order — with per-account failover — until one answers, so a rate-limited
    judge/synth rotates to the next model instead of collapsing the pipeline.
    """
    ordered: list[tuple[str, dict, str]] = []
    seen: set[str] = set()

    def _add(c: tuple[str, dict, str]) -> None:
        key = f"{c[0]}/{c[2]}".lower()
        if key not in seen:
            seen.add(key)
            ordered.append(c)

    if explicit:
        pn, pc, uid, err = _resolve_provider(explicit)
        if err is None and pc is not None and not direct_catalog(provider_base_url(pc)):
            _add((pn, pc, uid))
        else:
            logger.warning("[fusion] configured model %r unresolved; auto-picking.", explicit)

    if pool:
        cap_map = _model_capabilities(config)
        exclude_key = f"{exclude_first[0]}/{exclude_first[2]}".lower() if exclude_first else None

        def _has(c: tuple[str, dict, str]) -> bool:
            return (any(_model_has_capability(c[0], c[2], cap, cap_map) for cap in prefer_caps)
                    if prefer_caps else False)

        def _key(c: tuple[str, dict, str]) -> str:
            return f"{c[0]}/{c[2]}".lower()

        preferred = [c for c in pool if _has(c) and _key(c) != exclude_key]
        others = [c for c in pool if not _has(c) and _key(c) != exclude_key]
        excluded = [c for c in pool if _key(c) == exclude_key]
        for c in preferred + others + excluded:
            _add(c)
    return ordered


def _pick_aux_model(
    pool: list[tuple[str, dict, str]],
    explicit: str | None,
    config: dict,
    prefer_caps: frozenset[str] = frozenset(),
    exclude_first: tuple[str, dict, str] | None = None,
) -> tuple[str, dict, str] | None:
    """Return the single best judge/synthesizer model (see _rank_aux_models)."""
    ranked = _rank_aux_models(pool, explicit, config, prefer_caps, exclude_first)
    return ranked[0] if ranked else None


def _proxy_fusion(
    endpoint: str,
    model_full: str,
    payload: dict,
    config: dict,
    inbound_adapter,
    is_streaming: bool,
) -> Response:
    """Run the fusion pipeline: panel fan-out, judge, synthesis.

    See the module docstring of llmproxy/fusion.py for the four-step pipeline and
    the graceful-degradation policy. ``on_success`` accounting is recorded per
    upstream touched (each panel member, the judge, and the synthesizer), so a
    fusion request is costed like the several real requests it issues.
    """
    fcfg = _fusion.get_fusion_config(config)
    if fcfg.get("enabled") is False:
        return _error("Fusion is disabled (set config['fusion']['enabled'] = true).", status=404)
    if endpoint != "chat/completions":
        return _error("Fusion models are only available on chat/completions.", status=400)

    free = _is_fusion_free_model(model_full)
    server_cfg = config.get("server", {})
    timeout = server_cfg.get("request_timeout", 120)
    candidate_timeout = min(timeout, _VIRTUAL_CANDIDATE_TIMEOUT)

    pool = _fusion_pool(model_full, config, fcfg, payload, free)
    if len(pool) < _fusion.MIN_PANEL:
        return _error(
            f"No '{model_full}' panel available (need at least {_fusion.MIN_PANEL} "
            f"eligible models). " + _virtual_model_hint(model_full),
            status=503,
        )

    panel_cands = _fusion.select_panel(pool, fcfg["panel_size"], fcfg["diversity"] == "provider")
    original_messages = payload.get("messages", [])
    _base = {k: v for k, v in payload.items() if k not in ("model", "stream", "stream_options")}
    stripped = _strip_tool_keys(_base)
    # The synthesizer answers the user, so it must see the forced-output keys the
    # panel and judge deliberately did not. Reusing `stripped` here would drop a
    # required tool call or a json_schema request on the final answer.
    synth_base = dict(_base)

    logger.info("  [fusion] %s panel of %d (free=%s)", model_full, len(panel_cands), free)

    # 1 + 2. Fan the prompt out to the panel in parallel (non-streaming).
    # The fan-out runs on ThreadPoolExecutor worker threads, which do not have a
    # Flask request context. Rather than copy the request context into each worker
    # — which is unsafe to reuse across the many ex.map rounds the backfill/retry
    # loops issue (the shared RequestContext's contextvars token stack corrupts,
    # raising "Token was created in a different Context") — capture the forwarded
    # client headers once here on the request thread and hand them to each call,
    # so the workers never touch ``request``.
    forwarded_headers = _forwarded_client_headers()

    def _call_panel(cand: tuple[str, dict, str]):
        pn, pc, uid = cand
        try:
            resp, acct = _call_with_account_failover(
                endpoint, pn, pc, {**stripped, "model": uid}, candidate_timeout,
                forwarded_headers=forwarded_headers, config=config,
            )
            return cand, resp, acct
        except Exception as e:  # noqa: BLE001
            print(f"[server:_proxy_fusion:panel] {pn}/{uid}: {e}")
            traceback.print_exc()
            return cand, None, None

    # One panel fan-out, with reserve backfill so a few transient upstream
    # failures (rate limits, blips) on the chosen members don't collapse the whole
    # panel — mirroring the resilient cycling of the plain /free route. ``reserve``
    # is the ordered pool minus the chosen members; each failed slot is retried
    # with the next reserve candidate until the pool is exhausted.
    def _run_panel(cands, candidate_pool):
        chosen_keys = {f"{c[0]}/{c[2]}" for c in cands}
        reserve = [c for c in candidate_pool if f"{c[0]}/{c[2]}" not in chosen_keys]
        entries: list[dict] = []
        used: list[str] = []
        failed: list[dict] = []
        success: list[tuple[tuple[str, dict, str], bytes]] = []
        pending = list(cands)
        while pending:
            with ThreadPoolExecutor(max_workers=min(len(pending), 8)) as ex:
                results = list(ex.map(_call_panel, pending))
            failures = 0
            for cand, resp, acct in results:
                pn, _pc, uid = cand
                key = f"{pn}/{uid}"
                if resp is not None and resp.status_code < 400:
                    body = resp.get_data()
                    text = _fusion.extract_message_text(body)
                    if text.strip():
                        _charge_response_once(pn, uid, resp, config, account_id=acct,
                                              request_payload={**stripped, "model": uid})
                        entries.append({"label": key, "content": text})
                        used.append(key)
                        success.append((cand, body))
                        continue
                    # Empty, but still a completed (billed) call: charge it
                    # before a backfill candidate is budget-checked.
                    _charge_discarded_response(pn, uid, resp, config, account_id=acct,
                                               request_payload={**stripped, "model": uid})
                    failed.append({"model": key, "reason": "empty response"})
                else:
                    status = resp.status_code if resp is not None else "exception"
                    failed.append({"model": key, "reason": f"status {status}"})
                failures += 1
            # Pull one replacement per failed slot from the reserve (if any remain).
            pending = [reserve.pop(0) for _ in range(min(failures, len(reserve)))]
        return entries, used, failed, success

    # When the panel is auto-selected (no explicit fusion.panel), a whole fan-out
    # that fails is retried a few times against a freshly re-derived pool: the free
    # and bare pools re-randomize their ordering each call, so select_panel lands
    # on a different mix of models (and re-attempts transiently-failed ones) before
    # the request gives up. An explicitly configured panel is honored as-is.
    explicit_panel = (not free) and bool(fcfg.get("panel"))
    attempts = 1 if explicit_panel else _fusion.PANEL_SELECTION_ATTEMPTS
    panel_entries: list[dict] = []
    panel_used: list[str] = []
    failed_models: list[dict] = []
    panel_success: list[tuple[tuple[str, dict, str], bytes]] = []
    for attempt in range(attempts):
        if attempt > 0:
            pool = _fusion_pool(model_full, config, fcfg, payload, free)
            panel_cands = _fusion.select_panel(
                pool, fcfg["panel_size"], fcfg["diversity"] == "provider"
            )
            logger.info(
                "  [fusion] %s panel retry %d/%d (fresh selection of %d)",
                model_full, attempt + 1, attempts, len(panel_cands),
            )
        panel_entries, panel_used, failed_models, panel_success = _run_panel(panel_cands, pool)
        if panel_success:
            break

    if not panel_success:
        reasons = "; ".join(f"{f['model']} ({f['reason']})" for f in failed_models)
        detail = f" Panel failures: {reasons}." if reasons else ""
        return _error(
            f"All fusion panel models failed for '{model_full}'.{detail}",
            status=503,
        )

    # 3. Judge compares the panel responses and emits structured analysis. Try
    # judge candidates in ranked order, each with per-account failover, so a
    # rate-limited judge rotates to the next model instead of dropping analysis.
    judge_ranked = _rank_aux_models(pool, fcfg.get("judge_model"), config,
                                    prefer_caps=frozenset({"reasoning"}))
    judge_tuple = judge_ranked[0] if judge_ranked else None  # for synth exclusion
    analysis: dict | None = None
    judge_id: str | None = None
    jmsgs = _fusion.build_judge_messages(original_messages, panel_entries)
    for cand in judge_ranked:
        jpn, jpc, juid = cand
        try:
            jresp, jacct = _call_with_account_failover(
                endpoint, jpn, jpc, {"model": juid, "messages": jmsgs}, candidate_timeout,
                forwarded_headers=forwarded_headers, config=config,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[server:_proxy_fusion:judge] {jpn}/{juid}: {e}")
            traceback.print_exc()
            continue
        if jresp is not None and jresp.status_code < 400 and _response_unusable(jresp.get_data()):
            _charge_discarded_response(jpn, juid, jresp, config, account_id=jacct,
                                       request_payload={"model": juid, "messages": jmsgs})
        if jresp is not None and jresp.status_code < 400 and not _response_unusable(jresp.get_data()):
            _charge_response_once(jpn, juid, jresp, config, account_id=jacct,
                                  request_payload={"model": juid, "messages": jmsgs})
            analysis = _fusion.parse_analysis(_fusion.extract_message_text(jresp.get_data()))
            judge_id = f"{jpn}/{juid}"
            judge_tuple = cand
            break
        status = jresp.status_code if jresp is not None else "error"
        logger.warning("  [fusion] judge %s/%s -> %s, trying next", jpn, juid, status)

    # 4. Synthesizer writes the final answer grounded in the analysis. Rank synth
    # candidates (excluding the judge where possible); a panel member is the
    # last-resort synth model so there is always at least one.
    synth_ranked = _rank_aux_models(
        pool, fcfg.get("synthesizer_model"), config,
        prefer_caps=frozenset({"reasoning"}), exclude_first=judge_tuple,
    ) or [panel_success[0][0]]
    smsgs = _fusion.build_synthesizer_messages(original_messages, panel_entries, analysis)

    # A synthesizer over its monthly budget is never tried (the non-streaming
    # loop below is also gated per call in _call_with_account_failover).
    synth_ranked = [c for c in synth_ranked if not _over_budget(c[0], c[1], c[2], config)]
    synth_blocked = not synth_ranked
    if synth_blocked:
        synth_ranked = [panel_success[0][0]]

    # Provenance names the synth model actually used; default to the first ranked
    # (updated below when a later candidate wins after rotation).
    spn, spc, suid = synth_ranked[0]
    synth_id = f"{spn}/{suid}"

    def _report(fell_back: bool, with_analysis: bool) -> dict:
        return _fusion.build_report(
            panel_used=panel_used, judge_model=judge_id, synthesizer_model=synth_id,
            failed_models=failed_models, analysis=analysis if with_analysis else None,
            fell_back=fell_back, free=free,
        )

    if synth_blocked:
        # Every synthesizer is over its monthly budget: answer with the first
        # panel response (already paid for) instead of making another paid
        # call, as JSON or, for a streaming client, as SSE.
        logger.warning("  [fusion] every synthesizer is over budget; returning the panel answer")
        synth_id = None
        fallback_pn, _fallback_cfg, fallback_um = panel_success[0][0]
        _note_selected_model(fallback_pn, fallback_um)
        body = _fusion.inject_report(panel_success[0][1], _report(True, with_analysis=True))
        header_report = json.dumps(_report(True, with_analysis=False), ensure_ascii=True)
        if is_streaming:
            resp = Response(_completion_as_sse(body, inbound_adapter),
                            status=200, content_type="text/event-stream")
        else:
            out = body if inbound_adapter.is_identity else inbound_adapter.render_response(body)
            resp = Response(out, status=200, content_type="application/json")
        with contextlib.suppress(Exception):
            resp.headers["X-LLMProxy-Fusion"] = header_report
        return resp

    # Streaming: stream only the synthesis stage; provenance rides the header.
    # Can't rotate mid-stream, so bind the freshest account of the first synth
    # model and degrade to a panel answer if it fails to start.
    if is_streaming:
        stream_cfg, _sacct = _bind_freshest_account(spn, spc, suid)
        header_report = json.dumps(_report(False, with_analysis=False), ensure_ascii=True)
        stream_timeout = server_cfg.get("stream_timeout", 300)
        resp = _proxy_streaming(
            endpoint, spn, stream_cfg,
            {**synth_base, "model": suid, "messages": smsgs, "stream": True},
            stream_timeout, config=config, inbound=inbound_adapter,
        )
        if getattr(resp, "status_code", 200) < 400:
            # Fusion has no single "selected" candidate, but the synthesizer is
            # the model whose words reach the client, so that is what the
            # provenance header names. The panel and judge stay in the fusion
            # report, which is where the full picture belongs.
            _note_selected_model(spn, suid)
            with contextlib.suppress(Exception):
                resp.headers["X-LLMProxy-Fusion"] = header_report
            return resp
        # Synth failed to start: degrade to the first panel answer (non-streamed).
        logger.warning("  [fusion] synth %s failed to stream; falling back to panel answer", synth_id)
        body = panel_success[0][1]
        fallback_pn, _fallback_cfg, fallback_um = panel_success[0][0]
        _note_selected_model(fallback_pn, fallback_um)
        out = _fusion.inject_report(body, _report(True, with_analysis=True))
        if not inbound_adapter.is_identity:
            out = inbound_adapter.render_response(out)
        resp = Response(out, status=200, content_type="application/json")
        with contextlib.suppress(Exception):
            resp.headers["X-LLMProxy-Fusion"] = header_report
        return resp

    # Non-streaming synthesis: rotate across synth candidates (each with
    # per-account failover) until one returns a usable answer.
    sresp = None
    sacct = None
    for cand in synth_ranked:
        cpn, cpc, cuid = cand
        try:
            r, a = _call_with_account_failover(
                endpoint, cpn, cpc, {**synth_base, "model": cuid, "messages": smsgs}, timeout,
                forwarded_headers=forwarded_headers, config=config,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[server:_proxy_fusion:synth] {cpn}/{cuid}: {e}")
            traceback.print_exc()
            continue
        if r is not None and r.status_code < 400 and not _response_unusable(r.get_data()):
            sresp, sacct = r, a
            spn, spc, suid = cand
            synth_id = f"{spn}/{suid}"
            break
        if r is not None and r.status_code < 400:
            _charge_discarded_response(cpn, cuid, r, config, account_id=a,
                                       request_payload={**stripped, "model": cuid, "messages": smsgs})
        status = r.status_code if r is not None else "error"
        logger.warning("  [fusion] synth %s/%s -> %s, trying next", cpn, cuid, status)

    if sresp is None:
        # Graceful fallback: return the first successful panel response, flagged.
        logger.warning("  [fusion] all synth candidates failed; falling back to panel answer")
        fallback_pn, _fallback_cfg, fallback_um = panel_success[0][0]
        _note_selected_model(fallback_pn, fallback_um)
        out = _fusion.inject_report(panel_success[0][1], _report(True, with_analysis=True))
        fell_back = True
        synth_id = None
    else:
        _charge_response_once(spn, suid, sresp, config, account_id=sacct,
                              request_payload={**synth_base, "model": suid, "messages": smsgs})
        _note_selected_model(spn, suid)
        out = _fusion.inject_report(sresp.get_data(), _report(False, with_analysis=True))
        fell_back = False

    # The header must state what the body report states: a fallback that is
    # reported as fell_back=true in the body cannot claim false here.
    header_report = json.dumps(_report(fell_back, with_analysis=False), ensure_ascii=True)
    if not inbound_adapter.is_identity:
        out = inbound_adapter.render_response(out)
    resp = Response(out, status=200, content_type="application/json")
    with contextlib.suppress(Exception):
        resp.headers["X-LLMProxy-Fusion"] = header_report
    return resp


def _proxy_endpoint(
    endpoint: str,
    inbound: str = "openai",
    *,
    model_override: str | None = None,
    stream_override: bool | None = None,
) -> Response:
    """
    Generic handler that routes a POST request to the correct upstream provider.

    The ``inbound`` dialect (``openai`` for ``/v1/chat/completions``,
    ``anthropic`` for ``/v1/messages``) is normalized to the canonical OpenAI
    schema up front, so all routing, virtual-model, capability, caching, and
    usage logic below operate on one representation. The canonical response (and
    stream) is rendered back into the client's dialect at the boundary.

    Reads the 'model' field from the JSON body, resolves the provider, and
    delegates to the streaming or non-streaming proxy helper.  For non-streaming
    requests, successful responses are stored in a short-lived cache so that
    harnesses which replay the same request in quick succession avoid redundant
    upstream round-trips.

    The special model names "free" and "local" cycle through all matching
    cached models until one returns a successful response.
    """
    raw_body = request.get_json(force=True, silent=True)
    if raw_body is None:
        return _error("Request body must be valid JSON.", status=400)
    if not isinstance(raw_body, dict):
        return _error("Request body must be a JSON object.", status=400)

    inbound_adapter = get_inbound(inbound)
    try:
        payload = inbound_adapter.to_canonical_request(raw_body)
    except UnknownPreviousResponse as e:
        # A Responses client referenced a conversation this process does not
        # hold (never stored, expired, evicted, a different worker, or a restart
        # since). Answering anyway would silently drop the whole prior
        # transcript and return a confident, wrong reply, so say so instead and
        # let the client resend its history. omp falls back to its full context
        # on exactly this shape: 400, invalid_request_error, and the id named.
        return _error(
            f"Unknown previous_response_id '{e}'. llmproxy keeps no conversation "
            "by default (server.store_responses is off); kept ones expire after "
            "2 h unused and are evicted oldest-first past the caps. Resend the "
            "conversation in 'input', or turn storing on for this client.",
            status=400, code="invalid_request_error",
        )
    responses_store: bool | None = None
    if inbound == "responses":
        # The adapter recorded what the request asked for; the server policy
        # decides what really happens. Recompute now, before routing renders
        # and remembers anything.
        from .dialects.responses import apply_store_policy

        server_cfg = load_config().get("server", {})
        responses_store = apply_store_policy(
            server_cfg if isinstance(server_cfg, dict) else {},
            raw_body.get("store"),
            request.headers.get("User-Agent"),
        )

    # Dialects that carry the model id / stream flag outside the JSON body
    # (e.g. Gemini puts them in the URL path) override them here.
    if model_override is not None:
        payload["model"] = model_override
    if stream_override is not None:
        payload["stream"] = stream_override

    model_full = payload.get("model")
    if model_full is None or model_full == "":
        return _error("Request body must include a 'model' field.", status=400)
    if not isinstance(model_full, str):
        return _error("The 'model' field must be a string.", status=400)

    config = load_config()
    # Accept a slash-form id (provider/model) and normalize it back to the
    # canonical provider__model form before any virtual/route resolution runs.
    model_full = _canonicalize_model_id(model_full, config)
    payload["model"] = model_full
    server_cfg = config.get("server", {})
    is_streaming: bool = payload.get("stream", False)

    # A decision model named directly cannot hold a conversation. On a provider
    # speaking the typesafe protocol it can still answer a chat request whose
    # response_format schema is made of decisions (dialects/typesafe.py); check
    # that here so a request it cannot express fails with the reason rather
    # than as a 502. Anywhere else (a gateway relaying Jev, or TypeSafe without
    # the protocol) there is no chat endpoint to reach, so say where to go.
    if not _is_virtual_model(model_full) and _is_decision_model(
            model_full.rsplit("__", 1)[-1]):
        _dpn, decision_cfg, _dum, _derr = _resolve_provider(model_full)
        bridged = bool(decision_cfg) and (
            str(decision_cfg.get("protocol") or "").lower() == "typesafe")
        if not bridged:
            return _error(
                f"'{model_full}' is a decision model: it answers typed questions "
                "and does not generate text. Send the native TypeSafe body "
                "({model, state, questions}) to POST /v1/systemone, or set "
                "\"protocol\": \"typesafe\" on the typesafe provider to answer "
                "structured chat requests.",
                status=400, code="invalid_request_error",
            )
        try:
            typesafe_dialect.to_systemone_request(payload)
        except ValueError as e:
            return _error(
                f"'{model_full}' cannot answer this request: {e}. For full control "
                "over the questions, POST the native TypeSafe body to /v1/systemone.",
                status=400, code="invalid_request_error",
            )

    # Ask the upstream to emit a final usage chunk so streamed responses can be
    # accounted (token/cost). Standard OpenAI option; opt out per-server via
    # server.stream_include_usage=false if an upstream rejects it.
    if is_streaming and endpoint == "chat/completions" and server_cfg.get("stream_include_usage", True):
        if "stream_options" not in payload:
            payload = {**payload, "stream_options": {"include_usage": True}}

    # Check the short-lived response cache for non-streaming requests.
    # Virtual cycling models bypass the cache so their load-spreading and
    # failover logic runs on every request rather than pinning to one upstream.
    cache_key: str | None = None
    if not is_streaming and not _is_virtual_model(model_full):
        cache_ttl: int = server_cfg.get("response_cache_ttl", _DEFAULT_RESPONSE_CACHE_TTL)
        if cache_ttl > 0:
            cache_key = _response_cache_key(
                endpoint, payload, request.headers.get("Authorization", ""),
                extra=f"store={responses_store}" if responses_store is not None else "",
            )
            cached = _response_cache_get(cache_key, cache_ttl)
            if cached:
                content, status, ct, cached_model = cached
                logger.info("  [cache] HIT  key=%s…", cache_key[:12])
                if cached_model:
                    provider_part, _, model_part = cached_model.partition("/")
                    _note_selected_model(provider_part, model_part)
                return Response(content, status=status, content_type=ct)

    if _is_virtual_model(model_full):
        # Fusion is virtual but fans out + judges + synthesizes rather than
        # cycling to one upstream, so it dispatches on its own path first.
        if _is_fusion_model(model_full):
            return _proxy_fusion(
                endpoint, model_full, payload, config, inbound_adapter, is_streaming
            )
        candidates = _get_virtual_candidates(model_full)
        # The rest of this endpoint's cost tier, tried after its own pool so a
        # narrowed virtual whose slice is empty or failing still reaches every
        # other free (or local) model before giving up. Minus the primary pool,
        # so no model is walked twice.
        fallback_free, fallback_local = _virtual_fallback_candidates(model_full)
        _seen = {(pn, um) for pn, _pc, um in candidates}
        fallback_free = [c for c in fallback_free if (c[0], c[2]) not in _seen]
        _seen |= {(pn, um) for pn, _pc, um in fallback_free}
        fallback_local = [c for c in fallback_local if (c[0], c[2]) not in _seen]
        if not candidates and not fallback_free and not fallback_local:
            return _error(
                f"No '{model_full}' models are currently available. "
                + _virtual_model_hint(model_full),
                status=503,
            )
        # Whether this is a single-tier free/local virtual whose pool we triage
        # by request fit. Distinct from loadbalanced (which crosses tiers); these
        # only ever serve their own tier — the fit pass reorders, never adds or
        # crosses tiers, so a */free virtual stays in the free list and a */local
        # virtual stays in the local list.
        is_free_virtual = _is_free_virtual_model(model_full)
        is_local_virtual = _is_local_virtual_model(model_full)
        is_flagship_virtual = _is_flagship_virtual_model(model_full)
        # True once the pool has actually been ranked by benchmark score, which
        # is what licenses suppressing the soft ordering passes below. It stays
        # False when the membership cache carries no scores yet, so a fresh or
        # pre-upgrade deployment keeps its previous behaviour untouched.
        flagship_ranked = False
        # Every pass that reorders the pool records itself here, so the pick can
        # be explained afterwards instead of reconstructed from log archaeology.
        decisions: list[str] = []
        if _is_loadbalanced_model(model_full):
            # Cost waterfall (free → local → paid), optimized per-prompt within
            # each tier. Owns its full ordering, so the capability/reasoning
            # passes below are stable no-ops over it.
            ordered = _loadbalanced_ordered_candidates(candidates, payload, config)
            decisions.append(ROUTE_SOURCE_LOADBALANCED)
        elif is_flagship_virtual and candidates:
            # Tested BEFORE is_free_virtual: llmproxy__flagship/free belongs to
            # both sets, and the benchmark ranking is the stronger signal — it
            # is the only one measured per model rather than inferred from quota
            # or a name. Checked after loadbalanced, which crosses tiers and owns
            # its own waterfall.
            flagship_scores = _get_flagship_scores()
            free_limits = _get_normalized_free_limits(config)
            ranked = sum(
                1 for pn, _pc, um in candidates
                if _flagship_candidate_score(pn, um, flagship_scores) is not None
            )
            flagship_ranked = ranked > 0
            if flagship_ranked:
                ordered = _flagship_ordered_candidates(
                    candidates, flagship_scores, free_limits)
                # A COUNT of how many pool members carry a benchmark score, over
                # the pool size -- not a position. "9/9" means the ranking is
                # fully available, which is the healthy state; it says nothing
                # about which candidate won. It was named flagship_rank, and
                # both a human reader and an agent independently read that as
                # "ninth of nine" and concluded the ordering was inverted. The
                # position that WAS chosen is reported per attempt, by the
                # "trying <n>/<total>" line below and by failover#<n>.
                decisions.append(
                    f"{ROUTE_SOURCE_FLAGSHIP_RANK}={ranked}/{len(candidates)}")
            else:
                # No scores cached — fall back to what this pool did before, and
                # report that honestly rather than claiming a ranking we lack.
                _warn_flagship_unranked(model_full)
                if is_free_virtual:
                    ordered = _capacity_ordered_candidates(candidates, free_limits)
                    decisions.append(ROUTE_SOURCE_CAPACITY)
                else:
                    ordered = _cycling_candidates(candidates)
                    decisions.append(ROUTE_SOURCE_CYCLING)
        elif is_free_virtual:
            free_limits = _get_normalized_free_limits(config)
            ordered = _capacity_ordered_candidates(candidates, free_limits)
            decisions.append(ROUTE_SOURCE_CAPACITY)
        else:
            ordered = _cycling_candidates(candidates)
            decisions.append(ROUTE_SOURCE_CYCLING)

        # Computed once, inside the request context, because a session header
        # can be part of the key and on_success may run without one.
        request_affinity_key = _affinity_key(payload)
        # Record token/cost (and request count) for every cycled candidate,
        # scoped to the account that actually served it so per-account free-tier
        # quota is metered independently.
        def on_success(pn: str, um: str, body=None, account_id=None) -> None:
            # body is None on the streaming path (called at commit, before any
            # usage exists); the stream's own teardown closes its accounting.
            _record_usage(
                pn, um,
                usage=extract_usage(body) if body is not None else None,
                config=config,
                account_id=account_id,
                final=body is not None,
                response_body=body,
            )
            # Pin this conversation to whatever actually served it, so the next
            # turn keeps the same model (and therefore the same prompt cache and
            # the same tool-calling conventions) until it stops working.
            if is_free_virtual and _free_tier_cache_affinity_enabled(config):
                _record_affinity_success(request_affinity_key, pn, um)
        # Proactively prefer candidates that support the capabilities this
        # request needs (tools/vision/reasoning/json).  Stable, never drops
        # candidates, and a no-op when nothing is needed or no metadata exists.
        needed = _needed_capabilities(payload)
        # Request-fit triage for ALL */free and */local virtuals — strictly
        # within the tier. Bias the order by how well each candidate's reasoning
        # tier AND size fit the request (light/regular/deep), layered on top of
        # the capacity/random base order and below the hard capability ordering
        # (which still wins for forced tools/vision/JSON). Within a constrained
        # sub-virtual like deep/free the tier term is constant, so the size term
        # picks the right-sized model from what's available. Never crosses tiers.
        #
        # Skipped on a ranked flagship pool. Inside flagship the tier term is
        # constant too, which leaves _param_count — billions guessed from the
        # model id — as the effective key, and that is precisely the crude proxy
        # the benchmark score replaces. Letting it run would invert the ranking
        # whenever a large model scores below a smaller one.
        if (is_free_virtual or is_local_virtual) and not flagship_ranked:
            ordered = _order_by_request_fit(ordered, payload, _get_model_reasoning(config))
            tier, tier_source = _target_reasoning_tier_explained(payload)
            decisions.append(f"{ROUTE_SOURCE_REQUEST_FIT}={tier}({tier_source})")
            # Log the scorer's inputs, not just its verdict — a tier that looks
            # wrong is only debuggable if the evidence behind it is visible.
            logger.info(
                "  [%s] request-fit first-pick tier=%s via=%s", model_full, tier, tier_source
            )
            if tier_source.startswith(TIER_SOURCE_TOOL_SIGNALS):
                sig = extract_tool_signals(payload)
                logger.info(
                    "  [%s] tool signals: severity=%.2f depth=%d compacted=%s "
                    "recent(edit=%d write=%d read=%d plan=%d) tests_passed=%s score=%.3f",
                    model_full, sig.severity, sig.turn_depth, sig.compacted,
                    sig.recent_edit_count, sig.recent_write_count,
                    sig.recent_read_count, sig.recent_plan_count,
                    sig.tests_passed, score_signals(sig)[0],
                )
        # Candidates the gate removes are kept aside and walked last, after the
        # fallback tail: known-incapable is a prediction, and a prediction must
        # never stop a pool from being fully tried before the request fails.
        gate_dropped: list[tuple[str, dict, str]] = []
        if needed:
            _pre_gate = ordered
            ordered, _cap_dropped = _apply_capability_gate(
                ordered, needed, _model_capabilities(config), model_full,
            )
            decisions.append(f"{ROUTE_SOURCE_CAPABILITY}={'+'.join(sorted(needed))}")
            if _cap_dropped:
                decisions.append(f"{ROUTE_SOURCE_CAPABILITY}_dropped={_cap_dropped}")
                _kept = {(pn, um) for pn, _pc, um in ordered}
                gate_dropped = [c for c in _pre_gate if (c[0], c[2]) not in _kept]
        # favorite_free_models is a soft preference over an otherwise unranked
        # free pool. Flagship is ranked on measured capability, which is the
        # stronger claim, so a favorite does not reorder it.
        if is_free_virtual and not flagship_ranked:
            before = ordered[0] if ordered else None
            ordered = _apply_favorite_free_ordering(ordered, config)
            if ordered and ordered[0] is not before:
                decisions.append(ROUTE_SOURCE_FAVORITE)
        # Model-level stickiness for free pools, opt-in. Runs after favorites so
        # an explicitly ranked favorite still wins; among the rest, a
        # conversation keeps landing on the model that last worked for it.
        #
        # This applies to a ranked flagship pool too, which rendezvous hashing
        # could not: the pin is SET by whatever the ordering chose and only
        # moves the pinned target forward, so the first turn of a conversation
        # still gets the best-ranked candidate and best-first is never
        # contradicted. See _order_by_sticky_affinity.
        if is_free_virtual and _free_tier_cache_affinity_enabled(config):
            akey = request_affinity_key
            _note_affinity_pin(akey)
            if akey and len(ordered) > 1:
                pinned = ordered[0] if ordered else None
                ordered = _order_by_sticky_affinity(ordered, akey)
                if ordered and ordered[0] is not pinned:
                    decisions.append(f"{ROUTE_SOURCE_AFFINITY}=free")
        # Context fit runs last of the model-level passes. It is an identity
        # when nothing is known to overflow, so in the common case it costs the
        # earlier passes nothing; in the uncommon case it correctly outranks
        # them, because a pinned favorite or a tools-capable model that cannot
        # hold the conversation is not a usable pick at all. Capability metadata
        # only predicts a soft failure; a known-undersized window predicts a hard
        # one.
        #
        # Candidates whose trusted window cannot hold even the unbuffered
        # request are dropped here (and from the fallback tails below); ones
        # that only miss the buffered estimate, or whose window is borrowed,
        # are demoted, and unknown windows sit between the two. If the raw
        # prompt exceeds every window, the client gets one
        # context_length_exceeded 400 instead of a walk through the pool.
        context_fit = _context_aware_routing_enabled(config)
        ctx_dropped: list[tuple[str, dict, str]] = []
        ctx_demoted = 0
        ctx_stats: dict = {}
        ctx_big = False
        if context_fit:
            _ctx_map = _get_model_context(config)
            _ctx_discovered = _get_model_context_snapshot()
            # Decided once across every band, so "unknown windows go behind
            # the known fits" holds in the primary pool and both tails alike
            # whichever band holds the model that overflowed.
            ctx_big = _context_overflows_any(
                [ordered, fallback_free, fallback_local, gate_dropped],
                payload, _ctx_map, _ctx_discovered, config)
            ordered, ctx_dropped, ctx_demoted = _apply_context_fit(
                ordered, payload, _ctx_map, _ctx_discovered, config,
                prefer_known=ctx_big, stats=ctx_stats,
            )
        # Route around anything that has already refused a request this large.
        # Runs after every other model-level pass and before accounts are
        # expanded: a body limit is a hard fact about the endpoint, so it should
        # outrank a preference, but it says nothing about which credential to
        # use. A no-op until some candidate has actually returned a 413.
        ordered, _demoted = _demote_oversize_candidates(ordered, payload)
        if _demoted:
            decisions.append(f"{ROUTE_SOURCE_OVERSIZE}={_demoted}")
            logger.info(
                "  [%s] %d candidate(s) demoted: they have refused a request this large",
                model_full, _demoted,
            )
        # Expand accounts LAST: each model's credentials become adjacent
        # candidates in its ranked slot, so cycling rotates accounts-first then
        # models. A no-op for single-credential providers.
        affinity_applied = bool(_affinity_key(payload)) and _cache_affinity_applies(
            ordered, config, _is_loadbalanced_model(model_full)
        )
        ordered = _expand_accounts(ordered, payload)
        if affinity_applied:
            decisions.append(ROUTE_SOURCE_AFFINITY)
        primary_count = len(ordered)
        if fallback_free or fallback_local:
            tail, tail_dropped = _order_fallback_pool(
                fallback_free, fallback_local, payload, config, needed, model_full,
            )
            gate_dropped.extend(tail_dropped)
            if context_fit:
                tail, _tail_ctx, _tail_dem = _apply_context_fit(
                    tail, payload, _ctx_map, _ctx_discovered, config,
                    prefer_known=ctx_big, stats=ctx_stats)
                ctx_dropped.extend(_tail_ctx)
                ctx_demoted += _tail_dem
            ordered = ordered + _expand_accounts(tail, payload)
        if context_fit and gate_dropped:
            gate_dropped, _gate_ctx, _gate_dem = _apply_context_fit(
                gate_dropped, payload, _ctx_map, _ctx_discovered, config,
                prefer_known=ctx_big, stats=ctx_stats)
            ctx_dropped.extend(_gate_ctx)
            ctx_demoted += _gate_dem
        ordered = ordered + _expand_accounts(gate_dropped, payload)
        # A candidate that holds the raw prompt but not the output reserve was
        # kept (last, inside its own band and cost tier) by _apply_context_fit,
        # so an empty pool here means the raw prompt exceeds every window.
        ctx_last_resort = ctx_stats.get("tight", 0)
        if not ordered and ctx_dropped:
            needed_tokens = _hard_context_tokens(payload, config)
            windows = [
                w for w in (
                    _model_context_window(pn, um, _ctx_map, _ctx_discovered)
                    for pn, _pc, um in ctx_dropped
                ) if w is not None
            ]
            logger.info(
                "  [%s] no candidate can hold ~%d tokens (%d dropped by context fit)",
                model_full, needed_tokens, len(ctx_dropped),
            )
            return _context_length_exceeded(
                model_full, needed_tokens, max(windows) if windows else None)
        if ctx_dropped or ctx_demoted or ctx_last_resort:
            # Counted across the primary pool and both tails, after all of
            # them were filtered, so the header reports every drop.
            _fit = (
                f"{ROUTE_SOURCE_CONTEXT_FIT}=~{_required_context_tokens(payload, config)}tok"
                f",context_dropped={len(ctx_dropped)}"
            )
            if ctx_demoted:
                _fit += f",context_demoted={ctx_demoted}"
            if ctx_last_resort:
                _fit += f",context_last_resort={ctx_last_resort}"
            decisions.append(_fit)
        if len(ordered) > primary_count:
            decisions.append(f"fallback={len(ordered) - primary_count}")
            logger.info(
                "  [%s] %d primary + %d fallback candidate(s)",
                model_full, primary_count, len(ordered) - primary_count,
            )
        route_reason = ",".join(decisions)
        logger.info("  [%s] cycling through %d candidate(s) [%s]", model_full, len(ordered), route_reason)
        if is_streaming:
            timeout = server_cfg.get("stream_timeout", 300)
            return _proxy_cycling_streaming(
                endpoint, model_full, ordered, payload, timeout,
                on_success=on_success, config=config, inbound=inbound_adapter,
                route_reason=route_reason, virtual_model=model_full,
            )
        timeout = server_cfg.get("request_timeout", 120)
        resp = _proxy_cycling_non_streaming(
            endpoint, model_full, ordered, payload, timeout,
            on_success=on_success, route_reason=route_reason,
            virtual_model=model_full, config=config,
        )
    else:
        provider_name, provider_cfg, upstream_model, err = _resolve_provider(model_full)
        if err is not None:
            return err

        budget_err = _enforce_provider_budget(provider_name, provider_cfg, upstream_model, config)
        if budget_err is not None:
            return budget_err

        logger.info("  provider=%s  model=%s", provider_name, upstream_model)
        # A pinned request names its own model, but reporting it anyway means a
        # client never has to branch on whether it asked for a virtual or a real
        # id to find out what answered.
        _note_selected_model(provider_name, upstream_model)
        upstream_payload = {**payload, "model": upstream_model}

        if is_streaming:
            timeout = server_cfg.get("stream_timeout", 300)
            return _proxy_streaming(endpoint, provider_name, provider_cfg, upstream_payload,
                                    timeout, config=config, inbound=inbound_adapter)
        timeout = server_cfg.get("request_timeout", 120)
        resp = _proxy_request(endpoint, provider_name, provider_cfg, upstream_payload, timeout)
        # A pinned model has no failover, but its tool-call markup is still
        # repaired and invalid calls still count toward its tool health.
        _pinned_tc = _toolcall_policy(payload, endpoint, config)
        if _pinned_tc is not None and 200 <= resp.status_code < 300:
            _fixed, _notes, _problems = _repair_completion_body(resp.get_data(), _pinned_tc)
            if _notes:
                resp.set_data(_fixed)
            _note_toolcall_result(provider_name, upstream_model, _problems, config)
        # Account pinned (non-virtual) non-streaming requests too. Usage is read
        # from the canonical (OpenAI-shaped) body before any inbound rendering.
        if 200 <= resp.status_code < 300:
            _record_usage(provider_name, upstream_model,
                          usage=extract_usage(resp.get_data()), config=config,
                          response_body=resp.get_data())

    # Render the canonical response into the client's dialect (no-op for openai).
    if not inbound_adapter.is_identity and 200 <= resp.status_code < 300:
        # Rebuilding the Response drops every header stamped upstream of here,
        # which is how /v1/messages and /v1/responses came to lose the route
        # provenance. Carry the X-LLMProxy-* set across explicitly; Content-Length
        # and Content-Type belong to the rendered body, so they are not copied.
        resp = _carry_route_headers(resp, Response(
            inbound_adapter.render_response(resp.get_data()),
            status=resp.status_code,
            content_type="application/json",
        ))

    # Store successful non-streaming responses in the short-lived cache (rendered
    # bytes, so a cache hit returns the correct dialect).
    if cache_key is not None and 200 <= resp.status_code < 300:
        _response_cache_put(
            cache_key, resp.get_data(), resp.status_code, resp.content_type, cache_ttl,
            selected_model=g.get("llmproxy_selected_model") if has_request_context() else None,
        )
    return resp


# ---------------------------------------------------------------------------
# Endpoint handlers
# ---------------------------------------------------------------------------

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions() -> Response:
    """Proxy OpenAI chat completions (supports streaming via SSE)."""
    return _proxy_endpoint("chat/completions")


@app.route("/v1/completions", methods=["POST"])
def completions() -> Response:
    """Proxy legacy text completions, with a chat/completions fallback.

    The request is first forwarded verbatim to the provider's own
    ``/completions`` endpoint. If the upstream doesn't implement the legacy
    endpoint (HTTP 404), the same prompt is transparently retried against
    ``/chat/completions`` — wrapped as a single user message — and the chat
    response is rendered back into the legacy ``text_completion`` shape. Clients
    thus keep the legacy surface even against providers that only speak chat.

    Two cases translate to chat up front rather than probing ``/completions``:

    * **Virtual models** (``llmproxy/free``, ``loadbalanced``, fusion, …) are an
      llmproxy abstraction with no real legacy endpoint to forward to.
    * **Streaming** requests — a streamed passthrough can't surface a pre-stream
      404 without buffering the whole response, so the fallback couldn't be
      applied once bytes are already flowing to the client.
    """
    body = request.get_json(force=True, silent=True)
    if isinstance(body, dict) and isinstance(body.get("model"), str):
        model = _canonicalize_model_id(body["model"], load_config())
        if body.get("stream") or _is_virtual_model(model):
            return _proxy_endpoint("chat/completions", inbound="openai-completions")

    resp = _proxy_endpoint("completions")
    if resp.status_code == 404:
        logger.info("  [legacy-completions] upstream has no /completions — falling back to chat/completions")
        return _proxy_endpoint("chat/completions", inbound="openai-completions")
    return resp


@app.route("/v1/messages", methods=["POST"])
def anthropic_messages() -> Response:
    """Anthropic Messages API surface (supports streaming via Anthropic SSE).

    The request is translated to canonical OpenAI form, routed exactly like
    /v1/chat/completions (virtual models, capacity routing, native upstreams all
    apply), and the response is rendered back into the Anthropic Messages shape.
    """
    return _proxy_endpoint("chat/completions", inbound="anthropic")


@app.route("/v1/responses", methods=["POST"])
def openai_responses() -> Response:
    """OpenAI Responses API surface (``POST /v1/responses``).

    Without this route a Responses request fell through to the generic
    ``/v1/<subpath>`` passthrough, which resolves a provider directly and has no
    cycling engine behind it — so a virtual model like ``llmproxy/free`` could
    not be used from a Responses-speaking client at all. Here the request is
    translated to canonical OpenAI chat form and routed exactly like
    ``/v1/chat/completions``, so virtual models, capacity and capability
    ordering, context fit and failover all apply, and the result is rendered back
    into the Responses shape.
    """
    return _proxy_endpoint("chat/completions", inbound="responses")


@app.route("/v1/responses/<response_id>", methods=["GET"])
def openai_response_get(response_id: str) -> Response:
    """Fetch a stored Response by id.

    llmproxy keeps conversation state only in the bounded in-process store that
    backs ``previous_response_id`` (see ``dialects/responses._ResponseStore``),
    and that store holds the transcript rather than the rendered Response object.
    So this reports whether the conversation is still known and says plainly that
    the body is not retained, instead of fabricating one.
    """
    from .dialects.responses import STORE
    if STORE.get(response_id) is None:
        return _error(f"No stored response with id '{response_id}'.",
                      status=404, code="not_found")
    return jsonify({
        "id": response_id,
        "object": "response",
        "status": "completed",
        "_note": (
            "llmproxy stores the conversation transcript for previous_response_id "
            "but does not retain rendered response bodies."
        ),
    })


@app.route("/v1/responses/<response_id>", methods=["DELETE"])
def openai_response_delete(response_id: str) -> Response:
    """Forget a stored conversation."""
    from .dialects.responses import STORE
    deleted = STORE.delete(response_id)
    return jsonify({"id": response_id, "object": "response.deleted", "deleted": deleted})


@app.route("/v1/messages/count_tokens", methods=["POST"])
def anthropic_count_tokens() -> Response:
    """Approximate token count for the Anthropic Messages API.

    llmproxy has no model-exact tokenizer, so this returns a heuristic estimate
    (~4 characters/token over the rendered text) — enough for SDK clients that
    call count_tokens before sending a request.
    """
    body = request.get_json(force=True, silent=True)
    if body is None:
        return _error("Request body must be valid JSON.", status=400)
    return jsonify({"input_tokens": _estimate_tokens("anthropic", body)})


def _estimate_tokens(dialect: str, body: dict) -> int:
    """Heuristic token estimate (~4 chars/token) over a request's text."""
    payload = get_inbound(dialect).to_canonical_request(body)
    chars = 0
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(p.get("text", "")) for p in content if isinstance(p, dict))
    return max(1, chars // 4)


@app.route("/v1beta/models/<path:model_action>", methods=["POST"])
def gemini_generate(model_action: str) -> Response:
    """Google Gemini generateContent API surface.

    Routes ``/v1beta/models/{model}:generateContent`` (and
    ``:streamGenerateContent`` / ``:countTokens``) so the Google GenAI SDK can
    point at llmproxy. The model id is taken from the URL path and the streaming
    flag from the method verb; both are injected into the canonical request.
    """
    model, _, verb = model_action.rpartition(":")
    if not model or not verb:
        return _error("Expected /v1beta/models/<model>:<method>.", status=404)
    if verb == "countTokens":
        body = request.get_json(force=True, silent=True) or {}
        return jsonify({"totalTokens": _estimate_tokens("gemini", body)})
    return _proxy_endpoint(
        "chat/completions", inbound="gemini",
        model_override=model, stream_override=verb.startswith("stream"),
    )


@app.route("/v1/embeddings", methods=["POST"])
def embeddings() -> Response:
    """Proxy embeddings requests (streaming not applicable)."""
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return _error("Request body must be valid JSON.", status=400)

    model_full: str = payload.get("model", "")
    if not model_full:
        return _error("Request body must include a 'model' field.", status=400)

    config = load_config()
    model_full = _canonicalize_model_id(model_full, config)
    provider_name, provider_cfg, upstream_model, err = _resolve_provider(model_full)
    if err is not None:
        return err

    budget_err = _enforce_provider_budget(provider_name, provider_cfg, upstream_model, config)
    if budget_err is not None:
        return budget_err

    timeout = config.get("server", {}).get("request_timeout", 120)
    upstream_payload = {**payload, "model": upstream_model}
    resp = _proxy_request("embeddings", provider_name, provider_cfg, upstream_payload, timeout)
    if 200 <= resp.status_code < 300:
        _record_usage(provider_name, upstream_model,
                      usage=extract_usage(resp.get_data()), config=config)
    return resp


def _systemone_usage(body: bytes) -> dict | None:
    """Read a TypeSafe ``usage`` block ({input_tokens, output_tokens}) as OpenAI usage."""
    try:
        usage = json.loads(body).get("usage")
    except (ValueError, TypeError, AttributeError):
        return None
    if not isinstance(usage, dict):
        return None
    return extract_usage({"usage": {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
    }})


@app.route("/v1/systemone", methods=["POST"])
def systemone() -> Response:
    """Proxy TypeSafe System One decision requests (Jev) in their native shape.

    The body is TypeSafe's own ``{model, state, questions}`` and is forwarded
    verbatim apart from the model id, so every question type TypeSafe adds
    works without a change here. There is no streaming and no failover: a
    decision model is named directly, never picked by a virtual model.
    """
    payload = request.get_json(force=True, silent=True)
    if not isinstance(payload, dict):
        return _error("Request body must be a JSON object.", status=400)
    if payload.get("stream"):
        return _error("POST /v1/systemone does not support streaming.", status=400)

    model_full: str = payload.get("model", "")
    if not model_full:
        return _error("Request body must include a 'model' field, e.g. "
                      "'typesafe/jev-latest'.", status=400)

    config = load_config()
    model_full = _canonicalize_model_id(model_full, config)
    provider_name, provider_cfg, upstream_model, err = _resolve_provider(model_full)
    if err is not None:
        return err
    if not _is_decision_model(upstream_model):
        return _error(
            f"'{model_full}' is not a decision model; POST /v1/systemone only "
            "serves TypeSafe Jev models (e.g. 'typesafe/jev-latest').",
            status=400, code="invalid_request_error",
        )

    budget_err = _enforce_provider_budget(provider_name, provider_cfg, upstream_model, config)
    if budget_err is not None:
        return budget_err

    timeout = config.get("server", {}).get("request_timeout", 120)
    upstream_payload = {**payload, "model": upstream_model}
    # Native body, so bypass the provider's protocol adapter: with
    # "protocol": "typesafe" set for the chat bridge, that adapter would try to
    # rebuild this body from chat messages.
    resp = _proxy_request("systemone", provider_name, provider_cfg, upstream_payload,
                          timeout, outbound=get_outbound("openai"))
    if 200 <= resp.status_code < 300:
        _record_usage(provider_name, upstream_model,
                      usage=_systemone_usage(resp.get_data()), config=config)
    return resp


# ---------------------------------------------------------------------------
# /v1/usage — token + cost accounting report
# ---------------------------------------------------------------------------

def _split_usage_key(key: str) -> tuple[str, str | None, str]:
    """Parse a usage/saturation key into (provider_name, account_id, model).

    Handles both the anonymous ``provider/model`` form (account_id ``None``) and
    the per-account ``provider#account/model`` form written when a provider has
    multiple credentials.
    """
    provider_part, _, upstream_model = key.partition("/")
    provider_name, sep, account_id = provider_part.partition("#")
    return provider_name, (account_id if sep else None), upstream_model


def _build_usage_report() -> dict:
    """Snapshot the in-memory usage registry into a JSON-serializable report.

    Each metered credential is one entry; a provider with several accounts yields
    one row per account (with an ``account`` field), so per-account free-tier
    consumption is visible. Single-credential providers omit ``account`` and read
    exactly as before. Account labels are surfaced, never the key material.
    """
    config = load_config()
    backend = get_backend()
    rows = backend.usage_rows()

    models: list[dict] = []
    by_provider: dict[str, dict] = {}
    totals = {
        "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
        "total_tokens": 0, "cost": 0.0,
        "cache_read_tokens": 0, "cache_creation_tokens": 0,
        "unpriced_requests": 0, "unpriced_tokens": 0,
    }
    for key, snap in rows:
        tok_min = snap["tokens_last_60s"]
        tok_day = snap["tokens_today"]
        success_rate = snap["success_rate"]
        avg_latency_ms = snap["avg_latency_ms"]
        health_samples = snap["health_samples"]
        provider_name, account_id, upstream_model = _split_usage_key(key)
        believed_free = bool(upstream_model) and _is_model_free(provider_name, upstream_model, config)
        unpriced_reqs = snap.get("unpriced_requests", 0) or 0
        unpriced_toks = snap.get("unpriced_tokens", 0) or 0
        entry = {
            "model": f"{provider_name}/{upstream_model}" if upstream_model else key,
            "requests": snap["requests"],
            "prompt_tokens": snap["prompt_tokens"],
            "completion_tokens": snap["completion_tokens"],
            "total_tokens": snap["total_tokens"],
            # Prompt-cache activity, as reported by the upstream. Both are
            # subsets of prompt_tokens: read = served from cache, creation =
            # written to it (Anthropic and OpenRouter report the write side).
            "cache_read_tokens": snap.get("cache_read_tokens", 0),
            "cache_creation_tokens": snap.get("cache_creation_tokens", 0),
            "tokens_last_60s": tok_min,
            "tokens_today": tok_day,
            "cost": snap["cost"],
            "cost_currency": "USD",
            "cost_sources": snap["cost_sources"],
            "unpriced_requests": unpriced_reqs,
            "unpriced_tokens": unpriced_toks,
            "cost_complete": unpriced_reqs == 0,
            "believed_free": believed_free,
            # Only a provider-reported cost is unexpected on a free model; an
            # estimate from the catalog rate is a list price, not a charge.
            "unexpected_cost": (believed_free and snap["cost"] > 0
                                and bool((snap["cost_sources"] or {}).get("provider"))),
            # Health over the recent attempt window (see usage.HEALTH_WINDOW).
            # "health_samples" is what makes the rate readable: a success_rate of
            # 1.0 over zero samples means untried, not proven good.
            "success_rate": round(success_rate, 4),
            "avg_latency_ms": round(avg_latency_ms, 1),
            "health_samples": health_samples,
            "health_score": round(_health_score(provider_name, upstream_model, account_id), 4),
        }
        if account_id is not None:
            entry["account"] = account_id  # label/id only — never the key
        models.append(entry)
        prov_row = by_provider.setdefault(provider_name, {
            "requests": 0, "total_tokens": 0, "cost": 0.0,
            "unpriced_requests": 0, "unpriced_tokens": 0, "cost_complete": True,
        })
        prov_row["requests"] += snap["requests"]
        prov_row["total_tokens"] += snap["total_tokens"]
        prov_row["cost"] += snap["cost"]
        prov_row["unpriced_requests"] += unpriced_reqs
        prov_row["unpriced_tokens"] += unpriced_toks
        if unpriced_reqs > 0:
            prov_row["cost_complete"] = False
        for field in ("requests", "prompt_tokens", "completion_tokens", "total_tokens", "cost"):
            totals[field] += snap[field]
        for field in ("cache_read_tokens", "cache_creation_tokens"):
            totals[field] += snap.get(field, 0) or 0
        totals["unpriced_requests"] += unpriced_reqs
        totals["unpriced_tokens"] += unpriced_toks
    totals["cost"] = round(totals["cost"], 8)
    totals["cost_complete"] = totals["unpriced_requests"] == 0
    for prov_row in by_provider.values():
        prov_row["cost"] = round(prov_row["cost"], 8)
    models.sort(key=lambda m: (m["model"], m.get("account") or ""))

    flagged = [
        {"model": k, **v} for k, v in sorted(backend.paid_free_flags().items())
    ]

    return {
        "object": "usage.report",
        "since": backend.usage_since,
        "models": models,
        "by_provider": dict(sorted(by_provider.items())),
        "totals": totals,
        "flagged_paid_free_models": flagged,
    }


_PERIOD_DAYS = {"day": 1, "week": 7, "month": 31, "all": 0}


def _usage_period_days(raw: str | None) -> int | None:
    """Days covered by a ``?period=`` value, or None when absent or unknown.

    Unknown values are ignored rather than rejected: a monitoring client that
    adds ``?period=`` to an older proxy still gets the whole report.
    """
    if not raw:
        return None
    return _PERIOD_DAYS.get(raw.strip().lower())


@app.route("/v1/usage", methods=["GET"])
@app.route("/usage/stats", methods=["GET"])
def usage_stats() -> Response:
    """Report per-model and aggregate token + cost usage.

    The ``models`` block is this worker's live counters, as it always was. With
    ``?period=day|week|month|all`` (or ``?since=YYYY-MM-DD``) the report also
    carries ``ledger``, the durable per-day rows for that span, so a restart
    does not forget what was served. ``usage_write_error`` says why a row
    could not be saved, and ``memory_only`` marks a deployment whose state is
    not shared.
    """
    days = _usage_period_days(request.args.get("period"))
    since = request.args.get("since")
    if since is not None and (len(since) != 10 or since.count("-") != 2):
        since = None
    body = _build_usage_report()
    if days is not None or since is not None:
        backend = get_backend()
        try:
            rows = backend.usage_ledger_rows(since)
        except Exception as exc:  # noqa: BLE001 -- the report must still answer
            rows = []
            body["ledger_error"] = f"{type(exc).__name__}: {exc}"
        if days:
            import datetime as _dt

            cutoff = (_dt.datetime.now(_dt.UTC) - _dt.timedelta(days=days - 1)).strftime("%Y-%m-%d")
            rows = [r for r in rows if r["day"] >= cutoff]
        body["ledger"] = rows
        body["ledger_period_days"] = days
        body["ledger_since"] = since
        body["usage_write_error"] = getattr(backend, "usage_write_error", None)
    return jsonify(body)


_USAGE_METRICS = {
    "used_percent", "used", "remaining", "limit", "purchased", "spent", "requests",
    "total_tokens", "input_total", "input_uncached", "cache_read", "cache_write",
    "output", "estimated_cost", "priced_rows", "unpriced_rows", "balance", "credits",
}
_USAGE_UNITS = {"percent", "USD", "CNY", "EUR", "unspecified", "credits", "requests",
                "tokens", "minutes", "hours", "count", "boolean"}
_USAGE_COVERAGE = {"measured", "priced_only", "partial", "stale", "freshness_unknown",
                   "manual", "pending", "not_established", "unavailable", "unlimited"}
_USAGE_ERRORS = {"scope_required", "no_verified_endpoint", "auth_failed", "rate_limited",
                 "timeout", "unavailable", "invalid_data", "unpriced"}


def _usage_providers_report(period: str | None = None) -> dict:
    """Every configured provider's usage, as the monitor schema wants it.

    Three parts per provider: traffic (this deployment's own counting, from the
    durable ledger), account (what the provider itself says, from the readers)
    and limits (the rate-limit headers the provider reported). Each row names
    its source and scope, so a monitor never has to guess whether two rows are
    the same number.
    """
    from . import usage_readers as ur

    backend = get_backend()
    config = load_config()
    providers = config.get("providers") or {}
    now = int(time.time())
    rows: list[dict] = []

    try:
        days = _usage_period_days(period)
        since = time.strftime("%Y-%m-%d", time.gmtime(now - (days - 1) * 86400)) if days else None
        ledger = backend.usage_ledger_rows(since)
    except Exception:  # noqa: BLE001 -- a report must answer with what it has
        ledger = []
    by_provider: dict[str, dict] = {}
    for row in ledger:
        agg = by_provider.setdefault(row["provider"], {
            "requests": 0, "failed_requests": 0, "usage_less_requests": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0.0,
        })
        for field in ("requests", "failed_requests", "usage_less_requests",
                      "prompt_tokens", "completion_tokens", "total_tokens"):
            agg[field] += int(row.get(field) or 0)
        agg["cost"] += float(row.get("cost") or 0.0)

    try:
        reader_rows = backend.usage_reader_rows()
    except Exception:  # noqa: BLE001
        reader_rows = {}
    try:
        limits = backend.rate_limits()
    except Exception:  # noqa: BLE001
        limits = {}

    def _row(provider, kind, scope, metric, value, unit, *, source, coverage,
             error_class=None, observed=None, overlap=None):
        rows.append({
            "provider_id": provider,
            "kind": kind,
            "scope": scope,
            "pool": "default",
            "metric": metric,
            "value": value,
            "unit": unit,
            "window_start": None,
            "reset_at": None,
            "observed_at": int(observed or now),
            "source": source,
            "coverage_note": coverage,
            "error_class": error_class,
            "overlap_group": overlap or f"{provider}:billing",
            "additive": False,
        })

    for name in sorted(providers):
        traffic = by_provider.get(name)
        if traffic:
            _row(name, "proxy_estimate", "key", "requests", traffic["requests"],
                 "requests", source="proxy_log", coverage="measured",
                 overlap=f"{name}:traffic")
            _row(name, "proxy_estimate", "key", "total_tokens", traffic["total_tokens"],
                 "tokens", source="proxy_log", coverage="measured",
                 overlap=f"{name}:traffic")
            if traffic["cost"]:
                _row(name, "proxy_estimate", "key", "estimated_cost",
                     round(traffic["cost"], 6), "USD", source="proxy_log",
                     coverage="priced_only", overlap=f"{name}:billing")

        state = reader_rows.get(name)
        if state:
            status = state.get("status") or ""
            observed = int(state.get("observed_at") or 0) or None
            if status == "ok":
                for entry in state.get("rows") or []:
                    for field, metric, value, unit in ur.report_values(name, entry):
                        if metric not in _USAGE_METRICS:
                            continue
                        if unit not in _USAGE_UNITS:
                            unit = "unspecified"
                        _row(name, "billing", entry.get("scope") or "key", metric,
                             value, unit, source="provider_api", coverage="measured",
                             observed=observed)
                        if field != metric:
                            rows[-1]["field"] = field
            else:
                # The reader's own class, with the schema's names: a reader's
                # `needs_admin_key` is the schema's `auth_failed`, since the
                # endpoint answered 401/403 to the key we have.
                error = {
                    ur.NEEDS_ADMIN_KEY: "auth_failed",
                    ur.SCOPE_REQUIRED: "scope_required",
                    ur.INVALID_DATA: "invalid_data",
                }.get(status, "unavailable")
                coverage = "pending" if error == "scope_required" else "unavailable"
                _row(name, "billing", "key", "spent", None, "USD",
                     source="provider_api", coverage=coverage, error_class=error,
                     observed=observed)

        for label, entry in limits.items():
            if not label.startswith(name + "#") and label != name:
                continue
            observed = int(entry.get("observed_at") or 0) or None
            for header, value in entry.items():
                if header == "observed_at" or not isinstance(value, (int, float)):
                    continue
                prefix, _, metric = header.rpartition("-")
                if metric not in ("limit", "remaining"):
                    continue
                unit = "tokens" if prefix.endswith("-tokens") else (
                    "requests" if prefix.endswith("-requests") else "count")
                _row(name, "billing", "key", metric, int(value), unit,
                     source="provider_api", coverage="freshness_unknown",
                     observed=observed, overlap=f"{name}:quota")
                reset = entry.get(prefix + "-reset")
                if isinstance(reset, (int, float)) and reset >= 0:
                    rows[-1]["reset_at"] = int(reset)

    return {"schema_version": 1, "synthetic": False, "observed_at": now, "rows": rows}


# The monitor v1 catalog is closed. Only Admin may display local route names.
_MONITOR_PROVIDERS = frozenset("""
claude codex copilot gemini github grok junie kiro
longcat muse openmathmodel vibe aihubmix anthropic bai deepseek
fireworks minimax moonshot ollama_cloud openai openrouter venice vercel
xkiro xiaomi_mimo zai zhipu huggingface together requesty google
xai cloudflare_workers opencode_console sambanova teamorouter tokenrouter
""".split())


def _monitor_usage(report: dict) -> dict:
    """Project detailed Admin rows onto the monitor's fixed vocabulary."""
    routes = {}
    rows = {}
    for raw in report["rows"]:
        row = raw.copy()
        field = row.pop("field", "")
        name = row["provider_id"].replace("-", "_")
        group = row["overlap_group"].rsplit(":", 1)[-1]
        if name not in _MONITOR_PROVIDERS:
            ordinal = routes.setdefault(row["provider_id"], len(routes) + 1)
            if ordinal > 999:
                continue
            name = "other_route"
            row["scope"] = f"route_{ordinal}"
            row["kind"] = "proxy_estimate"
        elif row["scope"] not in ("key", "account", "pool", "organization", "project", "route"):
            continue
        row["provider_id"] = name
        row["overlap_group"] = f"{name}:{group}"
        if row["metric"] in ("balance", "credits"):
            row["metric"] = "remaining"
        if row["metric"] == "used_percent":
            if row["value"] is None or not 0 <= row["value"] <= 100:
                continue
            row["unit"] = "percent"
        if "weekly" in field:
            row["pool"] = "weekly"
        elif "monthly" in field:
            row["pool"] = "monthly"
        identity = tuple(row[k] for k in (
            "provider_id", "kind", "scope", "pool", "metric", "unit", "source", "window_start"))
        # Distinct provider counters sometimes share the same v1 identity.
        # Keep the detailed values in Admin and withhold ambiguous totals.
        if identity in rows and rows[identity] != row:
            rows[identity].update(value=None, coverage_note="unavailable",
                                  error_class="invalid_data", reset_at=None)
        else:
            rows[identity] = row
    return {**report, "rows": list(rows.values())}


@app.route("/v1/usage/providers", methods=["GET"])
def usage_providers() -> Response:
    """One row per provider per metric, in the shared monitor schema.

    The same access policy as [`/v1/usage`](#usage-accounting): read-only and
    unauthenticated on loopback, admin-gated elsewhere.
    """
    try:
        report = _monitor_usage(_usage_providers_report(request.args.get("period")))
        return jsonify(report) if report["rows"] else Response(status=204)
    except Exception as exc:
        logger.warning("Usage report unavailable (%s)", type(exc).__name__)
        return Response(status=503)


@app.route("/v1/budget", methods=["GET"])
@app.route("/budget", methods=["GET"])
def budget_status() -> Response:
    """Report per-provider monthly budget status, spend, and warn/exceeded state."""
    from . import state as _state
    backend = get_backend()
    reason = _state.billing_unavailable_reason() or _ledger_admission_problem(backend)
    config = load_config()
    report = _billing.build_budget_report(config, get_backend())
    if reason is not None:
        report["ledger_error"] = reason
        for name, pcfg in (config.get("providers") or {}).items():
            if isinstance(pcfg, dict) and provider_monthly_budget(pcfg) is not None:
                report["providers"][name] = _billing.ledger_unavailable_status(
                    name, pcfg, reason, month=report["month"])
    return jsonify(report)


@app.route("/v1/billing", methods=["GET"])
@app.route("/billing", methods=["GET"])
def billing_report() -> Response:
    """Report computed vs provider-reconciled monthly spend without exposing keys."""
    return jsonify(_billing.build_billing_report(load_config(), get_backend()))


@app.route("/v1/failures", methods=["GET"])
@app.route("/failures", methods=["GET"])
def failure_report() -> Response:
    """Report which routing targets have failed recently, and why.

    Answers the question a 502 from an exhausted pool always raises: which
    models were tried and what did each say. Two views of the same ring buffer —
    ``by_model``, aggregated per ``provider/model`` so a repeatedly failing
    target reads as one row with a count, and ``recent``, the flat newest-first
    list.

    Query parameters: ``limit`` bounds the ``recent`` list (default 50), and
    ``since`` takes a unix timestamp or a relative age like ``15m`` / ``2h``.

    In-memory and per-process, like /v1/usage: under a multi-worker WSGI server
    each worker reports only the requests it served. No secrets are recorded —
    request headers never enter the record at all, and each upstream detail is
    scrubbed of credential-shaped text and truncated.
    """
    since_ts = _parse_since(request.args.get("since"))
    rows = _failure_records(since_ts)
    try:
        limit = max(0, int(request.args.get("limit", 50)))
    except (TypeError, ValueError):
        limit = 50

    by_model: dict[str, dict] = {}
    for row in rows:  # newest first, so the first sighting of a target is its latest
        entry = by_model.get(row["target"])
        if entry is None:
            entry = by_model[row["target"]] = {
                "target": row["target"],
                "provider": row["provider"],
                "model": row["model"],
                "failures": 0,
                "last_status": row.get("status"),
                "last_seen": row.get("at"),
                "last_detail": row.get("detail") or "",
                "slowest_ms": None,
                "kinds": {},
                "statuses": {},
            }
        entry["failures"] += 1
        # A pool that burns a full candidate timeout every attempt and one that
        # returns fast 404s are different problems wearing the same status code.
        took = row.get("duration_ms")
        if took is not None and (entry["slowest_ms"] is None or took > entry["slowest_ms"]):
            entry["slowest_ms"] = took
        kind = row.get("kind") or "upstream"
        entry["kinds"][kind] = entry["kinds"].get(kind, 0) + 1
        status = row.get("status")
        if status is not None:
            key = str(status)
            entry["statuses"][key] = entry["statuses"].get(key, 0) + 1

    ranked = sorted(by_model.values(), key=lambda e: (-e["failures"], e["target"]))
    return jsonify({
        "object": "llmproxy.failures",
        "window_seconds": _FAILURE_LOG_TTL_S,
        "capacity": _FAILURE_LOG_MAX,
        "total": len(rows),
        "distinct_targets": len(ranked),
        "by_model": ranked,
        "recent": rows[:limit],
    })


# ---------------------------------------------------------------------------
# Read-only introspection: /v1/providers and /v1/config
# ---------------------------------------------------------------------------
#
# Both existed only as 404-shaped 400s before: no route matched, so they fell
# into the OpenAI passthrough below, which demands "?provider=<name>" to know
# which upstream to forward to. A client asking llmproxy about ITSELF got
# "Supply '?provider=<name>'", which reads like a malformed request rather than
# like a missing endpoint.
#
# They are deliberately in the same family as /v1/usage and /v1/failures:
# unauthenticated, read-only, and carrying NO secrets. That last one is a hard
# constraint rather than an aspiration, which is why neither endpoint emits a
# key even in masked form. A mask still leaks its last characters, and these
# endpoints answer to anyone who can reach the port. Whether a credential is
# configured is the only fact about it worth publishing, and it is a bool.
#
# The token-gated /admin/api/config remains the place to read or edit the
# actual configuration, masks included.

# Key names whose VALUES never appear in these responses, matched case-
# insensitively as substrings. Belt-and-braces: everything below is assembled
# field by field rather than copied wholesale, so nothing secret should reach
# the filter in the first place. It exists because "should" is doing load-
# bearing work in that sentence, and a future key added to the server block is
# exactly how that assumption breaks.
_SECRET_KEY_HINTS = ("key", "token", "secret", "password", "passwd", "credential",
                     "authorization", "passphrase", "cookie", "proxy", "bearer")


# The userinfo part of a URL is whatever precedes the last "@" in the authority,
# up to the first "/", "?" or "#". Dropping all of it, not just the ":password",
# because in token URLs the user name IS the secret (https://TOKEN@host), and
# only a "user:password" pair would keep the user name -- which still leaks half
# a credential when the user name is the token.
_URL_CREDENTIALS = re.compile(r"(://)[^/\s?#]*@")


def _strip_url_credentials(value: str) -> str:
    """Drop the userinfo (user and password) from a URL, keeping scheme and host."""
    return _URL_CREDENTIALS.sub(r"\1", value)


def _looks_secret(name: str, value=None) -> bool:
    """True when a config field name suggests it holds a credential.

    ``api_key_set`` and friends are deliberately NOT caught: the suffix marks a
    boolean derived from a secret, which is the safe form and the whole point of
    publishing it.
    """
    lowered = name.lower()
    if lowered.endswith(("_set", "_is_env", "_count")):
        return False
    # "proxy" is a settings container (server.proxy.url), not a credential: it is
    # a secret only when the value is the URL string itself.
    if lowered == "proxy" and not isinstance(value, str):
        return False
    return any(hint in lowered for hint in _SECRET_KEY_HINTS)


def _public_config_block(block: dict) -> dict:
    """A copy of *block* with credential-shaped fields dropped entirely.

    Dropped rather than masked, for the reason in the note above. Named apart
    from ``_scrub_secrets``, which redacts secrets out of free TEXT for the
    failure log: same intent, different input, and one shadowing the other is a
    bug that only shows up when a request actually fails.
    """
    out: dict = {}
    for k, v in block.items():
        if not isinstance(k, str) or _looks_secret(k, v):
            continue
        # Nested dicts are filtered too: a credential stored under a harmless
        # name (auth.api_key, server.proxy.password) is still a credential, and
        # a shallow copy would publish the whole subtree unchanged.
        if isinstance(v, dict):
            out[k] = _public_config_block(v)
            continue
        # A URL under any harmless name may still carry user:password@; publish
        # the URL without the credential.
        if isinstance(v, list):
            out[k] = [
                _public_config_block(item) if isinstance(item, dict)
                else _strip_url_credentials(item) if isinstance(item, str) else item
                for item in v
            ]
            continue
        out[k] = _strip_url_credentials(v) if isinstance(v, str) else v
    return out


def _provider_summary(name: str, cfg: dict, route_counts: dict[str, int]) -> dict:
    """One provider's public shape: what it is, not how to authenticate to it."""
    base_url = provider_base_url(cfg)
    try:
        accounts = provider_accounts(cfg)
    except Exception:  # noqa: BLE001 — introspection must not fail on bad config
        accounts = []
    summary = {
        "name": name,
        "base_url": base_url,
        "api_key_set": bool(provider_api_key(cfg)),
        "admin_api_key_set": bool(provider_admin_api_key(cfg)),
        "accounts": len(accounts),
        "account_strategy": cfg.get("account_strategy"),
        "models": route_counts.get(name, 0),
        # Both are per-provider switches an operator is likely to be checking
        # when they call this at all: "why is this provider not in my free pool"
        # is usually one of the two.
        "expose_to_virtual_models": _provider_exposes_to_virtual_models(cfg),
        "local": is_local_provider(cfg),
        "local_explicit": cfg.get("local") if isinstance(cfg.get("local"), bool) else None,
        "model_filter": cfg.get("model_filter"),
    }
    budget = provider_monthly_budget(cfg)
    if budget is not None:
        summary["monthly_budget_usd"] = budget
        summary["budget_warn_fraction"] = provider_budget_warn_fraction(cfg)
    return summary


@app.route("/v1/providers", methods=["GET"])
@app.route("/providers", methods=["GET"])
def list_providers() -> Response:
    """The configured providers, with no credentials.

    ``?provider=<name>`` is still honoured as a passthrough to that upstream's
    own ``/v1/providers``, so adding this route cannot break anyone who was
    relying on the previous behaviour. Without it, the question is about
    llmproxy and is answered here.
    """
    if request.args.get("provider"):
        return passthrough("providers")

    config = load_config()
    route_counts: dict[str, int] = {}
    for provider_name, _upstream in _yielding(_get_distinct_routes()):
        route_counts[provider_name] = route_counts.get(provider_name, 0) + 1

    providers = [
        _provider_summary(name, cfg, route_counts)
        for name, cfg in sorted((config.get("providers") or {}).items())
        if isinstance(cfg, dict)
    ]
    return jsonify({
        "object": "llmproxy.providers",
        "total": len(providers),
        # A provider configured but serving nothing is the single most common
        # "why is my model missing" cause, and counting it here saves diffing
        # this response against /v1/models by hand.
        "serving_models": sum(1 for p in providers if p["models"]),
        "providers": providers,
    })


@app.route("/v1/config", methods=["GET"])
@app.route("/config", methods=["GET"])
def effective_config() -> Response:
    """The EFFECTIVE configuration llmproxy is running on, with no credentials.

    Effective, not config.json's contents: the routing keys are merged from four
    layers (provider defaults, learned, listing, curated) before the router sees
    them, so reading config.json alone shows a deployment as having no free
    models and no capability data at all. What is reported here is what actually
    decides routing.

    The routing keys are summarised by SIZE rather than listed. They run to
    thousands of entries on an ordinary deployment, which is a different request
    from "show me my settings" — ``/admin/api/config`` and
    ``/admin/api/routing-metadata`` serve that one, with editing.
    """
    if request.args.get("provider"):
        return passthrough("config")

    config = load_config()
    merged = _merged_routing_config(config)

    def _size(key: str) -> int:
        value = merged.get(key)
        return len(value) if isinstance(value, (list, dict)) else 0

    admin_cfg = config.get("admin") or {}
    return jsonify({
        "object": "llmproxy.config",
        "version": __version__,
        "config_path": str(get_config_path()),
        "server": _public_config_block(config.get("server") or {}),
        "flagship_tier": flagship_tier_cfg(config),
        "providers": sorted((config.get("providers") or {}).keys()),
        # Sizes, not contents. See the docstring.
        "routing_metadata": {key: _size(key) for key in _ROUTING_CONFIG_KEYS},
        "request_log": _request_log_mode(config),
        "free_tier_cache_affinity": _free_tier_cache_affinity_enabled(config),
        "allow_implicit_paid": _allow_implicit_paid(config),
        "admin": {
            "enabled": bool(admin_cfg.get("enabled", True) is not False),
            # Whether a token is configured, never the token.
            "token_set": bool(admin_cfg.get("token")
                              or os.environ.get("LLMPROXY_ADMIN_TOKEN")),
        },
    })


@app.route("/v1/state", methods=["GET"])
@app.route("/state", methods=["GET"])
def state_report() -> Response:
    """What the routing state is doing, and whether it is shared.

    Admin-gated, unlike /v1/usage and /v1/failures: this names a filesystem
    path and the worker identities, which is more than an unauthenticated
    endpoint should hand out.

    It exists for one question -- "is sharing actually on?" -- which has no
    other symptom. A deployment that asked for four workers and fell back to
    one because its state directory was unwritable behaves correctly, just
    without the parallelism, and nothing else would say so. It also answers
    "why did that scheduled job not run", by naming who holds its lease.
    """
    from .admin import enforce_admin_auth  # local import: admin is wired after routes
    auth_err = enforce_admin_auth()
    if auth_err is not None:
        body, status = auth_err
        return make_response(body, status)
    try:
        diagnostics = get_backend().diagnostics()
    except Exception as exc:  # noqa: BLE001 — a diagnostic must never 500
        return jsonify({"object": "llmproxy.state", "error": str(exc)})
    return jsonify({"object": "llmproxy.state", **diagnostics})


@app.route("/v1/failures/reset", methods=["POST"])
def failure_reset() -> Response:
    """Clear the failure ring. Gated by the admin auth guard.

    Deployment-wide when workers share state, which is the only thing that
    makes it useful: on four workers an operator previously had a one-in-four
    chance of clearing the ring they were looking at, and no way to tell.
    """
    from .admin import enforce_admin_auth  # local import: admin is wired after routes
    auth_err = enforce_admin_auth()
    if auth_err is not None:
        body, status = auth_err
        return make_response(body, status)
    _reset_failures()
    return jsonify({"object": "llmproxy.failures.reset", "ok": True})


@app.route("/v1/usage/reset", methods=["POST"])
def usage_reset() -> Response:
    """Clear live counters and keep daily usage history. Requires admin access.

    Deployment-wide when workers share state, including the ``since`` stamp --
    otherwise worker B would go on reporting its own boot time after worker A
    reset, and the numbers underneath it would be from a different window.
    """
    from .admin import enforce_admin_auth  # local import: admin is wired after routes
    auth_err = enforce_admin_auth()
    if auth_err is not None:
        body, status = auth_err
        return make_response(body, status)
    _reset_usage()
    return jsonify({"object": "usage.reset", "ok": True,
                    "since": get_backend().usage_since,
                    "ledger_cleared": False})


# ---------------------------------------------------------------------------
# Catch-all pass-through for other /v1/* endpoints
# ---------------------------------------------------------------------------

_PASSTHROUGH_TOKEN_ENDPOINTS = frozenset({
    "chat/completions", "completions", "responses", "messages",
})


def _passthrough_bills_tokens(subpath: str) -> bool:
    """True for passthrough endpoints billed per generated token.

    Only these get the usage-less estimate. Everything else (moderations, which
    are free; files, uploads, batches, which are billed later through the batch
    itself; vector stores, assistants, threads; and per-item endpoints such as
    images and audio, whose price is not per token) is counted as a request
    and charged only if its response reports usage.
    """
    path = (subpath or "").strip("/").lower()
    path = path.removeprefix("v1/")
    return path in _PASSTHROUGH_TOKEN_ENDPOINTS


@app.route("/v1/<path:subpath>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
def passthrough(subpath: str) -> Response:
    """
    Best-effort pass-through for any /v1/* endpoint not explicitly handled
    above (e.g., /v1/audio/transcriptions, /v1/images/generations).

    For POST/PUT/PATCH, the 'model' field is used to determine the provider.
    For GET/DELETE, a query parameter 'provider=<name>' must be supplied.
    """
    config = load_config()
    server_cfg = config.get("server", {})
    timeout = server_cfg.get("request_timeout", 120)

    if request.method in ("POST", "PUT", "PATCH"):
        payload = request.get_json(force=True, silent=True) or {}
        model_full = payload.get("model", "")
        provider_name_hint = request.args.get("provider", "")

        if model_full:
            model_full = _canonicalize_model_id(model_full, config)
            provider_name, provider_cfg, upstream_model, err = _resolve_provider(model_full)
            if err:
                return err
            upstream_payload = {**payload, "model": upstream_model}
        elif provider_name_hint:
            provider_name = provider_name_hint
            provider_cfg = get_provider(config, provider_name)
            if not provider_cfg:
                return _error(f"Unknown provider '{provider_name}'.", status=404)
            if direct_catalog(provider_base_url(provider_cfg)):
                return _error("An explicit eligible model is required.", status=403)
            upstream_payload = payload
        else:
            return _error(
                "Cannot determine upstream provider: supply 'model' in the request body "
                "or '?provider=<name>' as a query parameter.",
                status=400,
            )

        budget_err = _enforce_provider_budget(
            provider_name,
            provider_cfg,
            upstream_model if model_full else None,
            config,
        )
        if budget_err is not None:
            return budget_err

        # Usage and spend are recorded like any other route, so a budget cannot
        # be bypassed through a passthrough endpoint. With no model in the body
        # the spend is keyed by the endpoint instead. A response that reports
        # usage is priced whatever the endpoint; a usage-less one is charged
        # the estimate only on token-billed generation endpoints, never on
        # free or setup calls (moderations, files, batches, vector stores...).
        usage_model = upstream_model if model_full else f"passthrough:{subpath}"
        bills_tokens = _passthrough_bills_tokens(subpath)
        is_streaming = payload.get("stream", False)
        if is_streaming:
            return _proxy_streaming(subpath, provider_name, provider_cfg, upstream_payload,
                                    server_cfg.get("stream_timeout", 300), config=config,
                                    usage_model=usage_model,
                                    charge_missing_usage=bills_tokens)
        resp = _proxy_request(subpath, provider_name, provider_cfg, upstream_payload, timeout)
        if getattr(resp, "status_code", 500) < 400:
            try:
                body_usage = extract_usage(resp.get_data())
            except Exception:  # noqa: BLE001 -- a binary body simply has no usage
                body_usage = None
            _record_usage(provider_name, usage_model, usage=body_usage, config=config,
                          request_payload=upstream_payload, final=bills_tokens,
                          response_body=resp.get_data())
        return resp

    else:  # GET / DELETE
        provider_name = request.args.get("provider", "")
        if not provider_name:
            return _error(
                f"Supply '?provider=<name>' to route GET /v1/{subpath} to the correct upstream.",
                status=400,
            )
        provider_cfg = get_provider(config, provider_name)
        if not provider_cfg:
            return _error(f"Unknown provider '{provider_name}'.", status=404)

        base_url = provider_base_url(provider_cfg)
        if direct_catalog(base_url):
            return _error("An explicit eligible model is required.", status=403)
        url = f"{base_url}/{subpath}"
        api_key = provider_api_key(provider_cfg)
        # Passthrough, so the client's own forwarded headers apply here too --
        # including the resolved User-Agent. This site built its dict by hand
        # and sent none at all.
        headers = {**_forwarded_client_headers()}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        params = {k: v for k, v in request.args.items() if k != "provider"}
        try:
            resp = requests.request(
                request.method, url, headers=headers, params=params, timeout=timeout
            )
            return Response(
                resp.content,
                status=resp.status_code,
                content_type=resp.headers.get("Content-Type", "application/json"),
            )
        except Exception as e:
            return _upstream_error(provider_name, e)


# ---------------------------------------------------------------------------
# Server launcher
# ---------------------------------------------------------------------------

def run_server(config_path: str | None = None) -> None:
    """
    Start the Flask development server using settings from the config file.

    In production, prefer running with a WSGI server (gunicorn) by calling
    the Flask app object directly.  The Dockerfile uses gunicorn for this
    reason.
    """
    config = load_config(config_path)
    server_cfg = config.get("server", {})

    host: str = server_cfg.get("host", "0.0.0.0")
    port: int = int(server_cfg.get("port", 8080))
    log_level: str = server_cfg.get("log_level", "INFO").upper()

    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    providers_cfg: dict = config.get("providers", {})
    logger.info("llmproxy starting — providers: %s", list(providers_cfg) or ["(none — run --setup)"])
    logger.info("Listening on %s:%d", host, port)

    # Warm the virtual-model route cache (so routing works before the first
    # /v1/models call) and, if enabled, run the free-models updater. Runs in a
    # background daemon thread, guarded to fire once.
    _run_startup_tasks_once(config_path)

    app.run(host=host, port=port, threaded=True, debug=False)


# ---------------------------------------------------------------------------
# Web admin UI / config API (/admin, /admin/api/*)
# ---------------------------------------------------------------------------
# Registered at import time so the blueprint is present whether the app is run
# via gunicorn (which imports `app` directly) or the Flask dev server. The
# blueprint's before_request guard enforces the localhost-only / token policy.
from .admin import register_admin  # noqa: E402  (deferred to avoid import cycle)

register_admin(app)


# ---------------------------------------------------------------------------
# Ollama-protocol endpoints (/api/show, /api/tags, ...)
# ---------------------------------------------------------------------------
# Registered at import time alongside the admin blueprint. The routes are bare
# (/show, /tags); _StripApiPrefix maps the /api/* spellings onto them.
from .ollama import register_ollama  # noqa: E402  (deferred to avoid import cycle)

register_ollama(app)
