"""Step 2 (llmproxy-memory-1227): the conversation store is off by default.

The store keeps transcripts only when the operator allows it, enforces every
cap on every save (count, compressed bytes, 2 h unused), and the reply echoes
what really happened. A refused previous_response_id keeps its clear 400 so
omp can fall back to its full context.
"""

from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from llmproxy import state
from llmproxy.state import InMemoryState, SharedState, SqliteState

OUTPUT_TEXT = "r" * 700


# ── settings parsing ────────────────────────────────────────────────────────

def test_store_defaults_to_off_with_64mb_and_no_clients():
    enabled, prefixes, max_bytes = state.store_limits({})
    assert enabled is False
    assert prefixes == ()
    assert max_bytes == 64 * 1024 * 1024


def test_store_on_keeps_everything_but_explicit_opt_out():
    from llmproxy.dialects.responses import effective_store

    cfg = {"store_responses": True}
    assert effective_store(cfg, None, None) is True
    assert effective_store(cfg, True, None) is True
    assert effective_store(cfg, False, None) is False


def test_store_off_drops_even_an_asked_store():
    from llmproxy.dialects.responses import effective_store

    assert effective_store({}, True, None) is False
    assert effective_store({}, None, None) is False
    assert effective_store({}, False, None) is False


def test_store_off_keeps_listed_clients_only():
    from llmproxy.dialects.responses import effective_store

    cfg = {"store_responses_for": ["opencode", "Claude"]}
    assert effective_store(cfg, True, "opencode/1.2.3") is True
    assert effective_store(cfg, None, "Claude/2.0") is True
    assert effective_store(cfg, True, "other/9.9") is False
    assert effective_store(cfg, True, None) is False
    assert effective_store(cfg, False, "opencode/1.2.3") is False


def test_store_client_matching_is_prefix_case_insensitive():
    assert state.store_client_allowed("OpenCode/1.0", ("opencode",)) is True
    assert state.store_client_allowed("opencode-beta/2", ("opencode",)) is True
    assert state.store_client_allowed("other/1", ("opencode",)) is False
    assert state.store_client_allowed(None, ("opencode",)) is False
    assert state.store_client_allowed("opencode/1", ()) is False


def test_bad_store_settings_raise_clearly():
    with pytest.raises(ValueError, match="store_responses must be true or false"):
        state.validate_store_settings({"store_responses": "yes"})
    with pytest.raises(ValueError, match="store_responses_for must be a list"):
        state.validate_store_settings({"store_responses_for": "opencode"})
    with pytest.raises(ValueError, match="store_responses_max_mb"):
        state.validate_store_settings({"store_responses_max_mb": 0})
    with pytest.raises(ValueError, match="store_responses_max_mb"):
        state.validate_store_settings({"store_responses_max_mb": "lots"})
    state.validate_store_settings({})  # defaults are valid


# ── backend contract (both backends, one body) ─────────────────────────────

@pytest.fixture(params=["memory", "sqlite"])
def sbackend(request, tmp_path, monkeypatch):
    """Both store backends under a tiny 1 MB cap, to keep the tests fast."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "server": {"store_responses": True, "store_responses_max_mb": 1},
    }))
    monkeypatch.setenv("LLMPROXY_CONFIG", str(cfg_path))
    from llmproxy import config as config_mod
    importlib.reload(config_mod)
    config_mod.load_config(force_reload=True)
    if request.param == "memory":
        be = InMemoryState()
    else:
        be = SqliteState(tmp_path / "shared_state.db")
    yield be
    close = getattr(be, "close", None)
    if close:
        close()
    monkeypatch.undo()
    config_mod.load_config(force_reload=True)


def _noise(n):
    """Incompressible filler: the caps measure compressed bytes."""
    import os

    return os.urandom((n + 1) // 2 + 1).hex()[:n]


def _messages(n=1, pad=700):
    return [
        msg
        for i in range(n)
        for msg in (
            {"role": "user", "content": f"w{i:06d} " + "t" * pad},
            {"role": "assistant", "content": OUTPUT_TEXT},
        )
    ]


def test_memory_backend_is_registered(sbackend):
    assert isinstance(sbackend, SharedState)
    assert sbackend.kind


def test_transcript_round_trips_exactly(sbackend):
    assert sbackend.store_response("r1", _messages()) is True
    assert sbackend.load_response("r1") == _messages()


def test_count_cap_keeps_the_newest(sbackend):
    for i in range(state.MAX_STORED_RESPONSES + 5):
        assert sbackend.store_response(f"r{i:04d}", _messages(n=1, pad=10)) is True
    assert sbackend.load_response("r0000") is None
    assert sbackend.load_response(f"r{state.MAX_STORED_RESPONSES + 4:04d}") == _messages(n=1, pad=10)


def test_single_transcript_over_the_cap_is_not_kept(sbackend):
    big = [{"role": "user", "content": "w" + _noise(3 * 1024 * 1024)}]
    assert sbackend.store_response("big", big) is False
    assert sbackend.load_response("big") is None


def _sized(pad):
    return [
        {"role": "user", "content": _noise(pad)},
        {"role": "assistant", "content": _noise(pad)},
    ]


def test_bytes_cap_evicts_oldest_first(sbackend):
    # Twelve ~200 KB payloads (about 1.4 MB kept) overflow the 1 MB test cap
    # partway, so the earliest entries go first and the newest stay.
    for i in range(12):
        assert sbackend.store_response(f"e{i:02d}", _sized(200_000)) is True
    assert sbackend.load_response("e00") is None
    assert sbackend.load_response("e08") is not None
    assert sbackend.load_response("e11") is not None


def test_unused_two_hours_means_gone(sbackend):
    sbackend.store_response("stale", _messages(pad=10))
    import time as time_mod

    if sbackend.kind == "memory":
        rec = sbackend._responses["stale"]
        sbackend._responses["stale"] = rec._replace(
            last_used=time_mod.time() - state.STORE_UNUSED_TTL_S - 1)
    else:
        sbackend._write([(
            "UPDATE response SET last_used = ? WHERE response_id = ?",
            (time_mod.time() - state.STORE_UNUSED_TTL_S - 1, "stale"),
        )])
    assert sbackend.load_response("stale") is None
    assert sbackend.load_response("stale") is None


def test_kept_bytes_are_compressed(sbackend):
    import zlib

    msgs = _messages(pad=2000)
    raw = len(json.dumps(msgs).encode("utf-8"))
    assert sbackend.store_response("c1", msgs) is True
    if sbackend.kind == "memory":
        kept = sbackend._responses["c1"].size
    else:
        row = sbackend._conn().execute(
            "SELECT LENGTH(messages) FROM response WHERE response_id = 'c1'",
        ).fetchone()
        kept = row[0]
    assert kept < raw
    assert kept == len(zlib.compress(json.dumps(msgs).encode("utf-8"), 1))


def test_plain_json_row_from_before_compression_still_reads(sbackend):
    """A row saved before transcripts were compressed falls back to
    plain JSON instead of failing the request with a 500."""
    import time

    from llmproxy.state import _StoredTranscript

    msgs = [{"role": "user", "content": "hello"}]
    raw = json.dumps(msgs).encode("utf-8")
    if sbackend.kind == "memory":
        now = time.time()
        sbackend._responses["legacy"] = _StoredTranscript(raw, now, now)
    else:
        sbackend._write([(
            "INSERT INTO response(response_id, messages, last_used)"
            " VALUES (?,?,?)",
            ("legacy", raw.decode("utf-8"), time.time()),
        )])
    assert sbackend.load_response("legacy") == msgs


def test_damaged_row_returns_none_instead_of_500(sbackend):
    """Bytes that are neither zlib nor JSON read as missing, not a 500."""
    import time

    from llmproxy.state import _StoredTranscript

    blob = b"\x00\x01\x02not-a-transcript\xff\xfe"
    if sbackend.kind == "memory":
        now = time.time()
        sbackend._responses["damaged"] = _StoredTranscript(blob, now, now)
    else:
        sbackend._write([(
            "INSERT INTO response(response_id, messages, last_used)"
            " VALUES (?,?,?)",
            ("damaged", blob, time.time()),
        )])
    assert sbackend.load_response("damaged") is None
