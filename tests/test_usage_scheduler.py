"""Synthetic regression tests for the usage poll scheduler.

No network, no real config, no real state: the cadence guard, the lease renewal
and the independent worker cadence are exercised with mocks and a scaled-down
timer.
"""

from __future__ import annotations

import time
from unittest.mock import Mock

from llmproxy import __main__ as main
from llmproxy import server
from llmproxy import state as state_mod


def test_cadence_defaults_and_guards_bad_values():
    """Malformed, NaN, inf and negative cadences fall back or clamp, never raise."""
    assert server._usage_poll_cadence({}) == (3600.0, 300.0)
    assert server._usage_poll_cadence(
        {"interval_minutes": 30, "jitter_minutes": 2}) == (1800.0, 120.0)
    # 0 keeps the historical "default" meaning for the interval, and means no jitter.
    assert server._usage_poll_cadence(
        {"interval_minutes": 0, "jitter_minutes": 0}) == (3600.0, 0.0)
    for bad in ("60m", "", None, float("nan"), float("inf"), -1, 1e308, 10**400):
        interval, jitter = server._usage_poll_cadence(
            {"interval_minutes": bad, "jitter_minutes": bad})
        assert interval == 3600.0, bad
        assert jitter in (0.0, 300.0), bad
    # A tiny positive jitter is kept, not divided by zero downstream.
    assert server._usage_poll_cadence(
        {"interval_minutes": 60, "jitter_minutes": 0.001}) == (3600.0, 0.06)


def _patch_reader(monkeypatch, backend):
    """One reader and one due provider, no network."""
    import llmproxy.usage_readers as ur

    reader = Mock()
    reader.fields = ("f",)
    monkeypatch.setattr(ur, "reader_for", lambda config, name: reader)
    monkeypatch.setattr(ur, "_key_for", lambda config, name: "k")
    monkeypatch.setattr(ur, "fetch",
                        lambda config, name, key: {"status": "ok", "rows": [],
                                                    "observed_at": 1.0})
    backend.usage_reader_rows.return_value = {}
    monkeypatch.setattr(server, "get_backend", lambda: backend)
    return reader


def test_tiny_jitter_does_not_divide_by_zero(monkeypatch):
    """A sub-second jitter (int(jitter) == 0) must not raise ZeroDivisionError."""
    backend = Mock()
    _patch_reader(monkeypatch, backend)
    server._poll_provider_usage({"providers": {"p": {}}}, 3600.0, 0.06)
    assert backend.record_usage_reader.called


def test_poll_renews_the_lease_once_per_due_provider(monkeypatch):
    backend = Mock()
    _patch_reader(monkeypatch, backend)
    server._poll_provider_usage(
        {"providers": {"a": {}, "b": {}}}, 3600.0, 300.0, token="tok")
    assert backend.renew_lease.call_count == 2
    backend.renew_lease.assert_called_with("usage-poll", "tok", 1800.0)


def test_global_off_switch_skips_the_poll(monkeypatch):
    claim = Mock(return_value=None)
    monkeypatch.setattr(server, "_claim_job", claim)
    server._maybe_fire_usage_poll({"usage_poll": {"enabled": False}})
    assert claim.call_count == 0


def test_worker_timer_schedules_the_poll_independently(monkeypatch):
    """The poll is driven by the worker timer, not by requests."""
    monkeypatch.setattr(main, "_USAGE_INTERVAL", 0.01)
    monkeypatch.setattr(main, "_USAGE_POLL_INTERVAL", 0.02)
    backend = Mock()
    monkeypatch.setattr(state_mod, "get_backend", lambda: backend)
    monkeypatch.setattr(main, "load_config", lambda *a, **k: {"providers": {}})
    calls = []
    monkeypatch.setattr(server, "_maybe_fire_usage_poll", lambda config: calls.append(config))
    finish = main._start_usage_timer()
    try:
        end = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < end:
            time.sleep(0.01)
    finally:
        finish()
    assert len(calls) >= 2


def test_lost_lease_stops_before_fetch(monkeypatch):
    backend = Mock()
    _patch_reader(monkeypatch, backend)
    backend.renew_lease.return_value = False
    server._poll_provider_usage({"providers": {"a": {}, "b": {}}}, 3600, 0, token="old")
    backend.renew_lease.assert_called_once()
    backend.record_usage_reader.assert_not_called()
