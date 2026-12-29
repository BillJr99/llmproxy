"""Exercise the worker timer without waiting for wall-clock time."""

import threading
from unittest.mock import Mock, call

import pytest

from llmproxy import __main__ as main
from llmproxy import state


@pytest.fixture(autouse=True)
def disable_provider_poll(monkeypatch):
    monkeypatch.setattr(main, "load_config", lambda: {"usage_poll": {"enabled": False}})


def test_timer_recovers_and_drains_on_exit(monkeypatch):
    backend = Mock()
    monkeypatch.setattr(state, "get_backend", lambda: backend)
    monkeypatch.setattr(main, "_USAGE_INTERVAL", 0.01)
    tick = threading.Event()

    def record(*, force):
        if backend.flush_usage.call_count == 1:
            raise OSError("full")
        if not force:
            tick.set()

    backend.flush_usage.side_effect = record
    finish = main._start_usage_timer()
    try:
        assert tick.wait(2)
    finally:
        finish()
    assert backend.flush_usage.call_args_list[:2] == [call(force=False)] * 2
    assert backend.flush_usage.call_args_list[-1] == call(force=True)


def test_shutdown_bounds_blocked_final_write(monkeypatch, caplog):
    backend = Mock()
    monkeypatch.setattr(state, "get_backend", lambda: backend)
    monkeypatch.setattr(main, "_USAGE_SHUTDOWN_TIMEOUT", 0.05)
    release = threading.Event()
    done = threading.Event()

    def blocked(*, force):
        release.wait(2)
        done.set()

    backend.flush_usage.side_effect = blocked
    finish = main._start_usage_timer()
    try:
        finish()
        assert not done.is_set()
        assert "usage" in caplog.text.lower()
    finally:
        release.set()
        assert done.wait(2)


def test_without_storage_keeps_pending_rows():
    backend = state.InMemoryState()
    backend.record_ledger("groq/model", requests=1)
    backend.reset_usage()
    backend.flush_usage(force=True)
    assert backend.usage_write_error is None
    row, = backend.usage_ledger_rows()
    assert row["requests"] == 1


def test_exit_before_first_tick_drains_real_buffer(monkeypatch, tmp_path):
    backend = state.InMemoryState()
    backend.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    monkeypatch.setattr(state, "get_backend", lambda: backend)
    finish = main._start_usage_timer()
    try:
        backend.record_ledger("groq/model", requests=1)
        backend.reset_usage()
    finally:
        finish()
    other = state.InMemoryState()
    other.attach_billing_ledger(state.BillingLedger(tmp_path / "billing.db"))
    row, = other.usage_ledger_rows()
    assert row["requests"] == 1


def test_stalled_tick_does_not_start_another_write_after_timeout(monkeypatch):
    assert main._USAGE_INTERVAL == 5
    backend = Mock()
    monkeypatch.setattr(state, "get_backend", lambda: backend)
    monkeypatch.setattr(main, "_USAGE_INTERVAL", 0.01)
    monkeypatch.setattr(main, "_USAGE_SHUTDOWN_TIMEOUT", 0.05)
    started = threading.Event()
    release = threading.Event()
    workers = []

    def stalled(*, force):
        workers.append(threading.current_thread())
        started.set()
        release.wait(2)

    backend.flush_usage.side_effect = stalled
    finish = main._start_usage_timer()
    try:
        assert started.wait(2)
        finish()
    finally:
        release.set()
    workers[0].join(timeout=2)
    assert not workers[0].is_alive()
    backend.flush_usage.assert_called_once_with(force=False)
