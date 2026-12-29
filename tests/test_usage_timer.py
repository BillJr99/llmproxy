"""Exercise the worker timer without waiting for wall-clock time."""

from unittest.mock import Mock

from llmproxy import __main__ as main
from llmproxy import state


def test_timer_recovers_and_drains_on_exit(monkeypatch):
    backend = Mock()
    backend.flush_usage.side_effect = [OSError("full"), None, None]
    monkeypatch.setattr(state, "get_backend", lambda: backend)
    threading = Mock()
    monkeypatch.setattr(main, "threading", threading)
    stop = threading.Event.return_value
    stop.wait.side_effect = [False, False, True]
    finish = main._start_usage_timer()
    thread = threading.Thread.return_value
    thread.start.assert_called_once()
    threading.Thread.call_args.kwargs["target"]()
    stop.wait.assert_called_with(5.0)
    assert backend.flush_usage.call_count == 2
    finish()
    stop.set.assert_called_once()
    thread.join.assert_called_once()
    backend.flush_usage.assert_called_with(force=True)
    assert backend.flush_usage.call_count == 3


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
