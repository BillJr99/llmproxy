"""The usage buffer honours the same 400-day retention as the stored ledger.

The buffer is the only copy a backend with no writable store has, and it is
where a failed write's rows go back to. These synthetic tests pin that both
paths keep exactly the persisted cutoff: a row on the cutoff day survives, a
row one day older is dropped, rows inside retention are never lost, and a
failed flush is recovered without double-counting.

They touch no network, no provider and no real state directory.
"""

from __future__ import annotations

import datetime
import sqlite3

import pytest

from llmproxy import state as state_mod


def _day_shift(day: str, days: int) -> str:
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=days)).isoformat()


def _bucket(**over) -> dict:
    row = {
        "requests": 0, "failed_requests": 0, "usage_less_requests": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "cost": 0.0, "cost_sources": {},
    }
    row.update(over)
    return row


class _FailingStore:
    """A ledger stand-in whose write always fails, as a full disk would."""

    kind = "failing"

    def _write_many(self, statements):
        raise OSError("disk full")


class _RecordingStore:
    """A ledger stand-in that applies the batch to a real SQLite table."""

    def __init__(self, path):
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            "CREATE TABLE usage_ledger ("
            " day TEXT, provider TEXT, account TEXT, model TEXT,"
            " requests INTEGER, PRIMARY KEY (day, provider, account, model))"
        )

    def _write_many(self, statements):
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            for sql, params in statements:
                # Only the ledger INSERT matters here; the prune DELETE and the
                # cost-source UPDATEs are no-ops against this small table.
                if sql.startswith("INSERT INTO usage_ledger"):
                    self._conn.execute(
                        "INSERT INTO usage_ledger(day, provider, account, model, requests)"
                        " VALUES(?,?,?,?,?)"
                        " ON CONFLICT(day, provider, account, model) DO UPDATE SET"
                        " requests=requests+excluded.requests",
                        params[:5],
                    )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def count(self, day: str) -> int:
        row = self._conn.execute(
            "SELECT requests FROM usage_ledger WHERE day=?", (day,)
        ).fetchone()
        return 0 if row is None else row[0]


def test_memory_only_buffer_keeps_the_cutoff_day_and_drops_the_day_before():
    """The boundary is the persisted one: day == cutoff stays, day < goes."""
    st = state_mod.InMemoryState()
    st._ledger_pruned_day = None
    cutoff = state_mod.ledger_cutoff_day()
    st._ledger_buffer[(_day_shift(cutoff, -1), "p", "", "m")] = _bucket(requests=1)
    st._ledger_buffer[(cutoff, "p", "", "m")] = _bucket(requests=2)
    st._ledger_buffer[(_day_shift(cutoff, 1), "p", "", "m")] = _bucket(requests=3)

    st.flush_usage()

    assert {key[0] for key in st._ledger_buffer} == {cutoff, _day_shift(cutoff, 1)}


def test_the_stored_prune_uses_the_same_cutoff_as_the_buffer(monkeypatch):
    """One source of truth: the DELETE parameter is ledger_cutoff_day()."""
    cutoff = "2026-06-01"
    monkeypatch.setattr(state_mod, "ledger_cutoff_day", lambda: cutoff)
    seen = {}

    class _Store:
        def _write_many(self, statements):
            seen["stmts"] = statements

    st = state_mod.InMemoryState()
    st._ledger_pruned_day = state_mod.utc_day()
    st.record_ledger("p/m", requests=1)
    st.attach_billing_ledger(_Store())
    st.flush_usage()

    deletes = [params for sql, params in seen["stmts"] if sql.startswith("DELETE")]
    assert deletes == [(cutoff,)]


def test_the_buffer_is_pruned_once_per_day_not_every_tick():
    """A tick costs one string compare; the rescan waits for the next UTC day."""
    st = state_mod.InMemoryState()
    st._ledger_pruned_day = None
    st.flush_usage()
    assert st._ledger_pruned_day is not None

    # Insert directly, bypassing record_ledger, to detect an unnecessary scan.
    cutoff = state_mod.ledger_cutoff_day()
    stale = (_day_shift(cutoff, -1), "p", "", "m")
    st._ledger_buffer[stale] = _bucket(requests=1)
    st.flush_usage()
    assert stale in st._ledger_buffer


def test_rows_inside_retention_survive_repeated_flushes():
    """Preservation: a normal row is never dropped by the retention prune."""
    st = state_mod.InMemoryState()
    st._ledger_pruned_day = None
    today = state_mod.utc_day()
    st.record_ledger("p/m", requests=1, prompt=2, completion=3, total=5, cost=0.5)

    for _ in range(5):
        st.flush_usage()

    rows = st.usage_ledger_rows()
    assert len(rows) == 1
    assert rows[0]["day"] == today
    assert rows[0]["requests"] == 1
    assert rows[0]["total_tokens"] == 5


def test_failed_flush_is_recovered_without_double_counting(tmp_path):
    """A failed write commits nothing, so the retry counts the row once."""
    st = state_mod.InMemoryState()
    st.attach_billing_ledger(_FailingStore())
    st.record_ledger("p/m", requests=1, prompt=2, completion=3, total=5)
    st.flush_usage()
    assert st.usage_write_error is not None
    assert len(st._ledger_buffer) == 1, "the failed batch went back to the buffer"

    store = _RecordingStore(tmp_path / "ledger.db")
    st.attach_billing_ledger(store)
    st.flush_usage()

    assert st.usage_write_error is None
    assert st._ledger_buffer == {}
    assert store.count(state_mod.utc_day()) == 1, "recovered exactly once"


def test_failed_flush_drops_rows_older_than_the_cutoff(tmp_path):
    """The re-merged batch is filtered by the same cutoff, not merged whole."""
    st = state_mod.InMemoryState()
    st._ledger_pruned_day = state_mod.utc_day()  # today's prune already ran
    cutoff = state_mod.ledger_cutoff_day()
    st._ledger_buffer[(_day_shift(cutoff, -1), "p", "", "m")] = _bucket(requests=7)
    st.attach_billing_ledger(_FailingStore())

    st.flush_usage()

    assert st._ledger_buffer == {}, "an out-of-retention row is not kept on failure"


def test_a_failed_transaction_commits_nothing(tmp_path):
    """The no-double-count premise: the writer rolls the whole batch back."""
    ledger = state_mod.BillingLedger(tmp_path / "billing.db")
    day = state_mod.utc_day()
    with pytest.raises(sqlite3.OperationalError):
        ledger._write_many([
            ("INSERT INTO usage_ledger(day, provider, account, model, requests)"
             " VALUES(?,?,?,?,?)", (day, "p", "", "m", 1)),
            ("THIS IS NOT SQL", ()),
        ])
    rows = ledger._conn().execute(
        "SELECT requests FROM usage_ledger WHERE day=?", (day,)
    ).fetchall()
    assert rows == []


def test_delayed_writer_cannot_restore_a_day_pruned_while_it_waited(monkeypatch):
    st = state_mod.InMemoryState()
    st.flush_usage()
    expired = _day_shift(state_mod.ledger_cutoff_day(), -1)
    monkeypatch.setattr(state_mod, "utc_day", lambda: expired)
    st.record_ledger("p/m", requests=1)
    assert not st._ledger_buffer
