# Usage ledger retention

The usage ledger keeps one row per UTC day, provider, account label and model.
Both copies of that row, the stored table and the in-memory flush buffer, are
pruned at the same 400-day cutoff.

## One cutoff

`llmproxy.state.ledger_cutoff_day()` returns the oldest day the ledger keeps:

```python
(datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(days=400)).isoformat()
```

The stored flush deletes with `WHERE day < ledger_cutoff_day()`, and the buffer
prune drops keys with `day < ledger_cutoff_day()`. ISO day strings compare in
calendar order, so the two agree exactly. A row on the cutoff day is kept by
both. A row one day older is dropped by both.

## The two buffer paths

- **No writable store** (`InMemoryState` with no billing ledger). The buffer is
  the ledger, so `flush_usage` prunes it and returns. Without this the buffer
  grows forever.
- **A failed write.** The batch goes back to the buffer, but rows older than the
  cutoff are dropped as they are merged. Without this a persistently failing
  database grows the buffer by one row per key per day.

Rows inside retention are never dropped. There is no count cap: the only thing
removed is what the stored prune would have removed anyway.

## Why a failed flush cannot double-count

`BillingLedger._write_many` and `SharedState._write` both wrap the whole batch
in one `BEGIN IMMEDIATE ... COMMIT` and roll back on error. A failed flush
commits nothing, so putting the batch back cannot add a row the table already
holds. Pruning old rows from that batch cannot double-count either: those rows
are outside retention, and a successful flush would have deleted them.

## Cost

The timer scans the buffer once per UTC day. It updates the cutoff and day
under the buffer lock. A request that was waiting for that lock compares its
day with the cached cutoff before recording the observation. A failed write
checks the cutoff again before restoring its batch. Neither path can restore
a day the timer already removed.

## Tests

```
pytest -q tests/test_usage_retention.py
```

Covers the cutoff boundary, one-cutoff-for-both-writes, once-per-day pruning,
preservation inside retention, recovery without double-counting, the failed
batch filter, and the atomic-write premise.
