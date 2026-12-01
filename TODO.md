# TODO

Deferred items, each with the reason it was deferred and what would reopen it.

## Billing and budgets (from the PR 191 reviews)

- **Journal lock wait during a database stall.** `BillingLedger.replay_journal`
  holds the journal file lock while each entry waits on SQLite's busy timeout
  (30 s), and budget reads take the same lock, so during a long SQLite stall a
  sibling worker's budget check can wait behind a replay (measured 2.7 s for a
  3 s stall). It fails safe: requests slow down, spend is never undercounted.
  Deferred because it only happens while the database is stalled. Reopen if
  budget checks are seen waiting in production; the fix is to skip the replay
  when the lock is busy (`LOCK_NB`) and give the replay a short busy timeout.
- **`pending_applied` is never pruned.** It gains one row per journaled entry
  (only spend written while SQLite was failing). Small and harmless. Reopen if
  billing.db grows noticeably; prune ids older than the month being kept.
- **Calls that cross midnight UTC are counted on both days** (billed on day D,
  recorded locally at finish on D+1, and the priced floor holds on D+1). It
  errs high by the cost of those calls only. Reopen if per-day figures are
  used for anything finer than budgets; record the day at request start.
- **A settled day the provider report omits counts only priced spend**, so
  that day's estimates drop. Intended (the report is the bill), but a report
  that lags by more than `REPORT_SETTLE_S` (24 h) would drop them too early.
  Reopen if a provider's report is seen lagging more than a day; make the
  settle window configurable per provider.
- **Body sizing ignores Anthropic `thinking` blocks and Responses `reasoning`
  items** when a reply arrives without usage. The 256-token margin covers short
  ones and reconciliation the rest. Reopen if usage-less replies with long
  reasoning are seen; add those fields to `estimate_output_tokens_from_body`.
- **If both SQLite and the journal cannot be written** (for example a full
  disk), the held amount lives only in that worker's memory: that worker
  refuses budgeted calls, but sibling workers cannot see it and a restart loses
  it. There is no durable place left to record it. Reopen if this is ever
  observed; a shared-memory marker could at least make siblings refuse too.
- **No per-model output limit is known**, so an unmeasured usage-less call
  without `max_tokens` assumes 4,096 output tokens. Reopen when model metadata
  carries maximum output tokens.
