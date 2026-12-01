# TODO

Deferred items, each with the reason it was deferred and what would reopen it.

## Billing and budgets (from the PR 191 reviews)

- **`pending_applied` is never pruned.** It gains one row per journaled entry
  (only spend written while SQLite was failing). Small and harmless. Reopen if
  billing.db grows noticeably; prune ids older than the month being kept.
- **Calls that cross midnight UTC are counted on both days** (billed on day D,
  recorded locally at finish on D+1, and the priced floor holds on D+1). It
  errs high by the cost of those calls only. Reopen if per-day figures are
  used for anything finer than budgets; record the day at request start.
- **On a covered day the organization-wide report is assumed to overlap
  llmproxy's own spend** (the larger counts, not the sum), because the report
  cannot be split by caller. It never drops llmproxy's own priced spend, but
  can under-count other organization traffic the report has not caught up
  with. Reopen if per-key or per-project cost reports become available, so
  other traffic could be added rather than maxed. The settle window
  (`REPORT_SETTLE_S`, 24 h) is fixed; reopen if a provider's report is seen
  lagging more than a day (a settled day's bill would then replace estimates
  too early), and make it configurable per provider.
- **Body sizing ignores Anthropic `thinking` blocks and Responses `reasoning`
  items** when a reply arrives without usage. The 256-token margin covers short
  ones and reconciliation the rest. Reopen if usage-less replies with long
  reasoning are seen; add those fields to `estimate_output_tokens_from_body`.
- **If neither SQLite, the journal nor the unsaved marker can be written**
  (for example a full disk), the held amount lives only in that worker's
  memory: that worker refuses budgeted calls, but sibling workers have no
  shared signal and a restart loses it. There is no durable place left to
  record it. Reopen if this is ever observed.
- **An unreadable marker from a dead worker** is charged a fixed conservative
  $5 per provider named in it (or to `__unreadable_marker__` if none can be
  read). Reopen if markers are ever seen corrupted; the real amounts could be
  kept in a second copy.
- **No per-model output limit is known**, so an unmeasured usage-less call
  without `max_tokens` assumes 4,096 output tokens. Reopen when model metadata
  carries maximum output tokens.
