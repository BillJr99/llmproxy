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
- **On a day the report covers, the organization-wide figure is assumed to
  overlap llmproxy's own spend** (the larger counts, not the sum), because the
  report cannot be split by caller. This never drops llmproxy's spend but can
  under-count other organization traffic the report has not caught up with.
  Reopen if the budget must also cover traffic from other machines precisely;
  that needs per-key or per-project cost reports. The settle window
  (`REPORT_SETTLE_S`, 24 h) is fixed; reopen if a provider's report is seen
  lagging more than a day, and make it configurable per provider.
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
