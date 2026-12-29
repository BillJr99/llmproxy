# Provider usage sources

What each provider itself says about usage, balance, credits or quota. One row per
provider in `llmproxy/providers.json`. Each row gives the date checked. A row marked
`not checked` has no verified endpoint for automatic polling.

| provider | usage endpoint (official, full URL) | key needed | fields returned | unit | scope | reset | official page | date read | status |
|---|---|---|---|---|---|---|---|---|---|
| minimax | https://api.minimax.io/backend/account/token_plan/remains_percent | normal key | current_interval_used_percent, current_interval_total_percent, current_interval_status, end_time, remains_time, current_weekly_used_percent, current_weekly_total_percent, current_weekly_status, weekly_end_time, weekly_remains_time | unknown | key | unknown | https://platform.minimax.io/docs/m-plan/usage-rules | 2026-12-25 | documented |
| atria-asi | none documented | console login | unknown | credits | account | monthly | https://discovery.intern-ai.org.cn/token-plan | 2026-12-25 | none documented |
| typesafe | https://api.typesafe.ai/v1/systemone | normal key | usage.input_tokens, usage.output_tokens | tokens | key | never | https://docs.typesafe.ai/api/system-one | 2026-12-25 | documented |
| kilo | https://ai-gateway.kilo.ai/api/v1 | normal key | usage.input_tokens, usage.output_tokens, usage.cache_write_tokens, usage.cache_hit_tokens, cost_microdollars | tokens | account | never | https://kilo.ai/docs/gateway/usage-and-billing | 2026-12-25 | documented |
| modelscope | none documented | normal key | unknown | requests | account | unknown | https://www.modelscope.cn/docs/model-service/API-Inference/limits | 2026-12-25 | none documented |
| aion-labs | none documented | normal key | unknown | requests | account | unknown | https://www.aionlabs.ai/docs/rate-limits/ | 2026-12-25 | none documented |
| agnes-ai | none documented | console login | unknown | credits | account | monthly | https://wiki.agnes-ai.com/en/docs/tokenplan | 2026-12-25 | none documented |
| xiaomi-mimo | none documented | console login | unknown | credits | account | monthly | https://mimo.mi.com/docs/en-US/quick-start/summary/welcome | 2026-12-25 | none documented |
| openmathmodel | none documented | management key | unknown | unknown | organization | unknown | https://www.openmathmodel.org/ | 2026-12-25 | none documented |
| huggingface | https://huggingface.co/api/organizations/{name}/billing/usage/inference | admin key | requests, cost, input_tokens, output_tokens, cached_input_tokens | unknown | organization | monthly | https://huggingface.co/docs/inference-providers/pricing | 2026-12-25 | documented |
| xai | none documented | management key | unknown | USD | account | unknown | https://docs.grok.com/developers/models | 2026-12-25 | needs_admin_key |
| cloudflare-ai-gateway | https://api.cloudflare.com/client/v4/graphql | management key | count, sum.cost, dimensions.model, dimensions.provider, dimensions.gateway, dimensions.ts | USD | account | unknown | https://developers.cloudflare.com/ai-gateway/observability/analytics/ | 2026-12-25 | documented |
| vercel | https://ai-gateway.vercel.sh/v1/credits | normal key | balance, token_pass.remaining, token_pass.resets_at, total_used | USD | organization | never | https://vercel.com/docs/ai-gateway/sdks-and-apis/rest-api | 2026-12-25 | documented |
| venice | https://api.venice.ai/api/v1/billing/balance | normal key | canConsume, consumptionCurrency, balances.diem, balances.usd, balances.bundledCredits, balances.earnedCredits, diemEpochAllocation | credits | key | monthly | https://docs.venice.ai/api-reference/endpoint/billing/balance | 2026-12-25 | documented |
| opencode-console | https://opencode.ai/inference/go/v1/usage | normal key | usage.rolling.percent, usage.rolling.resetsAt, usage.weekly.percent, usage.weekly.resetsAt, usage.monthly.percent, usage.monthly.resetsAt | unknown | key | monthly | https://opencode.ai/docs/console/go | 2026-12-25 | documented |
| scaleway | none documented | console login | unknown | tokens | project | unknown | https://www.scaleway.com/en/generative-apis/ | 2026-12-25 | none documented |
| ovhcloud | none documented | normal key | unknown | tokens | project | unknown | https://docs.ovhcloud.com/en/guides/public-cloud/ai-machine-learning/ai-endpoints-capabilities | 2026-12-25 | none documented |
| pollinations | https://gen.pollinations.ai/account/balance | normal key | balance, usage | credits | account | unknown | https://gen.pollinations.ai/docs | 2026-12-25 | documented |
| nebius | none documented | console login | unknown | USD | organization | monthly | https://docs.tokenfactory.nebius.com/other-capabilities/billing-new | 2026-12-25 | none documented |
| novita | https://api.novita.ai/openapi/v1/billing/balance/detail | normal key | availableBalance, cashBalance, creditLimit, pendingCharges, outstandingInvoices | USD | account | never | https://docs.novita.ai/api-reference/basic-get-user-balance | 2026-12-25 | documented |
| hyperbolic | https://api.hyperbolic.ai/v2/customer/balance | normal key | balanceCents, maxOverdraftCents | USD | account | never | https://hyperbolic.ai/docs/api-reference/balances/get-the-current-user-or-organization-accounts-balance | 2026-12-25 | documented |
| deepinfra | https://api.deepinfra.com/v1/me/rate_limit | normal key | rate_limit, tpm_rate_limit | requests | key | unknown | https://docs.deepinfra.com/api-reference/account/account-rate-limit | 2026-12-25 | documented |
| gmi | none documented | console login | unknown | unknown | organization | monthly | https://docs.gmicloud.ai/inference-engine/billing/usage | 2026-12-25 | none documented |
| llm7 | none documented | console login | unknown | USD | account | unknown | https://docs.llm7.io/api-reference/introduction | 2026-12-25 | none documented |
| chutes | https://api.chutes.ai/users/me/usage | normal key | unknown (usage summary data, schema not published) | unknown | account | unknown | https://chutes.ai/docs/api-reference/users/ | 2026-12-25 | documented |
| meta-muse | none documented | console login | unknown | USD | account | unknown | https://dev.meta.ai/docs/pricing-rate-limits | 2026-12-25 | none documented |
| anthropic | https://api.anthropic.com/v1/organizations/analytics/usage | admin key | usage.uncached_input_tokens, usage.cache_read_input_tokens, usage.output_tokens, usage.total_tokens, usage.requests | tokens | organization | unknown | https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api | 2026-12-25 | documented |
| gemini | none documented | console login | unknown | requests | project | daily | https://aistudio.google.com/docs/rate-limits | 2026-12-25 | none documented |
| jetstream2 | none documented | console login | unknown | unknown | account | never | https://docs.jetstream-cloud.org/inference-service/api-examples/ | 2026-12-25 | none documented |
| ollama | https://ollama.com/api/balance | normal key | included.balance_usd, included.allowance_usd, included.period.from, included.period.until, purchased.balance_usd | USD | account | monthly | https://docs.ollama.com/api/balance | 2026-12-25 | documented |
| docker-model-runner | none documented | none | unknown | unknown | unknown | never | https://docs.docker.com/ai/model-runner/ | 2026-12-25 | none documented |
| magnitude | none documented | none | unknown | unknown | unknown | never | https://docs.magnitude.dev/llms.txt | 2026-12-25 | none documented |
| junie | none documented | normal key | unknown | credits | account | monthly | https://junie.jetbrains.com/docs/custom-proxies.html | 2026-12-25 | none documented |
| openai | https://api.openai.com/v1/organization/usage/completions | admin key | input_tokens, output_tokens, input_cached_tokens, num_model_requests | tokens, requests | organization | daily buckets | https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/completions/ | 2026-12-25 | documented |
| nous | none documented | console login | unknown | credits | account | unknown | https://portal.nousresearch.com/api-docs | 2026-12-25 | none documented |
| nvidia | none documented | console login | unknown | requests | account | unknown | https://build.nvidia.com/ | 2026-12-25 | none documented |
| google | https://cloudbilling.googleapis.com/v1/billingAccounts/{id} | IAM role | unknown | USD | billing account | monthly | https://docs.cloud.google.com/billing/docs/reference/rest | 2026-12-25 | scope_required |
| cerebras | none documented | console login | unknown | tokens | organization | unknown | https://inference-docs.cerebras.ai/console/usage-monitoring | 2026-12-25 | none documented |
| sambanova | none documented | console login | unknown | requests | account | daily | https://docs.sambanova.ai/docs/en/models/rate-limits | 2026-12-25 | none documented |
| mistral | https://api.mistral.ai/v1/admin/usage | admin key | chat, completion, ocr, audio, start_date, end_date, currency | USD | organization | monthly | https://docs.mistral.ai/admin/admin-api/usage-metrics | 2026-12-25 | documented |
| longcat | none documented | console login | unknown | USD | account | never | https://longcat.chat/platform/docs/APIPayAsYouGo.html | 2026-12-25 | none documented |
| groq | none documented | console login | unknown | USD | organization | monthly | https://console.groq.com/docs/spend-limits | 2026-12-25 | none documented |
| together | https://api.together.ai/v1/org/billing/usage | management key | cost, quantity, unit_price, product_name, billing_period | USD | organization | monthly | https://docs.together.ai/reference/org-billing-usage | 2026-12-25 | documented |
| fireworks | https://api.fireworks.ai/v1/accounts/{account_id}/billingUsage | normal key | serverlessCosts, promptTokens, completionTokens, costNanoUsd | USD, tokens | account | unknown | https://docs.fireworks.ai/api-reference/get-billing-usage | 2026-12-25 | documented |
| cloudflare-workers | https://api.cloudflare.com/client/v4/graphql | management key | sum.requests, sum.neurons, dimensions.model | requests | account | unknown | https://developers.cloudflare.com/analytics/graphql-api/ | 2026-12-25 | documented |
| zhipu | none documented | console login | unknown | credits | account | unknown | https://docs.bigmodel.cn/cn/api/introduction | 2026-12-25 | none documented |
| z-ai | none documented | console login | unknown | credits | account | unknown | https://z.ai/model-api | 2026-12-25 | none documented |
| deepseek | https://api.deepseek.com/user/balance | normal key | is_available, balance_infos.total_balance, granted_balance, topped_up_balance | USD | account | never | https://api-docs.deepseek.com/api/get-user-balance/ | 2026-12-25 | documented |
| cohere | none documented | console login | unknown | requests | account | monthly | https://docs.cohere.com/docs/rate-limits | 2026-12-25 | none documented |
| openrouter | https://openrouter.ai/api/v1/credits | management key | total_credits, total_usage | USD | account | never | https://openrouter.ai/docs/api/api-reference/credits/get-remaining-credits | 2026-12-25 | documented |
| demonroute | none documented | console login | unknown | USD | account | unknown | https://demonroute.com/docs | 2026-12-25 | none documented |
| atlara | none documented | console login | unknown | credits | account | monthly | https://atlara.ai/api-docs-openapi-specification | 2026-12-25 | none documented |
| lunomi | none documented | console login | unknown | USD | account | never | https://lunomi.io/docs | 2026-12-25 | none documented |
| cheaper-inference | https://api.cheaperinference.com/v1/usage/requests | normal key (usage:read scope) | tokens, billed_cost_usd, status, model, latency | USD, tokens | account | unknown | https://www.cheaperinference.com/api-reference | 2026-12-25 | documented |
| bambooed | https://bambooed.ai/v1/billing/usage | normal key | monthly tokens, prepaid credits | tokens, credits | account | monthly | https://bambooed.ai/llms.txt | 2026-12-25 | not checked |
| hopscotch | https://api.hopscotchlabs.ai/v1/balance | normal key | available_balance, settled_balance, outstanding_reservations | USD | workspace | never | https://docs.hopscotchlabs.ai/api-reference/usage/retrieve-the-workspace-balance | 2026-12-25 | documented |
| requesty | https://api-v2.requesty.ai/v1/manage/org/usage | admin key | usage (map of period to usage entry) | USD | organization | unknown | https://docs.requesty.ai/api-reference/endpoint/manage-org-get-usage | 2026-12-25 | documented |
| bai | https://api.b.ai/v1/balance | normal key | personal_balance, team_balance, member_quota_limit, member_quota_used, quota_reset_at | credits | account | 30 days | https://docs.b.ai/llmservice/api/balance/ | 2026-12-25 | documented |
| xkiro | https://api.xkiro.com/v1/usage | normal key | wallet.balance_usd, free_tokens.remaining, windows[].used_pct, subscription.current_period_end | USD | account | monthly | https://docs.xkiro.com/api/usage/ | 2026-12-25 | documented |
| aihubmix | https://aihubmix.com/api/user/self | management key | quota (balance = quota/500000) | USD | account | never | https://docs.aihubmix.com/en/api/Cli | 2026-12-25 | documented |
| teamorouter | https://teamorouter.com/v1/billing/balance | normal key | balance.value | USD | account | never | https://teamorouter.com/docs/open-api | 2026-12-25 | documented |
| tokenharbor | https://tokenharbor.ai/api/cli/free-tier | normal key | plan_used_pct, used_pct, plan_exhausted, exhausted, reset_at | percent | account | 7-day window | https://tokenharbor.ai/docs/api/allowance | 2026-12-25 | documented |
| tokenrouter | https://api.tokenrouter.com/api/management/self/wallet | management key | topUpBalance, voucherEfficientAmount, toppedUpSpent, voucherSpent | USD | account | unknown | https://www.tokenrouter.com/docs/management-api-documentation/ | 2026-12-25 | documented |
| ollama-cloud | https://ollama.com/api/balance | normal key | included.balance_usd, included.allowance_usd, purchased.balance_usd | USD | account | monthly | https://docs.ollama.com/api/balance | 2026-12-25 | documented |
| moonshot | https://api.moonshot.ai/v1/admin/organizations/projects/{pid}/spend_limits | admin key | daily_consume_limit, monthly_consume_limit, total_consume_limit | USD | project | daily/monthly | https://platform.kimi.ai/docs/admin-api/project-spend-limits | 2026-12-25 | needs_admin_key |
| droprouter | not checked | unknown | unknown | unknown | unknown | unknown | https://droprouter.com/docs | 2026-12-29 | not checked |
| trustedrouter | https://trustedrouter.com/v1/credits/summary | normal key | data.remaining | USD | workspace | unknown | https://trustedrouter.com/docs | 2026-12-29 | documented |
| martllm | https://api.martllm.com/v1/analytics?days=30 | normal key | totals.cost_usd, totals.prompt_tokens, totals.completion_tokens, totals.requests | USD, tokens, requests | account | rolling 30 days | https://martllm.com/docs/analytics | 2026-12-29 | documented |
