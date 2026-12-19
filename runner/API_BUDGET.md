# Cost-budget-constrained autoresearch

Status: implementation in this PR; offline tests included, live pinned-harness
smoke tests still required before treating $200 runs as validated. CLI versions
are recorded, not locked; require compatible flags and telemetry.

## Goal

Add a per-trial USD-denominated agent budget to the existing FrontierAI4S runner,
for Claude Code, Codex, and Antigravity. The recommended $200 experiment compares
agents at the same **total research cost**, including API inference and one H100
rental, so an agent cannot treat local brute-force experiments as free compute.
Do not change tasks, instructions, GPU allocation, submission contracts,
verifiers, or score normalization.

    total_cost(t) = API_equivalent_cost(t) + H100_hourly_rate * elapsed_research_hours

API usage is priced at a pinned public list-price schedule even under subscription
auth. GPU time is the allocated wall clock, NOT measured GPU utilization: waiting,
LLM inference, CPU-only experiments, and idle time all count. Charge from the
budget supervisor's start until research processes have stopped, excluding
preparation, setup outside the supervisor, artifact collection, and the independent
verifier. The default rate is a fixed benchmark convention of $2.50/H100-hour,
not a live quote or an actual cloud bill. Use the same rate and physical H100
type across compared runs; the runner validates GPUS=1 but the operator must
provide an H100. No separate GPU-hour ceiling or GPU allocation change is needed.
Record authentication mode (not credentials), cost convention and price schedule.
The previous API-only mode remains available for ablations and GPU-free smoke tests.

## Interface and termination

Proposed invocation:
```bash
AGENT_KIND=claude-code TOTAL_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
AGENT_KIND=codex TOTAL_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
# API-only ablation:
AGENT_KIND=codex API_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
```

- `TOTAL_BUDGET_USD`: optional finite positive decimal, includes API and GPU rent.
  Requires GPUS=1. `GPU_HOURLY_RATE_USD` defaults to 2.50 in this mode; it must
  be finite and positive. `TOTAL_BUDGET_HEADROOM_USD` overrides the 5% reserve.
- `API_BUDGET_USD`: optional API-only constraint, mutually exclusive with total
  mode. Unset both budgets to preserve existing behavior, including grace.
  Reject invalid values, unsupported agents, missing CLI capabilities, and
  unknown requested-model prices before invoking the model. Do not require an
  exact CLI release. Validate usage schema, counters and reconciliation at runtime;
  each new CLI/accounting behavior still needs a live smoke test before evaluation.
- `HOURS`: optional independent wall-clock constraint. If a budget is set and HOURS
  is unset/empty, run without a research wall-clock limit; do not inject the legacy
  24 h default. If both are explicitly set, stop at the first limit reached. If
  neither is set, preserve the legacy 24 h default. Explicit HOURS must be finite
  and positive. The proposed $200 experiment is total-cost-only, with one H100.
- Supported modes: time-only (HOURS=48), API-only, total-cost-only, and either
  cost mode with an explicitly specified time limit. In cost-only mode ensure Harbor does not silently apply
  its task or default agent timeout: inspect the pinned 0.23.0 timeout path and
  explicitly disable/bypass the research deadline as needed. Do not replace it
  with a large finite magic timeout. Setup/verifier timeouts and infrastructure
  failure detection are separate and remain in place. If the pinned runner cannot
  implement this safely, fail before paid calls rather than silently time-cap it.
  Charge GPU rent continuously during research, including when there are no
  API events. At $2.50/hour the theoretical upper bound is 80 hours before any
  API cost or headroom; no independent wall-clock limit is necessary. Do not
  force spending the entire budget on a failed or stalled run.
- Initial budget mode requires `GRACE_SECONDS=0`: no extra model spend after the
  research cutoff. A future reserved submission allowance must be inside the $200.
- Do not tell the agent the budget or alter its normal research/resume prompts.
- A budget belongs to a trial, not a CLI invocation. All initial calls, resumed
  calls, compaction, retry-related billable usage and any allowed child model calls
  count against it. Never reset on restart, retry or resume; refuse reuse of an
  existing trial name unless ledger continuity is verified.
- Use a conservative, documented stop threshold below the nominal budget (5%
  by default, configurable with `API_BUDGET_HEADROOM_USD` or
  `TOTAL_BUDGET_HEADROOM_USD`) to absorb
  in-flight usage and telemetry delay. Record the threshold and actual observed
  overshoot/undershoot; do not present it as a guaranteed hard cap. No paid calls
  after a budget stop, including finalization calls. An over-budget run is flagged
  and not accepted as a valid $200 result. Missing usage is an accounting failure,
  not zero spend.

## Runner integration

Keep shared configuration in `runner/config.sh`. Resolve the optional budget and
HOURS consistently in `run.sh` and `run_trial.sh` (including the direct trial CLI),
then validate and propagate the budget and pinned price configuration in `runner/run_trial.sh`; check failures directly
rather than relying on exit status from process substitutions. Keep provider-neutral
ledger and stopping policy in a new `runner/harbor_ext/budget.py` (or a small module
with that responsibility). Keep provider-specific accounting/command changes in
`claude_continue.py`, `codex_continue.py`, and `antigravity_continue.py`.

The controller is uploaded by the runner as a standalone Python supervisor in
/tmp, outside the agent's research workspace. It writes one ledger per trial in
Harbor's agent log directory, launches the original CLI commands and monitors
telemetry. This location is not a security boundary against an adversarial agent. Reuse the existing
Harbor execution and artifact collection path: stop the active CLI, prevent its
resume loop, stop remaining research processes, and preserve the last complete
published submission for independent scoring. Do not stop the entire runner before
Harbor has collected the artifacts. Check first invocation as well as every resume;
fail closed if instrumentation cannot attach or stops reporting. Make an explicit
budget termination distinguishable from an infrastructure/CLI error.

Do not introduce a separate research harness or change the agent's permissions,
offline endpoint policy, or normal execution semantics for uncapped trials.
The budget-specific entrypoint patches only Harbor 0.23.0's research timeout
computation; the supervisor implements an explicit HOURS deadline if supplied.
The process supervisor uses Linux child-subreaper support to terminate orphaned
research jobs before Harbor collects the final submission.
Retain the raw usage events, and do not expose credentials or write them to logs.

### Claude Code

Use the existing print-mode stream-JSON invocation with
`--include-partial-messages` in both budget modes. The assistant-block output
counts are placeholders: meter raw `message_start` and cumulative
`message_delta` usage by request ID, and require complete message boundaries.
Price input, output, cache reads, 5m/1h cache writes and applicable US residency
premium using the fixed Anthropic reference rates. If cache write TTL is absent,
conservatively use the 1h reference rate and document the convention.

At each result, reconcile the per-model `modelUsage` token counts against the
complete streamed requests. Match either cumulative session totals or invocation
totals (older CLI behavior). One invocation can emit successive indexed results
when background work completes. Confirm each new segment once and compare
`model_usage_since_last_result` with that segment when the CLI provides it. Confirm
fixtures from the installed CLI, including compaction. Unknown models, missing
streamed usage, or unexplained token discrepancies invalidate the run.
The `total_cost_usd` and `costUSD` estimates are diagnostics only; never
substitute them for the reference calculation. The runner alone owns the
budget: do not pass `--max-budget-usd`, which would impose another pricing
policy. Disable Claude child model agents and fast mode in budgeted modes
because raw streams do not include child output usage.

If interruption leaves complete streamed requests after the last native result
or before the first, their reference cost is retained as an unreconciled estimate. An
unfinished or missing stream invalidates accounting. Hidden compaction or
in-flight billing may still be unobserved; this is best-effort, not an exact
billing cap. The live acceptance must confirm the CLI exposes all required
usage; do not certify a run on synthetic fixtures alone.

### Codex

Keep `codex exec` and `codex exec resume --last` in the existing Harbor adapter.
The documented JSONL stream has `turn.completed.usage`, but one exec can make many
model calls before completing. That event alone cannot bound long-running research.

Use the Codex live rollout JSONL
(`$CODEX_HOME/sessions/.../rollout-*.jsonl`) `event_msg/token_count` schema, and
monitor it while the invocation is running (not just between resumes). If the
installed binary does not provide reliable live accounting, fail closed; the
implementation does not fall back to end-of-turn-only monitoring. Preserve the existing harness and resume semantics.

Use `total_token_usage` deltas with per-thread identity and persisted baselines;
do not sum cumulative snapshots or count the final exec summary again. Check
counter continuity across resume/compaction, and reconcile with the final
`turn.completed` event. Account for cached and uncached input separately, output
(including reasoning tokens, without double-counting), and any cache-write or
other billable fields supported by the pinned version. Price each actual model and
service tier using a versioned explicit rate table, normalized to USD per million
tokens. Reject unknown models, price components or unaccounted reroutes. Budget mode disables Codex multi-agent and fast-mode features; multiple
rollout threads or an observed model reroute invalidate accounting. This is an
experimental difference from the uncapped runner. The pinned price schedule
uses standard rates and 30-minute cache-write pricing; long-context premiums
are applied per observed request. Other retention modes, unobservable model
routing, retry charges or compaction calls absent from CLI telemetry cannot be
reconciled to an invoice.

On crossing the stop threshold, interrupt the running Codex invocation and block
all further resumes, even if it was inside a long tool-use turn. Collect final
usage where possible. Preserve the standard offline feature flags.

### Antigravity CLI

Use `AGENT_KIND=antigravity` with a Gemini API key or a Google OAuth cache
(`AGY_OAUTH_FILE`). The pinned [Gemini Standard rates](https://ai.google.dev/gemini-api/docs/pricing)
cover Neon, Argon, and Hydrogen at all supported CLI effort levels. The ledger
uses the same reference rates for subscription runs. The supervisor meters each completed
[`stream-json` step](https://antigravity.google/docs/cli/headless/),
with cache reads billed separately from input and thinking included in output.
It reconciles the final usage envelope against the live steps, including across
resumes. Missing or conflicting telemetry, changed conversation or model, and
observed subagent or external-tool calls invalidate the ledger. A cutoff may
interrupt an invocation before its result arrives. The ledger then marks native
reconciliation incomplete and in-flight usage uncertain.

### Enforcement boundary

V1 is a telemetry-based, best-effort benchmark budget, not a provider billing
guarantee or protection against a hostile agent with direct model credentials.
A strict hard-dollar cap would require a trusted per-trial API gateway that owns
the upstream credentials, is the only reachable model endpoint, atomically
reserves worst-case cost before forwarding each request, and reconciles actual
usage. Do not add that infrastructure to V1 or claim the guarantee; consider it
separately if exact non-overshoot or adversarial isolation is required. Provider
monthly spend limits can be an extra billing safeguard, not the benchmark ledger.

## Results

Persist `results/NAME/budget.json` and a timestamped `budget-usage.jsonl` (or
equivalent) with the final artifacts, including:
- trial ID, harness/version, model(s), auth mode, pricing version/source;
- requested budget, effective stop threshold, cumulative estimated USD, remaining
  budget, overshoot, and raw/normalized token categories; nullable wall-clock
  limit, constraint mode, actual elapsed research time, API and GPU cost
  subtotals, total estimated cost, allocated GPU hours and fixed hourly rate;
  GPU-only clock checkpoints in the ledger even during long tool calls;
- timestamps, per-call or per-thread accounting identity, stop reason
  (`api_budget`, `total_budget`, `time_limit`, `agent_exit`, `accounting_error`,
  `infrastructure_error`), accounting completeness and estimated budget validity; an explicit
  `inflight_usage_uncertain` flag when a running invocation was interrupted.
  Budget stops preserve the budget stop reason if final accounting fails.
  An interrupted Claude request still missing final usage sets
  `inflight_usage_unreconciled` and leaves `accounting_complete` and
  `budget_valid` false.
  Completeness means emitted events were parsed and reconciled (if a final
  summary is available), not proof that an in-flight request incurred no
  further charge.

Keep `reward.json`, snapshots, and the verifier pipeline unchanged. A stopped
trial still scores the last complete published submission. No package or missing
usage remains an explicit failure; do not fabricate a reward or valid cost.
A later leaderboard can plot reward versus cumulative USD using the usage ledger
and existing snapshot times; no leaderboard changes in this PR.

## Pricing policy and future local inference

The benchmark budget uses a reference cost, not the participant's invoice or
subscription allowance. Provider API list-price equivalent is the hosted-model
reference for both API-key and subscription authentication; record the actual
auth mode and do not claim the reference cost represents subscription credits.
In particular, Codex subscription credit billing has no separate cache-write
charge, while the API can charge for cache writes. A price-equivalent score and
a subscription's actual bill are different metrics. Never invent usage when the
subscription does not expose a required category. Both hosted adapters compute
the benchmark cost independently from raw tokens and fixed first-party API
list prices. Claude native dollar estimates are diagnostic only. OpenAI's
current code uses a 30m cache-write reference price when a nonzero write count
is reported; this is a fixed reference convention, not a claim about actual
retention or invoice. Freeze and disclose this convention in formal results.

Follow-up architecture (not implemented here): separate usage adapters from a
versioned, externally configurable price schedule and the budget controller.
Normalize provider-specific uncached input, cache reads, cache writes with TTL,
output (including reasoning once), other billable usage, model and tier. Pin the
price schedule for a benchmark edition; record raw telemetry and the schedule
identifier, and reconcile native reported cost for diagnostics rather than
silently changing the benchmark prices. Unknown pricing/usage fails closed.

For open-weight models (hosted or self-hosted), FrontierAI4S defines and owns
a fixed reference token price for each exact model ID, informed by publicly
available standard paid OpenRouter prices. OpenRouter is a reference source,
not the pricing authority, required inference provider, or a runtime dependency.
The benchmark maintainers may select a representative reference price and
round or normalize it, with a documented rationale; prices need not equal
any single OpenRouter endpoint's quote. Avoid free endpoints, promotional
prices and transient cheapest-route prices as the reference basis.
Record the exact model ID, benchmark-defined input/output rates (USD per
million tokens), pricing edition, reference sources and their observation date,
and the rationale. Freeze the approved values for the benchmark edition;
do not automatically update or fetch prices during a run. Models absent from
OpenRouter may receive a benchmark-defined price with an explicit rationale
and source evidence. No OpenRouter inference requests are required.

Use server-side per-request token telemetry, counting reasoning output exactly
once. To avoid making physical KV-cache capacity or eviction a scoring variable
for open-weight models, the default reference policy prices all prompt tokens
at the uncached input rate; log actual cache hits separately. A future
standardized logical caching policy may enable benchmark-defined reference
cache discounts only when it is independent of the serving infrastructure.
Apply the same open-weight policy to hosted and local runs. Reject models
without an explicitly approved reference price; do not infer prices at runtime.

Charge only the existing allocated research H100 time in addition to reference
token spend, not separate serving GPU rent. Record serving GPU type/count,
runtime, latency, quantization, batching and throughput for reproducibility, not
as additional budget charges. Faster inference can still reduce the research
H100 occupancy cost; a token reference isolates price, not all latency effects.
These are future backend additions. The implemented adapters use the hosted
Claude, Codex, and Gemini pricing tables.

## Acceptance

1. Offline tests for configuration and exact ledger arithmetic, cached input,
   reasoning-token non-double-counting, repeated cumulative events, resumes,
   compaction, subagent behavior, malformed/truncated logs, unknown pricing,
   partial/missing usage, and trial isolation.
2. Mock a long active invocation: the controller observes the threshold before
   exec completion, stops it, blocks subsequent resumes, preserves the last
   submission, and still invokes normal collection and verification.
3. Verify uncapped runs produce their original commands and behavior, including
   grace and the legacy 24 h default when neither constraint is configured.
   Verify cost-only runs have no hidden research timeout, either cost mode with
   HOURS stops at the first limit, and direct `run_trial.sh` invocation resolves
   constraints consistently. Mock a long tool call with constant API spend and
   ensure the increasing GPU rent triggers total-budget cutoff for both harnesses.
   Reject invalid constraints and unsupported budgeted setups before paid calls.
4. Run the existing GPU-free `runner/selftest.sh` with each harness and a small
   budget (e.g. $0.25–$1 selected to allow the fixture to publish before cutoff).
   Explicitly test cost-only mode rather than inheriting selftest.sh's default HOURS.
   Also run a deterministic forced cutoff and confirm the expected stop reason,
   no later model invocation, complete accounting, and reward 1 when a package
   exists. Then run a real one-H100 task under a modest total budget for each
   harness; verify the clock, combined cutoff, preserved submission and verifier
   outcome. The GPU-free selftest intentionally covers API-only, not GPU rent.
   Record real CLI versions and usage logs; no full 20-task experiment.
5. Document remaining telemetry delay and any observed overshoot. If a live test
   cannot demonstrate reliable accounting, keep the budget feature unaccepted
   rather than calling it a hard cap.

## References

- [Claude Code CLI reference](https://code.claude.com/docs/en/cli-reference)
- [Claude Agent SDK cost tracking](https://code.claude.com/docs/en/agent-sdk/cost-tracking)
- [Claude raw streaming events](https://code.claude.com/docs/en/agent-sdk/streaming-output)
- [Anthropic model prices](https://platform.claude.com/docs/en/about-claude/pricing?v=20261011)
- [Codex non-interactive JSONL mode](https://learn.chatgpt.com/docs/non-interactive-mode)
- [Codex app-server protocol](https://learn.chatgpt.com/docs/app-server)
- [Codex token accounting notes](https://github.com/openai/symphony/blob/main/elixir/docs/token_accounting.md)
- [OpenAI API spend settings and enforcement delay](https://help.openai.com/en/articles/9186755-managing-projects-in-the-api-platform)

## Optional reference rates for compatible streaming usage

The Python ledger accepts a trusted pricing dictionary in
`cfg["profile"]` for Claude Code API-only accounting. For example:

```json
{"model":"model-fixture","base_url":"https://example.org/anthropic","edition":"test","source":"synthetic","input":"2","output":"5"}
```

Rates are positive decimal strings in USD per million tokens. Input, cache
reads and cache writes use the input rate. Output uses the output rate.
The exact model ID must match the stream and final usage report. The ledger
records the rate source and edition. This accounting interface does not
configure network routing or credentials. Use it only with a trusted
launcher that matches the profile to the provider and the actual model.
