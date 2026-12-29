# Replay every strict dev improvement

Use this optional post-hoc command after research and normal scoring finish. It answers
“what test score did the best dev candidate so far achieve at each change?”
It does not change the default evaluation policy or choose a winner by test score.

## Prepare one comparable series

Freeze a JSON manifest before inspecting test results. Supply all observations for
one run, task, metric, and dev panel. Use separate manifests for different splits,
sample counts, seeds or protocols. The producer must establish comparability and
bind each observation to the exact evaluated package. The runner can validate
archive identity but cannot infer these facts from arbitrary agent logs.

Example with illustrative hashes (replace both IDs and hashes from the corresponding
`results/NAME/submissions/ID/metadata.json` files). Use the run directory name and
the exact value in its `task` file.

```json
{
  "run": "example",
  "task": "demo",
  "metric": "rmse",
  "direction": "min",
  "panel": "dev-full-seed42-v1",
  "observations": [
    {
      "submission_id": "000001",
      "content_hash": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "cost_usd": 4.25,
      "dev_score": 0.37
    },
    {
      "submission_id": "000003",
      "content_hash": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "cost_usd": 11.80,
      "dev_score": 0.31
    }
  ]
}
```

Use cumulative spend when each dev result became available. Do not match packages
by nearest timestamp or cost. A missing archive, mismatched hash or ineligible
observation rejects the manifest before verification. Normal research eligibility
applies, including explicit final packages and excluding grace submissions.
No final or grace entry is appended automatically.

## Preview, replay and report

From the repository root with the original EVAL_ROOT, task data and verifier
environment, keep the manifest unchanged between steps.

```bash
root="$EVAL_ROOT/results/example/submissions"
python3 runner/dev_best.py "$root" series.json > plan.json
bash runner/score_submissions.sh example dev-best series.json
python3 runner/dev_best.py "$root" series.json --report > report.json
```

The preview needs no GPU. It sorts by ascending spend, keeps the strongest
score at each spend (lowest numeric ID breaks ties), then keeps the first point
and every strict improvement according to `min` or `max`. There is no budget grid.
Equal scores at later spends add no point. Selection never uses test scores.

- `events` preserves each selected observation. Its `evaluation_id` identifies
  the archive supplying the result. Identical content within the run shares
  one evaluation, preferring the lowest ID with a valid completed research result.
  Only reuse an archive under unchanged test conditions.
- `replay_ids` lists pending distinct packages. The worker recomputes the plan
  under the run lock, checks package bytes before verification and stores attempts
  alongside the numbered submission. Rerun the same command after failures.
  It exits nonzero for pending work. Investigate stale running states before retrying.
- `--report` adds the raw `test_rewards` map or null while pending. Keep these
  results away from research agents. Replay leaves top-level `reward.json` and
  `curve.tsv` untouched. A later ordinary curve rebuild can include newly scored entries.
