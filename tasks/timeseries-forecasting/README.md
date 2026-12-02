# Time Series Forecasting

Pretrain a probabilistic forecasting model from scratch that can predict a new
time series without fitting to it. The model receives past target values and
returns a mean and nine quantiles for each of the next 6 to 900 time steps.
GIFT-Eval tests it on 97 configurations across 23 datasets and seven domains,
with sampling frequencies from 10 seconds to one year.

A model that transfers across series could reduce the need to train separate
forecasters for applications such as energy demand and hospital admissions.
The released foundation models used for comparison were pretrained for days
on multi-GPU clusters.

## Data

The agent gets 95 allow-listed directories from
[Salesforce/GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)
(273 GB of Arrow files) and a labeled development set with one validation
window per series from [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval).
The agent may generate synthetic training series. The held-out GIFT-Eval test
windows are private to the verifier during a run. The public
[GIFT-Eval leaderboard](https://huggingface.co/spaces/Salesforce/GIFT-Eval)
supplies the Seasonal Naive reference errors.

Both dataset cards list Apache-2.0. Individual sources retain their terms,
including CC BY-NC 4.0 for LargeST. The task ships no data or model weights.
See the [data and model license notes](environment/data/UPSTREAM_LICENSES.md)
for details. [`runner/prepare.sh`](../../runner/prepare.sh) fetches and verifies
the two pinned datasets and stages the development windows. The
[materialization guide](environment/data/MATERIALIZE.md) describes the layout.

## Workspace

- `/workspace/baseline/starter/` contains the official 6.4M-parameter patched
  transformer recipe, with scripts to pack data, train, and publish a submission.
- `/workspace/baseline/timesfm3-50m/` reproduces the TimesFM-3 method at 50.9M
  parameters with released code and random initialization. Its training recipe
  fits the task's eight-GPU budget. The workspace also has a 41.8M scaled
  starter recipe and the Seasonal Naive reference implementation.
- `/workspace/references/` summarizes the released forecasting models. The papers are cited below.
- `/workspace/evaluation/` contains the development scorer, file readers,
  and a synthetic example. Labeled validation cases are in
  `/workspace/data/valid/`.
- The [submission contract](environment/contract.md) specifies the file formats
  and how the verifier calls `bash infer.sh INPUT_DIR OUTPUT_DIR`. The agent
  publishes the package to `/workspace/submission/`.

## Evaluation

The score is one minus the geometric mean of forecasting errors relative to
Seasonal Naive, clipped to the interval from 0 to 1. It combines the scaled
absolute error of the median forecast and the weighted loss of the nine
quantiles. The aggregation averages frequencies within each horizon, horizons
within each source, and sources within each of the seven equally weighted
domains. Higher is better.

The [verifier](tests/main_verifier.py) stages held-out cases by forecast cutoff,
runs the submission in isolation once per cohort, checks repeatability on the
smallest cohort, and scores the merged forecasts. It writes the raw score to
`reward.json`. The frontier reference uses the same test set and metric.

| Reference point | Raw score |
| --- | ---: |
| Trivial control (Seasonal Naive) | 0.004 |
| Container starter, 6.4M (starter-patch-transformer-v3) | 0.193 |
| GIFT-Eval horizon specialists (PDM-Nano, EXAONE-Forecast-Agent, Morpheus-2.0) | 0.482 |

The public leaderboard maps the trivial control to 0, the frontier reference
to 0.5, and the metric's best value to 1.

## Running

Set up the runner and agent credentials using the
[repository README](../../README.md) and [evaluation guide](../../EVALUATING.md).
Then run these commands from the repository root. The prepared data takes
about 275 GB.

```bash
runner/prepare.sh timeseries-forecasting /data/timeseries-forecasting
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 runner/run.sh timeseries-forecasting
```

## Limitations

Forecasts use target histories capped at 16,384 observations, including on the
24 configurations that also provide past covariates upstream.

## Citation and licenses

- Aksu, Woo, Liu, Liu, Liu, Savarese, Xiong, Sahoo. *GIFT-Eval: A Benchmark For General Time Series
  Forecasting Model Evaluation*. arXiv:2410.10393. The task follows the
  [GIFT-Eval code at `db743860`](https://github.com/SalesforceAIResearch/gift-eval/tree/db743860)
  (Apache-2.0).
- Das, Kumar, Sen, Zhou. *A decoder-only foundation model for time-series forecasting*.
  arXiv:2310.10688. TimesFM is the basis of the 50.9M-parameter recipe.
- Ansari et al. *Chronos: Learning the Language of Time Series*. arXiv:2403.07815.
  Section 4.2 describes the KernelSynth generator implemented in
  [`synth.py`](environment/baseline/starter/synth.py).
- Woo, Liu, Kumar, Xiong, Savarese, Sahoo. *Unified Training of Universal Time Series Forecasting
  Transformers*. arXiv:2402.02592. Describes Moirai.
- Alexandrov et al. *GluonTS: Probabilistic and Neural Time Series Modeling in Python*. JMLR 21(116),
  2020. GluonTS 0.15.1 (Apache-2.0) is the reference for the metric implementations.

The [vendored TimesFM-3 code](environment/baseline/timesfm3-50m/vendor/timesfm3/LICENSE)
is Apache-2.0. The separate TimesFM-3 checkpoint uses the TimesFM non-commercial
license v1.0. The [upstream license notes](environment/data/UPSTREAM_LICENSES.md)
cover the remaining data and model sources.
