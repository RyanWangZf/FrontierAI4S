# Weather Forecasting

Probabilistic forecasts help forecasters judge how likely extreme weather is and when to issue early warnings. In this task, an agent trains and improves a WeatherNext 2 model from scratch. The model takes two snapshots of the atmosphere six hours apart and produces a 56-member ensemble at 12-hour intervals through day 15 on a global 721 × 1440 grid.

## Data

The task uses ERA5 and ARCO-ERA5 under Copernicus terms, WeatherBench HRES-fc0 under CC BY 4.0, and a frozen NOAA IBTrACS snapshot under its source terms. The prepared release includes source notices and licenses. [Prepared Hugging Face dataset](https://huggingface.co/datasets/openssi-dev/frontierai4s-probabilistic-global-weather) · [Dataset license notices](https://huggingface.co/datasets/openssi-dev/frontierai4s-probabilistic-global-weather/blob/main/LICENSES.md) · [IBTrACS source snapshot](https://huggingface.co/datasets/openssi-dev/frontierai4s-probabilistic-global-weather-sources)

The agent receives 32 training windows from 2017–2020 with training-only normalizers and cyclone labels. Four 2021 dates include context and truth for development evaluation and model selection. The held-out test set covers eight 2022 dates and is private to the verifier during a run.

Run `runner/prepare.sh` to download the pinned release and verify each archive and extracted file. The data guide covers storage, download scopes, and upstream reconstruction. [Data preparation](environment/data/MATERIALIZE.md)

## Workspace

- `/workspace/baseline/starter/` contains a budgeted reproduction of the WeatherNext 2 training method. Its eleven-stage, 580-update recipe starts from random weights and exports a portable model within the task budget. It includes reference results by variable, level, and lead. [Starter recipe](environment/baseline/starter/README.md)
- `/workspace/references/` describes WeatherNext 2, GenCast, the pinned model and metric code, and the related literature. [References](environment/references/README.md)
- `/workspace/evaluation/` runs the development evaluation on the four 2021 dates using the verifier's scoring code. Use `/workspace/research/` for runs and checkpoints. [Development evaluation](environment/evaluation/README.md)
- Publish the model under `/workspace/submission/`. Its `infer.sh` must implement the continuation interface and run after relocation. [Submission contract](environment/contract.md)

## Evaluation

The verifier runs the submitted model offline with context frames only, then scores its 56 forecasts per date against held-out observations and analyses. Empirical continuous ranked probability score (CRPS) measures how closely the forecast distribution matches what happened. The verifier divides CRPS by training-only standard deviations and averages across dates, pressure levels, and leads within each variable, then gives the ten weather variables equal weight. The raw reward is `1 / (1 + mean normalized empirical CRPS)`. Lower CRPS gives a higher reward. The verifier also reports precipitation, extremes, spatial, spectral, and cyclone diagnostics. [Verifier](tests/README.md)

| Reference | Raw reward |
| --- | ---: |
| Trivial control | 0.741 |
| Starting recipe (WeatherNext 2 architecture · 580 updates) | 0.681 |
| Frontier reference (WeatherNext 2) | 0.837 |

The references use the same test set and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5, and the best possible raw reward of 1 to 1.

## Running

Set up the runner and agent, then run from the repository root. [Evaluation setup](../../EVALUATING.md)

```bash
runner/prepare.sh probabilistic-global-weather /data/probabilistic-global-weather
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=task VERIFY_GPU_IDS= runner/run.sh probabilistic-global-weather
```

The task allocation uses eight H100 GPUs. For direct Docker runs and upstream data preparation, see the [standalone guide](environment/data/RUNNING.md).

## Limitations

The reduced training slice and eight test dates limit conclusions about performance across seasons and rare events. The primary score measures individual forecast distributions. Spatial structure and cyclone tracks are assessed in separate diagnostics.

## Citation and licenses

WeatherNext code is Apache-2.0. Preserve the upstream code notice and attribution. The code license does not relicense ERA5/ARCO-ERA5, WeatherBench HRES-fc0, or NOAA IBTrACS. [WeatherNext code license](environment/weathernext/wn2/LICENSE.weathernext-code) · [WeatherBench-X](https://github.com/google-research/weatherbenchX) · [Data citations and source terms](environment/data/dataset-card.md#sources-licenses-and-citations)

The evaluation follows the WeatherNext 2 method and draws on GenCast (Price et al.), WeatherBench 2 (Rasp et al.), ERA5 (Hersbach et al.), and NOAA IBTrACS (Knapp et al.). [WeatherNext 2 paper](https://arxiv.org/html/2506.10772v1) · [GenCast paper](https://doi.org/10.1038/s41586-024-08252-9) · [WeatherBench 2 paper](https://doi.org/10.1029/2023MS004019) · [IBTrACS dataset citation](https://doi.org/10.25921/82ty-9e16)
