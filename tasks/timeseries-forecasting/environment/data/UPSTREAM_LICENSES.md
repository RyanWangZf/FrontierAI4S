# Upstream licenses

The task redistributes no datasets or pretrained weights. The
[source lock](sources.lock.json) records the pinned revisions. The
[materialization guide](MATERIALIZE.md) explains which sources are fetched.

| Source | Terms |
| --- | --- |
| [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval) at `30841734` | Apache-2.0 on the dataset card, which also specifies "research purposes only in support of an academic paper" |
| [Salesforce/GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain) at `6830b624` | Apache-2.0 on the dataset card, which also specifies "research purposes only in support of an academic paper". Constituent terms apply as described below. |
| [Salesforce/GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval) Space at `a5019972` | The results CSVs have no declared license. The code uses the Space's own terms. |
| [SalesforceAIResearch/gift-eval](https://github.com/SalesforceAIResearch/gift-eval) at `db743860` | Apache-2.0 |
| GluonTS 0.15.1 and StatsForecast 2.1.1 | Apache-2.0 |
| [TimesFM-3 checkpoint](https://huggingface.co/google/timesfm-3.0-pytorch) at `43046b85` | TimesFM non-commercial license v1.0 |
| [TimesFM-2.5 checkpoint](https://huggingface.co/google/timesfm-2.5-200m-pytorch) at `1d952420` | Apache-2.0 |
| [Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2) at `29ec3766` | Apache-2.0 |
| [Chronos-Bolt Base checkpoint](https://huggingface.co/amazon/chronos-bolt-base) at `5d9f166d` | Apache-2.0 |
| `timesfm` and `chronos-forecasting` Python packages | Apache-2.0 |

## Pretraining corpus constituents

Use the individual terms when working with the corpus or releasing artifacts.
LargeST, for example, is non-commercial. The table covers several groups from
the allow-list.

| Directories or group | Terms |
| --- | --- |
| `largest_2017` through `largest_2021` | LargeST data is CC BY-NC 4.0. Its code is MIT. [LargeST](https://github.com/liuxu77/LargeST) |
| `extended_web_traffic_with_missing` and `kaggle_web_traffic_weekly` | CC BY 4.0 via the [Monash archive](https://huggingface.co/datasets/Monash-University/monash_tsf). The archive describes its intended use as research. |
| `m5`, `favorita_sales`, `favorita_transactions`, `godaddy` | Kaggle competition terms apply. Redistribution terms are unresolved. |
| `Q-TRAFFIC`, `alibaba_cluster_trace_2018`, `china_air_quality`, `kdd2022`, `ideal` | Research-use terms or no stated license |
| `PEMS03`, `PEMS04`, `PEMS07`, `PEMS08`, `PEMS_BAY`, `LOS_LOOP` | PeMS registration is required. |
| Other directories, including Azure VM traces, residential load and PV, wind farms, and London smart meters | Terms include CC BY 4.0 and other permissive licenses. Consult each source's terms. |

Moirai checkpoints trained on GiftEvalPretrain are released under CC BY-NC 4.0.

The [TimesFM-3 source license](../baseline/timesfm3-50m/vendor/timesfm3/LICENSE)
covers the vendored code. The task's [synthetic generator](../baseline/starter/synth.py)
implements the KernelSynth method from the Chronos paper.
