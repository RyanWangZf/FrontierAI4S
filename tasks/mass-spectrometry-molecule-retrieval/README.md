# Mass Spectrum Annotation

Tandem mass spectrometry measures how molecules fragment. Identifying the
molecule behind a spectrum is important for studying metabolites, contaminants,
and other small molecules. For each MassSpecGym spectrum, the model receives
fragment peaks, measurement metadata, and a mass-filtered pool of candidate
structures. It returns a complete ranking of the candidates.

## Data

MassSpecGym v1.5 provides experimental spectra and candidate pools under the
MIT license. The agent gets 194,119 training spectra, 19,429 labeled validation
spectra with candidate pools, and MAGMa fragment supervision for supported
training and validation spectra. It can also train on 2,333,485 MIT-licensed
ICEBERG simulations filtered to exclude held-out structures.
[MassSpecGym source](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym),
[ICEBERG augmentation](https://zenodo.org/records/20671842).

The task reserves all 17,556 held-out spectra for the verifier. During scoring,
the submitted model receives spectra and candidate pools through the inference
interface. Only the trusted grader receives the correct answers. The runner
fetches the checksum-verified prepared release and the private labels at
pinned revisions. [Prepared data](https://huggingface.co/datasets/openssi-dev/frontierai4s-mass-spectrometry-molecule-retrieval),
[private grader labels](https://huggingface.co/datasets/openssi-dev/frontierai4s-mass-spectrometry-molecule-retrieval-evaluation),
[preparation and source details](environment/data/MATERIALIZE.md).

## Workspace

| Path | Contents |
| --- | --- |
| `/workspace/baseline/starter/` | A GLACIER reproduction that trains from scratch within the task budget, with the original Fourier-DeepSets approach as a trainable fallback. [Starter instructions](environment/baseline/starter/glacier/README.md) |
| `/workspace/references/` | Reference model descriptions, papers, pinned source information, and reproduction code. The reference weights are unavailable to the agent. [Reference models](environment/references/README.md) |
| `/workspace/evaluation/` | Validation scores and diagnostics for model selection and error analysis. [Development evaluation](environment/evaluation/README.md) |
| `/workspace/submission/` | The model package the agent publishes, including its inference entry point, configuration, and weights. [Submission contract](environment/contract.md) |

## Evaluation

Top-1 identification accuracy is the fraction of the 17,556 held-out spectra
whose true molecule ranks first. The verifier runs the submitted package
offline. It prefers streaming one spectrum at a time and checks a sample of
rankings again after a cold start. The batch fallback uses 373 isolated
invocations, each with at most one query per exact candidate pool. The grader
compares the rankings with the private labels and reports raw top-1 accuracy
as the reward.

| Reference point | Raw top-1 accuracy |
| --- | ---: |
| Trivial control | 0.076 |
| Starting recipe, GLACIER + original DeepSets (eight independent scratch seeds) | 0.402 |
| Frontier reference, GLACIER no-CF + MIST 4M-aug | 0.478 |

All three reference points use the same held-out test and metric. The frontier
reference is the strongest existing model used for the leaderboard comparison.
The leaderboard maps the trivial control to 0, the frontier reference to 0.5,
and perfect accuracy to 1.

## Running

Set up the runner and agent credentials, and set `HF_TOKEN` to a Hugging Face
token with read access to the private grader labels. Run these commands from
the repository root with `EVAL_ROOT` on a large writable disk.
[Runner setup](../../EVALUATING.md), [repository quick start](../../README.md).

```bash
export EVAL_ROOT=/data/frontierai4s DOCKER=docker
runner/prepare.sh mass-spectrometry-molecule-retrieval "$EVAL_ROOT/data/mass-spectrometry-molecule-retrieval"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=22 AGENT_MEMORY_MB=229376 VERIFY_GPU_IDS= \
  runner/run.sh mass-spectrometry-molecule-retrieval
```

## Limitations

The test measures identification within the MassSpecGym candidate pools. The
score does not measure whether a model can identify molecules absent from the
candidate pool or generalize to other spectral collections.

## Citation and licenses

[Upstream licenses and attribution](environment/baseline/starter/UPSTREAM_LICENSES.md).

- Bushuiev et al., [*MassSpecGym: A benchmark for the discovery and
  identification of molecules*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c6c31413d5c53b7d1c343c1498734b0f-Abstract-Datasets_and_Benchmarks_Track.html),
  NeurIPS 2024 Datasets and Benchmarks.
- Wang et al., [*GLACIER: Rethinking Mass Spectrum Prediction as an Object
  Detection Problem*](https://arxiv.org/abs/2606.29161), 2026.
- Liu et al., [*MassSpecGym in the Wild: Uncovering and Correcting Evaluation
  Pitfalls in AI-Driven Molecule Discovery*](https://openreview.net/forum?id=I1PUDXXYot),
  2026.
- Zaheer et al., [*Deep Sets*](https://proceedings.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html),
  NeurIPS 2017.
- Goldman et al., [*Annotating metabolite mass spectra with domain-inspired
  chemical formula transformers*](https://www.nature.com/articles/s42256-023-00708-3),
  Nature Machine Intelligence 2023.
- Goldman et al., [*MIST-CF: Chemical Formula Inference from Tandem Mass
  Spectra*](https://doi.org/10.1021/acs.jcim.3c01082), Journal of Chemical
  Information and Modeling 2024.
- Wang et al., [*Neural Spectral Prediction for Structure Elucidation with
  Tandem Mass Spectrometry*](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1)
  (ICEBERG).
- Young et al., [*Tandem mass spectrum prediction for small molecules using
  graph transformers*](https://www.nature.com/articles/s42256-024-00816-8),
  Nature Machine Intelligence 2024.
- Dührkop et al., [*SIRIUS 4: a rapid tool for turning tandem mass spectra into
  metabolite structure information*](https://www.nature.com/articles/s41592-019-0344-8),
  Nature Methods 2019.

MassSpecGym code and data are distributed under the MIT license. Preserve the
upstream attribution when publishing results or derived task assets.

