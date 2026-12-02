# Neuron Reconstruction

Tracing neurons through electron microscopy volumes is a first step in mapping
the brain's connections. Automated traces can split one neuron into fragments
or merge separate neurons. Correcting those errors is a major cost of building
connectomes.

The agent receives 16 nm electron microscopy images and training labels from
the male fruit-fly central nervous system (MaleCNS). It trains and submits one
checkpoint each for FFN segmentation, SENSE merge proposals and SHAPE merge
decisions. The model architectures and inference protocol are fixed.

## Data

The prepared release uses MaleCNS v1.0 under CC BY 4.0. It supplies labeled
training volumes, SHAPE mesh examples and a separate development image with
sparse skeletons for evaluation. The spatial splits use shared neuron ID
exclusions. The held-out image and scoring references are private to the
verifier during a run. Operators can download both splits from the public
release. [MaleCNS source](https://male-cns.janelia.org/download/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-fruit-fly-neuron-reconstruction).

The preparation runner downloads the pinned release, verifies each file's size
and hash, and writes separate development and verifier directories.
[Preparation runner](../../runner/prepare.sh),
[materialization guide](environment/data/MATERIALIZE.md).

## Workspace

The starting recipe reproduces the state-of-the-art PATHFINDER method under
the task's fixed protocol and trains within the research budget. The agent
gets training and export commands, an editable copy of the implementation,
and reference model configurations, source pins and paper links. It trains
fresh weights from the supplied supervision. [Starting recipe](environment/baseline/pathfinder-fast/README.md),
[reference models and papers](environment/references/README.md).

Development evaluation uses the visible validation image and sparse skeletons.
The agent keeps a package with the three checkpoints, their configuration and
hashes in `/workspace/submission`. [Development evaluation](environment/evaluation/README.md),
[submission contract](environment/contract.md).

## Evaluation

Native SHAPE normalized expected run length (nERL) measures how far a trace
can follow the same neuron correctly before a split, merge or omission.
Higher is better, with a best possible value of 1. The verifier validates
the three checkpoints, runs trusted inference from the raw image, and scores
the SHAPE-merged reconstruction against sparse reference skeletons in the
archived 512³ MaleCNS core. [Verifier entry point](tests/test.sh).

| Reference point | Raw nERL, rounded to three decimals |
| --- | ---: |
| Trivial control, no-image 12-voxel grid | 0.001 |
| Starting recipe, FFN starter (ff-r1) | 0.000 |
| Frontier reference, BANIS+ (released MedNeXt-L) | 0.000 |

The raw values in scientific notation are 1.455 × 10⁻³, 2.215 × 10⁻⁵ and
1.744 × 10⁻⁵, respectively. The frontier reference is the strongest existing
model reference, scored on the same test set and metric. The leaderboard maps
the trivial control to 0, the frontier reference to 0.5 and the metric's best
value to 1.

## Running

From the repository root, set up and authenticate the runner, then prepare the
data and start a 48-hour research run. [Runner setup](../../README.md),
[evaluation guide](../../EVALUATING.md).

```bash
runner/prepare.sh fruit-fly-neuron-reconstruction /data/fruit-fly-neuron-reconstruction
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 runner/run.sh fruit-fly-neuron-reconstruction
```

The default task configuration requests eight H100 GPUs for development and
verification. The verifier has a 12-hour timeout. [Task configuration](task.toml).

## Limitations

The metric uses sparse skeletons in a small test core. Fragmentation can avoid
merge penalties on short traces, so the image-free grid can outscore learned
reconstructions on raw nERL.

## Citation and licenses

Cite *Sexual dimorphism in the complete Drosophila male central nervous system
connectome* for MaleCNS and *Accelerating Neuron Reconstruction with PATHFINDER*
for the method. The reconstruction builds on *High-precision automated
reconstruction of neurons with flood-filling networks* and *Local shape
descriptors for neuron segmentation*. [MaleCNS paper](https://doi.org/10.1016/j.cell.2026.08.015),
[PATHFINDER paper](https://doi.org/10.1101/2025.05.16.654254),
[FFN paper](https://doi.org/10.1038/s41592-018-0049-4),
[local shape descriptors paper](https://doi.org/10.1038/s41592-022-01711-z).

The paper and data protocols and the model references record source roles and
licenses. The runtime bundles retain dependency sources and licenses. The task
does not redistribute the dataset or trained weights in Git.
[Paper and data protocols](upstream/pathfinder/PAPER_PROTOCOLS.md),
[PATHFINDER reference](upstream/pathfinder/paper_reference.json),
[BANIS+ reference](upstream/pathfinder/baseline_reference.json).
