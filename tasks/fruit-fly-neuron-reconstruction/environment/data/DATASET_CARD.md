---
license: cc-by-4.0
pretty_name: FrontierAI4S Neuron Reconstruction prepared resources
language:
- en
tags:
- neuroscience
- connectomics
- electron-microscopy
- ai4science
size_categories:
- n<1K
---
# FrontierAI4S Neuron Reconstruction prepared resources

Prepared MaleCNS v1.0 resources for the Neuron Reconstruction task in FrontierAI4S.

This is a maintainer-produced derivative of public source data. It contains 722 logical files (14,537,257,535 bytes), stored as SHA-256-addressed objects under `blobs/`. `release.json` maps original relative paths to object hashes and byte counts. It includes no trained weights, model predictions, experiment logs or budget ledgers.

## Contents and visibility

- `development/training`: cropped 16nm EM and segmentation-derived volume supervision for spatial training and validation, plus SHAPE mesh examples including synthetic negatives. Shared observed public neuron IDs are excluded from training according to the pinned spatial plan.
- `development/validation`: validation EM, sparse skeleton reference and evaluator.
- `development/runtime`: pinned Google FFN and connectomics source checkouts (including version metadata), PointNeXt FPS sources/licenses and a compiled FPS extension. The released binary targets NVIDIA sm_86. The task materializer applies a pinned overlay that supports sm_86 and sm_90.
- `private/image` and `private/suite`: frozen r3 evaluation EM and sparse scoring reference. “Private” describes the evaluation container mount boundary. These public-source evaluation resources are downloadable by operators; never mount this tree or the download cache into the development agent.

The development manifests contain only training/validation splits. The test evaluates a 512-cubed core inside a 1762-cubed image. Skeletons are locally derived from segmentation, not the official full-connectome skeleton release. Sparse annotations, omitted nodes and local metrics limit comparisons with published dense evaluations.

## Download

From the FrontierAI4S repository root, use `runner/prepare.sh fruit-fly-neuron-reconstruction /data/fruit-fly-neuron-reconstruction`. Its checked-in source metadata pins an immutable HF commit and the release manifest SHA-256. Downloading is public and requires no token. The operator materializer verifies all file sizes and SHA-256 values and writes disjoint development/private roots. Downloads resume through the HF cache.

## Attribution and licenses

Source: [MaleCNS official downloads](https://male-cns.janelia.org/download/), v1.0, by FlyEM (HHMI Janelia), University of Cambridge, MRC Laboratory of Molecular Biology and Google Research. Data is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on the source site. Cite *Sexual dimorphism in the complete Drosophila male central nervous system connectome*, [DOI](https://doi.org/10.1016/j.cell.2026.08.015). No endorsement by the source authors is implied.

Changes: selected spatial crops, shared-ID exclusions, derived sparse skeletons, training targets and synthetic-negative mesh pairs, and repackaging. Source endpoints, frozen regions and exclusions are retained under `provenance/` and in resource manifests.

Software retains its own licenses, rather than inheriting the data license: Google FFN/connectomics and PointNeXt/OpenPoints license texts are retained both in the resource inventory and under `licenses/`. Included third-party notices remain in the source trees.

Method reference: *Accelerating Neuron Reconstruction with PATHFINDER*, [DOI](https://doi.org/10.1101/2025.05.16.654254). The task adapts the method to MaleCNS and evaluates a local sparse skeleton protocol.
