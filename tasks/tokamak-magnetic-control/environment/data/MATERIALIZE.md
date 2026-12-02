# Data preparation

From the repository root, run `runner/prepare.sh tokamak-magnetic-control /data/tokamak-magnetic-control`. The runner creates the data root and writes `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to the task's environment file. Its tokamak recipe needs no dataset download.

The images include the pinned FreeGSNKE machine description and reference currents. The simulator builds its reference equilibria at startup and generates training rollouts on demand. The runner checks the sealed perturbation specification against its checksum before verification. The sealed plant configuration is available only in the verifier image. See the [data inventory](README.md).

The tools used to estimate the randomization ranges stay outside both images. Preparing and running the task uses the bundled machine files and perturbation configuration directly. See the [FAIR-MAST derivation tools](fair_mast/README.md).
