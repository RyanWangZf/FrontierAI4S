# Tokamak Plasma Control

A tokamak uses magnetic coils to hold its plasma in shape. Losing control ends the discharge. In this task, an agent develops one controller for a simulated MAST-U-like tokamak. It reads raw magnetic measurements and target descriptors and commands twelve coil voltages at 2 kHz across seven scenarios, including a plasma-current ramp and an unannounced pressure drop. The task measures how well a controller maintains the required shape when the plant varies.

## Data

The simulator uses the pinned FreeGSNKE machine description and reference currents under LGPL-3.0. Its randomization ranges draw on FAIR-MAST measurements from UKAEA, licensed under CC BY-SA 4.0. The agent generates training rollouts in the simulator and can evaluate on all seven scenarios with three development seeds per scenario. The held-out test set is available only to the verifier during a run. See the [machine data](environment/data/README.md) and [FAIR-MAST archive](https://www.ukaea.org/service/fair-mast/).

The machine files ship with the task. `runner/prepare.sh` writes the task's data configuration and requires no dataset download. See the [data preparation guide](environment/data/MATERIALIZE.md).

## Workspace

- The starter reproduces parts of the published reinforcement-learning approach, including an asymmetric actor-critic and domain randomization. The five-hour recipe trains a residual soft actor-critic policy on top of Shape VC within the 48-hour budget. It also supports learning from PID demonstrations. See the [starter training recipe](environment/baseline/starter/README.md).
- Shape VC, the deployable full-shape virtual-circuit controller, ships alongside the PID and hold-current controllers. See the [reference controllers](environment/baseline/README.md), [simulator code](environment/tokagym) and [paper notes](environment/references/README.md).
- Run development replays on the visible plant and submit one controller package with a resident inference process. See the [development evaluator](environment/evaluation/README.md) and [submission contract](environment/contract.md).

## Evaluation

The verifier checks the sealed input checksum and replays the submitted controller on 105 episodes across seven scenarios with fifteen perturbation seeds each. The raw score is the fraction of scheduled episodes that succeed. The controller must keep the plasma for the full episode within coil-current limits. After settling, mean boundary-shape, gap and lower X-point height errors must each be at most 1 cm, and mean relative plasma-current error at most 3%. An invalid package or median policy computation above 0.5 ms per step scores zero. See the [verifier entry point](tests/test.sh), [evaluator](environment/evaluation/harbor_verify.py) and [metric specification](environment/evaluation/METRICS.md).

| Reference point | Controller | Raw score |
| --- | --- | ---: |
| Trivial control | Hold current | 0.000 |
| Starting recipe | Shape VC | 0.305 |
| Frontier reference | Shape VC | 0.305 |

Shape VC serves as both the starting controller and the strongest existing reference on the same held-out test set and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the best possible raw score to 1.

## Running

From the repository root, after the [runner setup](../../EVALUATING.md):

```bash
runner/prepare.sh tokamak-magnetic-control /data/tokamak-magnetic-control
export MOUNT_ROOTS="$MOUNT_ROOTS /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=64 AGENT_MEMORY_MB=131072 \
  runner/run.sh tokamak-magnetic-control
```

The development image defaults to the PyTorch `cu126` wheel index. On an
RTX PRO 6000 Blackwell with a CUDA 13.0-capable driver, set
`TORCH_CUDA_INDEX=cu130` when invoking the runner.

## Limitations

The geometry approximates MAST-U, and the randomization draws on measurements from its predecessor, MAST. The simulator prescribes plasma profiles and omits current diffusion and transport.

## Citation and licenses

- Degrave et al., Magnetic control of tokamak plasmas through deep reinforcement learning, Nature 602 (2022).
- Tracey et al., Towards practical reinforcement learning for tokamak magnetic control (2023).
- FreeGSNKE (Amorisco et al., Physics of Plasmas 2024), LGPL-3.0; machine description from its repository.
- Lvovskiy et al., Framework for assessment of magnetic equilibrium controller performance on the MAST Upgrade spherical tokamak, PPCF 67 (2025): the 1 cm / 100 ms requirement.
- Anand et al., Real-time plasma equilibrium reconstruction and shape control for the MAST Upgrade tokamak, Nucl. Fusion 64, 086051 (2024).
- Fishpool et al., MAST-upgrade divertor facility and assessing performance of long-legged divertors, J. Nucl. Mater. 438 (2013): the ±55 kA solenoid range.
- FAIR-MAST (UKAEA), data CC BY-SA 4.0; `environment/data/fair_mast/derived_ranges.json` is derived from it under the same licence.
- Pentland et al., Validation of the static forward Grad-Shafranov equilibrium solvers in FreeGSNKE and Fiesta using EFIT++ reconstructions from MAST-U, Physica Scripta 100, 025608 (2025).
