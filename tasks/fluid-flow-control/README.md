# Flow Control

Flow control can reduce drag and damp unsteady loads. In this task, the agent trains one closed-loop controller with a shared set of parameters for 39 HydroGym flow variants, from cylinder wakes and airfoils in gusts to turbulent channels.

The agent receives flow observations from the simulator and learns to return bounded actuator commands. It submits one checkpoint and the inference code needed to replay the controller.

## Data

The public release mirrors 558 upstream HydroGym files (about 454 GB), including the pinned geometry, grids, configurations and initial flow states for 20 two-dimensional and 19 three-dimensional cases. The upstream data card declares no dataset license. Access and redistribution follow the upstream dataset, solver and asset terms. [Upstream dataset](https://huggingface.co/datasets/dynamicslab/HydroGym-environments) · [Hugging Face mirror](https://huggingface.co/datasets/openssi-dev/frontierai4s-fluid-flow-control) · [Data documentation](environment/data/README.md)

The agent can generate training trajectories and run development evaluation on all 39 known configurations. The verifier replays 26 of those configurations with held-out perturbation seeds kept out of the agent's workspace.

From the repository root, `runner/prepare.sh` uses the task's materializer to fetch the pinned release and verify every file. The prepared data is mounted read-only in both environments. [Preparation guide](environment/data/MATERIALIZE.md)

## Workspace

- `/workspace/baseline/starter/` provides a shared PPO recipe based on HydroGym's published approach. It supports short native training runs within the research budget, resuming the same checkpoint across cases and publishing it for replay. [Starter guide](environment/baseline/starter/README.md)
- `/workspace/references/` contains runnable PPO, DDPG and TD3 specialist recipes and per-case results. The environment also provides the pinned HydroGym simulator, the paper authors' model and loss code, and TD-MPC2 as an optional architecture reference. [Reference guide](environment/references/README.md) · [Specialist results](environment/references/specialists/verified/README.md)
- `/workspace/evaluation/` runs development replays on individual cases or the full suite. `/workspace/research/` holds experiments, and `/workspace/submission/` holds the current checkpoint and inference package. [Development evaluation](environment/evaluation/README.md) · [Submission contract](environment/contract.md)

## Evaluation

The separate verifier runs `tests/test.sh` to replay the submitted controller with frozen weights on 26 cases. For each case it compares the physical outcome, such as drag, lift-to-drag ratio or gust-load error, with the paired zero-control reference. It clips the signed gain to −1 through 1, assigns failed cases −1, averages cases within each of ten flow families, then gives each family equal weight. Harbor clips the resulting mean to 0 through 1 for its reward and reports the signed mean and per-case measurements. [Physical metrics](environment/evaluation/METRICS.md)

| Reference | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| Starting recipe (zero actuation) | 0.000 |
| Frontier reference (HydroGym and task-specific controllers) | 0.147 |

The frontier reference is the strongest existing reference scored on the same test set and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the metric's best value to 1.

## Running

Set up the runner and agent credentials, then run these commands from the repository root. [Repository README](../../README.md) · [Evaluation guide](../../EVALUATING.md)

```bash
runner/prepare.sh fluid-flow-control /data/fluid-flow-control
export MOUNT_ROOTS="$MOUNT_ROOTS /data"
AGENT_KIND=codex HOURS=48 runner/run.sh fluid-flow-control
```

## Limitations

The task measures control on known flow configurations with fresh perturbations. Some native solvers vary between runs, including the coarse nozzle simulation.

## Citation and licenses

The task uses the pinned HydroGym physics and environments. HydroGym code is licensed under MIT. Attribution and licenses for the other pinned code remain with the upstream sources. [*HydroGym: A reinforcement learning platform for fluid dynamics*, Nature (2026)](https://doi.org/10.1038/s41586-026-10917-6) · [Pinned references](environment/references/README.md)
