"""V4 regression tests for fluid-flow-control (#05):
1. Dual-rank single-GPU sharing in `maia_gpu_rank.py` + OpenMPI sandbox env vars;
2. Blind test seed roster (`blind_flow_seeds.json`), multi-seed per-case aggregation & failure (-1.0);
3. Secret simulator seed masking in `policy.reset(...)` (public `episode_index` only);
4. `check_dev_mpi_all_cases.py` smoke (26 cases = 4 HydroGym + 22 MAIA) & full-dual-rank (3 cases) modes;
5. Visibility boundary (`tests/` never copied into `development` image).
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parent
sys.path.insert(0, str(TASK / "environment" / "evaluation"))
sys.path.insert(0, str(TASK / "tests"))

from aggregate import task_score  # noqa: E402
from case_spec import BLIND_SEEDS_ENV, select_cases  # noqa: E402
import check_dev_mpi_all_cases as mpi_check  # noqa: E402
import metrics as physical_metrics  # noqa: E402
from protocol import replay_episode  # noqa: E402


class V4FlowUpgradesTests(unittest.TestCase):

    def test_seed_masking_hides_secret_seed_and_passes_episode_index(self):
        env_seeds = []
        policy_contexts = []

        class ToySpace:
            shape = (2,)
            low = [-1.0, -1.0]
            high = [1.0, 1.0]

        class ToyEnv:
            observation_space = ToySpace()
            action_space = ToySpace()

            def reset(self, seed=None):
                env_seeds.append(seed)
                self.t = 0
                return [0.1, -0.1], {}

            def step(self, action):
                self.t += 1
                return [0.0, 0.0], -0.5, self.t >= 2, False, {}

        class SpyPolicy:
            def reset(self, context, obs_shape, act_shape, low, high):
                policy_contexts.append(dict(context))

            def act(self, obs):
                return [0.0, 0.0]

        case = {"environment": "Cylinder_2D_Re200", "family": "cylinder", "horizon": 2}
        secret_seeds = [849201, 193847, 772615]
        episodes = [
            replay_episode(ToyEnv(), SpyPolicy(), case, s, episode_index=idx)
            for idx, s in enumerate(secret_seeds)
        ]
        self.assertEqual(env_seeds, secret_seeds)
        self.assertEqual([c["seed"] for c in policy_contexts], [0, 1, 2])
        self.assertEqual([c["episode_index"] for c in policy_contexts], [0, 1, 2])
        for ctx in policy_contexts:
            self.assertNotIn(ctx["seed"], secret_seeds)
        self.assertEqual([e["seed"] for e in episodes], secret_seeds)
        self.assertEqual([e["episode_index"] for e in episodes], [0, 1, 2])

    def test_sealed_blind_seed_roster_and_dev_default_decoupling(self):
        blind_path = TASK / "tests" / "sealed" / "blind_flow_seeds.json"
        if not blind_path.is_file():
            self.skipTest("sealed files are distributed separately (tests/sealed/README.md)")
        payload = json.loads(blind_path.read_text())
        self.assertEqual(payload["schema"], "hydrogym-blind-seeds/v1")
        self.assertEqual(payload["seeds_per_case"], 3)

        # Default dev mode keeps seeds=[123]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(BLIND_SEEDS_ENV, None)
            _, dev_cases = select_cases(["verifier"])
            self.assertTrue(all(c["seeds"] == [123] for c in dev_cases))

        # Sealed blind mode loads 3 private perturbation seeds != 123 per case
        with patch.dict(os.environ, {BLIND_SEEDS_ENV: str(blind_path)}):
            _, blind_cases = select_cases(["verifier"])
            for c in blind_cases:
                self.assertEqual(len(c["seeds"]), 3)
                self.assertEqual(len(set(c["seeds"])), 3)
                self.assertNotIn(123, c["seeds"])

    def test_multi_seed_aggregation_and_invalid_regime_propagation(self):
        defn = physical_metrics.definition("NACA0012_2D_Re100_AOA20")
        ok_eps = [
            {"primary_metric": dict(defn, status="ok", value=1.2)},
            {"primary_metric": dict(defn, status="ok", value=1.5)},
            {"primary_metric": dict(defn, status="ok", value=1.8)},
        ]
        agg = physical_metrics.aggregate(defn, ok_eps)
        self.assertEqual(agg["status"], "ok")
        self.assertAlmostEqual(agg["value"], 1.5, places=12)
        self.assertEqual(agg["episodes"], 3)

        bad_eps = [
            ok_eps[0],
            {"primary_metric": dict(defn, status="invalid_operating_regime", value=None)},
            ok_eps[2],
        ]
        agg_bad = physical_metrics.aggregate(defn, bad_eps)
        self.assertEqual(agg_bad["status"], "invalid_operating_regime")
        self.assertIsNone(agg_bad["value"])


    def test_mpi_check_script_modes_and_summary(self):
        smoke_cases = mpi_check.cases_for_mode("smoke")
        self.assertEqual(len(smoke_cases), 26)
        self.assertEqual(sum(1 for c in smoke_cases if c["backend"] != "maia"), 4)
        self.assertEqual(sum(1 for c in smoke_cases if c["backend"] == "maia"), 22)

        dual_cases = mpi_check.cases_for_mode("full-dual-rank")
        self.assertEqual([c["id"] for c in dual_cases], list(mpi_check.DUAL_RANK_CASES))
        self.assertTrue(all(c["solver_processes"] == 2 and c["backend"] == "maia" for c in dual_cases))

        with tempfile.TemporaryDirectory() as tmp:
            summary = mpi_check.run_suite(
                "full-dual-rank",
                Path(tmp),
                Path(tmp) / "out",
                verify_data=False,
                runner=lambda case, d, out, m, s: {
                    "status": "ok",
                    "case": case["id"],
                    "wall_sec": 1.0,
                    "gpu_memory": {"max_peak_used_mib": 12345.0},
                    "zero_control_stability": {"finite_stable": True, "rel_diff": 0.0},
                },
            )
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["passed_cases"], 3)
            self.assertTrue((Path(tmp) / "out" / "full_dual_rank_summary.json").is_file())

    def test_openmpi_container_env_and_visibility_boundary(self):
        dockerfile = (TASK / "environment" / "Dockerfile").read_text()
        dev_compose = (TASK / "environment" / "docker-compose.yaml").read_text()
        self.assertIn("OMPI_MCA_btl=self,vader,tcp", dockerfile)
        self.assertIn("OMPI_MCA_btl_vader_single_copy_mechanism=none", dockerfile)
        self.assertIn("OMPI_MCA_btl", dev_compose)

        # Ensure development target never copies tests/ into /workspace
        dev_section = dockerfile.split("FROM runtime AS development", 1)[1]
        self.assertNotIn("tests/", dev_section)
        self.assertNotIn("/tests", dev_compose)


if __name__ == "__main__":
    unittest.main()
