"""Offline checks for the published FrontierAI4S score scale."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
from leaderboard import ANCHORS, normalize, normalize_curve


class LeaderboardTests(unittest.TestCase):
    def test_task_coverage_and_anchors(self):
        tasks = {p.parent.name for p in (RUNNER.parent / "tasks").glob("*/task.toml")}
        self.assertEqual(set(ANCHORS), tasks)
        for task, anchors in ANCHORS.items():
            with self.subTest(task=task):
                top = max(anchors["trivial"], anchors["frontier"])
                floor = anchors["trivial"] if anchors["trivial"] < top else 0
                self.assertEqual(normalize(task, 0), 0)
                self.assertEqual(normalize(task, floor), 0)
                self.assertAlmostEqual(normalize(task, (top + floor) / 2), 0.25)
                self.assertEqual(normalize(task, top), 0.5)
                self.assertAlmostEqual(normalize(task, (1 + top) / 2), 0.75)
                self.assertEqual(normalize(task, 1), 1)

    def test_public_examples(self):
        self.assertAlmostEqual(normalize("crystal-structure-generation", 0.4172),
                               0.5671420083184788)
        self.assertEqual(normalize("fruit-fly-neuron-reconstruction", 0.0014548493585074553), 0.5)
        for task, expected in [("tokamak-magnetic-control", 0.5),
                               ("probabilistic-global-weather", 0)]:
            self.assertEqual(normalize(task, ANCHORS[task]["baseline"]), expected)

    def test_invalid_inputs(self):
        for value in [True, None, "0.1", -0.1, 2, float("nan"), float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize("pde-surrogate", value)
        with self.assertRaises(ValueError):
            normalize("unknown", 0.5)

    def test_curve_preserves_order_and_diagnostics(self):
        source = "hours\treward\tsigned_score\n1.00\t0.39166\t0.39166\n1.00\t0\t-0.1\n"
        output = io.StringIO()
        normalize_curve("pde-surrogate", io.StringIO(source), output)
        self.assertEqual(output.getvalue(),
                         "hours\treward\tsigned_score\tnormalized_reward\n"
                         "1.00\t0.39166\t0.39166\t0.5\n1.00\t0\t-0.1\t0.0\n")

    def test_malformed_curve(self):
        for text in ["hours\tscore\n", "reward\treward\n", "reward\tnormalized_reward\n",
                     "hours\treward\n1\n", "hours\treward\n1\tnan\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                normalize_curve("pde-surrogate", io.StringIO(text), io.StringIO())

    def test_reward_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reward.json"
            raw = '{"reward": 0.39166, "score": 0.1}'
            path.write_text(raw)
            result = subprocess.check_output(
                [sys.executable, RUNNER / "leaderboard.py", "pde-surrogate", "--result", path],
                text=True)
            self.assertEqual(json.loads(result)["normalized_reward"], 0.5)
            self.assertEqual(path.read_text(), raw)
