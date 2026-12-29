"""Convert raw FrontierAI4S rewards to the public leaderboard scale.

Formula: https://openssi.dev/frontier-ai4s/assets/core.js (normalized)
Anchors: https://openssi.dev/frontier-ai4s/data/ssi.js (2026-11-18T0026Z)
"""

import argparse
import csv
import json
from pathlib import Path
import sys

ANCHORS = json.loads(Path(__file__).with_name("leaderboard_anchors.json").read_text())


def normalize(task: str, reward: float) -> float:
    """Return the normalized score for one task's raw, higher-is-better reward."""
    if task not in ANCHORS:
        raise ValueError(f"Unknown task: {task}")
    if type(reward) not in (int, float) or not 0 <= reward <= 1:
        raise ValueError(f"Expected a numeric reward in [0, 1], got {reward!r}")
    anchors = ANCHORS[task]
    trivial = anchors["trivial"]
    top = max(trivial, anchors["frontier"])
    # For fruit fly reconstruction the trivial control itself sets the frontier.
    floor = trivial if trivial < top else 0.0
    if reward <= top:
        return max(0.0, 0.5 * (reward - floor) / (top - floor))
    return 0.5 + 0.5 * (reward - top) / (1 - top)


def normalize_curve(task, source, output):
    """Append a column to a runner curve, preserving row order and raw fields."""
    rows = csv.reader(source, delimiter="\t")
    header = next(rows, [])
    if header.count("reward") != 1 or "normalized_reward" in header:
        raise ValueError("Expected one reward column and no normalized_reward column")
    index = header.index("reward")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow([*header, "normalized_reward"])
    for line, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise ValueError(f"Wrong column count on line {line}")
        try:
            score = normalize(task, float(row[index]))
        except ValueError as exc:
            raise ValueError(f"Invalid reward on line {line}: {exc}") from exc
        writer.writerow([*row, score])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(ANCHORS))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reward", type=float, help="raw task reward")
    inputs.add_argument("--result", type=Path, help="runner reward.json")
    inputs.add_argument("--curve", type=Path, help="runner curve.tsv")
    args = parser.parse_args()
    try:
        if args.curve:
            with args.curve.open(newline="") as source:
                normalize_curve(args.task, source, sys.stdout)
            return
        reward = args.reward
        if args.result:
            result = json.loads(args.result.read_text())
            if not isinstance(result, dict) or "reward" not in result:
                raise ValueError("Expected a JSON object with a reward field")
            reward = result["reward"]
        print(json.dumps({"task": args.task, "reward": reward,
                          "normalized_reward": normalize(args.task, reward)}))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
