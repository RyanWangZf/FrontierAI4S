"""Plan post-hoc test replay for strict improvements on one dev series."""

import argparse
import json
import math
from pathlib import Path
import re

import submission


def improvements(series):
    """Choose by dev alone. At one spend, keep the best, then the lowest ID."""
    if not isinstance(series, dict):
        raise ValueError("expected a JSON object")
    for key in ("run", "task", "metric", "panel", "direction"):
        if not isinstance(series.get(key), str) or not series[key].strip():
            raise ValueError(f"missing or invalid {key}")
    if series["direction"] not in ("min", "max"):
        raise ValueError("direction must be min or max")
    rows = series.get("observations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty observations list")
    fields = {"submission_id", "content_hash", "cost_usd", "dev_score"}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError(f"observation {i} must contain exactly {sorted(fields)}")
        for key in ("cost_usd", "dev_score"):
            if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
                raise ValueError(f"invalid {key} in observation {i}")
        if row["cost_usd"] < 0:
            raise ValueError(f"negative cost in observation {i}")
        for key, pattern in (("submission_id", r"[0-9]{6,}"), ("content_hash", r"sha256:[0-9a-f]{64}")):
            if not isinstance(row[key], str) or not re.fullmatch(pattern, row[key]):
                raise ValueError(f"invalid {key} in observation {i}")

    sign = 1 if series["direction"] == "max" else -1
    ordered = sorted(rows, key=lambda r: (r["cost_usd"], -sign * r["dev_score"], int(r["submission_id"])))
    best = -math.inf
    selected = []
    for row in ordered:
        value = sign * row["dev_score"]
        if value > best:
            selected.append(row)
            best = value
    return selected


def plan(root, series, report=False):
    selected = improvements(series)
    if series["run"] != root.parent.name or series["task"] != (root.parent / "task").read_text().strip():
        raise ValueError("manifest run or task does not match this archive")
    grace = submission.grace_info(root)
    archive = {}
    for entry in submission.entries(root):
        meta = submission.read_json(entry / "metadata.json")
        if meta["submission_id"] != entry.name:
            raise ValueError(f"inconsistent submission ID at {entry}")
        if submission.research_entry(meta, grace):
            archive[entry.name] = meta
    for row in series["observations"]:
        sid = row["submission_id"]
        if sid not in archive or archive[sid]["content_hash"] != row["content_hash"]:
            raise ValueError(f"{sid}: missing research submission or mismatched content hash")

    # Only after selection, resolve reusable results and duplicate package bytes.
    wanted = {row["content_hash"] for row in selected}
    sources = {}
    for sid, meta in archive.items():
        digest = meta["content_hash"]
        if digest not in wanted:
            continue
        if meta["evaluation_status"] == "running":
            raise ValueError(f"{sid}: verification marked running, reconcile before replay")
        if meta["evaluation_status"] == "completed" and submission.completed(root / sid):
            sources.setdefault(digest, sid)

    replay = []
    events = []
    for row in selected:
        digest = row["content_hash"]
        if digest not in sources:
            sources[digest] = row["submission_id"]
            replay.append(row["submission_id"])
        source = sources[digest]
        event = dict(row, evaluation_id=source)
        if report:
            event["test_rewards"] = (
                None if source in replay else submission.read_json(root / source / "reward.json")
            )
        events.append(event)
    return {**{k: series[k] for k in ("run", "task", "metric", "panel", "direction")},
            "events": events, "replay_ids": replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="results/NAME/submissions")
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ids", action="store_true", help="print pending submission IDs only")
    mode.add_argument("--report", action="store_true", help="include raw test rewards after selection")
    args = parser.parse_args()
    try:
        result = plan(args.root, submission.read_json(args.manifest), args.report)
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    if args.ids:
        print("\n".join(result["replay_ids"]))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
