"""Score a trusted single-sample organizer archive inside the pinned scorer image."""
import argparse
import csv
import shutil
from pathlib import Path

import grade


def replay(root, predictions, output, paired, failures):
    suite = root / "suite"
    native = root / "ground_truths"
    requests = grade.suite_requests(suite)
    targets = grade.suite_targets(suite, requests, native)
    if set(targets) != set(grade.TRACKS):
        raise ValueError("Expected a complete nine-track suite")
    for request in requests.values():
        if request["run"] != {"seeds": [101], "num_samples": 1}:
            raise ValueError("Unexpected replay policy")
    if predictions is None:
        predictions = native
    ids = {p.stem for p in predictions.glob("*.cif")}
    if ids & failures or ids | failures != set(requests):
        raise ValueError("Supply all predictions and explicitly account for failed requests")
    rows = [dict(pdb_id=rid, seed=101, sample=0, ranking_score=1, prediction_path=rid + ".cif")
            for rid in sorted(ids)]
    output.mkdir(parents=True, exist_ok=False)
    if predictions == native:
        if failures:
            raise ValueError("Native replay requires every structure")
        accepted = [dict(row, prediction_path=str((native / row["prediction_path"]).resolve()))
                    for row in rows]
        invalid = []
    else:
        # Use a separate directory so the input archive stays read-only.
        archive = output / "predictions"
        archive.mkdir()
        for row in rows:
            name = row["prediction_path"]
            source = predictions / name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Expected regular prediction files")
            shutil.copyfile(source, archive / name)
        with (archive / "prediction_reference.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=grade.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        accepted, invalid = grade.predictions(archive, requests)
    return grade._score_accepted_predictions(
        suite, native, targets, requests, accepted, invalid, output,
        label_isolated_sandbox=False, paired_scores=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Prepared foldbench-test directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--failed-ids", type=Path, help="One failed request ID per line")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    missing = set(args.failed_ids.read_text().splitlines()) if args.failed_ids else set()
    report = replay(args.root.resolve(), args.predictions and args.predictions.resolve(),
                    args.output.resolve(), args.paired, missing)
    print(report["reward"])
