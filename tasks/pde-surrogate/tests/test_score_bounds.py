"""Verify the V4 PDE surrogate 4-group score bounds and removal of normalised_score."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "environment" / "evaluation"))
import main_verifier as mv  # noqa: E402
import score as S  # noqa: E402

BOUNDS = ROOT / "environment" / "evaluation" / "score_bounds.json"


def test_bounds_file_is_well_formed():
    b = json.loads(BOUNDS.read_text())
    assert b["schema"] == "benchmark-score-bounds/v1"
    assert b["upper"]["reward"] > b["lower"]["reward"]
    for side in ("lower", "upper"):
        assert b[side]["what"] and b[side]["source"]


def test_obsolete_normalised_score_removed_from_main_verifier():
    assert not hasattr(mv, "normalised")
    src = (ROOT / "tests" / "main_verifier.py").read_text(encoding="utf-8")
    assert "normalised_score" not in src


def _stage_four_group_fixture(tmp_path: Path):
    rng = np.random.default_rng(20261115)
    inp, truth, out = tmp_path / "in", tmp_path / "truth", tmp_path / "out"
    (inp / "cases").mkdir(parents=True)
    (truth / "cases").mkdir(parents=True)
    (out / "cases").mkdir(parents=True)

    specs = [
        ("c_ape_0", "ape2d/burgers", 4),
        ("c_ape_1", "ape2d/kdv", 4),
        ("c_pdea", "pdearena/navier_stokes_2d", 4),
        ("c_am", "well/active_matter", 4),
        ("c_trl", "well/turbulent_radiative_layer_2D", 4),
    ]
    index_cases = []
    targets = {}
    for cid, ds, k_steps in specs:
        target = rng.normal(size=(k_steps, 2, 8, 8)).astype(np.float32)
        targets[cid] = target
        with h5py.File(truth / "cases" / f"{cid}.h5", "w") as f:
            f.create_dataset("target", data=target)
            f.attrs["fields"] = ["u", "v"]
            f.attrs["field_scheme"] = "VV"
            f.attrs["dataset"] = ds
        index_cases.append({"case_id": cid, "dataset": ds, "n_steps_out": k_steps})

    (inp / "index.json").write_text(json.dumps({"contract": S.CONTRACT, "cases": index_cases}))
    return inp, truth, out, targets


def test_dev_container_excludes_tests_tree():
    dev_dockerfile = (ROOT / "environment" / "Dockerfile").read_text(encoding="utf-8")
    dev_compose = (ROOT / "environment" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert "COPY tests" not in dev_dockerfile
    assert "/tests" not in dev_dockerfile
    assert "tests" not in dev_compose
