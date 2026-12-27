import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import grade
from compare_scores import compare

spec = importlib.util.spec_from_file_location(
    "audit_structure", Path(__file__).resolve().parents[1] / "environment/evaluation/audit_structure.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DiagnosticTests(unittest.TestCase):
    def test_interface_collapse_can_win_on_score(self):
        scores = {t: 0.9 if t.startswith("monomer") else 0 for t in grade.TRACKS}
        score, groups = grade.aggregate_modalities(scores)
        self.assertAlmostEqual(score, 0.36)
        info = grade.score_diagnostics(
            {t: {"score": x, "targets": 12} for t, x in scores.items()}, groups)
        self.assertEqual(len(info["zero_score_tracks"]), 6)
        self.assertEqual(len(info["weakest_modalities"]), 3)
        self.assertAlmostEqual(info["max_score_change_per_target"]["monomer_dna"], 0.1 / 12)
        self.assertAlmostEqual(sum(info["track_weights"].values()), 1)

        def run(values):
            return {"suite_manifest_sha256": "split", "grader_sha256": "version",
                    "tracks": {t: [[assembly, "A", values[t]] for assembly in ("a", "b")]
                               for t in grade.TRACKS}}

        candidate = run(scores)
        reference = run(dict.fromkeys(grade.TRACKS, 0.35))
        result = compare(candidate, reference, draws=20)
        self.assertAlmostEqual(result["score_delta"], 0.01)
        self.assertEqual(result["tracks_improved"], 3)
        self.assertAlmostEqual(result["score_delta_95pct"][0], 0.01)
        json.dumps(result)
        candidate["tracks"]["monomer_rna"][0][-1] = 0.65
        result = compare(candidate, reference, draws=20)
        self.assertEqual(result["leave_one_target_out"]["monomer_rna"]["rank_reversals"], 1)
        for field in ("suite_manifest_sha256", "grader_sha256"):
            with self.assertRaises(ValueError):
                compare({**candidate, field: "different"}, reference)
        mismatch = copy.deepcopy(reference)
        mismatch["tracks"]["monomer_dna"].pop()
        with self.assertRaises(ValueError):
            compare(candidate, mismatch)

    def test_bootstrap_keeps_chains_and_tracks_together(self):
        # Opposite effects in two equally weighted tracks cancel in every paired draw.
        rows = {t: [[assembly, chain, 0] for assembly in ("a", "b") for chain in "AB"]
                for t in grade.TRACKS}
        left = {"suite_manifest_sha256": "split", "grader_sha256": "version", "tracks": rows}
        right = copy.deepcopy(left)
        rows["monomer_rna"][0][-1] = 1
        right["tracks"]["monomer_dna"][1][-1] = 1
        result = compare(left, right, draws=100)
        self.assertEqual(result["complete_draws"], 100)
        self.assertEqual(result["score_delta_95pct"], [0, 0])

    def test_cluster_bootstrap_and_equal_group_weight(self):
        # Two copies from one family and a singleton, shared across both tracks.
        groups = {"a": "a", "b": "a", "c": "c"}
        rows = {t: [[rid, "A", int(rid != "c")] for rid in groups]
                for t in ("monomer_rna", "monomer_dna")}
        left = {"suite_manifest_sha256": "split", "grader_sha256": "version",
                "tracks": rows, "near_duplicate_groups": groups}
        right = copy.deepcopy(left)
        for track in right["tracks"].values():
            for row in track:
                row[-1] = 0
        result = compare(left, right, draws=100)
        self.assertEqual(result["bootstrap_unit"], "near_duplicate_group")
        self.assertEqual(result["units_by_track"]["monomer_dna"], 2)
        self.assertEqual(result["score_delta"], 0.5)
        self.assertEqual(result["score_delta_95pct"], [0, 1])
        right["near_duplicate_groups"]["b"] = "b"
        with self.assertRaisesRegex(ValueError, "Different near-duplicate"):
            compare(left, right)

    def test_private_export_includes_unscored_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "suite_manifest.json").write_text(json.dumps({"near_duplicate_groups": {"x": "x"}}))
            targets = {"monomer_dna": [{"pdb_id": "x", "chain_id": c} for c in "AB"]}
            private = root / "private.json"
            report = grade._score_accepted_predictions(
                root, root, targets, {"x": {"run": {"seeds": [1], "num_samples": 1}}},
                [], [], root / "out", label_isolated_sandbox=True, paired_scores=private)
            self.assertEqual(report["tracks"]["monomer_dna"]["assemblies"], 1)
            self.assertEqual(report["diagnostics"]["max_score_change_per_target"]["monomer_dna"], 0.5)
            self.assertEqual(json.loads(private.read_text())["tracks"]["monomer_dna"],
                             [["x", "A", 0], ["x", "B", 0]])

    def test_missing_chain_distortion_and_close_contact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.cif"
            path.write_text("""data_test
loop_
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
A 1 ALA N N 0 0 0
A 1 ALA CA C 1.46 0 0
B 1 GLY CA C 6 0 0
W . HOH O O 0 0 0
W . HOH O O 1 0 0
""")
            native = audit.heavy_atoms(path)
            path.write_text(path.read_text().replace("1.46", "6"))
            prediction = audit.heavy_atoms(path)
            result = audit.audit(native, prediction)
            self.assertEqual(result["native"]["interchain_pairs_within_1.5A"], 0)
            self.assertEqual(result["prediction"]["interchain_pairs_within_1.5A"], 1)
            self.assertEqual(result["prediction"]["backbone_bonds_outside_1_to_2A"], 1)
            prediction.pop(("B", "1", "GLY", "CA"))
            self.assertEqual(audit.audit(native, prediction)["observed_atom_coverage_by_chain"]["B"], 0)
