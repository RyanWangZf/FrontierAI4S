import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import grade

DATA = Path(__file__).resolve().parents[1] / "environment/data"
sys.path.insert(0, str(DATA))
import extend_monomers as extension

CIF = b"""data_test
_entity_poly.type polyribonucleotide
_entity_poly.pdbx_seq_one_letter_code_can ACGU
loop_
_entity_poly_seq.mon_id
A
C
G
PSU
loop_
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.label_comp_id
A 1 A
A 2 C
A 3 G
A 4 PSU
B . MG
C . MG
D . HOH
"""


class ExtensionTests(unittest.TestCase):
    def test_pinned_panel_sizes(self):
        with (DATA / "monomer_extension.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({r["pdb"] for r in rows}), 37)
        for kind, priority, total in [("rna", 22, 33), ("dna", 3, 4)]:
            panel = [r for r in rows if r["kind"] == kind]
            self.assertEqual(len(panel), total)
            self.assertEqual(sum(int(r["representative"]) for r in panel), priority)

    def test_stale_base_requires_resplitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("test", "val"):
                suite = root / f"foldbench-{name}/suite"
                suite.mkdir(parents=True)
                items = []
                if name == "test":
                    items.append({"request_id": "8twh-assembly1", "path": "request.json"})
                    (suite / "request.json").write_text("{}")
                (suite / "suite_manifest.json").write_text(json.dumps({
                    "requests": items, "split": {"name": name}}))
            with self.assertRaisesRegex(ValueError, "training duplicates"):
                extension.build(root / "output", [], None, root)
            self.assertFalse((root / "output").exists())

    def test_offline_build_and_group_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for pdb in ("ABC1", "ABC2"):
                (root / f"{pdb}.gz").write_bytes(gzip.compress(CIF))
                rows.append({"pdb": pdb, "kind": "rna", "estimated_tokens": 20,
                             "cif_sha256": hashlib.sha256(CIF).hexdigest()})
            dest = root / "output"
            extension.build(dest, rows, root)
            suite = dest / "suite"
            requests = grade.suite_requests(suite)
            targets = grade.suite_targets(suite, requests, dest / "ground_truths")
            entities = requests["abc1-assembly1"]["target"]["entities"]
            self.assertEqual(entities[0]["modifications"], [{"position": 4, "ccd": "PSU"}])
            self.assertEqual(len(entities), 2)
            self.assertEqual(entities[1]["copies"], 2)
            private = root / "paired.json"
            report = grade._score_accepted_predictions(
                suite, dest, targets, requests, [], [], dest / "results",
                label_isolated_sandbox=True, paired_scores=private)
            self.assertEqual(report["tracks"]["monomer_rna"]["groups"], 1)
            self.assertEqual(report["score"], 0)
            self.assertEqual(len(json.loads(private.read_text())["near_duplicate_groups"]), 2)
            rows[0]["cif_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "assembly changed"):
                extension.read_structure(rows[0], root)
