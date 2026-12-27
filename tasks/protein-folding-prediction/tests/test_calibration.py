"""Optional Gemmi checks for the offline physical audit."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("gemmi"), "install gemmi for organizer diagnostics")
class CalibrationTests(unittest.TestCase):
    def test_perturbations(self):
        spec = importlib.util.spec_from_file_location(
            "calibrate", Path(__file__).parents[1] / "environment/evaluation/calibrate.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        atoms = [("N", 1, 0, 0), ("CA", 0, 0, 0), ("C", 0, 1, 0), ("CB", 0, 0, 1)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "control.pdb"

            def run(chain_b, offset, hand):
                rows = []
                for chain, dx in [("A", 0)] + ([("B", chain_b)] if chain_b is not None else []):
                    for atom, x, y, z in atoms:
                        x = dx + x * offset
                        rows.append(f"ATOM  {len(rows)+1:5d} {atom:^4s} ALA {chain}   1    "
                                    f"{x:8.3f}{y:8.3f}{z*hand:8.3f}  1.00 20.00          {atom[0]:>2}")
                path.write_text("\n".join(rows) + "\nEND\n")
                return audit.inspect(path)[0]

            clean = run(5, 1.5, 1)
            self.assertEqual(clean["bad_bonds"] + clean["wrong_hand"] + clean["contacts"], 0)
            self.assertEqual(run(None, 1.5, 1)["atoms"], clean["atoms"] // 2)
            self.assertEqual(run(5, 3, 1)["bad_bonds"], 2)
            self.assertEqual(run(5, 1.5, -1)["wrong_hand"], 2)
            self.assertGreater(run(0, 1.5, 1)["contacts"], 0)
            native = {(1, "CA"): audit.gemmi.Position(0, 0, 0),
                      (2, "CA"): audit.gemmi.Position(4, 0, 0)}
            self.assertEqual(audit.chain_lddt(native, native), 1)
            self.assertEqual(audit.chain_lddt(native, {}), 0)

    def test_success_summary_keeps_unmapped_cases_visible(self):
        spec = importlib.util.spec_from_file_location(
            "calibrate", Path(__file__).parents[1] / "environment/evaluation/calibrate.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        baseline = dict.fromkeys(audit.RATES, 0.)
        base = dict(baseline, bad_bonds=0, wrong_hand=0, contacts=0)
        track = "interface_protein_protein"
        data = [dict(request=rid, native=base, prediction=base, tracks=[track]) for rid in "abc"]
        data[0]["prediction"] = dict(base, coverage={"A": 1., "B": 0.}, mapped_labels=["A"],
                                     chain_lddt={"A": 1., "B": 0.})
        pairs = {"tracks": {track: [["a", "A", "B", 1], ["a", "A", "C", 1],
                                    ["b", "A", "B", 1], ["c", "A", "B", 0]]}}
        summary = audit.summarize(data, data, pairs)["tracks"][track]["successful_assemblies"]
        self.assertEqual(summary["assemblies"], 2)
        self.assertEqual(summary["mapped_evaluations"], 1)
        self.assertEqual(summary["mean_atom_coverage"], .5)
        self.assertEqual(summary["coverage_on_mapped_chains"], 1.)
        self.assertEqual(summary["mean_chain_lddt"], .5)

    def test_discounted_success_stays_in_physical_audit(self):
        spec = importlib.util.spec_from_file_location(
            "calibrate", Path(__file__).parents[1] / "environment/evaluation/calibrate.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        clean = dict.fromkeys(audit.RATES, 0.)
        clean.update(bad_bonds=0, wrong_hand=0, contacts=0)
        clash = dict(clean, contacts=2, contacts_per_atom=0.01)
        track = "interface_protein_ligand"
        data = [dict(request=rid, native=clean, prediction=pred, tracks=[track])
                for rid, pred in (("a", clean), ("b", clash), ("c", clean))]
        for score in (1, audit.PHYSICAL_FACTOR):
            with self.subTest(score=score):
                pairs = {"tracks": {track: [["a", "A", "B", 1], ["b", "A", "B", score],
                                             ["b", "A", "C", score], ["c", "A", "B", 0]]}}
                result = audit.summarize(data, data, pairs)["tracks"][track]["successful_assemblies"]
                self.assertEqual(result["assemblies"], 2)
                self.assertEqual(result["passed"], 1)
                self.assertEqual(result["short_pairs"], 2)

    def test_d_amino_acids_and_short_interchain_contacts(self):
        spec = importlib.util.spec_from_file_location(
            "calibrate", Path(__file__).parents[1] / "environment/evaluation/calibrate.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "protein.pdb"

            def make(residue, distance, occupancy=1):
                atoms = [("N", 1.4, 0, 0), ("CA", 0, 0, 0),
                         ("C", 0, 1.5, 0), ("CB", 0, 0, -1.4)]
                lines = [f"ATOM  {i:5d} {atom:^4s} {residue} A   1    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {atom[0]:>2}"
                         for i, (atom, x, y, z) in enumerate(atoms, 1)]
                lines.append(f"HETATM    5  C1  NAG B   2    {1.4+distance:8.3f}   0.000   0.000"
                             f"{occupancy:6.2f} 20.00           C")
                path.write_text("\n".join(lines) + "\nEND\n")
                return audit.screen(path)

            self.assertEqual(make("DAL", 1.44), ())
            old = audit.inspect(path, legacy=True)[0]
            self.assertEqual((old["contacts"], old["wrong_hand"]), (1, 1))
            self.assertEqual(make("ALA", 1.44), ("wrong_hand",))
            self.assertEqual(make("DAL", .6, 0), ("contacts",))
            self.assertEqual(make("DAL", .6, 1), ("contacts",))
