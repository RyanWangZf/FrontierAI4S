"""Physical checks shared by the verifier and offline calibration."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

PROTEIN = ("N", "CA", "C", "O")
SUGAR = ("P", "O5'", "C5'", "C4'", "C3'", "O3'")
RATES = ("bad_bond_fraction", "wrong_hand_fraction", "contacts_per_atom")


PHYSICAL_FACTOR = 0.95


def reasons(metrics):
    if not metrics["bonds"] or not metrics["centers"]:
        return ("unmeasurable",)
    return tuple(key for key in ("bad_bonds", "wrong_hand", "contacts") if metrics[key])


def screen(path):
    try:
        metrics, _ = inspect(path, stop_at_contact=True)
    except (ValueError, RuntimeError, IndexError, OverflowError):
        return ("unmeasurable",)
    return reasons(metrics)


def prediction_key(row):
    return row["pdb_id"].lower(), int(row["seed"]), int(row["sample"])


def inspect(path, *, legacy=False, stop_at_contact=False):
    model = gemmi.read_structure(str(path))[0]
    model.remove_alternative_conformations()
    coords, chains, polymer, observed = [], [], [], {}
    bonds = bad = centers = wrong = 0
    for chain in model:
        for residue in chain:
            if residue.is_water():
                continue
            info = gemmi.find_tabulated_residue(residue.name)
            # Submitted occupancies do not establish that two sites are mutually exclusive.
            atoms = {a.name: a.pos for a in residue
                     if not a.element.is_hydrogen and (not legacy or a.occ > 0)}
            for name, pos in atoms.items():
                coords.append(pos.tolist())
                polymer.append(info.is_amino_acid() or info.is_nucleic_acid())
                chains.append(residue.subchain or chain.name)
                if residue.label_seq is not None:
                    observed.setdefault(residue.subchain or chain.name, {})[residue.label_seq, name] = pos
            if info.is_amino_acid():
                backbone, hand = PROTEIN, ("CA", "N", "C", "CB")
                sign = -1 if not legacy and info.kind == gemmi.ResidueKind.AAD else 1
            elif info.is_nucleic_acid():
                backbone, hand, sign = SUGAR, ("C4'", "C3'", "C5'", "O4'"), -1
            else:
                continue
            for a, b in zip(backbone, backbone[1:]):
                if a in atoms and b in atoms:
                    bonds += 1
                    bad += int(not 1 <= atoms[a].dist(atoms[b]) <= 2)
            if all(key in atoms for key in hand):
                o, a, b, c = (atoms[key] for key in hand)
                centers += 1
                wrong += int(sign * (a-o).cross(b-o).dot(c-o) <= 0)
    if not coords:
        raise ValueError("Empty assembly")
    tree = cKDTree(coords)
    # Bound memory even for collapsed coordinates.
    radius = 1.5 if legacy else 1.2
    contacts = 0
    for i, xyz in enumerate(coords):
        if stop_at_contact and not polymer[i]:
            continue
        for j in tree.query_ball_point(xyz, radius):
            if chains[i] == chains[j]:
                continue
            if stop_at_contact:
                contacts = 1
                break
            if i < j and (legacy or polymer[i] or polymer[j]):
                contacts += 1
        if stop_at_contact and contacts:
            break
    return dict(atoms=len(coords), bonds=bonds, bad_bonds=bad, centers=centers,
                wrong_hand=wrong, contacts=contacts, contacts_per_atom=contacts / len(coords),
                bad_bond_fraction=bad / bonds if bonds else None,
                wrong_hand_fraction=wrong / centers if centers else None), observed


def chain_lddt(native, prediction):
    """Intra-chain heavy-atom lDDT on fixed labels. Missing pairs contribute zero."""
    keys = list(native)
    xyz = np.array([native[k].tolist() for k in keys])
    pred = np.array([prediction[k].tolist() if k in prediction else [np.nan] * 3 for k in keys])
    seq = np.array([k[0] for k in keys])
    tree = cKDTree(xyz)
    count = conserved = 0
    for start in range(0, len(xyz), 128):
        neighbors = tree.query_ball_point(xyz[start:start+128], 15.)
        i = np.repeat(np.arange(start, start + len(neighbors)), [len(v) for v in neighbors])
        j = np.concatenate(neighbors)
        mask = (i < j) & (seq[i] != seq[j])
        i, j = i[mask], j[mask]
        diff = np.abs(np.linalg.norm(xyz[i] - xyz[j], axis=1)
                      - np.linalg.norm(pred[i] - pred[j], axis=1))
        count += len(diff)
        conserved += sum(int((diff < t).sum()) for t in (.5, 1., 2., 4.))
    return conserved / (4 * count) if count else None


def measure(job):
    native, prediction, scores, tracks, legacy = job
    metrics, observed = inspect(native, legacy=legacy)
    result = dict(request=native.stem, tracks=tracks, native=metrics)
    if prediction and prediction.is_file():
        model, predicted = inspect(prediction, legacy=legacy)
        result["prediction"] = model
        if scores and not scores.is_file():
            scores = scores.with_name(native.stem + "_101_0_structure_ost.json")
        if scores and scores.is_file():
            ost = json.loads(scores.read_text())
            if not isinstance(ost.get("chain_mapping"), dict):
                return result
            mapping = ost["chain_mapping"]
            coverage, local, mapped = {}, {}, []
            for chain, atoms in observed.items():
                if mapping.get(chain) in predicted:
                    mapped.append(chain)
                other = predicted.get(mapping.get(chain), {})
                local[chain] = chain_lddt(atoms, other)
                coverage[chain] = len(atoms.keys() & other.keys()) / len(atoms)
            model.update(coverage=coverage, chain_lddt=local, mapped_chains=len(mapped),
                         mapped_labels=mapped,
                         native_chains=len(coverage), ost_bad_bonds=len(ost["model_bad_bonds"]),
                         ost_clashes=len(ost["model_clashes"]), lddt=ost["lddt"])
    return result


def collect(root, pool, predictions=None, scores=None, *, legacy=False):
    items = json.loads((root / "suite/suite_manifest.json").read_text())["requests"]
    jobs = []
    for item in items:
        rid = item["request_id"]
        jobs.append((root / "ground_truths" / (rid + ".cif"),
                     predictions and predictions / (rid + ".cif"),
                     scores and scores / (rid + ".json"), item["tracks"], legacy))
    return list(pool.map(measure, jobs))


def success_summary(rows, limits):
    measured = [r for r in rows if "coverage" in r and r["coverage"]]
    coverage = [x for r in measured for x in r["coverage"].values()]
    matched = [r["coverage"][k] for r in measured for k in r["mapped_labels"]]
    lddt = [x for r in measured for x in r["chain_lddt"].values() if x is not None]
    return dict(assemblies=len(rows), mapped_evaluations=len(measured),
                polymer_chains=len(coverage), mapped_chains=len(matched),
                coverage_on_mapped_chains=float(np.mean(matched)) if matched else None,
                mean_atom_coverage=float(np.mean(coverage)) if coverage else None,
                mean_chain_lddt=float(np.mean(lddt)) if lddt else None,
                chains_with_lddt=len(lddt),
                bad_bonds=sum(r["bad_bonds"] for r in rows),
                wrong_hand=sum(r["wrong_hand"] for r in rows),
                short_pairs=sum(r["contacts"] for r in rows),
                passed=sum(all(r[k] is not None and r[k] <= v for k, v in limits.items()) for r in rows))


def summarize(validation, test, paired=None, *, legacy=False):
    limits = {k: float(np.quantile([r["native"][k] for r in validation
                                    if r["native"][k] is not None], .95, method="higher"))
              for k in RATES}
    if not legacy:
        # Freeze the zero cutoffs measured on the v2 validation natives.
        limits = dict.fromkeys(RATES, 0.)
    results = {}
    for track in sorted({t for r in test for t in r["tracks"]}):
        results[track] = {}
        for kind in ("native", "prediction"):
            rows = [r[kind] for r in test if track in r["tracks"] and kind in r]
            usable = [r for r in rows if all(r[k] is not None for k in limits)]
            results[track][kind] = dict(total=len(rows), measurable=len(usable),
                passed=sum(all(r[k] <= bound for k, bound in limits.items()) for r in usable))
        if paired is not None and track.startswith("interface_"):
            # Interface successes remain positive after the physical discount.
            ids = {row[0] for row in paired["tracks"][track] if row[-1] > 0}
            rows = [r["prediction"] for r in test if r["request"].lower() in ids and "prediction" in r]
            if len(rows) != len(ids):
                raise ValueError("Missing successful interface predictions")
            results[track]["successful_assemblies"] = success_summary(rows, limits)
    return dict(limits=limits, tracks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--paired", type=Path, help="Private paired export for this prediction run")
    parser.add_argument("--legacy", action="store_true", help="Reproduce the historical v0.5 screen")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        val = collect(args.root / "foldbench-val", pool, legacy=args.legacy)
        test = collect(args.root / "foldbench-test", pool, args.predictions, args.scores, legacy=args.legacy)
    paired = json.loads(args.paired.read_text()) if args.paired else None
    if paired is not None:
        manifest = args.root / "foldbench-test/suite/suite_manifest.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != paired["suite_manifest_sha256"]:
            raise ValueError("Unexpected paired suite")
    summary = summarize(val, test, paired, legacy=args.legacy)
    args.output.write_text(json.dumps(dict(summary=summary, validation=val, test=test), allow_nan=False))
    print(json.dumps(summary, indent=2))
