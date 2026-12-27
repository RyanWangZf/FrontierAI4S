"""Descriptive mmCIF checks for one aligned assembly pair. Never used for scoring."""
import argparse
import json
from collections import Counter

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree


def heavy_atoms(path):
    cif = MMCIF2Dict(str(path))
    fields = ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
              "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")
    columns = [cif["_atom_site." + name] for name in fields]
    atoms = {}
    for chain, seq, residue, atom, element, *xyz in zip(*columns, strict=True):
        if element.upper() in {"H", "D"} or residue in {"HOH", "DOD"}:
            continue
        key = chain, seq, residue, atom
        if key in atoms:
            raise ValueError("Ambiguous atom labels. Select one model and conformer first.")
        atoms[key] = np.asarray(xyz, dtype=float)
    if not atoms or not np.isfinite(list(atoms.values())).all():
        raise ValueError("Expected finite heavy-atom coordinates")
    return atoms


def geometry(atoms):
    keys = list(atoms)
    tree = cKDTree(list(atoms.values()))
    # Count each pair once, streaming neighbors to avoid a quadratic pair array.
    close = sum(i < j and keys[i][0] != keys[j][0]
                for i, xyz in enumerate(atoms.values())
                for j in tree.query_ball_point(xyz, 1.5))
    ca_distances = []
    for (chain, seq, residue, atom), xyz in atoms.items():
        if atom == "CA":
            for neighbor in ("N", "C"):
                other = atoms.get((chain, seq, residue, neighbor))
                if other is not None:
                    ca_distances.append(float(np.linalg.norm(xyz - other)))
    return {
        "heavy_atoms": len(atoms),
        "interchain_pairs_within_1.5A": close,
        "backbone_bonds_checked": len(ca_distances),
        "backbone_bonds_outside_1_to_2A": sum(d < 1 or d > 2 for d in ca_distances),
    }


def audit(native, prediction):
    observed = Counter(key[0] for key in native)
    matched = Counter(key[0] for key in native.keys() & prediction.keys())
    return {
        "native": geometry(native),
        "prediction": geometry(prediction),
        "observed_atom_coverage_by_chain": {k: matched[k] / n for k, n in observed.items()},
        "prediction_only_atoms": len(prediction.keys() - native.keys()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native")
    parser.add_argument("prediction")
    args = parser.parse_args()
    print(json.dumps(audit(heavy_atoms(args.native), heavy_atoms(args.prediction)), indent=2))
