"""Build a separate experimental FoldBench suite from pinned first assemblies."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from split_suite import TRAINING_DUPLICATES, groups_of, load_requests


def read_structure(row, cache):
    pdb = row["pdb"]
    if cache is None:
        with urlopen(f"https://files.rcsb.org/download/{pdb}-assembly1.cif.gz", timeout=60) as response:
            data = gzip.decompress(response.read())
    else:
        data = gzip.decompress((cache / f"{pdb}.gz").read_bytes())
    if hashlib.sha256(data).hexdigest() != row["cif_sha256"]:
        raise ValueError(f"First assembly changed for {pdb}")
    return data


def make_request(rid, kind, data):
    cif = MMCIF2Dict(io.StringIO(data.decode()))
    sequence = "".join(cif["_entity_poly.pdbx_seq_one_letter_code_can"][0].split())
    monomers = cif["_entity_poly_seq.mon_id"]
    expected = {"rna": "polyribonucleotide", "dna": "polydeoxyribonucleotide"}
    if cif["_entity_poly.type"] != [expected[kind]] or len(sequence) != len(monomers):
        raise ValueError(f"Unexpected polymer for {rid}")
    standard = set("ACGU") if kind == "rna" else {"DA", "DC", "DG", "DT"}
    modifications = [{"position": i, "ccd": code}
                     for i, code in enumerate(monomers, 1) if code not in standard]
    polymer = {"id": "E1", "type": kind, "copies": 1, "sequence": sequence}
    if modifications:
        polymer["modifications"] = modifications
    chains, ligands = set(), set()
    for chain, pos, code in zip(cif["_atom_site.label_asym_id"], cif["_atom_site.label_seq_id"],
                                cif["_atom_site.label_comp_id"], strict=True):
        if pos != ".":
            chains.add(chain)
        elif code not in {"HOH", "DOD"}:
            ligands.add((chain, code))
    if len(chains) != 1 or "covale" in cif.get("_struct_conn.conn_type_id", []):
        raise ValueError(f"Unexpected chains or covalent links for {rid}")
    entities = [polymer]
    for code, copies in sorted(Counter(code for _, code in ligands).items()):
        entities.append({"id": f"E{len(entities) + 1}", "type": "ligand",
                         "copies": copies, "ccd_codes": [code]})
    return {"schema_version": "foldbench-folding-request/v0", "request_id": rid,
            "target": {"entities": entities}, "run": {"seeds": [101], "num_samples": 1}}, chains.pop()


def build(output, rows, cache, base=None):
    if base:
        manifest, requests = load_requests(base / "foldbench-test/suite")
        _, validation = load_requests(base / "foldbench-val/suite")
        if manifest["split"]["name"] != "test" or set(validation) & set(requests):
            raise ValueError("Expected disjoint test and validation suites")
        if TRAINING_DUPLICATES.intersection(requests.keys() | validation.keys()):
            raise ValueError("Base includes training duplicates. Regenerate both splits with split_suite.py")
        shutil.copytree(base / "foldbench-test", output)
    else:
        manifest = {"requests": [], "contains_ground_truth_coordinates": False,
                    "assemblies_by_track": {}, "targets_by_track": {}}
        requests, validation = {}, {}
        (output / "ground_truths").mkdir(parents=True)
        (output / "suite/requests").mkdir(parents=True)
        (output / "suite/targets").mkdir()
        (output / "features.esmc6b_final_int8.jsonl").touch()

    suite = output / "suite"
    original = set(requests) | set(validation)
    added = {}
    for row in rows:
        rid = row["pdb"].lower() + "-assembly1"
        if rid in original or rid in added or rid in TRAINING_DUPLICATES:
            raise ValueError(f"Duplicate assembly {rid}")
        track = "monomer_" + row["kind"]
        data = read_structure(row, cache)
        request, chain = make_request(rid, row["kind"], data)
        requests[rid] = request
        added[rid] = row["cif_sha256"]
        (output / "ground_truths" / f"{rid}.cif").write_bytes(data)
        path = f"requests/{rid}.json"
        payload = (json.dumps(request, sort_keys=True, indent=2) + "\n").encode()
        (suite / path).write_bytes(payload)
        manifest["requests"].append({"request_id": rid, "path": path, "tracks": [track],
                                     "estimated_tokens": int(row["estimated_tokens"]),
                                     "sha256": hashlib.sha256(payload).hexdigest()})
        table = suite / "targets" / f"{track}.csv"
        with table.open("a", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            if not stream.tell():
                writer.writerow(["pdb_id", "chain_id"])
            writer.writerow([rid, chain])
        for key in ("assemblies_by_track", "targets_by_track"):
            manifest[key][track] = manifest[key].get(track, 0) + 1

    combined = {**requests, **validation}
    groups = groups_of({"requests": [{"request_id": k} for k in combined]}, combined)
    group_ids = {}
    for group in groups:
        if set(group) & original and set(group) & added.keys():
            raise ValueError(f"New assembly overlaps an existing group: {group}")
        if set(group) & validation.keys() and set(group) & requests.keys():
            raise ValueError("A group crosses the validation boundary")
        group_ids.update(dict.fromkeys(group, min(group)))
    manifest.update(assemblies=len(requests), experimental_monomers=added,
                    near_duplicate_groups={k: group_ids[k] for k in requests})
    (suite / "suite_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest["targets_by_track"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, help="Parent of foldbench-val and foldbench-test")
    parser.add_argument("--cache", type=Path, help="Offline first assemblies named PDB.gz")
    parser.add_argument("--all-candidates", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or (args.base and args.output.resolve().is_relative_to(
            (args.base / "foldbench-test").resolve())):
        parser.error("Choose a fresh output outside the test tree")
    with Path(__file__).with_name("monomer_extension.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if args.all_candidates or r["representative"] == "1"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "extension"
        counts = build(stage, rows, args.cache, args.base)
        stage.rename(args.output)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
