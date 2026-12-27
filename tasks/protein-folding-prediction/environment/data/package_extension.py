"""Append the verified monomer suite to an immutable v1 release."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from materialize import load_inventory, load_manifest


def record(path, name):
    return dict(path=name, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def package(base_manifest, inventory, extension, output):
    manifest = load_manifest(base_manifest)
    load_inventory(inventory, manifest)
    shard = "archives/foldbench-0003.tar"
    archive = output / shard
    archive.parent.mkdir(parents=True, exist_ok=True)
    index = output / manifest["inventory"]["path"]
    shutil.copyfile(inventory, index)
    rows = []
    with tarfile.open(archive, "x") as tar, index.open("a") as stream:
        for path in sorted(extension.rglob("*")):
            if path.is_symlink():
                raise ValueError("Unexpected symlink")
            if path.is_file():
                name = "foldbench/extension/" + path.relative_to(extension).as_posix()
                row = record(path, name)
                rows.append(row)
                member = tarfile.TarInfo(name)
                member.size = row["size"]
                with path.open("rb") as data:
                    tar.addfile(member, data)
                print(json.dumps(row, separators=(",", ":")), file=stream)
    size = sum(row["size"] for row in rows)
    manifest["archives"].append(dict(record(archive, shard), files=len(rows), payload_bytes=size))
    manifest["inventory"] = record(index, index.name)
    manifest["release_id"] = "foldbench-100k-esmc-int8-v2"
    for key, increment in (("files", len(rows)), ("bytes", size)):
        manifest["payload_" + key] += increment
        manifest["groups"]["foldbench"][key] += increment
    dest = output / "release-manifest.json"
    dest.write_text(json.dumps(manifest, indent=2) + "\n")
    load_inventory(index, load_manifest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base_manifest", "inventory", "extension", "output"):
        parser.add_argument(name, type=Path)
    package(**vars(parser.parse_args()))
