"""Plan, build, export and verify local development images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

from .recipe import profile, recipe

REPO = Path(__file__).resolve().parents[2]
SUFFIX = {"docker": "tar", "enroot": "sqsh"}


def inspect(tag, platform):
    raw = subprocess.check_output(["docker", "image", "inspect", tag])
    image, = json.loads(raw)
    if f"{image['Os']}/{image['Architecture']}" != platform:
        raise ValueError(f"wrong platform for {tag}, expected {platform}")
    return image["Id"]


def build(repo, spec, rendered, tmp):
    source = repo / spec["dockerfile"]
    dockerfile = source
    if spec["recipe_sha256"] != spec["dockerfile_sha256"]:
        dockerfile = tmp / "Dockerfile"
        dockerfile.write_bytes(rendered)
        ignore = source.with_name(source.name + ".dockerignore")
        if ignore.is_file():
            shutil.copyfile(ignore, tmp / "Dockerfile.dockerignore")
    iid = tmp / "iid"
    cmd = ["docker", "build", "--platform", spec["platform"], "--iidfile", str(iid),
           "-t", spec["tag"], "-f", str(dockerfile)]
    if spec["target"]:
        cmd += ["--target", spec["target"]]
    for key, value in spec["build_args"].items():
        cmd += ["--build-arg", f"{key}={value}"]
    subprocess.run([*cmd, spec["context"]], cwd=repo, check=True,
                   env={**os.environ, "DOCKER_BUILDKIT": "1"})
    image_id = iid.read_text().strip()
    if inspect(spec["tag"], spec["platform"]) != image_id:
        raise ValueError("built image ID does not match local tag")
    return image_id


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_record(path, data, tmp):
    staged = tmp / "record.json"
    staged.write_text(json.dumps(data, indent=2) + "\n")
    staged.replace(path)


def export(spec, image_id, fmt, out, tmp):
    staged = tmp / ("image." + SUFFIX[fmt])
    if fmt == "docker":
        cmd = ["docker", "image", "save", "-o", str(staged), spec["tag"]]
    else:
        cmd = ["enroot", "import", "-o", str(staged), "dockerd://" + spec["tag"]]
    subprocess.run(cmd, check=True)
    if inspect(spec["tag"], spec["platform"]) != image_id:
        raise ValueError("tag changed during export")
    if not staged.stat().st_size:
        raise ValueError("empty image export")
    if fmt == "enroot":
        with staged.open("rb") as stream:
            if stream.read(4) != b"hsqs":
                raise ValueError("invalid SquashFS header")
    digest = checksum(staged)
    name = f"{spec['track']}-{digest}.{SUFFIX[fmt]}"
    staged.replace(out / name)
    return dict(file=name, sha256=digest, bytes=(out / name).stat().st_size)


def process(action, repo, spec, rendered, fmt, out):
    local = out / (spec["track"] + ".docker.json")
    manifest = out / (spec["track"] + "." + SUFFIX[fmt] + ".json")
    if action == "verify":
        record = json.loads(manifest.read_text())
        if record["spec"] != spec:
            raise ValueError("build plan does not match manifest")
        item = record["artifact"]
        name = f"{spec['track']}-{item['sha256']}.{SUFFIX[fmt]}"
        path = out / name
        if (item["file"] != name or path.name != name or path.is_symlink()
                or not path.is_file() or path.stat().st_size != item["bytes"]
                or checksum(path) != item["sha256"]):
            raise ValueError("artifact is missing or corrupt")
        return
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        tmp = Path(directory)
        if action == "build":
            image_id = build(repo, spec, rendered, tmp)
            write_record(local, dict(spec=spec, image_id=image_id), tmp)
        else:
            record = json.loads(local.read_text())
            if record["spec"] != spec or inspect(spec["tag"], spec["platform"]) != record["image_id"]:
                raise ValueError("build recipe or Docker image changed, rebuild first")
            if action == "export":
                record["artifact"] = export(spec, record["image_id"], fmt, out, tmp)
                write_record(manifest, record, tmp)


def main(argv=None, repo=REPO):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "build", "inspect", "export", "verify"])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--track", action="append", help="exact task name, repeatable")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--profile", default="docker-amd64", help="built-in name or a JSON file")
    parser.add_argument("--format", choices=SUFFIX, help="override the profile export format")
    parser.add_argument("--output", type=Path, default=Path("image-artifacts"))
    opts = parser.parse_args(argv)
    available = sorted(t.parent.name for t in (repo / "tasks").glob("*/task.toml"))
    names = available if opts.all else list(dict.fromkeys(opts.track))
    if not names or set(names) - set(available):
        parser.error("no tasks found or unknown track requested")
    try:
        config = profile(opts.profile)
        fmt = opts.format or config["export"]
        plans = [recipe(repo, name, config) for name in names]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if opts.action == "plan":
        print(json.dumps({"format": fmt, "images": [s for s, _ in plans]}, indent=2))
        return 0
    failed = []
    for spec, rendered in plans:
        name = spec["track"]
        try:
            process(opts.action, repo, spec, rendered, fmt, opts.output.resolve())
            print(f"{name} {opts.action} OK", flush=True)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            failed.append(name)
            print(f"{name} {opts.action} failed: {exc}", file=sys.stderr)
    if failed:
        print("Failed tracks:", ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
