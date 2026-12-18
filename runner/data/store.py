"""Publish runner environment files only after checking the mounted payload."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .plan import DATA, PRIVATE, RUNNER, TASKS


def parse_roots(text, directory):
    roots = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        path = Path(value)
        if (key not in (DATA, PRIVATE) or key in roots or not path.is_absolute()
                or not path.is_relative_to(directory) or path.resolve() != path or not path.is_dir()):
            raise ValueError(f"invalid prepared root for {key}")
        roots[key] = path
    if set(roots) != {DATA, PRIVATE}:
        raise ValueError("incomplete data environment")
    return roots


def files(path):
    if path.is_symlink():
        raise ValueError(f"unexpected symlink in prepared data: {path}")
    if path.is_file():
        yield path
    elif path.is_dir():
        for child in sorted(path.iterdir()):
            yield from files(child)
    else:
        raise ValueError(f"invalid data file: {path}")


def inventory(spec, directory, roots, quick=False):
    """Hash each mounted path once, including its relative name and length."""
    paths = set()
    for item in spec["development"] + spec["verification"]:
        path = roots[item["root"]] / item["path"]
        if path.resolve() != path or not (path.is_dir() or path.is_file()):
            raise ValueError(f"missing or redirected mount: {path}")
        if path.is_dir() and not any(path.iterdir()):
            raise ValueError(f"empty mount: {path}")
        paths.add(path)
    if quick:
        return
    digest = hashlib.sha256()
    count = size = 0
    for path in sorted(paths):
        if any(parent in paths for parent in path.parents):
            continue
        for file in files(path):
            before = file.stat()
            with file.open("rb") as stream:
                content = hashlib.file_digest(stream, "sha256").digest()
            after = file.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError(f"file changed during hashing: {file}")
            digest.update(os.fsencode(file.relative_to(directory)) + b"\0" + content)
            count += 1
            size += before.st_size
    if paths and not size:
        raise ValueError("no data in the mounted payload")
    return dict(files=count, bytes=size, sha256=digest.hexdigest())


def publish(path, text):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "pending"
        staged.write_text(text)
        staged.chmod(0o600)
        staged.replace(path)


def preflight(directory, spec, options):
    if spec["access"] and not os.environ.get("HF_TOKEN"):
        raise ValueError(f"HF_TOKEN required for {spec['access']}")
    if spec["track"] == "crystal-structure-generation" and not options.acknowledge_hull_license_review:
        raise ValueError("review the hull license and pass --acknowledge-hull-license-review")
    fs = os.statvfs(directory)
    if fs.f_bavail * fs.f_frsize < options.min_free_gib * 2**30:
        raise ValueError("insufficient free storage")
    if options.min_free_inodes and (not fs.f_files or fs.f_favail < options.min_free_inodes):
        raise ValueError("insufficient or unknown free inode count")


def materialize(spec, directory, stage):
    # Keep the legacy recipe's environment file private until all checks pass.
    env = dict(os.environ, EVAL_ROOT=str(directory.parents[1]), ENVS_DIR=str(stage),
               TASKS_DIR=str(TASKS), PDE_FULL_VIEWS="1")
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY", "COMPUTE_CONFIG"):
        env.pop(key, None)
    if not spec["access"]:
        env.pop("HF_TOKEN", None)
    subprocess.run(["bash", str(RUNNER / "prepare.sh"), spec["track"], str(directory)],
                   env=env, check=True, stdout=2)
    return (stage / f"{spec['track']}.env").read_text()


def run(action, root, spec, options):
    name = spec["track"]
    directory = root / "data" / name
    state = root / "data-state"
    env = root / "envs" / f"{name}.env"
    receipt = state / f"{name}.json"
    for path in (directory, receipt, env):
        if path.resolve() != path:
            raise ValueError(f"redirected output path: {path}")

    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record["plan"] != spec:
            raise ValueError("recipe or version changed, use a fresh root")
        text = "".join(f"{key}={directory / record['roots'][key]}\n" for key in (DATA, PRIVATE))
        roots = parse_roots(text, directory)
        if env.exists() and env.read_text() != text:
            raise ValueError("conflicting runner environment")
        payload = inventory(spec, directory, roots, quick=action == "status")
        if action != "status" and record["inventory"] != payload:
            raise ValueError("data failed integrity check, use a fresh root")
        if not env.exists():
            if action != "prepare":
                raise ValueError("missing runner environment")
            publish(env, text)
        return "present" if action == "status" else "verified"

    if env.exists():
        raise ValueError("existing unmanaged environment, choose a fresh root")
    if action != "prepare":
        if action == "status":
            return "partial" if directory.exists() else "missing"
        raise ValueError("missing data receipt")
    preflight(root, spec, options)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=state) as stage:
        text = materialize(spec, directory, Path(stage))
    roots = parse_roots(text, directory)
    payload = inventory(spec, directory, roots)
    relative = {k: str(v.relative_to(directory)) for k, v in roots.items()}
    publish(receipt, json.dumps(dict(plan=spec, roots=relative, inventory=payload), indent=2) + "\n")
    publish(env, text)
    return "prepared"


def execute(action, root, spec, options):
    if action != "prepare":
        return run(action, root, spec, options)
    # Runner shell tooling requires simple, whitespace-free paths.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(root)):
        raise ValueError("use a simple runner path without spaces or shell metacharacters")
    for subdir in ("data-state", "envs", "data"):
        path = root / subdir
        if path.is_symlink():
            raise ValueError(f"redirected output directory: {path}")
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = root / "data-state" / f"{spec['track']}.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(action, root, spec, options)
