"""Read task metadata and Compose data bindings without runtime interpolation."""
import hashlib
import re
import tomllib
from pathlib import Path

import yaml

RUNNER = Path(__file__).resolve().parents[1]
TASKS = RUNNER.parent / "tasks"
DATA = "TASK_DATA_DIR"
PRIVATE = "TASK_PRIVATE_DIR"
ACCESS = {
    "brain-computer-interface-decoding": "approved controlled EEG release",
    "natural-disease-progression": "credentialed MIMIC-IV release",
    "mass-spectrometry-molecule-retrieval": "private grader labels",
    "surface-code-decoding": "private grader labels",
    "crystal-structure-generation": "UMA access and hull license review",
}


def bindings(path, development):
    services = yaml.safe_load(path.read_text())["services"]
    for service, spec in services.items():
        for volume in spec.get("volumes", []):
            if isinstance(volume, str):
                if re.fullmatch(r"[a-zA-Z0-9_.-]+:/[^:]+(?::(?:ro|rw))?", volume):
                    continue  # named volumes
                source, sep, rest = volume.partition("}")
                suffix, colon, rest = rest.partition(":")
                if not sep or not colon:
                    raise ValueError(f"unsupported volume in {path.name}")
                source += "}" + suffix
                target, _, mode = rest.partition(":")
                readonly = mode == "ro"
            else:
                source = volume.get("source", "")
                target = volume["target"]
                readonly = volume.get("type") == "bind" and volume.get("read_only") is True
            if re.fullmatch(r"\$\{TASK_(?:RESEARCH_DIR|VERIFIER_SCRATCH)(?::\?[^}]*)?\}", source):
                if target != "/workspace/research":
                    raise ValueError(f"unexpected scratch target: {target}")
                continue
            match = re.fullmatch(r"\$\{(TASK_DATA_DIR|TASK_PRIVATE_DIR)(?::\?[^}]*)?\}(/[^$]*)?", source)
            if not match or not readonly:
                raise ValueError(f"unsupported data binding for {service} at {target}")
            root, suffix = match.groups()
            relative = (suffix or "").removeprefix("/")
            if ".." in Path(relative).parts or Path(relative).is_absolute():
                raise ValueError("unsafe data source")
            if development and (root != DATA or not target.startswith("/workspace/data/")
                                or ".." in Path(target).parts):
                raise ValueError(f"unsafe development binding at {target}")
            yield dict(service=service, root=root, path=relative, target=target)


def plan(task):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", task.name):
        raise ValueError("invalid task name")
    script = RUNNER / "prepare.sh"
    if f"  {task.name})" not in script.read_text():
        raise ValueError(f"no runner preparation recipe for {task.name}")
    data = task / "environment/data"
    if not (data / "MATERIALIZE.md").is_file():
        raise ValueError("missing materialization guide")
    # Include release pins and the actual top-level installation scripts.
    inputs = [script, RUNNER / "Dockerfile.prepare"]
    inputs.extend(sorted(p for p in data.iterdir() if p.suffix in (".json", ".py", ".sh", ".txt") and p.is_file()))
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return dict(track=task.name, version=tomllib.loads((task / "task.toml").read_text())["task"]["version"],
                recipe_sha256=digest.hexdigest(), access=ACCESS.get(task.name),
                guide=f"tasks/{task.name}/environment/data/MATERIALIZE.md",
                development=list(bindings(task / "environment/docker-compose.yaml", True)),
                verification=list(bindings(task / "tests/docker-compose.yaml", False)))
