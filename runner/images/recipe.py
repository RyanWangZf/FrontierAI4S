"""Read the development service only. Never resolve runtime environment variables."""
import hashlib
import json
from pathlib import Path
import re
import tomllib

import yaml

PROFILES = Path(__file__).with_name("profiles")


def profile(name):
    path = Path(name) if name.endswith(".json") else PROFILES / f"{name}.json"
    data = json.loads(path.read_text())
    if set(data) - {"platform", "export", "build_args"}:
        raise ValueError("unknown profile option")
    if data["platform"] not in ("linux/amd64", "linux/arm64") or data["export"] != "docker":
        raise ValueError("unsupported platform or export format")
    for task, args in data.get("build_args", {}).items():
        if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
            raise ValueError(f"expected a build argument mapping for {task}")
    return data


def recipe(repo, name, config):
    task = repo / "tasks" / name
    env = task / "environment"
    build = yaml.safe_load((env / "docker-compose.yaml").read_text())["services"]["main"]["build"]
    if isinstance(build, str):
        build = {"context": build}
    if "target" in build and not re.fullmatch(r"[a-zA-Z0-9_.-]+", build["target"]):
        raise ValueError("expected a literal build target")
    if set(build) - {"context", "dockerfile", "target", "args"}:
        raise ValueError("unsupported Compose build options")
    context = (env / build["context"]).resolve()
    path = (context / build.get("dockerfile", "Dockerfile")).resolve()
    if not context.is_relative_to(task) or not path.is_relative_to(task) or not context.is_dir():
        raise ValueError("build paths must stay in the task")
    args = {}
    for key, value in build.get("args", {}).items():
        default = re.fullmatch(r"\$\{\w+:-([^{}$]+)\}", str(value))
        value = default[1] if default else value
        if value is None or "$" in str(value) or not re.fullmatch(r"\w+", key):
            raise ValueError("expected literal build args or explicit Compose defaults")
        args[key] = str(value)
    overrides = config.get("build_args", {}).get(name, {})
    if set(overrides) - set(args):
        raise ValueError(f"undeclared build argument for {name}")
    args.update(overrides)
    version = tomllib.loads((task / "task.toml").read_text())["task"]["version"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or not re.fullmatch(r"[\w.-]+", version):
        raise ValueError("invalid track or version")
    ignore = path.with_name(path.name + ".dockerignore")
    if not ignore.is_file():
        ignore = context / ".dockerignore"
    if ignore.is_symlink():
        raise ValueError("expected a regular Docker ignore file")
    ignore_hash = hashlib.sha256(ignore.read_bytes()).hexdigest() if ignore.is_file() else None
    raw = path.read_bytes()
    arch = config["platform"].split("/")[1]
    tag = f"frontier-local/{name}:{version}-{arch}"
    return dict(track=name, version=version, platform=config["platform"], tag=tag,
                context=context.relative_to(repo).as_posix(), dockerfile=path.relative_to(repo).as_posix(),
                target=build.get("target"), build_args=args, ignore_sha256=ignore_hash,
                dockerfile_sha256=hashlib.sha256(raw).hexdigest())
