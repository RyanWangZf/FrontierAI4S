"""Read the development service only. Never resolve runtime environment variables."""
import hashlib
import json
from pathlib import Path
import re
import tomllib

import yaml

PROFILES = Path(__file__).with_name("profiles")
EMU = "/dev/.buildkit_qemu_emulator"


def profile(name):
    path = Path(name) if name.endswith(".json") else PROFILES / f"{name}.json"
    data = json.loads(path.read_text())
    if set(data) - {"platform", "export", "emulation", "build_args"}:
        raise ValueError("unknown profile option")
    if data["platform"] not in ("linux/amd64", "linux/arm64") or data["export"] not in ("docker", "enroot"):
        raise ValueError("unsupported platform or export format")
    for task, args in data.get("build_args", {}).items():
        if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
            raise ValueError(f"expected a build argument mapping for {task}")
    if "emulation" in data:
        em = data["emulation"]
        if data["platform"] != "linux/amd64" or set(em) != {
            "image", "guest_base", "uv_timeout", "pip_timeout", "uv_downloads", "bash_tracks"
        }:
            raise ValueError("invalid AMD64 emulation profile")
        if not re.fullmatch(r"[a-z0-9./:_-]+@sha256:[a-f0-9]{64}", em["image"]):
            raise ValueError("pin the emulator image by digest")
        if not re.fullmatch(r"0x[0-9a-fA-F]+", em["guest_base"]):
            raise ValueError("expected a hexadecimal guest base")
        for key in ("uv_timeout", "pip_timeout", "uv_downloads"):
            if type(em[key]) is not int or em[key] < 1:
                raise ValueError(f"expected positive integer for {key}")
        if not isinstance(em["bash_tracks"], list) or not all(isinstance(t, str) for t in em["bash_tracks"]):
            raise ValueError("bash_tracks must be a list of task names")
    return data


def emulate(source, track, em):
    """Wrap shell RUNs in a disposable BuildKit mount, preserving other mounts."""
    if re.search(r"(?im)^\s*(SHELL\s|#\s*escape\s*=)|--from=\d|\bfrontier_emulator\b|<<", source):
        raise ValueError("unsupported Dockerfile syntax for explicit emulation")
    shell = "/bin/bash" if track in em["bash_tracks"] else "/bin/sh"
    env = (f"export QEMU_GUEST_BASE={em['guest_base']} UV_HTTP_TIMEOUT={em['uv_timeout']} "
           f"PIP_DEFAULT_TIMEOUT={em['pip_timeout']} UV_CONCURRENT_DOWNLOADS={em['uv_downloads']}")
    if not re.search(r"(?im)^[ \t]*FROM\s+", source):
        raise ValueError("missing FROM stage")
    stage = f"FROM --platform=$BUILDPLATFORM {em['image']} AS frontier_emulator\n"
    mount = f"--mount=type=bind,from=frontier_emulator,source=/usr/bin/buildkit-qemu-x86_64,target={EMU}"
    # Insert before the first FROM so parser directives and global ARGs stay in place.
    source = re.sub(r"(?im)^[ \t]*FROM\s+", lambda m: stage + m[0], source, count=1)
    lines = iter(source.splitlines())
    result = []
    for line in lines:
        if not re.match(r"(?i)^\s*RUN\s", line):
            result.append(line)
            continue
        while line.endswith("\\"):
            part = next(lines, None)
            if part is None or part.lstrip().startswith("#"):
                raise ValueError("unsupported RUN continuation")
            line = line[:-1] + part
        match = re.fullmatch(r"\s*RUN\s+((?:--mount=\S+\s+)*)(.*)", line, re.I)
        flags, command = match.groups()
        if command.startswith(("[", "--")):
            raise ValueError("explicit emulation requires shell-form RUN with optional mounts")
        argv = [EMU, shell, "-c", f"{env} && {command}"]
        result.append(f"RUN {flags}{mount} {json.dumps(argv)}")
    return "\n".join(result) + "\n"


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
    rendered = emulate(raw.decode(), name, config["emulation"]).encode() if "emulation" in config else raw
    arch = config["platform"].split("/")[1]
    tag = f"frontier-local/{name}:{version}-{arch}" + ("-emulated" if "emulation" in config else "")
    spec = dict(track=name, version=version, platform=config["platform"], tag=tag,
                context=context.relative_to(repo).as_posix(), dockerfile=path.relative_to(repo).as_posix(),
                target=build.get("target"), build_args=args, ignore_sha256=ignore_hash,
                dockerfile_sha256=hashlib.sha256(raw).hexdigest())
    if "emulation" in config:
        spec["recipe_sha256"] = hashlib.sha256(rendered).hexdigest()
    return spec, rendered
