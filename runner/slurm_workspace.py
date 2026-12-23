"""Small, one-way code updates to a persistent remote working directory."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10"]
EXCLUDES = [
    ".*", "__pycache__/", "venv/", "node_modules/", "data/", "datasets/",
    "results/", "output/", "outputs/", "checkpoints/", "cache/", "logs/",
    "*.pyc", "*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.onnx", "*.bin",
    "*.npy", "*.npz", "*.h5", "*.parquet", "*.pem", "*.key", "id_rsa", "id_ed25519",
    "credentials.json", "auth.json",
]


def filters(local, config_file):
    patterns = list(EXCLUDES)
    config_file = config_file.resolve()
    if local in config_file.parents:
        patterns.append("/" + config_file.relative_to(local).as_posix())
    ignore = local / ".frontierignore"
    if ignore.is_symlink():
        raise ValueError(".frontierignore must not be a symlink")
    if ignore.is_file():
        for line in ignore.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("!", "+ ", "- ")):
                raise ValueError(".frontierignore accepts exclusion patterns only")
            patterns.append(line)
    return patterns


def workspace(args, config):
    configured = config.pop("local_workspace", None)
    local = Path(args.workspace or configured or Path.cwd()).expanduser().resolve()
    if not local.is_dir() or local in (Path.home(), Path(local.anchor)):
        raise ValueError("choose a dedicated workspace directory with --workspace")
    key = args.workspace_id or config.get("workspace_id") or hashlib.sha256(os.fsencode(local)).hexdigest()[:24]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key):
        raise ValueError("invalid workspace ID")
    root = Path(config["root"])
    if not root.is_absolute() or ".." in root.parts or root == Path(root.anchor):
        raise ValueError("expected an absolute, dedicated remote root")
    return local, root / "workspaces" / key


def sync(local, remote, host, config, config_file, script=None):
    limit = config.get("max_file_bytes", 8 * 1024 * 1024)
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_file_bytes must be a positive integer")
    budget = config.get("max_workspace_bytes", 64 * 1024 * 1024)
    if type(budget) is not int or budget <= 0:
        raise ValueError("max_workspace_bytes must be a positive integer")
    # Build a bounded list locally before asking either end to checksum files.
    # A dry run into an empty directory applies rsync's own exclusion semantics.
    rules = "\n".join(filters(local, config_file)) + "\n"
    with tempfile.TemporaryDirectory() as empty:
        preview = subprocess.run(
            ["rsync", "-rni8", "--out-format=%i %l %n", "--exclude-from=-",
             "--max-size=" + str(limit), "--", str(local) + "/", empty + "/"],
            input=rules, text=True, stdout=subprocess.PIPE, check=True)
    names = []
    total = 0
    for line in preview.stdout.split("\n"):
        if line.startswith(">f"):
            size, name = line[12:].split(" ", 1)
            if re.search(r"\\#[0-7]{3}", name):
                raise ValueError("unsupported escaped filename in workspace")
            names.append(name)
            total += int(size)
    if total > budget:
        raise ValueError(f"workspace exceeds {budget} bytes, narrow --workspace or add .frontierignore")
    if script and script not in names:
        raise ValueError("script missing from sync, check .frontierignore and file size")
    # No recursion here. Only the regular files selected above may be sent.
    command = ["rsync", "-tpci", "--chmod=go-rwx", "--mkpath", "--secluded-args",
               "--out-format=%i", "--max-size=" + str(limit), "--from0", "--files-from=-",
               "-e", shlex.join(SSH), "--", str(local) + "/", f"{host}:{remote}/"]
    result = subprocess.run(command, input="\0".join(names), stdout=subprocess.PIPE,
                            text=True, check=True)
    files = result.stdout.splitlines()
    return {"workspace": str(remote), "transferred": sum(line.startswith("<") for line in files)}


@contextmanager
def lock_workspace(local):
    fd = os.open(local, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
