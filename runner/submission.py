#!/usr/bin/env python3
"""Explicit submission capture, with a host-owned archive and an agent-only Unix socket.

Only the socket and client are mounted in the research container. A successful
client invocation means the complete package has been atomically published on
the host. The official verifier never reads a mutable research directory.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time

SOCKET = "/run/frontier-submit/socket"
CHUNK = 1024 * 1024


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def entries(root):
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdecimal())


def package_hash(code):
    """Hash file contents, paths, executable modes and relative symlink targets."""
    manifest = []
    for path in sorted(code.rglob("*")):
        row = [path.relative_to(code).as_posix()]
        if path.is_symlink():
            row += ["link", os.readlink(path)]
        elif path.is_dir():
            row += ["dir"]
        elif path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(CHUNK), b""):
                    h.update(block)
            row += ["file", path.stat().st_mode & 0o777, h.hexdigest()]
        else:
            raise ValueError("unsupported package entry: " + str(path))
        manifest.append(row)
    if not manifest:
        raise ValueError("submission package is empty")
    return "sha256:" + hashlib.sha256(
        json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def require_safe_tar():
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("submission archiving requires Python tarfile.data_filter (Python 3.12 or patched older Python)")


def safe_member(member, destination):
    # Use the standard data filter to reject traversal, external symlinks,
    # device files and other unsafe entries. Do not strip executable bits.
    if member.issym() and os.path.isabs(member.linkname):
        raise ValueError("absolute symlinks are not portable")
    return tarfile.data_filter(member, destination)


def commit_tar(root, archive, kind, captured_at=None):
    require_safe_tar()
    root.mkdir(parents=True, exist_ok=True)
    captured_at = time.time() if captured_at is None else captured_at
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=root) as work:
        stage = Path(work) / "entry"
        code = stage / "code"
        code.mkdir(parents=True)
        with tarfile.open(fileobj=archive, mode="r:") as tf:
            tf.extractall(code, filter=safe_member)
        digest = package_hash(code)
        start = float((root / ".start").read_text()) if (root / ".start").exists() else captured_at
        with (root / ".capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ids = entries(root)
            sid = f"{int(ids[-1].name) + 1 if ids else 1:06d}"
            write_json(stage / "metadata.json", {
                "submission_id": sid,
                "kind": kind,
                "captured_at_epoch": captured_at,
                "captured_at_utc": datetime.datetime.fromtimestamp(
                    captured_at, datetime.timezone.utc).isoformat(),
                "elapsed_seconds": max(0.0, captured_at - start),
                "content_hash": digest,
                "evaluation_status": "pending",
            })
            # Same filesystem, a single rename; incomplete entries never appear
            # as numbered submissions. Do not reuse an existing ID.
            stage.rename(root / sid)
        return sid


def read_exact(stream, size):
    block = stream.read(size)
    if len(block) != size:
        raise EOFError("submission stream ended before commit")
    return block


def receive(conn, root):
    """A zero-length frame is emitted only after tar exits successfully."""
    conn.settimeout(300)
    with conn.makefile("rb") as stream, tempfile.TemporaryFile(dir=root) as archive:
        while True:
            length, = struct.unpack("!I", read_exact(stream, 4))
            if length == 0:
                break
            if length > CHUNK:
                raise ValueError("invalid submission frame")
            archive.write(read_exact(stream, length))
        captured_at = time.time()
        archive.seek(0)
        return commit_tar(root, archive, "agent", captured_at)


def serve(root, address):
    require_safe_tar()
    root.mkdir(parents=True, exist_ok=True)
    (root / ".start").write_text(str(time.time()) + "\n")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(address))
        os.chmod(address, 0o666)
        listener.listen(16)
        while True:
            conn, _ = listener.accept()
            with conn:
                try:
                    sid = receive(conn, root)
                    response = {"submission_id": sid}
                    print("archived submission " + sid, flush=True)
                except Exception as exc:
                    # Return a generic failure to the agent; retain details only
                    # in the host log (which can contain host paths).
                    print(f"capture failed: {exc}", file=sys.stderr, flush=True)
                    response = {"error": "submission capture failed"}
                try:
                    conn.sendall((json.dumps(response) + "\n").encode())
                except OSError:
                    pass


def submit(package, address=SOCKET):
    if not package.is_dir():
        raise ValueError("package directory does not exist")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(address))
        # GNU tar returns nonzero if a file changes during reading. The caller
        # must still keep the package quiescent until the acknowledgement.
        with subprocess.Popen(["tar", "-C", str(package), "-cf", "-", "."],
                              stdout=subprocess.PIPE) as tar:
            try:
                for block in iter(lambda: tar.stdout.read(CHUNK), b""):
                    conn.sendall(struct.pack("!I", len(block)) + block)
                if tar.wait() != 0:
                    raise RuntimeError("tar failed; no submission was committed")
            finally:
                if tar.poll() is None:
                    tar.kill()
        conn.sendall(struct.pack("!I", 0))
        with conn.makefile("rb") as stream:
            response = json.loads(stream.readline())
        if "submission_id" not in response:
            raise RuntimeError(response.get("error", "submission failed"))
        return response["submission_id"]


def archive_local(root, package, kind, captured_at=None):
    """Archive the final Harbor artifact (including legacy agents' packages)."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root) as archive:
        subprocess.run(["tar", "-C", str(package), "-cf", "-", "."],
                       stdout=archive, check=True)
        archive.seek(0)
        return commit_tar(root, archive, kind, captured_at)


def research_entry(metadata, grace):
    return metadata["kind"] != "grace" and (
        grace is None or metadata["kind"] == "final" or
        metadata["captured_at_epoch"] <= grace["research_end_epoch"])


def grace_info(root):
    path = root.parent / "grace-period.json"
    return read_json(path) if path.exists() else None


def picks(root, policy, k):
    rows = [(p.name, read_json(p / "metadata.json")) for p in entries(root)]
    if policy == "all":
        return [sid for sid, _ in rows]
    mandatory = {sid for sid, m in rows if m["kind"] in ("final", "grace")}
    if policy == "sampled":
        if k < 1:
            raise ValueError("sample count must be positive")
        grace = grace_info(root)
        candidates = [sid for sid, m in rows if research_entry(m, grace)]
        if len(candidates) <= k:
            mandatory.update(candidates)
        elif k == 1:
            mandatory.add(candidates[-1])
        else:
            mandatory.update(candidates[round(i * (len(candidates) - 1) / (k - 1))]
                             for i in range(k))
    return [sid for sid, _ in rows if sid in mandatory]


def status(entry, state, attempt):
    metadata = read_json(entry / "metadata.json")
    metadata.update(evaluation_status=state, evaluation_attempt=attempt)
    write_json(entry / "metadata.json", metadata)


def completed(entry):
    try:
        reward = read_json(entry / "reward.json")
        # Harbor reward.json is a numeric reward map.
        return bool(reward) and isinstance(reward, dict) and all(
            type(value) in (int, float) and value == value and abs(value) != float("inf")
            for value in reward.values())
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def curve(root):
    grace = grace_info(root)
    rows = []
    for entry in entries(root):
        m = read_json(entry / "metadata.json")
        if m["evaluation_status"] == "completed" and research_entry(m, grace) and completed(entry):
            rows.append((m["elapsed_seconds"] / 3600, read_json(entry / "reward.json")))
    keys = sorted({key for _, reward in rows for key in reward})
    lines = ["\t".join(["hours"] + keys)]
    lines += ["\t".join([f"{hours:.6f}"] + [str(reward.get(key, "")) for key in keys])
              for hours, reward in sorted(rows, key=lambda row: row[0])]
    (root.parent / "curve.tsv").write_text("\n".join(lines) + "\n")


def main():
    if Path(sys.argv[0]).name == "frontier-submit":
        parser = argparse.ArgumentParser(description="Archive a complete FrontierAI4S submission")
        parser.add_argument("package", type=Path, nargs="?", default=Path("/workspace/submission"))
        print(submit(parser.parse_args().package))
        return
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("root", type=Path)
    p.add_argument("address", type=Path)
    p = sub.add_parser("archive")
    p.add_argument("root", type=Path)
    p.add_argument("package", type=Path)
    p.add_argument("kind", choices=("final", "grace"))
    p.add_argument("--captured-at", type=float)
    p = sub.add_parser("picks")
    p.add_argument("root", type=Path)
    p.add_argument("policy", choices=("all", "final", "sampled"))
    p.add_argument("k", type=int, nargs="?", default=6)
    p = sub.add_parser("status")
    p.add_argument("entry", type=Path)
    p.add_argument("state", choices=("running", "completed", "failed"))
    p.add_argument("attempt")
    p = sub.add_parser("valid-reward")
    p.add_argument("entry", type=Path)
    p = sub.add_parser("curve")
    p.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.root, args.address)
    elif args.command == "archive":
        print(archive_local(args.root, args.package, args.kind, args.captured_at))
    elif args.command == "picks":
        print("\n".join(picks(args.root, args.policy, args.k)))
    elif args.command == "status":
        status(args.entry, args.state, args.attempt)
    elif args.command == "valid-reward":
        sys.exit(0 if completed(args.entry) else 1)
    elif args.command == "curve":
        curve(args.root)


if __name__ == "__main__":
    main()
