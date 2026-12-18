#!/usr/bin/env python3
"""Host-owned archive and internal transport for automatic submission capture.

The research container's watcher streams stable packages; the official
verifier reads only the host's numbered archive.
"""
import argparse
import ctypes
import select
import stat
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
            # Repeated filesystem notifications for an unchanged candidate
            # must not create repeated evaluation jobs. Keep reverts to an
            # older, non-consecutive version as new events.
            if kind == "agent" and ids:
                last = read_json(ids[-1] / "metadata.json")
                if last["content_hash"] == digest:
                    return last["submission_id"]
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
        captured_at, = struct.unpack("!d", read_exact(stream, 8))
        if not (0 < captured_at <= time.time() + 1):
            raise ValueError("invalid capture timestamp")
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


def fingerprint(package):
    """Metadata consistency guard, not the archived content identity."""
    if package.is_symlink() or not package.is_dir():
        raise ValueError("submission must be a real directory")
    paths = [package] + sorted(package.rglob("*"))
    if len(paths) == 1:
        raise ValueError("submission package is empty")
    result = []
    for path in paths:
        s = path.lstat()
        if not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode) or stat.S_ISLNK(s.st_mode)):
            raise ValueError("unsupported submission entry")
        result.append((path.relative_to(package).as_posix(), s.st_dev, s.st_ino,
                       s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return tuple(result)


def submit(package, address=SOCKET, captured_at=None):
    before = fingerprint(package)
    captured_at = time.time() if captured_at is None else captured_at
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(address))
        # GNU tar checks for changes during reading. Also compare the tree
        # before/after, including inode changes from an atomic directory swap.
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
        if fingerprint(package) != before:
            raise RuntimeError("package changed during capture; retry on a stable version")
        conn.sendall(struct.pack("!Id", 0, captured_at))
        with conn.makefile("rb") as stream:
            response = json.loads(stream.readline())
        if "submission_id" not in response:
            raise RuntimeError(response.get("error", "submission failed"))
        return response["submission_id"]



# Linux inotify watches the parent for atomic publication and the current
# submission tree for direct writes. No task instruction or agent tool changes.
IN_ATTRIB = 0x00000004
IN_CLOSE_WRITE = 0x00000008
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ISDIR = 0x40000000
WATCH_MASK = (IN_ATTRIB | IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO |
              IN_CREATE | IN_DELETE | IN_DELETE_SELF | IN_MOVE_SELF)
EVENT = struct.Struct("iIII")


class Inotify:
    def __init__(self, package):
        self.package = package
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        self.libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
        self.fd = self.libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.watches = {}
        self.sync()

    def sync(self):
        paths = [self.package.parent]
        if self.package.is_dir() and not self.package.is_symlink():
            paths.append(self.package)
            for base, dirs, _ in os.walk(self.package, followlinks=False):
                paths.extend(Path(base) / d for d in dirs if not (Path(base) / d).is_symlink())
        current = {}
        for path in paths:
            wd = self.libc.inotify_add_watch(self.fd, os.fsencode(path), WATCH_MASK)
            if wd < 0:
                error = ctypes.get_errno()
                if error in (2, 20):  # directory disappeared during the scan
                    continue
                raise OSError(error, "inotify_add_watch", str(path))
            current[wd] = path
        for wd in self.watches.keys() - current.keys():
            self.libc.inotify_rm_watch(self.fd, wd)
        self.watches = current

    def events(self, timeout):
        if not select.select([self.fd], [], [], timeout)[0]:
            return []
        result = []
        # Read one bounded batch; do not starve capture on a busy producer.
        try:
            data = os.read(self.fd, 65536)
        except BlockingIOError:
            return []
        pos = 0
        while pos < len(data):
            wd, mask, cookie, length = EVENT.unpack_from(data, pos)
            pos += EVENT.size
            name = os.fsdecode(data[pos:pos + length].split(b"\0", 1)[0])
            pos += length
            path = self.watches.get(wd)
            if mask & IN_Q_OVERFLOW:
                print("inotify overflow: rescanning latest package; versions may be missed",
                      file=sys.stderr, flush=True)
                result.append((self.package, mask))
            elif path is not None and not mask & IN_IGNORED:
                result.append((path / name, mask))
        return result

    def close(self):
        os.close(self.fd)


def watch(package, address, ready, quiet=2.0, *, local_root=None):
    """Capture atomic directory publication promptly; debounce in-place edits.

    inotify is not a versioned filesystem: overwritten versions during a
    capture, process death or queue overflow are not recoverable. The final
    Harbor artifact is always archived separately by run.sh.
    """
    watcher = Inotify(package)
    try:
        ready.touch()
        deadline = time.monotonic() + quiet  # initial nonempty package
        event_time = time.time()
        retries = 0
        while True:
            timeout = None if deadline is None else max(0, deadline - time.monotonic())
            events = watcher.events(timeout)
            relevant = [(path, mask) for path, mask in events
                        if path == package or package in path.parents]
            if relevant:
                # A new root inode or nested directory needs fresh watches.
                if any(mask & (IN_ISDIR | IN_MOVE_SELF | IN_DELETE_SELF | IN_Q_OVERFLOW)
                       for _, mask in relevant):
                    watcher.sync()
                now = time.monotonic()
                event_time = time.time()
                atomic = any(path == package and mask & IN_MOVED_TO
                             for path, mask in relevant)
                deadline = now if atomic else now + quiet
                retries = 0
            if deadline is None or time.monotonic() < deadline:
                continue
            deadline = None
            if not package.is_dir() or not any(package.iterdir()):
                continue
            try:
                if local_root is None:
                    sid = submit(package, address, event_time)
                else:
                    sid = archive_local(local_root, package, "agent", event_time)
                print("captured submission " + sid, flush=True)
            except (OSError, ValueError, RuntimeError, EOFError, subprocess.CalledProcessError) as exc:
                print(f"submission capture deferred: {exc}", file=sys.stderr, flush=True)
                retries += 1
                if retries <= 3:
                    deadline = time.monotonic() + quiet
                # A subsequent change also triggers a fresh attempt.
    finally:
        watcher.close()


def archive_local(root, package, kind, captured_at=None):
    """Archive the final Harbor artifact (including legacy agents' packages)."""
    root.mkdir(parents=True, exist_ok=True)
    before = fingerprint(package)
    with tempfile.TemporaryFile(dir=root) as archive:
        fd = os.open(package, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            subprocess.run(["tar", "-C", f"/proc/self/fd/{fd}", "-cf", "-", "."],
                           stdout=archive, pass_fds=(fd,), check=True)
        finally:
            os.close(fd)
        if fingerprint(package) != before:
            raise RuntimeError("submission changed during capture")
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
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("root", type=Path)
    p.add_argument("address", type=Path)
    p = sub.add_parser("watch")
    p.add_argument("package", type=Path)
    p.add_argument("ready", type=Path)
    p.add_argument("--address", type=Path, default=Path(SOCKET))
    p.add_argument("--quiet", type=float, default=2.0)
    p.add_argument("--local-root", type=Path)
    p = sub.add_parser("check-package")
    p.add_argument("entry", type=Path)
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
    elif args.command == "watch":
        watch(args.package, args.address, args.ready, args.quiet, local_root=args.local_root)
    elif args.command == "check-package":
        sys.exit(0 if package_hash(args.entry / "code") ==
                 read_json(args.entry / "metadata.json")["content_hash"] else 1)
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
