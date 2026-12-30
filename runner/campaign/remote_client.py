#!/usr/bin/env python3
"""Agent-side entry point. Only the host can select the site and trial."""
import base64
import json
from pathlib import Path
import socket
import sys


def main(argv, address="/run/remote-slurm/socket"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(address)
        conn.sendall(json.dumps(argv).encode() + b"\n")
        result = json.load(conn.makefile("rb"))
    if result["code"] == 0 and "artifact" in result:
        path = Path(result["name"])
        with path.open("xb") as f:
            f.write(base64.b64decode(result["artifact"], validate=True))
        print(json.dumps({"file": str(path), "bytes": path.stat().st_size}))
    else:
        print(result["output"], end="", file=sys.stderr if result["code"] else sys.stdout)
    return result["code"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
