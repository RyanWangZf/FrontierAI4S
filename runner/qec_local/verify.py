"""Trusted stages, each launched in a fresh isolated Apptainer process."""
import json
from pathlib import Path
import sys
import socket
from main_verifier import validate_submission, seal_output, load_manifest
from grader import grade

if {name for _, name in socket.if_nameindex()} != {"lo"}:
    raise RuntimeError("Network must be disabled")
stage = sys.argv[1]
inputs = Path("/benchmark")
if stage == "validate":
    validate_submission(Path("/package"))
elif stage == "seal":
    seal_output(Path("/predictions"), Path("/out/run"), inputs, load_manifest(inputs), "local")
elif stage == "grade":
    grade(Path("/sealed/run"), inputs, Path("/private"), Path("/opt/task/score_config.json"),
          Path("/out"), json.loads(Path("/sealed/READY").read_text()))
