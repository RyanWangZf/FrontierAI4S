#!/usr/bin/env python3
"""Offline fixture. Exercise the real CLI stream reader and subset scorer."""
import json
import os
from pathlib import Path
import sys
import time

if "--version" in sys.argv:
    sys.exit(print("0.0.1-smoke"))
if "--help" in sys.argv:
    sys.exit(print("--output-format --continue --include-partial-messages --disallowedTools"))

import numpy as np
base = Path("/opt/alphaqubit")
sys.path.insert(0, str(base))
from qecbench.data import sha256, write_json, SCHEMA
from qecbench.scoring import score

cfg = json.loads(Path("/tmp/launch.json").read_text())
n = cfg["segment"]["number"]
sid = "smoke-session"
transcript = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects/-workspace" / (sid + ".jsonl")
data = Path("research")
name = "surface_code_bX_d3_r01_center_1_1"
if n == 1:
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({"session": sid, "job": cfg["segment"]["job"]}) + "\n")
    ids = np.arange(32, dtype=np.uint64)
    detectors = np.arange(32, dtype=np.uint8).reshape(-1, 1)
    np.savez(data / "samples.npz", sample_ids=ids, detectors=detectors, labels=(detectors[:, 0] & 1))
    (data / "circuit.stim").write_text("# synthetic diagnostic only\n")
    row = dict(name=name, distance=3, basis="X", rounds=1, group="d3_bX_center_1_1",
               num_detectors=8, shots=len(ids), arrays="samples.npz", circuit="circuit.stim",
               arrays_sha256=sha256(data / "samples.npz"), circuit_sha256=sha256(data / "circuit.stim"))
    write_json(data / "manifest.json", dict(schema=SCHEMA, split="validation", conditions=[row]))
    Path("workspace-marker").write_text(cfg["segment"]["job"])
    time.sleep(max(0, float(Path("/tmp/drain").read_text()) - time.time() + .05))
elif n == 2:
    prior = json.loads(transcript.read_text())
    if (sys.argv[sys.argv.index("--resume")+1] != sid or prior["session"] != sid or
            prior["job"] != Path("workspace-marker").read_text() or prior["job"] == cfg["segment"]["job"]):
        raise RuntimeError("wrong restored session, job or workspace")
    with np.load(data / "samples.npz") as inputs:
        predictions = (inputs["detectors"][:, 0] & 1).astype(np.float32)
        np.savez(Path("submission") / (name + ".npz"), sample_ids=inputs["sample_ids"], probabilities=predictions)
    report = score(data, Path("submission"), data, base / "score_config.json",
                   require_full_suite=False, validation=True)
    if report["status"] != "valid" or report["shots"] != 32 or report["performance"] != 1:
        raise RuntimeError("subset diagnostic failed")
    write_json(Path("/logs/agent/smoke.json"), dict(synthetic=True, previous_job=prior["job"],
               session=sid, status=report["status"], shots=report["shots"], numpy=np.__version__))
else:
    raise RuntimeError("unexpected segment")


def stream(kind, **fields):
    return dict(type="stream_event", session_id=sid, event=dict(type=kind, **fields))


model = cfg["model"]
events = [stream("message_start", message=dict(id=f"m{n}", model=model, usage=dict(input_tokens=0, output_tokens=0))),
          stream("message_delta", usage=dict(output_tokens=24000)), stream("message_stop"),
          dict(type="result", session_id=sid, modelUsage={model: dict(inputTokens=0, outputTokens=n*24000,
                                                                    cacheReadInputTokens=0, cacheCreationInputTokens=0)})]
for event in events:
    print(json.dumps(event))
