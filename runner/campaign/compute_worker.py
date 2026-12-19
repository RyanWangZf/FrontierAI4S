"""Trusted compute-node bootstrap. Resolve assigned GPUs before entering Pyxis."""
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def devices(count):
    ids = (os.environ.get("SLURM_STEP_GPUS") or os.environ["SLURM_JOB_GPUS"]).split(",")
    lines = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                     "--format=csv,noheader"], text=True).splitlines()
    visible = dict(line.split(", ") for line in lines)
    selected = list(visible.values()) if len(visible) == count else [visible[i] for i in ids]
    if len(selected) != count or len(set(selected)) != count or any(
            not re.fullmatch(r"GPU-[a-fA-F0-9-]+", u) for u in selected):
        raise ValueError("cannot identify allocated devices")
    return ",".join(selected)


def inside(count, gpu_type, args):
    driver = ctypes.CDLL("libcuda.so.1")
    actual = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(actual)) or actual.value != count:
        raise RuntimeError("wrong CUDA device count")
    for i in range(count):
        name = ctypes.create_string_buffer(256)
        if driver.cuDeviceGetName(name, len(name), i) or gpu_type not in name.value.decode().upper().split():
            raise RuntimeError("unexpected GPU model")
        print(name.value.decode(), flush=True)
    os.environ.update(OUTPUT_DIR="/output", TMPDIR="/tmp", HOME="/tmp", XDG_CACHE_HOME="/cache",
                      HF_HOME="/cache/hf", TORCH_HOME="/cache/torch")
    os.execvp("bash", ["bash", "/run/trial.sh", *args])


def step(work, spec, count, gpu_type, args):
    workspace = Path.cwd()
    mounts = [f"{workspace}:/workspace/research:rw", f"{work}/run.sh:/run/trial.sh:ro",
              f"{work}/worker.py:/run/worker.py:ro", f"{work}/output:/output:rw",
              f"{work}/cache:/cache:rw", f"{work}/tmp:/tmp:rw"]
    if spec.get("data"):
        mounts.append(spec["data"] + ":/workspace/data:ro")
    if any(c in str(p) for p in (work, workspace) for c in ",:\n"):
        raise ValueError("invalid mount source")
    return ["srun", "--overlap", "--nodes=1", "--ntasks=1", f"--gres=gpu:{count}",
            "--container-image=" + spec["image"], "--no-container-mount-home",
            "--no-container-entrypoint", "--no-container-remap-root",
            "--container-mounts=" + ",".join(mounts), "--container-workdir=/workspace/research",
            "--export=HOME,NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES",
            "--container-env=NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES",
            "python3", "-I", "/run/worker.py", "inside", str(count), gpu_type, *args]


if __name__ == "__main__":
    mode, n, sku, *args = sys.argv[1:]
    if mode == "inside":
        inside(int(n), sku, args)
    elif mode == "launch":
        work = Path(__file__).parent
        spec = json.loads(args.pop(0))
        os.environ.update(HOME=str(work / "tmp"), NVIDIA_VISIBLE_DEVICES=devices(int(n)),
                          NVIDIA_DRIVER_CAPABILITIES="compute,utility")
        os.execvp("srun", step(work, spec, int(n), sku, args))
