"""Validate a GPU profile shared by research and independent scoring."""
import json
from pathlib import Path
import re
import subprocess
import sys

from harbor_ext import budget


def compute_profile(config):
    # Older configuration files supplied only a per-H100 hourly rate.
    if "compute" not in config:
        return dict(gpu_type="H100", gpus=1, gpu_hourly_usd=str(
            budget.decimal(config.get("gpu_hourly_usd", "2.50"), "gpu_hourly_usd")))
    compute = config["compute"]
    if ("gpu_hourly_usd" in config or not isinstance(compute, dict)
            or set(compute) - {"recommended_cpus", "recommended_memory_mb"}
            != {"gpu_type", "gpus", "gpu_hourly_usd"}):
        raise ValueError("set gpu_type, gpus and gpu_hourly_usd together in compute")
    for key in ("recommended_cpus", "recommended_memory_mb"):
        if key in compute and (type(compute[key]) is not int or compute[key] < 1):
            raise ValueError(f"compute.{key} must be a positive integer")
    sku = compute["gpu_type"]
    if not isinstance(sku, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", sku):
        raise ValueError("expected a GPU model such as H100 or A100")
    if type(compute["gpus"]) is not int or compute["gpus"] < 1:
        raise ValueError("compute.gpus must be a positive integer")
    return dict(compute, gpu_type=sku.upper(), gpu_hourly_usd=str(
        budget.decimal(compute["gpu_hourly_usd"], "gpu_hourly_usd")))


def check_indices(gpu, count):
    ids = gpu.split(",")
    if len(ids) != count or any(not re.fullmatch(r"0|[1-9][0-9]*", i) for i in ids) or len(set(ids)) != count:
        raise ValueError(f"select {count} distinct numeric GPU indices")


def check_gpu(gpu, gpu_type="H100", count=1):
    check_indices(gpu, count)
    names = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=name",
                                     "--format=csv,noheader"], text=True).strip().splitlines()
    if len(names) != count or any(not re.search(r"\b" + re.escape(gpu_type) + r"\b", n, re.I)
                                  or "MIG " in n for n in names):
        raise ValueError(f"expected {count} x {gpu_type} on devices {gpu}, found {names}")
    return ", ".join(names)


if __name__ == "__main__":
    try:
        config = json.loads(Path(sys.argv[1]).read_text())
        if not isinstance(config, dict) or "compute" not in config:
            raise ValueError("expected a compute object")
        profile = compute_profile(config)
        print(profile["gpu_type"], profile["gpus"], profile["gpu_hourly_usd"])
    except (OSError, ValueError, budget.AccountingError) as exc:
        sys.exit(str(exc))
