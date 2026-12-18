"""Read the actual single-node allocation, never the requested TRES."""
import os
import re
import subprocess


def allocation():
    def positive(value):
        return int(value) if value.isdecimal() and int(value) > 0 else None

    cpus = positive(os.getenv("SLURM_CPUS_ON_NODE", ""))
    memory = positive(os.getenv("SLURM_MEM_PER_NODE", ""))
    per_cpu = positive(os.getenv("SLURM_MEM_PER_CPU", ""))
    try:
        info = subprocess.check_output(
            ["scontrol", "show", "job", "-o", os.environ["SLURM_JOB_ID"]],
            text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        info = ""
    match = re.search(r"\bAllocTRES=(\S+)", info)
    if match:
        fields = dict(item.split("=", 1) for item in match[1].split(",") if "=" in item)
        cpus = positive(fields.get("cpu", "")) or cpus
        size = re.fullmatch(r"([1-9]\d*)([KMGT]?)", fields.get("mem", ""))
        if size:
            memory = int(size[1]) * {"K": 1, "": 1024, "M": 1024, "G": 1024**2,
                                     "T": 1024**3}[size[2]] // 1024
    if not memory and cpus and per_cpu:
        memory = cpus * per_cpu
    return {"cpus": cpus, "memory_mb": memory}


if __name__ == "__main__":
    values = allocation()
    print(values["cpus"] or 0, values["memory_mb"] or 0)
