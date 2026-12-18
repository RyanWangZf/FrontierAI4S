"""Pin Compose GPU reservations, including GPU-enabled verifier sidecars."""
import json


def gpu_overlay(compose, count, pool):
    ids = [i.strip() for i in pool.split(",") if i.strip()]
    if not ids:
        ids = [str(i) for i in range(count)]
    if len(ids) < count or len(set(ids)) != len(ids):
        raise ValueError(f"need {count} distinct GPU IDs")
    ids = ids[:count]
    services = {"main"}
    if compose.is_file():
        import yaml  # provided by the pinned Harbor image
        spec = yaml.safe_load(compose.read_text())
        for name, service in spec["services"].items():
            reservations = service.get("deploy", {}).get("resources", {}).get("reservations", {})
            if service.get("gpus") or any("gpu" in d.get("capabilities", [])
                                          for d in reservations.get("devices", [])):
                services.add(name)
    device = dict(driver="nvidia", capabilities=["gpu"], device_ids=ids)
    lines = ["services:"]
    for name in sorted(services):
        # Compose otherwise merges the original 'all' request with our IDs.
        lines.extend([f"  {json.dumps(name)}:", "    gpus: !reset []", "    deploy:",
                      "      resources:", "        reservations:",
                      "          devices: !override " + json.dumps([device])])
        # Keep device cgroup access across systemctl daemon-reload.
        if all(i.isdecimal() for i in ids):
            nodes = ["/dev/nvidia" + i for i in ids] + ["/dev/nvidiactl", "/dev/nvidia-uvm",
                                                       "/dev/nvidia-uvm-tools"]
            lines.append("    devices: " + json.dumps([f"{n}:{n}" for n in nodes]))
    return "\n".join(lines) + "\n"
