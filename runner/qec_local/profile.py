"""Print an Apptainer task profile for materialized surface-code data."""
import argparse
import json
from pathlib import Path


def profile(binary, image, data):
    here = Path(__file__).resolve().parent
    task = here.parents[1] / "tasks/surface-code-decoding"
    env = task / "environment"
    project = env / "baseline/alphaqubit"
    trusted = {
        "/opt/task/tests/verify.py": here / "verify.py",
        "/opt/task/tests/main_verifier.py": task / "tests/main_verifier.py",
        "/opt/task/tests/grader.py": task / "tests/grader.py",
        **{"/opt/task/" + name: project / name for name in ("qecbench", "baselines", "score_config.json")},
    }
    research = {"/workspace/" + name: env / name for name in ("baseline", "references", "evaluation", "contract.md")}
    research.update({"/workspace/instruction.md": task / "instruction.md", "/workspace/data": data / "development"})

    def stage(name, mounts):
        return dict(name=name, argv=["python3", "/opt/task/tests/verify.py", name],
                    mounts={**trusted, **mounts}, gpu=False, timeout=300)

    inputs = {"/benchmark": data / "verifier"}
    package = {"/package": "@code"}
    return dict(binary=binary, image=image, research=research,
                environment=["PYTHONPATH=/workspace/baseline/alphaqubit"],
                stages=[
                    stage("validate", package),
                    dict(name="infer", cwd="/package", argv=["bash", "infer.sh", "/benchmark", "/out"],
                         mounts={**inputs, **package}, gpu=True, timeout=3600),
                    stage("seal", {**inputs, "/predictions": "@infer"}),
                    stage("grade", {**inputs, "/sealed": "@seal", "/private": data / "grader"}),
                ], results="grade/local", expect=dict(status="valid", conditions=130, shots=3250000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "image", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(profile(args.binary.resolve(), args.image.resolve(), args.data.resolve()), indent=2, default=str))
