"""Check that documented task scripts provide command-line help without data."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _referenced_scripts():
    """Every .py a committed document tells a reader to run, resolved to a path in this task."""
    docs = [ROOT / "README.md", ROOT / "environment" / "data" / "MATERIALIZE.md"]
    docs += list(ROOT.rglob("environment/**/README.md")) + [ROOT / "tests" / "README.md"]
    found = set()
    for d in docs:
        if not d.exists():
            continue
        for m in re.finditer(r"python3\s+([A-Za-z0-9_./-]+\.py)", d.read_text()):
            raw = m.group(1).split("/")[-1]
            hits = [q for q in ROOT.rglob(raw) if "__pycache__" not in str(q)]
            found.update(hits)
    return found


SCRIPTS = sorted({*(p for p in (ROOT / "environment" / "data").glob("*.py") if p.name != "__init__.py"),
                  *_referenced_scripts()})


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_responds_to_help(script):
    """--help must work without any data present: it is how a reader discovers the inputs."""
    out = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, f"{script.name} --help failed:\n{out.stderr[-800:]}"
    assert "usage:" in out.stdout.lower()
