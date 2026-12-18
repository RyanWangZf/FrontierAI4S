"""Run as python3 runner/campaign from the repository root."""
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campaign import core, slurm
from harbor_ext.budget import AccountingError


def cli():
    try:
        action = sys.argv[1] if len(sys.argv) > 1 else ""
        if action in ("prepare", "preflight", "launch"):
            from campaign import batch
            batch.main()
        elif action in ("follow", "smoke"):
            slurm.main()
        else:
            core.main()
    except (OSError, ValueError, TypeError, KeyError, AccountingError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    cli()
