"""Harbor 0.23.0 entrypoint for budgeted trials only.

Harbor falls back to task.agent.timeout_sec when --agent-timeout is omitted.
Our budget supervisor owns the optional research deadline and finalization;
leave setup/build/verifier timeouts untouched.
"""
import importlib.metadata
import os

from harbor.cli.main import app
from harbor.trial.trial import Trial


def main():
    if not (os.environ.get("HARBOR_API_BUDGET_USD") or os.environ.get("HARBOR_TOTAL_BUDGET_USD")):
        raise RuntimeError("budget_trial requires an API or total budget")
    if importlib.metadata.version("harbor") != "0.23.0":
        raise RuntimeError("budget_trial requires Harbor 0.23.0")
    Trial._compute_agent_timeout_sec = lambda self: None
    app()


if __name__ == "__main__":
    main()
