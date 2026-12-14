"""Expose an explicit publication event only when the runner provides it."""
import os


def augment(instruction):
    if not os.environ.get("FRONTIER_SUBMIT_SOCKET_DIR"):
        return instruction
    return instruction + (
        "\n\n## Submission archiving (runner)\n"
        "After atomically publishing each complete candidate to /workspace/submission, "
        "run frontier-submit /workspace/submission and wait for the numbered submission ID "
        "before modifying that package. Keep the package unchanged until the command returns. "
        "This archives the exact candidate (including weights/configuration), but does not "
        "run the sealed verifier or return a score. Continue research normally. "
        "Keep your final chosen package in /workspace/submission as before. "
        "Do not submit incomplete or temporary experiments."
    )
