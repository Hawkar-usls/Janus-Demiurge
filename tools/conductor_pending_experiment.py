"""Fail closed when an experiment already exists in staged conductor evidence."""
import re
import subprocess
from pathlib import Path

REVIEW_REFS = "refs/remotes/origin/janus/nimb-review/conductor/"
SUCCESSORS = "demiurge/conductor/state/LIVE_EXPERIENCE_SUCCESSORS_R1"


def pending_experiment(directory, *, repo=Path(".")):
    directory = Path(directory)
    if directory.parent.as_posix() != SUCCESSORS or not re.fullmatch(
        r"[0-9a-f]{16}-[0-9a-f]{16}", directory.name
    ):
        raise ValueError("PENDING_EXPERIMENT_INVALID_PATH")

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, stderr=subprocess.PIPE, timeout=90
        )

    try:
        git("fetch", "--no-tags", "origin",
            "+refs/heads/janus/nimb-review/conductor/*:" + REVIEW_REFS + "*")
        refs = git("for-each-ref", "--format=%(refname)", REVIEW_REFS).decode().splitlines()
        for ref in refs:
            paths = git("ls-tree", "-r", "--name-only", "-z", ref, "--", SUCCESSORS)
            for raw in paths.split(b"\0"):
                if not raw:
                    continue
                path = Path(raw.decode("utf-8"))
                if len(path.parts) <= len(directory.parts):
                    continue
                candidate = path.parts[len(directory.parts) - 1]
                if candidate.endswith("-" + directory.name[-16:]):
                    return ref
    except (subprocess.SubprocessError, OSError, UnicodeError) as exc:
        raise RuntimeError("PENDING_EXPERIMENT_REVIEW_REFS_UNAVAILABLE") from exc
    return None
