"""Shared deny-by-default rule for unadmitted reflection archives.

This is a path firewall, not evidence validation or an R1.2 admission grant.
A future dedicated admitted-corpus reader must be separately reviewed.
"""
from pathlib import PurePosixPath

REFLECTION_CONTROL_DIRS = frozenset({
    "reflection-raw", "reflection-quality", "reflection-evidence",
    "god-dialogues", "native-reflection",
})

def is_reflection_control_path(relative_path: str) -> bool:
    return any(
        part.casefold().replace("_", "-") in REFLECTION_CONTROL_DIRS
        for part in PurePosixPath(relative_path.replace("\\", "/")).parts
    )
