"""Deterministic, outcome-agnostic source scheduling for prospective observation."""
from collections import deque

POLICY_PATH = "protocol/LIVE_EXPERIENCE_PROSPECTIVE_FAIR_R2.json"
POLICY_ID = "LIVE_EXPERIENCE_PROSPECTIVE_FAIR_R2"


def source_round_robin(source_lists):
    """Visit one event per nonempty source per round; do not inspect labels."""
    pending = deque(map(iter, source_lists))
    sentinel = object()
    while pending:
        source = pending.popleft()
        event = next(source, sentinel)
        if event is not sentinel:
            yield event
            pending.append(source)
