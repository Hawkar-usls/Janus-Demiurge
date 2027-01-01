"""Shared fail-closed JANUS autonomous cycle decision contract.

This module evaluates evidence only. It never merges, dispatches, trains,
promotes, modifies GitHub protection, or grants authority from its own output.
Trusted GitHub Actions must supply independently verified facts.
"""
from dataclasses import dataclass
from typing import Mapping

REQUIRED_EXAMS = ("survive", "maat", "sha256", "heredity", "replay_guard")

@dataclass(frozen=True)
class CycleDecision:
    status: str
    reason: str
    may_advance: bool
    training_authority: bool = False
    promotion_authority: bool = False


def decide(*, producer_sha: str, verifier_sha: str, source_sha: str,
           current_source_sha: str, checks: Mapping[str, bool],
           trusted_verifier: bool, source_receipt_verified: bool,
           already_executed: bool, publication_only: bool = True) -> CycleDecision:
    """No human APPROVED input: independent machine evidence is mandatory.

    The caller MUST independently establish verifier identity and all check
    results from GitHub-owned APIs. Self-reported PR files are not evidence.
    This is an additional guard, never a substitute for protected merge gates.
    """
    import re
    sha = re.compile(r"[0-9a-f]{40}\\Z")
    if not all(isinstance(s, str) and sha.fullmatch(s)
               for s in (producer_sha, verifier_sha, source_sha, current_source_sha)):
        return CycleDecision("HOLD", "INVALID_SHA", False)
    if producer_sha == verifier_sha:
        return CycleDecision("HOLD", "SELF_VERIFICATION", False)
    if source_sha != current_source_sha:
        return CycleDecision("HOLD", "STALE_SOURCE", False)
    if not trusted_verifier or not source_receipt_verified:
        return CycleDecision("HOLD", "UNTRUSTED_EVIDENCE", False)
    if already_executed:
        return CycleDecision("HOLD", "REPLAY_DENIED", False)
    if not isinstance(checks, Mapping) or any(checks.get(k) is not True for k in REQUIRED_EXAMS):
        return CycleDecision("HOLD", "EXAM_NOT_PASS", False)
    if not publication_only:
        return CycleDecision("HOLD", "AUTHORITY_SCOPE_DENIED", False)
    return CycleDecision("PASS", "INDEPENDENT_AUTOMATED_EXAM_PASS", True)
