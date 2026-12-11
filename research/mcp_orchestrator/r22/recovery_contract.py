"""Read-only contract for the fixed R2.2 recovery exam."""
import re

if __package__ == "r22":
    from r21.recovery_policy import verify
else:
    from ..r21.recovery_policy import verify

TOTAL_STEPS = 24
CHECKPOINT_STEP = 9
MAX_ARTIFACT_BYTES = 2_000_000
COMPARISONS = ("adapter", "optimizer", "python_rng", "torch_rng", "trace", "probe_logits")
GUARDS = ("corrupt_checkpoint", "foreign_run", "missing_checkpoint", "omitted_rng")


def policy():
    return {
        "scope": "R22_FIXED_CPU_ADAPTER_RECOVERY",
        "total_steps": TOTAL_STEPS,
        "checkpoint_step": CHECKPOINT_STEP,
        "max_resume_attempts": 1,
        "max_optimizer_updates": 2 * TOTAL_STEPS,
        "paid_budget_usd": 0,
        "execution_authority": False,
    }


def validate_receipt(receipt):
    """Check receipt content. Origin and independence require separate evidence."""
    try:
        valid = (
            isinstance(receipt, dict)
            and verify(receipt)
            and receipt["schema"] == "janus.mcp.r22.exam"
            and receipt["status"] == "PASS"
            and receipt["child_exit"] == -9
            and receipt["saved_step"] == CHECKPOINT_STEP
            and receipt["resumed_updates"] == TOTAL_STEPS - CHECKPOINT_STEP
            and receipt["matched_steps"] == TOTAL_STEPS
            and receipt["repeat_completed_steps"] == 0
            and receipt["optimizer_updates"] == 2 * TOTAL_STEPS
            and receipt["frozen_parent_unchanged"] is True
            and set(receipt["digests"]) == set(COMPARISONS)
            and all(
                len(pair) == 2 and pair[0] == pair[1] and re.fullmatch("[a-f0-9]{64}", pair[0])
                for pair in receipt["digests"].values()
            )
            and set(receipt["guards"]) == set(GUARDS)
            and all(result is True for result in receipt["guards"].values())
            and receipt["production_authority"] is False
            and receipt["gs_credit"] == 0
        )
    except (KeyError, TypeError, ValueError):
        valid = False
    return {"status": "PASS_CONTENT_ONLY" if valid else "HOLD", "execution_authority": False}
