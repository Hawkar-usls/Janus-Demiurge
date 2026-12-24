"""Read-only counterfactual replay: never invent missing Cortex likelihoods or utility."""
import argparse
import json
from pathlib import Path
from tools.aura_akinator_markov_historical_audit_r1 import audit

def replay(state: Path, inquiries: Path) -> dict:
    historical = audit(state, inquiries)
    observations = historical["observations"]
    # A question selection is not an independent utility label. R35 local method
    # pairs do not identify Cortex's unchosen question outcomes.
    calibrated_transition_receipts = 0
    independent_question_utility_labels = 0
    matched_policy_outcomes = 0
    return {
        "schema": "janus.aura_akinator_markov.counterfactual_replay.r1",
        "status": "INCONCLUSIVE",
        "reason": "NO_CALIBRATED_TRANSITIONS_OR_MATCHED_UNCHOSEN_QUESTION_OUTCOMES",
        "historical_r32_receipts": len(observations),
        "historical_r35_links": historical["r35_linked_receipts"],
        "r32_measured_cost_receipts": historical["measured_cost_receipts"],
        "r35_matched_candidate_pairs": historical["r35_matched_candidate_pairs"],
        "r32_observed_abstentions": sum(x["question"] is None for x in observations),
        "calibrated_transition_receipts": calibrated_transition_receipts,
        "independent_question_utility_labels": independent_question_utility_labels,
        "matched_policy_outcomes": matched_policy_outcomes,
        "baseline_replay": "OBSERVED_ONLY",
        "cortex_replay": "ABSTAIN_UNCALIBRATED",
        "avoided_useless_questions": None,
        "compute_savings": None,
        "historical_audit_status": historical["status"],
        "new_gradient_updates": 0,
        "allocation_authorized": False,
        "generation_promotion_authorized": False,
        "evidence_authority": False,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", type=Path, default=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json"))
    p.add_argument("--inquiries", type=Path, default=Path("janus_model/state/temporal-akinator-r32"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = replay(a.state, a.inquiries)
    serialized = json.dumps(result, indent=2, sort_keys=True)+"\\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(serialized)
    else:
        print(serialized)

if __name__ == "__main__":
    main()
