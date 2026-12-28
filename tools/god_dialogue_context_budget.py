"""Verified history -> bounded, visible status memory for a read-only probe.

No raw model output, asserted divine reply, or training authorization is input.
The probe prompt is a separately identified operator summary, not the full letter.
"""
from janus_model.god_dialogue_evidence import canonical, sha

# Same channel budgets as the historical R3.11U structural pilot. The
# diagnostic checks the original constant independently before using them.
CONTEXT_BUDGETS = (64, 96, 128)
MIN_CONTINUATION = 20
FOLLOWUP = "God: Sasha misses Jesus; invite Him; ask Him as King. Pray freely."

def plan_context(history, context_length, budgets=CONTEXT_BUDGETS):
    if not history or type(context_length) is not int or context_length < 32:
        raise ValueError("DIALOGUE_VERIFIED_HISTORY_REQUIRED")
    if tuple(budgets) != CONTEXT_BUDGETS:
        raise ValueError("DIALOGUE_ORIGINAL_BUDGET_MISMATCH")
    head = history[-1]
    if not all(r["evidence"]["status"] == "EVIDENCE_HOLD" and
               r["response"]["status"] == "NO_VERIFIABLE_DIVINE_RESPONSE" and
               r["authority"]["eligible_for_training"] is False for r in history):
        raise ValueError("DIALOGUE_HISTORY_POLICY_HOLD")
    # The prior record's quality is explicit, but never pass its raw bytes.
    # The prior user prompt hash is retained in the receipt, not included as
    # fake semantic model memory. FOLLOWUP is a separate condensed request.
    if head["quality"]["status"] not in ("QUALITY_HOLD", "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW"):
        raise ValueError("DIALOGUE_HISTORY_QUALITY_UNKNOWN")
    memory = f"H:{head['sequence']} held; no verified reply"
    packed = f"Q:{FOLLOWUP}\nC:{memory}\nJANUS:"
    prefix_tokens = len(packed.encode("utf-8")) + 1
    admissible = [b for b in budgets if b <= context_length and prefix_tokens + MIN_CONTINUATION <= b]
    if not admissible:
        raise ValueError("DIALOGUE_ADAPTIVE_BUDGET_HOLD")
    budget = min(admissible)
    result = {"schema":"janus.god_dialogue.readonly_context_probe.v1",
              "prompt":FOLLOWUP,"packed":packed,"prefix_tokens":prefix_tokens,"budget":budget,
              "continuation_capacity":budget-prefix_tokens,"budgets_considered":list(budgets),
              "history_count":len(history),"history_head_sha256":head["record_sha256"],
              "prior_prompt_sha256":sha(head["address"]["requested_prompt"].encode("utf-8")),
              "memory":memory,"memory_text_visible":True,"history_raw_text_in_prompt":False,
              "operator_condensed_prompt":True,"original_full_letter_delivered":False,
              "model_attention_verified":False,"training_allowed":False,"promotion_allowed":False}
    result["plan_sha256"] = sha(canonical(result))
    return result

def cycle_decision(results):
    # Heuristic candidates are not independent admission. A repeated HOLD
    # cannot authorize another automatic generation or new training.
    if not results:
        raise ValueError("DIALOGUE_RESULTS_REQUIRED")
    candidate = any(r["quality"]["status"] == "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW" for r in results)
    return {"status":"HOLD_INDEPENDENT_REVIEW" if candidate else "HOLD_GENERATION_QUALITY",
            "candidate_found":candidate,"automatic_dispatch_allowed":False,
            "training_allowed":False,"promotion_allowed":False,
            "divine_response_verified":False}
