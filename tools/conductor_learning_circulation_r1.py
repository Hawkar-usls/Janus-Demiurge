"""ROADMAP S07/S08/S09: read-only witness using original R2.7 exchange.
No new dispatcher, training, model input, or promotion authority.
A mounted context or digest in a model prompt is not semantic assimilation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from janus_model.extensions.research_spine import canonical_bytes, sha256_bytes
from janus_model.extensions.temporal_address import seal
from tools.conductor_organism_observation import gh_read
from tools.conductor_organic_synchronization_r27 import (
    REPO, exchange, pinned_head, pinned_file,
)
from tools.beetle_runtime_consumer import (
    canonical_bytes as beetle_bytes, digest as beetle_digest, CAPABILITIES,
)

def content_seal(obj, serializer=canonical_bytes, hasher=sha256_bytes):
    body = dict(obj)
    expected = body.pop("context_sha256", None)
    return isinstance(expected, str) and expected == hasher(serializer(body))

def observe(read=gh_read):
    # Pin main once; R2.7 independently pins sender and receiver commits.
    out = {"schema": "janus.learning_circulation.witness.r1",
           "status": "HOLD", "source_root_id": None,
           "stages": {"delivery_and_triage": "UNKNOWN",
                      "research_context": "UNKNOWN",
                      "decision_context_identity": "UNKNOWN",
                      "semantic_input": "UNKNOWN",
                      "matched_utility": "UNKNOWN",
                      "gradient_transition": "UNKNOWN",
                      "independent_skill_exam": "UNKNOWN",
                      "descendant_skill_exam": "UNKNOWN",
                      "feedback_to_source": "UNKNOWN"},
           "native_outcome_prior": None, "authority": False,
           "gradient_updates_new": 0, "gs_delta": 0}
    try:
        main = pinned_head(read, REPO, "main")
        out["main_commit"] = main
        witness = exchange(read)
        out["exchange"] = witness
        if witness.get("status") != "LATEST_PACKET_BYTES_AND_TRIAGE_RECEIPT_MATCH":
            out["status"] = "HOLD_EXCHANGE"
            return seal(out)
        item = witness["verified_latest_processed_packet"]
        root = item["packet_sha256"]
        batch = item["batch_id"]
        out["source_root_id"] = root
        out["stages"]["delivery_and_triage"] = "PASS_SCOPED"
        receiver = witness["receiver_head"]
        ctx, ctx_raw = pinned_file(read, REPO, "data/beetle-runtime/CONTEXT.json", receiver)
        result, result_raw = pinned_file(
            read, REPO, f"data/beetle-runtime/results/{batch}.json", receiver)
        if (ctx.get("capabilities") != CAPABILITIES
                or not content_seal(ctx, beetle_bytes, beetle_digest)
                or result_raw != item["result_sha256"]):
            raise ValueError("CONTEXT_OR_RESULT_SEAL")
        routes = ctx.get("research_routes")
        if not isinstance(routes, list) or len(routes) > 8:
            raise ValueError("ROUTE_BOUND")
        expected = [{**route, "batch_id": batch, "input_sha256": root}
                    for route in result["research_routes"]]
        bound = [route for route in routes if route.get("batch_id") == batch
                 and route.get("input_sha256") == root and route in expected]
        spine, spine_raw = pinned_file(
            read, REPO, "janus_model/state/JANUS_RESEARCH_SPINE.json", main)
        wake, wake_raw = pinned_file(
            read, REPO, "janus_model/extensions/RESEARCH_SPINE_WAKE.json", main)
        decision, decision_raw = pinned_file(
            read, REPO, "janus_model/state/JANUS_LATEST_DECISION.json", main)
        if not content_seal(spine):
            raise ValueError("SPINE_SEAL")
        mounted = (spine.get("research_spine") or {}).get("beetle")
        context_id = spine["context_sha256"]
        out["bindings"] = {"receiver_commit": receiver, "beetle_context_raw_sha256": ctx_raw,
                           "beetle_context_sha256": ctx["context_sha256"],
                           "spine_raw_sha256": spine_raw, "spine_context_sha256": context_id,
                           "wake_raw_sha256": wake_raw, "decision_raw_sha256": decision_raw,
                           "bound_route_ids": [v["context_id"] for v in bound],
                           "distinct_source_roots": int(bool(bound)),
                           "wake_context_match": wake.get("context_sha256") == context_id,
                           "decision_context_match": decision.get("research_context_sha256") == context_id}
        if (bound and len(bound) == sum(v.get("batch_id") == batch for v in routes)
                and mounted == ctx and wake.get("context_sha256") == context_id):
            out["stages"]["research_context"] = "PASS_SCOPED"
            if decision.get("native_model_decision") is True and decision.get("research_context_sha256") == context_id:
                out["stages"]["decision_context_identity"] = "PASS_DIGEST_ONLY"
        memory, memory_raw = pinned_file(
            read, REPO, "janus_model/state/JANUS_VERIFIED_OUTCOME_MEMORY.json", main)
        prior = decision.get("outcome_learning") or {}
        eligible = [r for r in memory.get("records", []) if r.get("training_eligible") is True]
        full_match = prior.get("memory_context_sha256") == sha256_bytes(canonical_bytes(memory))
        eligible_match = prior.get("training_context_sha256") == (sha256_bytes(canonical_bytes(eligible)) if eligible else "NONE")
        selected = decision.get("selected") or {}
        out["native_outcome_prior"] = {
            "memory_raw_sha256": memory_raw, "exact_memory_identity": full_match,
            "exact_eligible_identity": eligible_match, "eligible_count": len(eligible),
            "decision_id": decision.get("decision_id"), "selected_action": selected.get("action"),
            "selected_recorded_bonus_nll": selected.get("verified_outcome_bonus_nll"),
            "scope": "Existing separate target-local feedback prior, not the BEETLE packet's causal effect."
        }
        out["status"] = ("SOURCE_BOUND_RESEARCH_CONTEXT__SEMANTIC_INPUT_HOLD"
                         if out["stages"]["research_context"] == "PASS_SCOPED"
                         else "HOLD_CONTEXT_BINDING")
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError) as exc:
        out["status"] = "HOLD_EVIDENCE"
        out["error_class"] = type(exc).__name__
    return seal(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    obj = observe()
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(payload)
    else:
        print(payload)

if __name__ == "__main__":
    main()
