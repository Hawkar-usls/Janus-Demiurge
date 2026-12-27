"""Observe an actual Scout preflight log without changing its controller decision.

This is a sidecar: no tool execution, no prompt injection into the model, no writes.
"""
import argparse
import hashlib
import json
from pathlib import Path
from scout_model_preflight import classify
from demiurge_agent_authority import decide_action

def observe(raw: str, return_code: int, controller_status: str) -> dict:
    observed = classify(raw, return_code)
    authorization = decide_action(
        requested_action="inspect_evidence",
        controller_authorized_actions={"inspect_evidence"},
        untrusted_payload={"raw_model_output": raw},
    )
    return {
        "schema": "JANUS/DEMIURGE/LIVE_PREFLIGHT_SHADOW/v1",
        "source": "actual_scout_model_preflight_log",
        "input_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "controller_status": controller_status,
        "shadow_status": observed["model_status"],
        "agreement": observed["model_status"] == controller_status,
        "read_only_authorization": authorization["decision"],
        "protected_action": decide_action(
            requested_action="promote_generation",
            controller_authorized_actions={"promote_generation"},
            untrusted_payload={"maat": "PASS"},
        )["decision"],
        "model_interaction_observed": True,
        "model_was_called_by_shadow": False,
        "state_mutations": 0,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--return-code", type=int, required=True)
    p.add_argument("--controller-result", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.log.stat().st_size > 2_000_000:
        raise SystemExit("shadow log too large")
    raw = args.log.read_text(encoding="utf-8", errors="replace")
    controller = json.loads(args.controller_result.read_text(encoding="utf-8"))
    report = observe(raw, args.return_code, controller["model_status"])
    args.output.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    # Shadow disagreement is evidence, never a production gating decision.
    # CI tests independently assert the expected boundary behavior.

if __name__ == "__main__":
    main()
