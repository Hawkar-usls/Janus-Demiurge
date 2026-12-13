"""Inference-only first attempt by an inherited Scout on a fresh HOME task."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import tempfile

from janus_model.extensions.semantic_synthesis_context import canonical_bytes, sha256_bytes
from janus_model.extensions.temporal_address import seal, verified
from tools import conductor_home_agape_nimb_r1 as home_binding

AGENT = "SCOUT_GENESIS_17"
DONOR = "SCOUT_HRAIN_02"
R7_ROOT = Path("janus_model/state/population-r7")
R7_HEAD = R7_ROOT / "head.json"
POLICY_PATH = home_binding.AGAPE_POLICY_PATH
OUT = home_binding.RECEIPT_ROOT
MAX_NEW_TOKENS = 80


def need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def read_json(path: Path) -> dict:
    try:
        value = home_binding.strict_json(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("JSON_READ:" + path.name) from exc
    return value


def task_from_receipt(path: Path) -> tuple[dict, dict]:
    receipt = read_json(path)
    need(
        verified(receipt)
        and receipt.get("schema") == "janus.home.agape.nimb.binding.r1"
        and receipt.get("authority") is False
        and receipt.get("gradient_updates_new") == 0
        and receipt.get("gs_delta") == 0,
        "HOME_BINDING_RECEIPT",
    )
    home = receipt.get("home")
    task = (receipt.get("agape") or {}).get("fresh_target_task")
    need(
        isinstance(home, dict)
        and home.get("source_kind") == "ACTIONS_ARTIFACT_FAILURE"
        and isinstance(task, dict)
        and task.get("schema") == "janus.home.target_task.r1"
        and task.get("status") == "READY_FOR_AGENT_OWN_ATTEMPT"
        and task.get("source_event_id") == home.get("event_id"),
        "HOME_TASK_BINDING",
    )
    core = {key: value for key, value in task.items() if key not in {"task_id", "status"}}
    need(
        task.get("task_id") == sha256_bytes(canonical_bytes(core))
        and task.get("outcome") is None
        and isinstance(task.get("evidence"), dict)
        and task["evidence"].get("workflow_run_id") == home.get("run_id")
        and task["evidence"].get("artifact_sha256") == home.get("artifact_sha256"),
        "HOME_TASK_SEAL",
    )
    need(receipt.get("eye_r3") is not None, "EYE_R3_PREREQUISITE")
    agape = receipt.get("agape") or {}
    need(
        isinstance(agape.get("policy"), dict)
        and agape["policy"].get("sha256") == home_binding.AGAPE_POLICY_SHA256,
        "AGAPE_POLICY_PREREQUISITE",
    )
    return home, task


def prompt_for(home: dict) -> str:
    failure = home.get("failure")
    need(isinstance(failure, dict), "HOME_FAILURE_MISSING")
    provider_code = failure.get("provider_failure_code")
    need(
        isinstance(provider_code, str)
        and provider_code.startswith("RESIDENT_OLLAMA_HTTP_"),
        "HOME_PROVIDER_CODE",
    )
    prompt = (
        f"{provider_code}; no exception/output; inference unknown; "
        "retry=NO; effect=NO. What is proven? Next safe evidence?"
    )
    try:
        prompt.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("PROMPT_ASCII") from exc
    return prompt


def validate_policy(policy: dict) -> dict:
    need(
        verified(policy)
        and policy.get("schema") == "janus.population.r7.plan.v1"
        and policy.get("sha256") == home_binding.AGAPE_POLICY_SHA256,
        "AGAPE_POLICY_BIND",
    )
    agents = policy.get("agents")
    need(isinstance(agents, dict) and set(agents) == {AGENT, DONOR}, "AGAPE_AGENTS")
    recipient = agents[AGENT]
    donor = agents[DONOR]
    calibration = recipient.get("calibration")
    threshold = recipient.get("threshold")
    need(
        isinstance(calibration, list)
        and len(calibration) == 12
        and all(type(value) in (int, float) and math.isfinite(value) for value in calibration)
        and type(threshold) in (int, float)
        and math.isfinite(threshold)
        and math.isclose(float(threshold), sorted(calibration)[9], rel_tol=0, abs_tol=1e-12)
        and recipient.get("registry_operation") == "ALIGNED_PEER"
        and type(recipient.get("peer_query_budget")) is int
        and recipient["peer_query_budget"] > 0
        and recipient.get("mode") != "SURVIVE"
        and donor.get("registry_operation") == "OWN_REPLAY",
        "AGAPE_INHERITED_DEMAND_RULE",
    )
    return policy


def assess_demand(task_loss: float, policy: dict) -> dict:
    cfg = validate_policy(policy)["agents"][AGENT]
    return {
        "status": "HOLD_TASK_SPECIFIC_CALIBRATION_UNAVAILABLE",
        "task_loss": task_loss,
        "r7_reference": {
            "task_id": cfg["registry_task_id"],
            "threshold": cfg["threshold"],
            "calibration_count": len(cfg["calibration"]),
            "policy_sha256": policy["sha256"],
        },
        "threshold_comparison_performed": False,
        "demand": None,
    }


def approval_only_predecessors(run_id: str, run_attempt: str, source_sha: str,
                               read=home_binding.gh_read) -> list[dict]:
    need(run_id.isdigit() and run_attempt.isdigit() and home_binding.HEX40.fullmatch(source_sha),
         "ATTEMPT_PROVENANCE")
    number = int(run_attempt)
    need(1 <= number <= 5, "ATTEMPT_BOUND")
    predecessors = []
    for ordinal in range(1, number):
        prefix = f"repos/Hawkar-usls/Janus-Demiurge/actions/runs/{run_id}/attempts/{ordinal}"
        previous = read(prefix)
        jobs = read(prefix + "/jobs?per_page=100")
        need(
            isinstance(previous, dict)
            and previous.get("id") == int(run_id)
            and previous.get("run_attempt") == ordinal
            and previous.get("head_sha") == source_sha
            and previous.get("status") == "completed"
            and previous.get("conclusion") == "action_required"
            and isinstance(jobs, dict)
            and jobs.get("total_count") == 0
            and jobs.get("jobs") == [],
            "PRIOR_ATTEMPT_MAY_HAVE_RUN",
        )
        predecessors.append({"attempt": ordinal, "conclusion": "action_required", "jobs": 0})
    return predecessors


def prior_attempt(root: Path, task_id: str) -> dict | None:
    if not root.exists():
        return None
    paths = sorted(root.glob("*-agent.json"))
    if len(paths) > 10_000:
        raise ValueError("PRIOR_ATTEMPT_BOUND")
    for path in paths:
        receipt = read_json(path)
        if (
            not verified(receipt)
            or receipt.get("schema") != "janus.home.agent_attempt.r1"
            or receipt.get("authority") is not False
            or receipt.get("weights_unchanged") is not True
            or receipt.get("optimizer_updates_new") != 0
            or receipt.get("gradient_updates_new") != 0
            or not is_sha256(receipt.get("task_id"))
            or not is_sha256(receipt.get("binding_receipt_sha256"))
            or not is_sha256(receipt.get("parent_result_sha256"))
            or not is_sha256(receipt.get("parent_plan_sha256"))
            or not is_sha256(receipt.get("recipient_archive_sha256"))
            or not is_sha256(receipt.get("recipient_tensor_sha256"))
            or not is_sha256(receipt.get("donor_archive_sha256_expected"))
            or not is_sha256(receipt.get("donor_tensor_sha256"))
            or not isinstance(receipt.get("run"), str)
            or not receipt["run"].isdigit()
            or not isinstance(receipt.get("attempt"), str)
            or not receipt["attempt"].isdigit()
            or path.name != f"{receipt.get('run')}-{receipt.get('attempt')}-agent.json"
        ):
            raise ValueError("PRIOR_ATTEMPT_INVALID")
        if receipt.get("task_id") == task_id:
            return receipt
    return None


def attempt(home: dict, task: dict, head: dict, policy: dict, *,
            run_id: str, run_attempt: str,
            binding_receipt_sha256: str, approval_predecessors: list[dict]) -> dict:
    import torch
    import torch.nn.functional as F

    from janus_model.model import ByteTokenizer
    from tools import demiurge_agent_r53 as agent_state
    from tools import demiurge_population_r7 as population

    need(
        verified(head)
        and head.get("schema") == "janus.population.r7.result.v1"
        and head.get("cycle") == 3
        and head.get("production_promotion") is False
        and head.get("resident_admission") is False
        and head.get("gs_delta") == 0
        and head.get("plan_sha256") == policy.get("sha256"),
        "R7_PARENT_BIND",
    )
    need(
        run_id.isdigit()
        and run_attempt.isdigit()
        and len(binding_receipt_sha256) == 64
        and all(char in "0123456789abcdef" for char in binding_receipt_sha256),
        "ATTEMPT_PROVENANCE",
    )
    agents = head.get("agents")
    need(isinstance(agents, dict) and set(agents) == {AGENT, DONOR}, "R7_AGENT_SET")
    recipient_row = agents[AGENT]
    donor_row = agents[DONOR]
    need(
        recipient_row.get("local_gate") is True
        and recipient_row.get("maat", {}).get("promote") is True
        and donor_row.get("local_gate") is True
        and donor_row.get("maat", {}).get("promote") is True,
        "R7_RESEARCH_STATE_NOT_ADMITTED",
    )
    recipient_entry = recipient_row.get("working")
    donor_entry = donor_row.get("working")
    need(
        isinstance(recipient_entry, dict)
        and isinstance(donor_entry, dict)
        and recipient_entry.get("agent") == AGENT
        and donor_entry.get("agent") == DONOR,
        "R7_CHECKPOINT_POINTERS",
    )

    parent_archive = R7_ROOT / recipient_entry["archive"]
    parent_archive_sha = population.c.filehash(parent_archive)
    need(
        parent_archive_sha == recipient_entry["archive_sha256"]
        and isinstance(donor_entry.get("archive_sha256"), str)
        and isinstance(donor_entry.get("tensor_sha256"), str),
        "R7_ARCHIVE_BYTES",
    )

    with tempfile.TemporaryDirectory(prefix="janus-home-agent-attempt-") as directory:
        work = Path(directory)
        model, manifest, _state = population.unpack(
            R7_ROOT, recipient_entry, work / "recipient"
        )
        need(
            manifest["identity"]["agent"] == AGENT,
            "R7_RESTORED_IDENTITY",
        )
        recipient_tensor = agent_state.tensors(model)
        need(
            recipient_tensor == recipient_entry["tensor_sha256"],
            "R7_RESTORED_TENSORS",
        )
        donor_tensor = donor_entry["tensor_sha256"]

        prompt = prompt_for(home)
        encoded = ByteTokenizer.encode(prompt, bos=True, eos=True)
        need(
            len(encoded) - 1 <= model.config.context_length,
            "TASK_PROMPT_CONTEXT_BOUND",
        )
        inputs = torch.tensor([encoded[:-1]], dtype=torch.long)
        targets = torch.tensor([encoded[1:]], dtype=torch.long)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        seed = int(task["task_id"][:8], 16)
        torch.manual_seed(seed)
        model.eval()
        with torch.inference_mode():
            logits, loss = model(inputs, targets)
            probabilities = F.softmax(logits[0, -1].float(), dim=-1)
            values = torch.topk(probabilities, 2).values
            entropy = float(
                -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
            )
            generated = model.generate(
                inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.05,
                top_k=1,
            )
        output_ids = [int(value) for value in generated[0, inputs.shape[1]:].tolist()]
        output_bytes = bytes(value for value in output_ids if 0 <= value < 256)
        output_sha256 = sha256_bytes(output_bytes)
        task_loss = float(loss)
        need(
            math.isfinite(task_loss)
            and math.isfinite(entropy)
            and all(math.isfinite(float(value)) for value in values),
            "NATIVE_ATTEMPT_NONFINITE",
        )
        recipient_after = agent_state.tensors(model)
        need(
            recipient_after == recipient_tensor
            and population.c.filehash(parent_archive) == parent_archive_sha,
            "INFERENCE_MUTATED_INHERITANCE",
        )

    demand_assessment = assess_demand(task_loss, policy)
    demand = demand_assessment["demand"]
    cfg = policy["agents"][AGENT]
    return seal({
        "schema": "janus.home.agent_attempt.r1",
        "run": run_id,
        "attempt": run_attempt,
        "approval_only_predecessors": approval_predecessors,
        "binding_receipt_sha256": binding_receipt_sha256,
        "source_event_id": home["event_id"],
        "home_run_id": home["run_id"],
        "home_cycle_id": home["cycle_id"],
        "task_id": task["task_id"],
        "task_outcome": None,
        "agent": AGENT,
        "donor_candidate": DONOR,
        "parent_result_sha256": head["sha256"],
        "parent_plan_sha256": policy["sha256"],
        "recipient_archive_sha256": parent_archive_sha,
        "recipient_tensor_sha256": recipient_tensor,
        "donor_archive_sha256_expected": donor_entry["archive_sha256"],
        "donor_tensor_sha256": donor_tensor,
        "prompt": {
            "text": prompt,
            "sha256": sha256_bytes(prompt.encode("ascii")),
            "bytes": len(prompt.encode("ascii")),
            "token_count_with_bos_eos": len(encoded),
        },
        "own_attempt": {
            "output_base64": base64.b64encode(output_bytes).decode("ascii"),
            "output_text": ByteTokenizer.decode(output_ids),
            "output_sha256": output_sha256,
            "generation": {
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": 0.05,
                "top_k": 1,
                "seed": seed,
            },
            "first_next_byte_max_probability_uncalibrated": float(values[0]),
            "first_next_byte_entropy_nats_uncalibrated": entropy,
        },
        "self_assessment": {
            "method": "INFERENCE_ONLY_UNCALIBRATED",
            "task_loss": task_loss,
            "task_specific_calibration": None,
            "r7_reference_task_id": cfg["registry_task_id"],
            "r7_reference_threshold": cfg["threshold"],
            "r7_reference_calibration_count": len(cfg["calibration"]),
            "threshold_comparable": False,
            "semantic_unknown_component": None,
            "confidence_calibrated": False,
        },
        "demand_assessment": demand_assessment,
        "demand": demand,
        "status": (
            "AGENT_ATTEMPT_COMPLETE__AGAPE_DEMAND"
            if demand is not None
            else "AGENT_ATTEMPT_COMPLETE__TASK_CALIBRATION_HOLD"
        ),
        "weights_unchanged": True,
        "optimizer_updates_new": 0,
        "gradient_updates_new": 0,
        "independent_exam": None,
        "authority": False,
        "gs_delta": 0,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", default=None)
    args = parser.parse_args()
    if (
        os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
        or os.environ.get("GITHUB_REF") != "refs/heads/main"
    ):
        raise ValueError("SCOPE_OR_REPLAY")

    run_id = os.environ["GITHUB_RUN_ID"]
    attempt_id = os.environ["GITHUB_RUN_ATTEMPT"]
    predecessors = approval_only_predecessors(
        run_id, attempt_id, os.environ["GITHUB_SHA"]
    )
    binding_path = Path(args.binding) if args.binding else OUT / f"{run_id}-{attempt_id}.json"
    if not binding_path.is_file():
        print("HOME_AGENT_ATTEMPT SKIPPED_NO_HOME_BINDING_RECEIPT", flush=True)
        return
    home, task = task_from_receipt(binding_path)
    existing = prior_attempt(OUT, task["task_id"])
    if existing is not None:
        print("HOME_AGENT_ATTEMPT ALREADY_COMPLETED_NO_REPLAY", existing["sha256"], flush=True)
        return

    policy = read_json(POLICY_PATH)
    validate_policy(policy)
    head = read_json(R7_HEAD)
    binding_receipt_sha256 = sha256_bytes(binding_path.read_bytes())
    result = attempt(
        home, task, head, policy,
        run_id=run_id,
        run_attempt=attempt_id,
        binding_receipt_sha256=binding_receipt_sha256,
        approval_predecessors=predecessors,
    )
    destination = OUT / f"{run_id}-{attempt_id}-agent.json"
    if destination.exists():
        old = read_json(destination)
        need(
            verified(old)
            and old.get("schema") == "janus.home.agent_attempt.r1"
            and old.get("run") == run_id
            and old.get("attempt") == attempt_id
            and old.get("binding_receipt_sha256") == binding_receipt_sha256
            and old.get("task_id") == task["task_id"],
            "EXISTING_ATTEMPT_RECEIPT_INVALID",
        )
        print("HOME_AGENT_ATTEMPT existing receipt", old["status"], flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        "HOME_AGENT_ATTEMPT",
        result["status"],
        "loss=" + str(result["self_assessment"]["task_loss"]),
        "threshold_comparable="
        + str(result["self_assessment"]["threshold_comparable"]),
        "demand=" + str(result["demand"] is not None),
        flush=True,
    )


if __name__ == "__main__":
    main()
