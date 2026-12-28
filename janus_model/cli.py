from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from janus_model.extensions.neural_activity import observe as observe_neural_activity
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint, sha256_file
from janus_model.checkpoint_admission import is_canonical_promoted

ALLOWED_ORGAN_CONTEXT_STATUSES = {"READ_ONLY_ORGAN_CONTEXT", "READ_ONLY_MODULAR_ORGAN_CONTEXT"}
PROMPT_PREFIX = "Q:"
CONTEXT_PREFIX = "C:"
ASSISTANT_SUFFIX = "\nJANUS:"


def _utf8_tail(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    tail = raw[-max_bytes:]
    while tail and (tail[0] & 0xC0) == 0x80:
        tail = tail[1:]
    return tail.decode("utf-8", errors="ignore")


def _derive_compact_context(obj: dict) -> str:
    compact = obj.get("native_prompt_compact")
    if isinstance(compact, str) and compact.strip():
        return compact.strip()

    organs = obj.get("organs") or {}
    hrain = ((organs.get("HRAiN") or {}).get("target_commit") or "NONE")[:8]
    inaihr = ((organs.get("iNaiHR") or {}).get("target_commit") or "NONE")[:8]
    trump = obj.get("trump_research") or {}
    intake = trump.get("native_frontier_intake") or {}
    intake_commit = (intake.get("selected_commit") or "NONE")[:8]
    p_vs_np = trump.get("P_VS_NP") or "OPEN"
    modules = int(obj.get("module_count") or 0)
    return f"M{modules}|H{hrain}|I{inaihr}|T{p_vs_np}|F{intake_commit}|V1"


def _load_read_only_organ_context(organ_context_path: str) -> dict:
    path = Path(organ_context_path)
    if not path.exists():
        raise SystemExit("JANUS_ORGAN_CONTEXT_MISSING")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("status") not in ALLOWED_ORGAN_CONTEXT_STATUSES:
        raise SystemExit("JANUS_ORGAN_CONTEXT_NOT_READ_ONLY")
    firewalls = obj.get("firewalls") or {}
    if firewalls.get("read_only") is not True or firewalls.get("terminal_authority") != "VERIFY":
        raise SystemExit("JANUS_ORGAN_CONTEXT_FIREWALL_FAIL")
    if obj.get("status") == "READ_ONLY_MODULAR_ORGAN_CONTEXT":
        if int(obj.get("module_count") or 0) < 2:
            raise SystemExit("JANUS_MODULAR_ORGAN_COUNT_INVALID")
        if firewalls.get("module_observation_grants_mutation") is not False:
            raise SystemExit("JANUS_MODULE_OBSERVATION_AUTHORITY_FAIL")
        if firewalls.get("raw_self_reflection_is_training_source") is not False:
            raise SystemExit("JANUS_SELF_MEMORY_TRAINING_FIREWALL_FAIL")
        pnp = obj.get("pnp_research")
        if pnp is not None:
            if not isinstance(pnp, dict) or pnp.get("status") != "BOUND_READ_ONLY_PNP_RESEARCH_SUPERVISOR":
                raise SystemExit("JANUS_PNP_CONTEXT_NOT_BOUND")
            if pnp.get("P_VS_NP") != "OPEN" or pnp.get("promotion_barrier") != "BLOCKED":
                raise SystemExit("JANUS_PNP_CONTEXT_CLAIM_BOUNDARY_FAIL")
            if pnp.get("grants_mutation_authority") is not False:
                raise SystemExit("JANUS_PNP_CONTEXT_MUTATION_AUTHORITY_FAIL")
            if pnp.get("supervisor_is_proof") is not False or pnp.get("route_assignment_is_evidence") is not False:
                raise SystemExit("JANUS_PNP_CONTEXT_EPISTEMIC_FIREWALL_FAIL")
            if firewalls.get("pnp_research_grants_mutation") is not False:
                raise SystemExit("JANUS_PNP_FIREWALL_MUTATION_FAIL")
            if firewalls.get("pnp_supervisor_is_proof") is not False or firewalls.get("pnp_route_assignment_is_evidence") is not False:
                raise SystemExit("JANUS_PNP_FIREWALL_EPISTEMIC_FAIL")
            if firewalls.get("pnp_promotion_barrier_must_remain_blocked") is not True:
                raise SystemExit("JANUS_PNP_FIREWALL_PROMOTION_BARRIER_FAIL")
    return obj


def _pack_prompt(prompt: str, compact_context: str, context_length: int) -> str:
    """Pack user intent + verified context so neither is silently evicted.

    The native model is byte-tokenized, and BOS consumes one token. We reserve
    the compact context and the JANUS response marker first, then retain as much
    of the *tail* of the user prompt as the model can actually attend to. This
    makes truncation explicit and deterministic instead of relying on the model's
    hidden last-N-token crop.
    """
    if context_length < 32:
        raise SystemExit("JANUS_CONTEXT_LENGTH_TOO_SMALL_FOR_SAFE_PACKING")
    text_budget = context_length - 1  # BOS
    fixed = f"\n{CONTEXT_PREFIX}{compact_context}{ASSISTANT_SUFFIX}"
    fixed_bytes = len(fixed.encode("utf-8"))
    prompt_prefix_bytes = len(PROMPT_PREFIX.encode("utf-8"))
    prompt_budget = text_budget - fixed_bytes - prompt_prefix_bytes
    if prompt_budget < 8:
        raise SystemExit("JANUS_COMPACT_CONTEXT_EXCEEDS_MODEL_BUDGET")
    prompt_tail = _utf8_tail(prompt, prompt_budget)
    packed = f"{PROMPT_PREFIX}{prompt_tail}{fixed}"
    token_count = len(ByteTokenizer.encode(packed, bos=True))
    if token_count > context_length:
        raise SystemExit("JANUS_PROMPT_PACKING_OVERFLOW")
    return packed


def _pack_reflection_prompt(prompt: str, organ_context_path: str, context_length: int) -> tuple[str, dict]:
    """Intent-first packing for a bounded read-only reflection.
    
    The existing verified organ contract is still checked. If its full compact
    text does not fit, a digest marker ties the prompt to the verified sidecar,
    not to semantic organ content. There is no extension of positional weights
    and no implicit shortening of the requested user text.
    """
    if not isinstance(prompt, str) or not prompt.strip() or any(ch in prompt for ch in ("\n", "\r", "\x00")):
        raise SystemExit("JANUS_REFLECTION_PROMPT_FRAME_INVALID")
    if not organ_context_path:
        raise SystemExit("JANUS_REFLECTION_ORGAN_CONTEXT_REQUIRED")
    obj = _load_read_only_organ_context(organ_context_path)
    context_digest = hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    compact = _derive_compact_context(obj)
    if any(ch in compact for ch in ("\n", "\r", "\x00")):
        raise SystemExit("JANUS_REFLECTION_ORGAN_FRAME_INVALID")
    # Preserve full compact content when it fits; otherwise retain only its
    # sidecar binding. Never pretend a digest is model-readable memory.
    for mode, context in (("FULL_COMPACT", compact), ("DIGEST_ONLY", "R" + context_digest[:8])):
        packed = f"{PROMPT_PREFIX}{prompt}\n{CONTEXT_PREFIX}{context}{ASSISTANT_SUFFIX}"
        count = len(ByteTokenizer.encode(packed, bos=True))
        if count <= context_length:
            receipt = {
                "schema": "janus.native.reflection_prompt_binding.v1",
                "status": "FULL_SUPPLIED_PROMPT_PACKED",
                "requested_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "packed_prompt_sha256": hashlib.sha256(packed.encode("utf-8")).hexdigest(),
                "requested_prompt_utf8_bytes": len(prompt.encode("utf-8")),
                "packed_tokens_including_bos": count, "checkpoint_context_length": context_length,
                "organ_context_canonical_sha256": context_digest, "organ_context_mode": mode,
                "organ_semantic_content_included": mode == "FULL_COMPACT",
                "full_supplied_prompt_visible": True, "model_attention_verified": False,
                "training_allowed": False, "promotion_allowed": False,
            }
            return packed, receipt
    raise SystemExit("JANUS_REFLECTION_PROMPT_TOO_LONG_HOLD_NO_INFERENCE")


def _augment_prompt(prompt: str, organ_context_path: str | None, context_length: int | None = None) -> str:
    if not organ_context_path:
        if context_length is None:
            return prompt
        prompt_budget = context_length - 1
        packed = _utf8_tail(prompt, prompt_budget)
        if len(ByteTokenizer.encode(packed, bos=True)) > context_length:
            raise SystemExit("JANUS_PROMPT_PACKING_OVERFLOW")
        return packed

    obj = _load_read_only_organ_context(organ_context_path)
    if context_length is not None:
        return _pack_prompt(prompt, _derive_compact_context(obj), context_length)

    # Compatibility path for older callers/tests that explicitly request the
    # unbounded descriptive suffix. Runtime inference always passes a budget.
    suffix = obj.get("native_prompt_suffix")
    if not isinstance(suffix, str) or not suffix:
        suffix = _derive_compact_context(obj)
    return f"{prompt}\n{suffix}\nJANUS:"


def main():
    ap = argparse.ArgumentParser(prog="janus")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--checkpoint", default="janus_model/checkpoints/promoted.pt")
    run.add_argument("--expected-sha256", help="Required for a non-promoted checkpoint")
    run.add_argument("--prompt", required=True)
    run.add_argument("--reflection-strict", action="store_true")
    run.add_argument("--prompt-receipt", type=Path)
    run.add_argument("--history-receipt", type=Path)
    run.add_argument("--organ-context")
    run.add_argument("--portable-state-dir", help="Reconstruct model through verified data-only native genome before inference")
    run.add_argument("--calibration", help="Optional independently admitted output adapter from the repository state branch")
    run.add_argument("--max-new-tokens", type=int, default=160)
    run.add_argument("--temperature", type=float, default=0.75)
    cap = sub.add_parser("capability", help="Execute a bounded algorithmic research capability")
    cap.add_argument("--request-json", required=True)
    ins = sub.add_parser("inspect")
    ins.add_argument("--checkpoint", default="janus_model/checkpoints/promoted.pt")
    ins.add_argument("--expected-sha256", help="Required for a non-promoted checkpoint")
    assimilation = sub.add_parser("semantic-assimilation", help="Run bounded source assimilation or offline shadow evaluation (no promotion)")
    assimilation.add_argument("mode", choices=["train", "exam"])
    plasticity = sub.add_parser("protected-semantic", help="Run protected real-source adaptation or offline shadow exam")
    plasticity.add_argument("mode", choices=["train", "exam"])
    compartment = sub.add_parser("compartment-semantic", help="Train isolated semantic specialists or run read-only routed exam")
    compartment.add_argument("mode", choices=["train", "exam"])
    a = ap.parse_args()
    if a.cmd == "compartment-semantic":
        from janus_model.compartmentalized_semantic import main as compartment_main
        compartment_main([a.mode])
        return
    if a.cmd == "protected-semantic":
        from janus_model.protected_semantic_plasticity import main as protected_main
        protected_main([a.mode])
        return
    if a.cmd == "semantic-assimilation":
        from janus_model.semantic_assimilation import main as assimilation_main
        assimilation_main([a.mode])
        return
    if a.cmd == "capability":
        from janus_model.algorithmic.homeostasis import run as capability_run
        print(json.dumps(capability_run(json.loads(a.request_json)), ensure_ascii=False, sort_keys=True))
        return
    path = Path(a.checkpoint)
    if not path.exists():
        raise SystemExit("JANUS_CHECKPOINT_MISSING")
    if not is_canonical_promoted(path) and not a.expected_sha256:
        raise SystemExit("JANUS_CUSTOM_CHECKPOINT_REQUIRES_DIGEST")
    model, obj = load_checkpoint(path, expected_sha256=a.expected_sha256)
    if a.cmd == "inspect":
        print(
            json.dumps(
                {
                    "checkpoint_sha256": sha256_file(path),
                    "config": obj["config"],
                    "meta": obj.get("meta", {}),
                    "external_llm": False,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return
    binding = None
    if a.reflection_strict:
        if not a.portable_state_dir or not a.prompt_receipt or not a.history_receipt:
            raise SystemExit("JANUS_REFLECTION_PORTABLE_HISTORY_AND_RECEIPT_REQUIRED")
        if a.calibration:
            raise SystemExit("JANUS_REFLECTION_STRICT_CALIBRATION_FORBIDDEN")
        if a.prompt_receipt.exists():
            raise SystemExit("JANUS_REFLECTION_RECEIPT_ALREADY_EXISTS")
        prompt, binding = _pack_reflection_prompt(a.prompt, a.organ_context, model.config.context_length)
        history_raw = a.history_receipt.read_bytes()
        history = json.loads(history_raw)
        if (history.get("schema") != "janus.god_dialogue.archive_readback.v1" or
                history.get("status") != "VERIFIED_HISTORY_READBACK" or
                not isinstance(history.get("records"), int) or history["records"] < 1 or
                history.get("raw_text_in_prompt") is not False or history.get("eligible_for_training") is not False):
            raise SystemExit("JANUS_REFLECTION_HISTORY_RECEIPT_INVALID")
        binding["checkpoint_sha256"] = sha256_file(path)
        binding["history_readback_sha256"] = hashlib.sha256(history_raw).hexdigest()
        binding["history_raw_text_in_prompt"] = False
        binding["workflow_run_id"] = os.environ.get("GITHUB_RUN_ID")
    else:
        if a.prompt_receipt or a.history_receipt:
            raise SystemExit("JANUS_REFLECTION_RECEIPT_REQUIRES_STRICT_MODE")
        prompt = _augment_prompt(a.prompt, a.organ_context, model.config.context_length)
    if a.portable_state_dir:
        from janus_model.extensions.native_portable import roundtrip,seal,canonical
        model, portable_receipt = roundtrip(model, sha256_file(path), Path(a.portable_state_dir))
    if a.calibration:
        from janus_model.extensions.helios_calibration import attach_calibration
        receipt = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
        attach_calibration(model, receipt, sha256_file(path))
    ids = ByteTokenizer.encode(prompt, bos=True)
    if len(ids) > model.config.context_length:
        raise SystemExit("JANUS_RUNTIME_PROMPT_EXCEEDS_CONTEXT")
    x = torch.tensor([ids], dtype=torch.long)
    torch.manual_seed(20260901)
    activity_checkpoint = sha256_file(path) if os.environ.get("JANUS_NEURAL_ACTIVITY_DIR") else None
    with observe_neural_activity("NATIVE_GENERATE", activity_checkpoint, 1):
        out = model.generate(
            x,
            max_new_tokens=a.max_new_tokens,
            temperature=a.temperature,
            top_k=40,
        )[0].tolist()
    answer=ByteTokenizer.decode(out)
    if binding is not None:
        if not answer.startswith(prompt):
            raise SystemExit("JANUS_REFLECTION_PRINTED_PREFIX_MISMATCH")
        binding["status"] = "FULL_SUPPLIED_PROMPT_PACKED_AND_GENERATION_EXECUTED"
        binding["generation_sha256"] = hashlib.sha256(answer.encode("utf-8")).hexdigest()
        binding["printed_output_sha256"] = hashlib.sha256((answer + "\n").encode("utf-8")).hexdigest()
        binding["receipt_sha256"] = hashlib.sha256(json.dumps(binding, ensure_ascii=False,
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        a.prompt_receipt.parent.mkdir(parents=True, exist_ok=True)
        with a.prompt_receipt.open("x", encoding="utf-8") as handle:
            json.dump(binding, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
    if a.portable_state_dir:
        from janus_model.extensions.native_portable import save
        evidence=seal({**{k:v for k,v in portable_receipt.items() if k!="sha256"},"restored_model_used_for_inference":True,"generation_sha256":hashlib.sha256(answer.encode()).hexdigest()})
        save(Path(a.portable_state_dir)/"inference-receipt.json",canonical(evidence)+b"\n")
    print(answer)


if __name__ == "__main__":
    main()
