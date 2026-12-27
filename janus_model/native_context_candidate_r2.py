"""R2 experimental 256/512-byte native-model context shadow.

This never writes/checkpoints/promotes a model. It copies a verified v1
checkpoint into an ephemeral expanded architecture, preserving the original
128 positional weights and leaving added positions *untrained*. A finite
forward pass only proves the larger input fits; it does not prove improved
reasoning or memory understanding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from janus_model.hrain_memory_cortex import canonical_hash, sha256
from janus_model.model import ByteTokenizer, JanusModelConfig, JanusTinyTransformer, parameter_count

ALLOWED_CONTEXTS = (256, 512)  # legacy fixed-window replay
MAX_ADAPTIVE_CONTEXT = 8192  # checkpoint admission ceiling; not an admitted context
MAX_ADAPTIVE_FORWARD = 4096  # conservative read-only CPU shadow cap
MAX_R1_PACKET = 16_384
MAX_QUERY = 120


class ContextV2Hold(ValueError):
    pass


def clone_expanded(base: JanusTinyTransformer, context_length: int) -> JanusTinyTransformer:
    """Preserve the historical fixed-window replay contract."""
    if type(context_length) is not int or context_length not in ALLOWED_CONTEXTS:
        raise ContextV2Hold("CONTEXT_CANDIDATE_NOT_ALLOWLISTED")
    if base.config.context_length != 128:
        raise ContextV2Hold("V1_SOURCE_CONTEXT_REQUIRED")
    return _clone_context(base, context_length)


def _clone_context(base: JanusTinyTransformer, context_length: int) -> JanusTinyTransformer:
    """Independent CPU shadow; copy every existing position and weight exactly."""
    import torch
    from janus_model.checkpoint_admission import checked_config
    original_length = base.config.context_length
    if (type(context_length) is not int or not original_length <= context_length <= MAX_ADAPTIVE_CONTEXT or
            any(v.device.type != "cpu" for v in base.state_dict().values())):
        raise ContextV2Hold("CANDIDATE_CONTEXT_OR_DEVICE_HOLD")
    cfg = JanusModelConfig.from_dict(checked_config({**base.config.to_dict(), "context_length": context_length}))
    with torch.random.fork_rng(devices=[]):
        candidate = JanusTinyTransformer(cfg)
    original = base.state_dict()
    expanded = candidate.state_dict()
    if set(original) != set(expanded):
        raise ContextV2Hold("CANDIDATE_WEIGHT_KEYS_DRIFT")
    with torch.no_grad():
        for key, value in original.items():
            if key == "pos.weight":
                continue
            if expanded[key].shape != value.shape:
                raise ContextV2Hold("CANDIDATE_WEIGHT_SHAPE_DRIFT")
            expanded[key].copy_(value)
        original_pos = original["pos.weight"]
        expanded["pos.weight"][:original_length].copy_(original_pos)
        # Preserve the historical deterministic seed, not a trained tail.
        for i in range(original_length, context_length):
            j = i % original_length
            residual = torch.arange(cfg.d_model, dtype=expanded["pos.weight"].dtype, device=expanded["pos.weight"].device)
            residual = 0.005 * torch.sin(residual * (i + 1) * 0.003)
            expanded["pos.weight"][i].copy_(0.5 * original_pos[j] + residual)
        candidate.load_state_dict(expanded, strict=True)
    result = candidate.state_dict()
    if any(not torch.isfinite(t).all() for t in result.values()):
        raise ContextV2Hold("NONFINITE_CANDIDATE")
    for key, value in original.items():
        inherited = result[key][:original_length] if key == "pos.weight" else result[key]
        if result[key].data_ptr() == value.data_ptr() or not torch.equal(inherited, value):
            raise ContextV2Hold("INHERITED_WEIGHT_OR_STORAGE_HOLD")
    candidate.eval()
    return candidate


def adaptive_window_plan(prompt_tokens: int, base_context: int, *,
                         reserve_output_tokens: int = 0,
                         max_context: int = MAX_ADAPTIVE_CONTEXT) -> dict:
    """Plan the smallest fitting doubling tier. Never grant new native capacity."""
    if (any(type(x) is not int for x in (prompt_tokens, base_context, reserve_output_tokens, max_context))
            or not 32 <= base_context <= max_context <= MAX_ADAPTIVE_CONTEXT
            or prompt_tokens < 1 or reserve_output_tokens < 0):
        raise ContextV2Hold("ADAPTIVE_BUDGET_INVALID")
    required = prompt_tokens + reserve_output_tokens
    tiers = [base_context]
    while tiers[-1] < max_context:
        tiers.append(min(tiers[-1] * 2, max_context))
    selected = next((tier for tier in tiers if required <= tier), None)
    return {
        "prompt_tokens_including_bos": prompt_tokens,
        "reserved_output_tokens": reserve_output_tokens,
        "required_context_tokens": required,
        "admitted_checkpoint_context_tokens": base_context,
        "admitted_checkpoint_max_prompt_bytes_before_formatting": base_context - 1,
        "planner_ceiling_tokens": max_context,
        "selected_context_tokens": selected,
        "selected_candidate_max_prompt_bytes_before_formatting": selected - 1 if selected is not None else None,
        "selected_candidate_available_prompt_bytes_after_output_reserve": selected - 1 - reserve_output_tokens if selected is not None else None,
        "status": ("CANONICAL_CAPACITY_FITS" if selected == base_context else
                   "SHADOW_REQUIRED_NOT_ADMITTED" if selected is not None else "HOLD_EXCEEDS_PLANNER_CEILING"),
        "native_capacity_changed": False,
        "model_invocation_allowed": False,
        "training_allowed": False,
    }


def _require_packet(text: str, receipt: dict) -> None:
    if not isinstance(receipt, dict):
        raise ContextV2Hold("R1_RECEIPT_REQUIRED")
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or claimed != canonical_hash(
            {k: v for k, v in receipt.items() if k != "receipt_sha256"}):
        raise ContextV2Hold("R1_RECEIPT_DIGEST_HOLD")
    if (receipt.get("schema") != "janus.native.hrain_memory_cortex.r1" or
            receipt.get("status") != "VERIFIED_CONTEXT_PACKET_READY" or
            receipt.get("model_checkpoint_modified") is not False or
            receipt.get("new_training_source_admitted") is not False or
            receipt.get("native_v1_context_length_changed") is not False or
            receipt.get("holdout_used") is not False or
            receipt.get("scientific_authority_delta") != 0 or
            receipt.get("write_authority") is not False or
            receipt.get("source_content_is_instruction") is not False or
            not receipt.get("selected_sources")):
        raise ContextV2Hold("R1_RECEIPT_AUTHORITY_HOLD")
    encoded = text.encode("utf-8")
    if (len(encoded) > MAX_R1_PACKET or
            len(encoded) != receipt.get("candidate_text_bytes") or
            sha256(encoded) != receipt.get("candidate_text_sha256")):
        raise ContextV2Hold("R1_SOURCE_TEXT_SHA_HOLD")


def pack_shadow_input(query: str, r1_text: str, r1_receipt: dict, context_length: int) -> tuple[str, dict]:
    if context_length not in ALLOWED_CONTEXTS:
        raise ContextV2Hold("CONTEXT_CANDIDATE_NOT_ALLOWLISTED")
    if not isinstance(query, str) or not query.strip() or len(query.encode("utf-8")) > MAX_QUERY:
        raise ContextV2Hold("QUERY_EXCEEDS_BUDGET")
    _require_packet(r1_text, r1_receipt)
    # Source is untrusted JSON data, not a system prompt or command. We remove
    # verbose transport headers only in this derived candidate input; exact
    # path, source SHA and complete bytes remain in R1 sidecar receipt.
    sentinel = "]\n"
    first_header = r1_text.find(sentinel)
    if not r1_text.startswith("[UNTRUSTED_JSON_SOURCE ") or first_header < 0:
        raise ContextV2Hold("R1_TEXT_FRAME_INVALID")
    body = r1_text[first_header + len(sentinel):]
    end = body.find("\n[/UNTRUSTED_JSON_SOURCE]")
    if end < 0:
        raise ContextV2Hold("R1_TEXT_FRAME_INCOMPLETE")
    body = body[:end]
    # Preserve intent and response delimiter. BOS occupies a separate byte.
    prefix = f"Q:{query}\nUNTRUSTED_MEMORY_JSON:"
    suffix = "\nA:"
    budget = context_length - 1 - len((prefix + suffix).encode("utf-8"))
    if budget < 32:
        raise ContextV2Hold("SOURCE_CONTEXT_FIT_HOLD")
    excerpt = body.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    if len(excerpt.encode("utf-8")) < 1:
        raise ContextV2Hold("EMPTY_SOURCE_EXCERPT")
    packed = prefix + excerpt + suffix
    tokens = ByteTokenizer.encode(packed, bos=True)
    if len(tokens) > context_length:
        raise ContextV2Hold("CONTEXT_OVERFLOW_HOLD")
    if "Q:" + query not in packed or not packed.endswith("\nA:"):
        raise ContextV2Hold("QUERY_EVICTED_HOLD")
    receipt = {
        "schema": "janus.native.context_candidate_r2.input.v1",
        "status": "SHADOW_PACKED_UNTRAINED_POSITIONAL_TAIL",
        "context_length_bytes": context_length,
        "model_input_bytes": len(packed.encode("utf-8")),
        "source_excerpt_bytes": len(excerpt.encode("utf-8")),
        "source_excerpt_truncated": excerpt != body,
        "source_packet_sha256": sha256(r1_text.encode("utf-8")),
        "source_receipt_sha256": r1_receipt["receipt_sha256"],
        "source_count_available": len(r1_receipt["selected_sources"]),
        "source_count_in_model_input": 1,
        "source_claim_verified": False,
        "model_weights_promoted": False,
        "scientific_authority_delta": 0,
        "external_effect_authority": False,
    }
    receipt["receipt_sha256"] = canonical_hash(receipt)
    return packed, receipt


def forward_shadow(base: JanusTinyTransformer, query: str, r1_text: str, r1_receipt: dict,
                   context_length: int) -> dict:
    import torch
    candidate = clone_expanded(base, context_length)
    packed, receipt = pack_shadow_input(query, r1_text, r1_receipt, context_length)
    ids = torch.tensor([ByteTokenizer.encode(packed, bos=True)], dtype=torch.long)
    with torch.no_grad():
        logits, _ = candidate(ids)
    if logits.shape != (1, ids.shape[1], base.config.vocab_size) or not torch.isfinite(logits).all():
        raise ContextV2Hold("CANDIDATE_FORWARD_INVALID")
    report = {
        **receipt,
        "status": "SHADOW_MODEL_FORWARD_PASS_NOT_QUALITY_PROOF",
        "v1_parameter_count": parameter_count(base),
        "candidate_parameter_count": parameter_count(candidate),
        "model_inference_executed": True,
        "model_weights_modified": False,
        "model_weights_promoted": False,
        "model_answer_quality_verified": False,
        "candidate_training_completed": False,
        "logits_finite": True,
    }
    report["receipt_sha256"] = canonical_hash({k: v for k, v in report.items() if k != "receipt_sha256"})
    return report


def pack_adaptive_input(query: str, r1_text: str, r1_receipt: dict, base_context: int,
                        *, reserve_output_tokens: int, max_context: int) -> tuple[str, dict]:
    """Preserve every byte of the exact R1 packet; never evict query or memory."""
    if (not isinstance(query, str) or not query.strip() or any(c in query for c in "\r\n\x00") or
            len(query.encode("utf-8")) > MAX_R1_PACKET):
        raise ContextV2Hold("ADAPTIVE_QUERY_INVALID")
    _require_packet(r1_text, r1_receipt)
    sources = r1_receipt["selected_sources"]
    if not isinstance(sources, list) or not all(isinstance(s, dict) and type(s.get("excerpt_truncated")) is bool for s in sources):
        raise ContextV2Hold("R1_UPSTREAM_TRUNCATION_METADATA_REQUIRED")
    prefix = f"Q:{query}\nUNTRUSTED_MEMORY_PACKET:\n"
    suffix = "\nA:"
    packed = prefix + r1_text + suffix
    # ByteTokenizer must be lossless on this UTF-8 frame, including all R1 blocks.
    ids = ByteTokenizer.encode(packed, bos=True)
    if ByteTokenizer.decode(ids) != packed:
        raise ContextV2Hold("ADAPTIVE_FRAME_NOT_LOSSLESS")
    plan = adaptive_window_plan(len(ids), base_context, reserve_output_tokens=reserve_output_tokens,
                                max_context=max_context)
    if plan["selected_context_tokens"] is None:
        raise ContextV2Hold("ADAPTIVE_FULL_PACKET_EXCEEDS_CEILING")
    if len(ids) + reserve_output_tokens > plan["selected_context_tokens"]:
        raise ContextV2Hold("ADAPTIVE_FULL_PACKET_OVERFLOW")
    return packed, {
        "schema": "janus.native.context_candidate_r2.adaptive_input.v1",
        "plan": plan,
        "model_input_bytes": len(packed.encode("utf-8")),
        "formatting_bytes": len((prefix + suffix).encode("utf-8")) - len(query.encode("utf-8")),
        "query_bytes": len(query.encode("utf-8")),
        "query_sha256": sha256(query.encode("utf-8")),
        "source_packet_bytes": len(r1_text.encode("utf-8")),
        "source_packet_sha256": sha256(r1_text.encode("utf-8")),
        "source_receipt_sha256": r1_receipt["receipt_sha256"],
        "source_count_available": len(sources),
        "source_count_in_model_input": len(sources),
        "upstream_r1_excerpt_truncated_count": sum(s["excerpt_truncated"] for s in sources),
        "secondary_truncation": False,
        "model_input_sha256": sha256(packed.encode("utf-8")),
        "source_claim_verified": False,
        "scientific_authority_delta": 0,
        "model_weights_promoted": False,
    }


def forward_adaptive_shadow(base: JanusTinyTransformer, query: str, r1_text: str, r1_receipt: dict,
                            *, reserve_output_tokens: int = 32,
                            max_context: int = MAX_ADAPTIVE_FORWARD) -> dict:
    import torch
    if type(max_context) is not int or max_context > MAX_ADAPTIVE_FORWARD:
        raise ContextV2Hold("ADAPTIVE_CPU_FORWARD_CAP_HOLD")
    packed, receipt = pack_adaptive_input(query, r1_text, r1_receipt, base.config.context_length,
                                          reserve_output_tokens=reserve_output_tokens, max_context=max_context)
    rng_before = torch.get_rng_state().clone()
    original = {k: v.detach().clone() for k, v in base.state_dict().items()}
    candidate = _clone_context(base, receipt["plan"]["selected_context_tokens"])
    ids = torch.tensor([ByteTokenizer.encode(packed, bos=True)], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = candidate(ids)
    if logits.shape != (1, ids.shape[1], base.config.vocab_size) or not torch.isfinite(logits).all():
        raise ContextV2Hold("ADAPTIVE_FORWARD_INVALID")
    if not torch.equal(rng_before, torch.get_rng_state()) or not all(
            torch.equal(original[k], value) for k, value in base.state_dict().items()):
        raise ContextV2Hold("PARENT_STATE_OR_RNG_CHANGED")
    report = {
        **receipt, "status": "ADAPTIVE_SHADOW_FORWARD_PASS_NOT_QUALITY_PROOF",
        "base_parameter_count": parameter_count(base),
        "candidate_parameter_count": parameter_count(candidate),
        "added_untrained_positions": candidate.config.context_length - base.config.context_length,
        "parent_weights_equal": True, "rng_unchanged": True,
        "model_inference_executed": True, "model_generation_executed": False,
        "logits_finite": True, "model_weights_modified": False,
        "model_answer_quality_verified": False, "candidate_training_completed": False,
        "optimizer_inheritance_verified": False, "maat": "HOLD", "survive": "NOT_RUN",
    }
    report["receipt_sha256"] = canonical_hash(report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--context-length", type=int, choices=ALLOWED_CONTEXTS)
    mode.add_argument("--adaptive", action="store_true")
    ap.add_argument("--reserve-output-tokens", type=int, default=32)
    ap.add_argument("--max-adaptive-context", type=int, default=MAX_ADAPTIVE_FORWARD)
    ap.add_argument("--query", required=True)
    ap.add_argument("--r1-text", type=Path, required=True)
    ap.add_argument("--r1-receipt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise ContextV2Hold("REPORT_EXISTS")
    # SHA-preflight for authoritative promoted v1 before torch.load. No
    # candidate checkpoints are serialized or promoted in this run.
    from janus_model.train_registry import load_checkpoint
    from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, preflight
    import torch
    checkpoint_before = preflight(PROMOTED)
    state_before = sha256(PROMOTED_STATE.read_bytes())
    with torch.random.fork_rng(devices=[]):
        model, _ = load_checkpoint(PROMOTED, expected_sha256=checkpoint_before)
    state = json.loads(PROMOTED_STATE.read_bytes())
    if state["config"] != model.config.to_dict():
        raise ContextV2Hold("DECLARED_CHECKPOINT_CONFIG_MISMATCH")
    raw = args.r1_text.read_bytes()
    if len(raw) > MAX_R1_PACKET:
        raise ContextV2Hold("R1_TEXT_LIMIT")
    receipt = json.loads(args.r1_receipt.read_text(encoding="utf-8"))
    if args.adaptive:
        report = forward_adaptive_shadow(model, args.query, raw.decode("utf-8"), receipt,
                                         reserve_output_tokens=args.reserve_output_tokens,
                                         max_context=args.max_adaptive_context)
        if preflight(PROMOTED) != checkpoint_before or sha256(PROMOTED_STATE.read_bytes()) != state_before:
            raise ContextV2Hold("CANONICAL_CHECKPOINT_OR_STATE_CHANGED")
        report.pop("receipt_sha256")
        report.update(checkpoint_sha256=checkpoint_before, checkpoint_config_verified=True,
                      checkpoint_bytes_unchanged=True, canonical_state_bytes_unchanged=True)
        report["receipt_sha256"] = canonical_hash(report)
    else:
        report = forward_shadow(model, args.query, raw.decode("utf-8"), receipt, args.context_length)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    keys = ("status", "plan", "model_input_bytes", "source_packet_bytes", "secondary_truncation",
            "model_answer_quality_verified", "checkpoint_config_verified", "model_weights_promoted") if args.adaptive else (
            "status", "context_length_bytes", "model_input_bytes", "source_excerpt_bytes",
            "v1_parameter_count", "candidate_parameter_count", "model_answer_quality_verified", "model_weights_promoted")
    print(json.dumps({k: report[k] for k in keys}, sort_keys=True))


if __name__ == "__main__":
    main()
