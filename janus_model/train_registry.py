from __future__ import annotations

import argparse
import hashlib
import gzip
import io
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import torch

from janus_model.extensions.neural_activity import observe as observe_neural_activity
from janus_model.eval_contract import (
    ADAPTIVE_REGRESSION_TOLERANCE,
    ANCHOR_REGRESSION_TOLERANCE,
    BOOTSTRAP_FINITE_LOSS_CEILING,
    DEFAULT_ANCHOR,
    EVAL_BATCHES,
    EVAL_BATCH_SIZE,
    MIN_MEANINGFUL_IMPROVEMENT_FRACTION,
    VERIFIED_NONREGRESSION_NOISE_FRACTION,
    contract_identity,
    sha256_file,
)
from janus_model.checkpoint_admission import preflight as checkpoint_preflight, checked_config
from janus_model.model import (
    ByteTokenizer,
    JanusModelConfig,
    JanusTinyTransformer,
    parameter_count,
)


def _maat_finite(tensor):
    return bool(torch.isfinite(tensor.detach()).all().item())


def _maat_check_optimizer_state(optimizer, reject, stage):
    # Native AdamW uses tensor-valued step/moments; do not mask bad state.
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not _maat_finite(value):
                reject(stage)
            if isinstance(value, float) and not math.isfinite(value):
                reject(stage)


def maat_gradient_observation(params, tau=1e-8):
    """Read-only BlackholeGuard donor statistics; no control of learning."""
    grads = tuple(p.grad.detach() for p in params if p.grad is not None)
    count = sum(g.numel() for g in grads)
    missing = sum(p.requires_grad and p.grad is None for p in params)
    if not count or any(not _maat_finite(g) for g in grads):
        return {"status": "UNKNOWN_NONFINITE_OR_EMPTY", "gradient_elements": count,
                "missing_parameter_gradients": missing, "small_fraction": None}
    return {"status": "OBSERVED", "gradient_elements": count,
            "missing_parameter_gradients": missing,
            "small_fraction": sum(int((g.abs() < tau).sum().item()) for g in grads) / count,
            "diagnostic_threshold": tau}


def maat_parameter_observation(named_params, tau=1e-8):
    """Read-only preclip observations per named parameter; no diagnosis."""
    rows = []
    inspected_elements = 0
    for name, p in named_params:
        # Bound additional diagnostic work; never report partial coverage as complete.
        if len(rows) >= 256 or len(name) > 512:
            raise ValueError("MAAT_R14_PARAMETER_BUDGET")
        inspected_elements += p.numel()
        if inspected_elements > 8_000_000:
            raise ValueError("MAAT_R14_ELEMENT_BUDGET")
        row = {"name": name, "elements": p.numel(), "requires_grad": p.requires_grad,
               "rms": None, "small_fraction": None}
        if not p.requires_grad:
            row["state"] = "FROZEN"
        elif p.grad is None:
            row["state"] = "MISSING"
        elif p.grad.numel() == 0 or not _maat_finite(p.grad):
            row["state"] = "UNKNOWN_EMPTY_OR_NONFINITE"
        else:
            g = p.grad.detach().to(dtype=torch.float64)
            rms = float(g.square().mean().sqrt().item())
            if math.isfinite(rms):
                row.update(state="OBSERVED", rms=rms,
                           small_fraction=float((g.abs() < tau).double().mean().item()))
            else:
                row["state"] = "UNKNOWN_NONFINITE_DERIVED"
        rows.append(row)
    return rows


_MAAT_RECEIPT_LIMIT = 16 * 1024
_MAAT_COMPRESSED_LIMIT = _MAAT_RECEIPT_LIMIT + 1024


def maat_decode_gradient_receipt(payload, *, run, attempt, source, identity, ordinal, slot):
    """Decode exact canonical bytes, validate scope, seal and bounded expansion.
    Transport integrity only; this is not independent measurement attestation.
    """
    from janus_model.extensions.neural_activity import seal
    if not isinstance(payload, bytes) or not 0 < len(payload) <= _MAAT_COMPRESSED_LIMIT:
        raise ValueError("MAAT_COMPRESSED_BOUND")
    with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as stream:
        raw = stream.read(_MAAT_RECEIPT_LIMIT + 1)
    if not 0 < len(raw) <= _MAAT_RECEIPT_LIMIT:
        raise ValueError("MAAT_EXPANSION_BOUND")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("MAAT_RECEIPT_TYPE")
    canonical = (json.dumps(record, sort_keys=True, separators=(",", ":"),
                            allow_nan=False) + "\n").encode("utf-8")
    # Reject duplicate JSON keys, alternative encodings, trailing data and
    # noncanonical values before using the digest.
    if raw != canonical:
        raise ValueError("MAAT_CANONICAL_BYTES")
    if (record.get("schema") != "janus.maat.gradient_receipt.r14b.v1"
            or not isinstance(run, str) or not re.fullmatch(r"[0-9]{1,20}", run)
            or not isinstance(attempt, str) or not re.fullmatch(r"[0-9]{1,10}", attempt)
            or not isinstance(source, str) or not re.fullmatch(r"[0-9a-f]{40}", source)
            or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)
            or type(ordinal) is not int or not 1 <= ordinal <= 512
            or type(record.get("ordinal")) is not int
            or type(record.get("authority_delta")) is not int or record["authority_delta"] != 0
            or record.get("training_authority") is not False
            or record.get("promotion_authority") is not False
            or type(record.get("observed_utc_ns")) is not int or record["observed_utc_ns"] <= 0
            or (record.get("run_id"), record.get("run_attempt"), record.get("source_sha"),
                record.get("training_identity_sha256"), record.get("ordinal"), record.get("slot"))
                != (run, attempt, source, identity, ordinal, slot)):
        raise ValueError("MAAT_RECEIPT_SCOPE")
    stage, status = record.get("stage"), record.get("status")
    if not ((slot == "preclip" and stage == "PRECLIP"
             and status in ("OBSERVATION_ONLY", "UNKNOWN_OBSERVER_ERROR"))
            or (slot == "terminal" and (
                (stage == "POST_STEP" and status == "STEP_COMPLETED")
                or (stage == "CLIP" and status == "CLIP_REFUSED")
                or (stage in ("LOGITS", "LOSS", "PARAMETERS_BEFORE", "OPTIMIZER_BEFORE",
                              "NO_GRADIENT", "GRADIENT", "CLIPPED_GRADIENT",
                              "PARAMETERS_AFTER", "OPTIMIZER_AFTER")
                    and status == "NUMERIC_REJECTED")))):
        raise ValueError("MAAT_RECEIPT_SLOT")
    if record.get("sha256") != seal({k: v for k, v in record.items() if k != "sha256"}):
        raise ValueError("MAAT_RECEIPT_DIGEST")
    return record


def _maat_store_r14(event):
    """Bounded, write-once evidence in the existing native artifact tree.
    Missing, malformed, duplicate or oversized records are not attestations.
    """
    from janus_model.extensions.neural_activity import seal
    root = os.environ.get("JANUS_NEURAL_ACTIVITY_DIR")
    source = os.environ.get("JANUS_NEURAL_ACTIVITY_SOURCE", "")
    identity = event.get("training_identity_sha256")
    run, attempt = event.get("run_id"), event.get("run_attempt")
    ordinal = event.get("ordinal")
    if (not root or os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
            or not isinstance(run, str) or not re.fullmatch(r"[0-9]{1,20}", run)
            or not isinstance(attempt, str) or not re.fullmatch(r"[0-9]{1,10}", attempt)
            or not re.fullmatch(r"[0-9a-f]{40}", source)
            or not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity)
            or type(ordinal) is not int or not 1 <= ordinal <= 512):
        return False
    stage, status = event["stage"], event["status"]
    if stage == "PRECLIP" and status in ("OBSERVATION_ONLY", "UNKNOWN_OBSERVER_ERROR"):
        slot = "preclip"
    elif (stage == "POST_STEP" and status == "STEP_COMPLETED") or status in (
            "NUMERIC_REJECTED", "CLIP_REFUSED"):
        slot = "terminal"
    else:
        return False
    record = {**event, "schema": "janus.maat.gradient_receipt.r14b.v1",
              "source_sha": source, "observed_utc_ns": time.time_ns(),
              "slot": slot, "training_authority": False, "promotion_authority": False}
    record["sha256"] = seal(record)
    data = (json.dumps(record, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")
    # Retain every original JSON field and digest, not rounded statistics.
    if len(data) > _MAAT_RECEIPT_LIMIT:
        return False
    compressed = gzip.compress(data, compresslevel=6, mtime=0)
    if len(compressed) > _MAAT_COMPRESSED_LIMIT:
        return False
    if maat_decode_gradient_receipt(compressed, run=run, attempt=attempt,
            source=source, identity=identity, ordinal=ordinal, slot=slot) != record:
        return False
    directory = Path(root) / "maat-r14b"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{ordinal:04d}-{slot}.json.gz"
    # Exclusive create: no replacement on restart or replay. Partial writes
    # are not admissible; consumer must verify exact digest and coverage.
    with path.open("xb") as f:
        f.write(compressed)
    return True


def _maat_emit_r14(ordinal, stage, status, **fields):
    event = {"schema": "janus.maat.parameter_observation.r14.v1",
             "run_id": os.environ.get("GITHUB_RUN_ID"),
             "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
             "github_event_sha": os.environ.get("GITHUB_SHA"),
             "ordinal": ordinal, "stage": stage, "status": status,
             "authority_delta": 0, **fields}
    if "training_identity_sha256" in fields:
        try:
            _maat_store_r14(event)
        except Exception:
            # Optional evidence failure cannot affect optimizer decisions.
            # Absent/corrupt receipts remain UNKNOWN at consumption.
            pass
    print("MAAT_R14_OBSERVATION=" + json.dumps(event, sort_keys=True, allow_nan=False),
          flush=True)


def _maat_try_emit_r14(ordinal, stage, status, **fields):
    """Optional observer boundary; absent evidence must be treated as UNKNOWN downstream."""
    try:
        _maat_emit_r14(ordinal, stage, status, **fields)
    except Exception:
        # Only diagnostic output is caught. No retry through a broken sink.
        return False
    return True


def maat_guarded_step(model, optimizer, logits, loss, ordinal, training_identity=None, *, gradient_transform=None):
    """MAAT P0: fail-stop numerical integrity only, not an admission gate.

    Source contract: Meta Registry data/MAAT.json at
    3a87e2b3c5d1f384abe87c6ac6c515aeba53c730.
    The candidate is isolated from the incumbent. A post-step failure
    invalidates it; this is deliberately not a claim of in-place rollback.
    No retries, changed hyperparameters, or replacement of NaNs.
    """
    r14_enabled = bool(os.environ.get("JANUS_NEURAL_ACTIVITY_DIR")
                       and os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
                       and os.environ.get("GITHUB_REF") == "refs/heads/main")
    scope = ({"training_identity_sha256": training_identity}
             if training_identity is not None else {})

    def reject(stage):
        optimizer.zero_grad(set_to_none=True)
        if r14_enabled:
            _maat_try_emit_r14(ordinal, stage, "NUMERIC_REJECTED", **scope)
        print(f"MAAT_NUMERIC_REJECTION stage={stage} ordinal={ordinal}", flush=True)
        raise FloatingPointError(f"MAAT_NUMERIC_REJECTION:{stage}:{ordinal}")

    optimizer.zero_grad(set_to_none=True)
    if not _maat_finite(logits):
        reject("LOGITS")
    if loss.ndim != 0 or not _maat_finite(loss):
        reject("LOSS")
    params = tuple(model.parameters())
    if any(not _maat_finite(p) for p in params):
        reject("PARAMETERS_BEFORE")
    _maat_check_optimizer_state(optimizer, reject, "OPTIMIZER_BEFORE")
    loss.backward()
    grads = tuple(p.grad for p in params if p.grad is not None)
    if not grads:
        reject("NO_GRADIENT")
    if any(not _maat_finite(g) for g in grads):
        reject("GRADIENT")
    # Optional research-only transform, subject to the original MAAT checks and clipping.
    if gradient_transform is not None:
        if len(grads) != len(params):
            reject("NO_GRADIENT")
        gradient_transform(model)
        grads = tuple(p.grad for p in params if p.grad is not None)
        if len(grads) != len(params) or any(not _maat_finite(g) for g in grads):
            reject("GRADIENT")
    observation = None
    if (os.environ.get("JANUS_NEURAL_ACTIVITY_DIR")
            and os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
            and os.environ.get("GITHUB_REF") == "refs/heads/main"):
        observation = maat_gradient_observation(params)
        try:
            rows = maat_parameter_observation(model.named_parameters())
        except Exception as exc:
            _maat_try_emit_r14(ordinal, "PRECLIP", "UNKNOWN_OBSERVER_ERROR",
                           error_type=type(exc).__name__, **scope)
        else:
            _maat_try_emit_r14(ordinal, "PRECLIP", "OBSERVATION_ONLY",
                           diagnostic_threshold=1e-8, parameters=rows, **scope)
    try:
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    except RuntimeError:
        # Preserve the original exception as well as the bounded diagnostic.
        optimizer.zero_grad(set_to_none=True)
        if r14_enabled:
            _maat_try_emit_r14(ordinal, "CLIP", "CLIP_REFUSED", **scope)
        print(f"MAAT_CLIP_REFUSED ordinal={ordinal}", flush=True)
        raise
    if not _maat_finite(norm) or any(not _maat_finite(g) for g in grads):
        reject("CLIPPED_GRADIENT")
    optimizer.step()
    if any(not _maat_finite(p) for p in params):
        reject("PARAMETERS_AFTER")
    _maat_check_optimizer_state(optimizer, reject, "OPTIMIZER_AFTER")
    if r14_enabled and scope:
        _maat_try_emit_r14(ordinal, "POST_STEP", "STEP_COMPLETED",
                           preclip_norm=float(norm.item()), train_loss=float(loss.item()), **scope)
    if observation is not None:
        observation.update(schema="janus.maat.gradient_observation.v1",
                           ordinal=ordinal, preclip_norm=float(norm.item()),
                           authority_delta=0, ema_inherited=False)
        print("MAAT_GRADIENT_OBSERVATION=" + json.dumps(observation, sort_keys=True,
                                                     allow_nan=False), flush=True)
    return float(loss.item())


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def resolve_training_seed(requested_seed, *, exact=False):
    """Keep local runs reproducible while making GitHub Actions exploration unique.

    The historical 1337 value remains the local/default sentinel. Inside Actions,
    that sentinel is deterministically expanded from the immutable run identity,
    so every distinct run gets a distinct, replayable training trajectory.
    """
    if exact:
        if type(requested_seed) is not int or not 0 <= requested_seed <= 0x7FFFFFFF:
            raise ValueError("EXACT_SEED_BOUND")
        return requested_seed, "CLI_FROZEN_EXACT"
    run_id = os.environ.get("GITHUB_RUN_ID")
    if requested_seed != 1337 or not run_id:
        return requested_seed, "CLI_EXPLICIT_OR_LOCAL_DEFAULT"
    material = ":".join(
        [
            run_id,
            os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
            os.environ.get("GITHUB_SHA", ""),
        ]
    ).encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(material).digest()[:4], "big") & 0x7FFFFFFF
    return (derived or 1), "GITHUB_RUN_ID_DERIVED"


def tokens(path):
    return torch.tensor(
        ByteTokenizer.encode(
            Path(path).read_text(encoding="utf-8", errors="replace"),
            bos=True,
            eos=True,
        ),
        dtype=torch.long,
    )


def batch_from(stream, batch_size, context, g):
    if stream.numel() <= context + 2:
        raise RuntimeError("TOKEN_STREAM_TOO_SMALL")
    starts = torch.randint(
        0,
        stream.numel() - context - 1,
        (batch_size,),
        generator=g,
    )
    x = torch.stack([stream[int(s) : int(s) + context] for s in starts])
    y = torch.stack([stream[int(s) + 1 : int(s) + context + 1] for s in starts])
    return x, y


@torch.no_grad()
def eval_loss(model, stream, batches, batch_size, seed):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(batches):
        x, y = batch_from(stream, batch_size, model.config.context_length, g)
        _, loss = model(x, y)
        vals.append(float(loss.item()))
    return sum(vals) / len(vals)


def load_checkpoint(path, expected_sha256=None):
    """Check exact committed identity, bounded allocation and tensor finiteness."""
    checkpoint_preflight(Path(path), expected_sha256=expected_sha256)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not isinstance(obj.get("model_state"), dict):
        raise RuntimeError("JANUS_CHECKPOINT_OBJECT_SHAPE_HOLD")
    clean = checked_config(obj.get("config"))
    cfg = JanusModelConfig.from_dict(clean)
    state = obj["model_state"]
    if len(state) > 4096 or any(not isinstance(k, str) or not isinstance(v, torch.Tensor)
                                for k, v in state.items()):
        raise RuntimeError("JANUS_CHECKPOINT_STATE_SCHEMA_HOLD")
    if sum(v.numel() for v in state.values()) > 30_000_000:
        raise RuntimeError("JANUS_CHECKPOINT_STATE_TENSOR_BUDGET_HOLD")
    for value in state.values():
        if torch.is_floating_point(value) and not bool(torch.isfinite(value).all().item()):
            raise RuntimeError("JANUS_CHECKPOINT_NONFINITE_WEIGHTS_HOLD")
    model = JanusTinyTransformer(cfg)
    model.load_state_dict(state, strict=True)
    return model, obj


def save_checkpoint(path, model, meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.config.to_dict(),
            "model_state": model.state_dict(),
            "meta": meta,
        },
        path,
    )


def promotion_gate(
    *,
    candidate_loss,
    incumbent_loss,
    candidate_anchor_loss,
    incumbent_anchor_loss,
    adaptive_regression_tolerance=ADAPTIVE_REGRESSION_TOLERANCE,
    anchor_regression_tolerance=ANCHOR_REGRESSION_TOLERANCE,
    nonregression_noise_fraction=VERIFIED_NONREGRESSION_NOISE_FRACTION,
    min_meaningful_improvement_fraction=MIN_MEANINGFUL_IMPROVEMENT_FRACTION,
):
    """Return a bounded verified-improvement promotion decision.

    The adaptive and frozen-anchor tolerances remain hard outer safety gates.
    Promotion is stricter than merely staying inside those tolerances: both
    protected metrics must be non-regressing inside a small noise band and at
    least one must improve by a minimum meaningful fraction. This prevents a
    long sequence of individually tolerated but cumulatively worse checkpoints.
    """

    candidate_finite = math.isfinite(candidate_loss)
    candidate_anchor_finite = math.isfinite(candidate_anchor_loss)

    if incumbent_loss is None:
        adaptive_ok = candidate_finite and candidate_loss < BOOTSTRAP_FINITE_LOSS_CEILING
        anchor_ok = (
            candidate_anchor_finite
            and candidate_anchor_loss < BOOTSTRAP_FINITE_LOSS_CEILING
        )
        promote = adaptive_ok and anchor_ok
        if promote:
            reason = "BOOTSTRAP_DUAL_FINITE_LOSS_GATE"
        elif not adaptive_ok:
            reason = "BOOTSTRAP_ADAPTIVE_GATE_REJECTED"
        else:
            reason = "BOOTSTRAP_ANCHOR_GATE_REJECTED"
        return {
            "promote": promote,
            "reason": reason,
            "adaptive_ok": adaptive_ok,
            "anchor_ok": anchor_ok,
            "adaptive_limit": BOOTSTRAP_FINITE_LOSS_CEILING,
            "anchor_limit": BOOTSTRAP_FINITE_LOSS_CEILING,
            "adaptive_nonregression": adaptive_ok,
            "anchor_nonregression": anchor_ok,
            "adaptive_meaningful_improvement": None,
            "anchor_meaningful_improvement": None,
            "meaningful_improvement": None,
            "verified_improvement_gate": promote,
        }

    incumbent_finite = math.isfinite(incumbent_loss)
    incumbent_anchor_finite = (
        incumbent_anchor_loss is not None and math.isfinite(incumbent_anchor_loss)
    )
    adaptive_limit = (
        incumbent_loss * (1.0 + adaptive_regression_tolerance)
        if incumbent_finite
        else None
    )
    anchor_limit = (
        incumbent_anchor_loss * (1.0 + anchor_regression_tolerance)
        if incumbent_anchor_finite
        else None
    )
    adaptive_ok = (
        candidate_finite
        and incumbent_finite
        and candidate_loss <= adaptive_limit
    )
    anchor_ok = (
        candidate_anchor_finite
        and incumbent_anchor_finite
        and candidate_anchor_loss <= anchor_limit
    )

    adaptive_nonregression_limit = (
        incumbent_loss * (1.0 + nonregression_noise_fraction)
        if incumbent_finite
        else None
    )
    anchor_nonregression_limit = (
        incumbent_anchor_loss * (1.0 + nonregression_noise_fraction)
        if incumbent_anchor_finite
        else None
    )
    adaptive_nonregression = (
        candidate_finite
        and incumbent_finite
        and candidate_loss <= adaptive_nonregression_limit
    )
    anchor_nonregression = (
        candidate_anchor_finite
        and incumbent_anchor_finite
        and candidate_anchor_loss <= anchor_nonregression_limit
    )

    adaptive_meaningful_limit = (
        incumbent_loss * (1.0 - min_meaningful_improvement_fraction)
        if incumbent_finite
        else None
    )
    anchor_meaningful_limit = (
        incumbent_anchor_loss * (1.0 - min_meaningful_improvement_fraction)
        if incumbent_anchor_finite
        else None
    )
    adaptive_meaningful_improvement = (
        candidate_finite
        and incumbent_finite
        and candidate_loss <= adaptive_meaningful_limit
    )
    anchor_meaningful_improvement = (
        candidate_anchor_finite
        and incumbent_anchor_finite
        and candidate_anchor_loss <= anchor_meaningful_limit
    )
    meaningful_improvement = adaptive_meaningful_improvement or anchor_meaningful_improvement
    verified_improvement_gate = (
        adaptive_ok
        and anchor_ok
        and adaptive_nonregression
        and anchor_nonregression
        and meaningful_improvement
    )
    promote = verified_improvement_gate

    if not adaptive_ok:
        reason = "CANDIDATE_REJECTED_BY_ADAPTIVE_HOLDOUT_GATE"
    elif not anchor_ok:
        reason = "CANDIDATE_REJECTED_BY_FROZEN_ANCHOR_GATE"
    elif not adaptive_nonregression or not anchor_nonregression:
        reason = "CANDIDATE_REJECTED_BY_VERIFIED_NONREGRESSION_GATE"
    elif not meaningful_improvement:
        reason = "CANDIDATE_NO_MEANINGFUL_VERIFIED_GAIN"
    else:
        reason = "CANDIDATE_PASSED_VERIFIED_IMPROVEMENT_AND_DUAL_GATES"

    return {
        "promote": promote,
        "reason": reason,
        "adaptive_ok": adaptive_ok,
        "anchor_ok": anchor_ok,
        "adaptive_limit": adaptive_limit,
        "anchor_limit": anchor_limit,
        "adaptive_nonregression_limit": adaptive_nonregression_limit,
        "anchor_nonregression_limit": anchor_nonregression_limit,
        "adaptive_meaningful_limit": adaptive_meaningful_limit,
        "anchor_meaningful_limit": anchor_meaningful_limit,
        "adaptive_nonregression": adaptive_nonregression,
        "anchor_nonregression": anchor_nonregression,
        "adaptive_meaningful_improvement": adaptive_meaningful_improvement,
        "anchor_meaningful_improvement": anchor_meaningful_improvement,
        "meaningful_improvement": meaningful_improvement,
        "verified_improvement_gate": verified_improvement_gate,
        "nonregression_noise_fraction": nonregression_noise_fraction,
        "minimum_meaningful_improvement_fraction": min_meaningful_improvement_fraction,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--corpus-manifest", required=True)
    ap.add_argument("--incumbent")
    ap.add_argument("--anchor", default=str(DEFAULT_ANCHOR))
    ap.add_argument("--out", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--exact-seed", action="store_true", help="Do not expand the seed sentinel")
    ap.add_argument("--continuity-dir")
    ap.add_argument("--continuity-interval", type=int, default=40)
    ap.add_argument("--resume-seal")
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--g66-inheritance-dir",
                     help="Read-only historical G66 continuity archive; enables isolated hereditary research mode.")
    ap.add_argument("--g66-inheritance-manifest-sha256")
    ap.add_argument("--g66-survive-map-dir")
    ap.add_argument("--g66-inheritance-run-id", default="49035906207")
    a = ap.parse_args()
    inherited_mode = bool(a.g66_inheritance_dir)
    if inherited_mode and (not a.g66_inheritance_manifest_sha256
                           or not a.g66_survive_map_dir
                           or a.g66_inheritance_run_id != "49035906207"
                           or not a.continuity_dir
                           or a.steps != 36):
        raise SystemExit("G66_HEREDITARY_MODE_REQUIRES_PINNED_ARCHIVE_MAPS_AND_12_STEP_DOSE")
    if not inherited_mode and (a.g66_inheritance_manifest_sha256 or a.g66_survive_map_dir):
        raise SystemExit("G66_HEREDITARY_ARGUMENTS_WITHOUT_ARCHIVE")
    if (a.resume_seal or a.stop_after is not None) and not a.continuity_dir:
        raise SystemExit("CONTINUITY_DIR_REQUIRED")
    if a.continuity_dir:
        from janus_model.extensions import native_continuity as continuity
        continuity.configure()
        if not 1 <= a.continuity_interval <= 320 or (a.stop_after is not None and not 1 <= a.stop_after < a.steps):
            raise SystemExit("CONTINUITY_INTERVAL_BOUND")

    training_seed, training_seed_source = resolve_training_seed(a.seed, exact=a.exact_seed)
    seed_everything(training_seed)
    train_stream = tokens(a.train)
    holdout_stream = tokens(a.holdout)
    anchor_path = Path(a.anchor)
    anchor_stream = tokens(anchor_path)
    corpus = json.loads(Path(a.corpus_manifest).read_text())

    # The training seed is exploratory. Evaluation seeds stay frozen inside the
    # evaluation contract so candidates from different attempts remain comparable.
    local_contract = contract_identity(anchor_path)
    adaptive_eval_seed = int(local_contract["adaptive"]["seed"])
    anchor_eval_seed = int(local_contract["anchor"]["seed"])
    manifest_contract_sha = corpus.get("evaluation_contract_sha256")
    if manifest_contract_sha != local_contract["contract_sha256"]:
        raise RuntimeError(
            "EVALUATION_CONTRACT_MISMATCH:"
            f"manifest={manifest_contract_sha}:local={local_contract['contract_sha256']}"
        )
    if corpus.get("anchor_is_training_source") is not False:
        raise RuntimeError("ANCHOR_TRAINING_FIREWALL_NOT_SEALED")
    anchor_sha256 = local_contract["anchor"]["sha256"]

    incumbent_path = Path(a.incumbent) if a.incumbent else None
    if inherited_mode and (incumbent_path is None or not incumbent_path.is_file()):
        raise SystemExit("G66_HEREDITARY_MODE_REQUIRES_PROMOTED_G66_PARENT")
    incumbent_loss = None
    incumbent_anchor_loss = None
    parent_sha = None

    if incumbent_path and incumbent_path.exists():
        incumbent_model, _ = load_checkpoint(incumbent_path)
        incumbent_loss = eval_loss(
            incumbent_model,
            holdout_stream,
            EVAL_BATCHES,
            EVAL_BATCH_SIZE,
            adaptive_eval_seed,
        )
        incumbent_anchor_loss = eval_loss(
            incumbent_model,
            anchor_stream,
            EVAL_BATCHES,
            EVAL_BATCH_SIZE,
            anchor_eval_seed,
        )
        candidate = JanusTinyTransformer(incumbent_model.config)
        candidate.load_state_dict(incumbent_model.state_dict())
        parent_sha = sha256_file(incumbent_path)
        if inherited_mode and parent_sha != "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084":
            raise RuntimeError("G66_HEREDITARY_PARENT_CHECKPOINT_MISMATCH")
        mode = "CONTINUE_G66_EXACT_INHERITED_STATE" if inherited_mode else "CONTINUE_PROMOTED_WEIGHTS"
    else:
        candidate = JanusTinyTransformer(JanusModelConfig())
        mode = "BOOTSTRAP_FROM_SCRATCH"

    candidate.train()
    inheritance_info = None
    survive_info = None
    gradient_transform = None
    inherited_trace = []
    source_optimizer_state_sha256 = None
    source_rng_sha256 = None
    if inherited_mode:
        from janus_model.extensions import native_portable as portable
        from tools.native_g66_state_recovery_r1 import verify_survive_maps
        source_root = Path(a.g66_inheritance_dir)
        source_identity_path = source_root / "latest.json"
        source_receipt_path = source_root / "latest-receipt.json"
        for source_path in (source_identity_path, source_receipt_path):
            if source_path.is_symlink() or not source_path.is_file() or not 0 < source_path.stat().st_size <= 16_000_000:
                raise RuntimeError("G66_HEREDITARY_SOURCE_ARCHIVE_MISSING_OR_BOUNDED")
        source_wrapper = json.loads(source_identity_path.read_bytes())
        source_manifest = source_wrapper.get("manifest")
        source_identity = source_manifest.get("identity") if isinstance(source_manifest, dict) else None
        if (not isinstance(source_identity, dict)
                or not portable.verify(source_manifest)
                or source_manifest.get("schema") != "janus.native.training-continuity.v1"
                or source_manifest.get("sha256") != a.g66_inheritance_manifest_sha256
                or source_manifest.get("step") != 24
                or source_identity.get("steps") != 24
                or source_identity.get("parent") != "2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
                or source_identity.get("lr") != a.lr):
            raise RuntimeError("G66_HEREDITARY_ARCHIVE_IDENTITY_OR_DOSE_MISMATCH")
        source_receipt = json.loads(source_receipt_path.read_bytes())
        if (not portable.verify(source_receipt)
                or source_receipt.get("schema") != "janus.native.training-continuity.receipt.v1"
                or source_receipt.get("manifest_sha256") != source_manifest["sha256"]
                or source_receipt.get("step") != 24
                or source_receipt.get("target") != 24):
            raise RuntimeError("G66_HEREDITARY_SOURCE_RECEIPT")
        current_runtime = continuity.fingerprint()
        source_runtime = source_identity.get("runtime", {})
        runtime_keys = ("torch", "python", "threads", "interop_threads", "deterministic", "mkldnn")
        if any(source_runtime.get(key) != current_runtime.get(key) for key in runtime_keys):
            raise RuntimeError("G66_HEREDITARY_RUNTIME_SEMANTICS_MISMATCH")
        optimizer_lr = source_identity["lr"]
        opt = torch.optim.AdamW(candidate.parameters(), lr=optimizer_lr, weight_decay=0.01)
        g = torch.Generator()
        inherited_trace = continuity.restore(
            source_root, source_identity, a.g66_inheritance_manifest_sha256,
            candidate, opt, g
        )
        if (len(inherited_trace) != 24
                or any(not torch.equal(candidate.state_dict()[k], incumbent_model.state_dict()[k])
                       for k in incumbent_model.state_dict())):
            raise RuntimeError("G66_HEREDITARY_EXACT_PARENT_OR_TRACE")
        source_optimizer_state = opt.state_dict()
        optimizer_tree, optimizer_payload = portable.pack(source_optimizer_state)
        source_optimizer_state_sha256 = hashlib.sha256(
            portable.canonical(optimizer_tree) + optimizer_payload
        ).hexdigest()
        source_rng_sha256 = {
            "python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
            "torch": hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),
            "batch": hashlib.sha256(bytes(g.get_state().tolist())).hexdigest(),
        }
        if (source_optimizer_state_sha256 != "411f9fd873aea1f995dc7f55aed0d52604272a45af7b9156f3481da3390d2243"
                or source_rng_sha256 != {
                    "python": "a91554edfa67c35a7a2b2959a06b6597f7ce46ae837cda90c172596d3670e4d4",
                    "torch": "4abf31c72feeecce563473fe3dffdd84686a92c077f444440628b8f84fb9687d",
                    "batch": "d722811954dfd8c347fd35359661855a45f7456295aad783d11fd42f6541154b",
                }):
            raise RuntimeError("G66_HEREDITARY_OPTIMIZER_OR_RNG_DIGEST_MISMATCH")
        candidate_state_dir = Path(a.continuity_dir)
        if candidate_state_dir.exists() or candidate_state_dir.is_symlink():
            raise RuntimeError("G67_CANDIDATE_STATE_DIRECTORY_MUST_BE_NEW")
        survive_info, survive_maps = verify_survive_maps(
            Path(a.g66_survive_map_dir), candidate, return_maps=True
        )
        if (survive_info.get("capsule_sha256") != "2164abda5d90a79061b0b904e75a08625c44c11b65059409d3c4482e2da64c51"
                or survive_info.get("source_head") != "0f041c3caa26868dbafd6b29a72496c290866ee4"):
            raise RuntimeError("G66_SURVIVE_CAPSULE_NOT_THE_AUDITED_MAIN_SNAPSHOT")
        # Carry the exact verified protection capsule alongside the child's
        # checkpoint, optimizer/RNG state and lineage receipt.
        candidate_state_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(a.g66_survive_map_dir), candidate_state_dir / "survive-maps")
        named_parameters = dict(candidate.named_parameters())
        importance = survive_maps["combined"]
        anchors = survive_maps["anchor"]
        if set(importance) != set(named_parameters) or set(anchors) != set(named_parameters):
            raise RuntimeError("G66_SURVIVE_TRAINER_PARAMETER_BINDING")
        def gradient_transform(model):
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    raise RuntimeError("G66_SURVIVE_MISSING_PARAMETER_GRADIENT")
                weights = importance[name].to(device=parameter.grad.device,
                                               dtype=parameter.grad.dtype)
                parameter.grad.mul_(torch.reciprocal(1.0 + weights))
        ident = continuity.identity(a, parent_sha, training_seed, candidate.config.to_dict())
        ident["g66_inherited_state_manifest_sha256"] = a.g66_inheritance_manifest_sha256
        ident["g66_inherited_run_id"] = a.g66_inheritance_run_id
        ident["g66_source_optimizer_step"] = 24
        ident["g66_survive_capsule_sha256"] = survive_info["capsule_sha256"]
        ident["g66_survive_source_head"] = survive_info["source_head"]
        ident["g66_survive_gradient_rule"] = "GRADIENT_DIVIDED_BY_ONE_PLUS_NORMALIZED_COMBINED_FISHER_MAS"
        ident["g66_survive_gradient_rule_strength"] = 1.0
        inheritance_info = {
            "source_run_id": a.g66_inheritance_run_id,
            "source_manifest_sha256": a.g66_inheritance_manifest_sha256,
            "source_receipt_sha256": source_receipt["sha256"],
            "source_optimizer_state_sha256": source_optimizer_state_sha256,
            "source_rng_sha256": source_rng_sha256,
            "source_optimizer_steps": sorted({int(v["step"].item()) for v in opt.state.values()}),
            "historical_runtime": source_identity.get("runtime"),
            "current_runtime": continuity.fingerprint(),
            "bitwise_cross_hardware_replay_claimed": False,
            "survive": survive_info,
            "production_promotion": False,
        }
        resume_step = 24
        trace = list(inherited_trace)
        losses = [float.fromhex(row["loss_hex"]) for row in trace]
        continuity_receipt = None
    else:
        opt = torch.optim.AdamW(candidate.parameters(), lr=a.lr, weight_decay=0.01)
        g = torch.Generator().manual_seed(training_seed + 1)
        losses = []
        trace = []
        continuity_receipt = None
        resume_step = 0
    if a.continuity_dir:
        if not inherited_mode:
            ident = continuity.identity(a, parent_sha, training_seed, candidate.config.to_dict())
            if a.resume_seal:
                trace = continuity.restore(a.continuity_dir, ident, a.resume_seal, candidate, opt, g)
                resume_step = len(trace)
                losses = [float.fromhex(r["loss_hex"]) for r in trace]
            elif (Path(a.continuity_dir) / "latest.json").exists():
                raise SystemExit("EXISTING_CONTINUITY_REQUIRES_SEAL")
        elif (Path(a.continuity_dir) / "latest.json").exists():
            raise SystemExit("G67_CANDIDATE_CONTINUITY_MUST_BE_NEW")
    if a.stop_after is not None and a.stop_after <= resume_step:
        raise SystemExit("STOP_ALREADY_REACHED")
    activity_identity = None
    if a.continuity_dir and os.environ.get("JANUS_NEURAL_ACTIVITY_DIR"):
        from janus_model.extensions.native_portable import canonical, digest
        activity_identity = digest(canonical(ident))
    for index in range(resume_step, a.steps):
        x, y = batch_from(
            train_stream,
            a.batch_size,
            candidate.config.context_length,
            g,
        )
        with observe_neural_activity("TRAIN_STEP", activity_identity, index + 1):
            logits, loss = candidate(x, y)
            loss_value = maat_guarded_step(candidate, opt, logits, loss, index + 1,
                                           training_identity=activity_identity,
                                           gradient_transform=gradient_transform)
        losses.append(loss_value)
        if a.continuity_dir:
            step = index + 1
            trace.append({"step":step,"batch_sha256":continuity.batch_digest(x,y),"loss_hex":losses[-1].hex()})
            if step % a.continuity_interval == 0 or step == a.steps or step == a.stop_after:
                continuity_receipt = continuity.save(a.continuity_dir, ident, candidate, opt, g, trace)
            if step == a.stop_after:
                raise SystemExit(75)
    if a.continuity_dir and continuity_receipt is None:
        continuity_receipt = continuity.save(a.continuity_dir, ident, candidate, opt, g, trace)

    candidate_loss = eval_loss(
        candidate,
        holdout_stream,
        EVAL_BATCHES,
        EVAL_BATCH_SIZE,
        adaptive_eval_seed,
    )
    candidate_anchor_loss = eval_loss(
        candidate,
        anchor_stream,
        EVAL_BATCHES,
        EVAL_BATCH_SIZE,
        anchor_eval_seed,
    )

    gate = promotion_gate(
        candidate_loss=candidate_loss,
        incumbent_loss=incumbent_loss,
        candidate_anchor_loss=candidate_anchor_loss,
        incumbent_anchor_loss=incumbent_anchor_loss,
    )
    promote = gate["promote"]
    reason = gate["reason"]
    if inherited_mode:
        # This path always creates a research-only child artifact. It has no
        # authority to alter promoted.pt, JANUS_MODEL_STATE, or CHAMPION.
        reason = "G67_RESEARCH_CANDIDATE__INDEPENDENT_MAAT_AND_SURVIVE_REQUIRED"

    evaluation_contract = {
        **local_contract,
        "adaptive": {
            **local_contract["adaptive"],
            "source_digest": corpus["source_digest"],
            "registry_source_digest": corpus.get("registry_source_digest"),
            "incumbent_loss": incumbent_loss,
            "candidate_loss": candidate_loss,
            "gate_pass": gate["adaptive_ok"],
        },
        "anchor": {
            **local_contract["anchor"],
            "incumbent_loss": incumbent_anchor_loss,
            "candidate_loss": candidate_anchor_loss,
            "gate_pass": gate["anchor_ok"],
        },
        "verified_improvement": {
            **local_contract["verified_improvement"],
            "adaptive_nonregression": gate["adaptive_nonregression"],
            "anchor_nonregression": gate["anchor_nonregression"],
            "adaptive_meaningful_improvement": gate["adaptive_meaningful_improvement"],
            "anchor_meaningful_improvement": gate["anchor_meaningful_improvement"],
            "meaningful_improvement": gate["meaningful_improvement"],
            "gate_pass": gate["verified_improvement_gate"],
            "reason": reason,
        },
        "historical_comparability": (
            "ANCHOR_BASELINE_ESTABLISHED"
            if incumbent_anchor_loss is None
            else "FROZEN_ANCHOR_V1_COMPARABLE"
        ),
        "legacy_records_without_anchor": "NON_COMPARABLE_LEGACY",
    }

    out = Path(a.out)
    checkpoint_sha = None
    if promote or inherited_mode:
        meta = {
            "source_repository": corpus["source_repository"],
            "source_commit": corpus["source_commit"],
            "source_digest": corpus["source_digest"],
            "registry_source_digest": corpus.get("registry_source_digest"),
            "evaluation_contract_sha256": local_contract["contract_sha256"],
            "parent_checkpoint_sha256": parent_sha,
            "training_mode": mode,
            "g66_inheritance": inheritance_info,
            "research_only": inherited_mode,
            "production_promotion": False if inherited_mode else promote,
            "seed": training_seed,
            "training_seed": training_seed,
            "training_seed_source": training_seed_source,
            "requested_seed": a.seed,
            "evaluation_seeds": {
                "adaptive": adaptive_eval_seed,
                "anchor": anchor_eval_seed,
            },
            "steps": a.steps,
            "candidate_eval_loss": candidate_loss,
            "incumbent_eval_loss": incumbent_loss,
            "candidate_anchor_eval_loss": candidate_anchor_loss,
            "incumbent_anchor_eval_loss": incumbent_anchor_loss,
            "anchor_sha256": anchor_sha256,
            "evaluation_contract": evaluation_contract,
            "promotion_gate": gate,
            "parameter_count": parameter_count(candidate),
        }
        save_checkpoint(out, candidate, meta)
        checkpoint_sha = sha256_file(out)

    prompt = "JANUS remembers the registry. "
    context = torch.tensor(
        [ByteTokenizer.encode(prompt, bos=True)],
        dtype=torch.long,
    )
    torch.manual_seed(training_seed + 99)
    sample_ids = candidate.generate(
        context,
        max_new_tokens=96,
        temperature=0.75,
        top_k=32,
    )[0].tolist()
    sample = ByteTokenizer.decode(sample_ids)

    receipt = {
        "schema": "janus.model.training_receipt.v2",
        "status": ("RESEARCH_CANDIDATE" if promote else "RESEARCH_CANDIDATE_REJECTED")
                   if inherited_mode else ("PROMOTED" if promote else "REJECTED"),
        "promotion_reason": reason,
        "research_only": inherited_mode,
        "production_promotion": False if inherited_mode else promote,
        "independent_maat_required": inherited_mode,
        "g66_inheritance": inheritance_info,
        "promotion_gate": gate,
        "training_mode": mode,
        "source_commit": corpus["source_commit"],
        "source_digest": corpus["source_digest"],
        "registry_source_digest": corpus.get("registry_source_digest"),
        "evaluation_contract_sha256": local_contract["contract_sha256"],
        "parent_checkpoint_sha256": parent_sha,
        "candidate_checkpoint_sha256": checkpoint_sha,
        "incumbent_eval_loss": incumbent_loss,
        "candidate_eval_loss": candidate_loss,
        "incumbent_anchor_eval_loss": incumbent_anchor_loss,
        "candidate_anchor_eval_loss": candidate_anchor_loss,
        "anchor_sha256": anchor_sha256,
        "evaluation_contract": evaluation_contract,
        "final_train_loss": losses[-1],
        "mean_last_20_train_loss": sum(losses[-20:]) / min(20, len(losses)),
        "parameter_count": parameter_count(candidate),
        "config": candidate.config.to_dict(),
        "steps": a.steps,
        "seed": training_seed,
        "training_seed": training_seed,
        "training_seed_source": training_seed_source,
        "requested_seed": a.seed,
        "evaluation_seeds": {
            "adaptive": adaptive_eval_seed,
            "anchor": anchor_eval_seed,
        },
        "sample": sample[-500:],
        "continuity": {"receipt": continuity_receipt, "resumed_from_step": resume_step, "new_steps": a.steps-resume_step,
                       "candidate_state_sha256": continuity_receipt.get("manifest_sha256") if continuity_receipt else None} if a.continuity_dir else None,
        "claim_ceiling": {
            "own_weights_trained": True,
            "external_llm_used_for_training_or_inference": False,
            "registry_text_is_automatic_truth": False,
            "anchor_is_training_source": False,
            "anchor_gate_can_override_failed_adaptive_gate": False,
            "training_seed_is_exploratory_only": True,
            "evaluation_seeds_frozen": True,
            "neutral_noise_zone_can_promote": False,
            "promotion_requires_meaningful_verified_gain": True,
            "general_intelligence_proven": False,
            "self_development": "BOUNDED_WEIGHT_UPDATE_WITH_VERIFIED_IMPROVEMENT_PROMOTION_GATE",
        },
    }
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt).write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "training_mode": receipt["training_mode"],
                "promotion_reason": reason,
                "source_digest": corpus["source_digest"],
                "registry_source_digest": corpus.get("registry_source_digest"),
                "evaluation_contract_sha256": local_contract["contract_sha256"],
                "training_seed": training_seed,
                "training_seed_source": training_seed_source,
                "requested_seed": a.seed,
                "evaluation_seeds": {
                    "adaptive": adaptive_eval_seed,
                    "anchor": anchor_eval_seed,
                },
                "incumbent_eval_loss": incumbent_loss,
                "candidate_eval_loss": candidate_loss,
                "incumbent_anchor_eval_loss": incumbent_anchor_loss,
                "candidate_anchor_eval_loss": candidate_anchor_loss,
                "meaningful_improvement": gate["meaningful_improvement"],
                "verified_improvement_gate": gate["verified_improvement_gate"],
                "anchor_sha256": anchor_sha256,
                "candidate_checkpoint_sha256": checkpoint_sha,
            },
            indent=2,
        )
    )
    raise SystemExit(0 if (promote or inherited_mode) else 2)


if __name__ == "__main__":
    main()
