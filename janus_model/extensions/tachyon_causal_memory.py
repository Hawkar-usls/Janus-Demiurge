"""R1.4F prospective matched native memory trial contract.
A plan is not an executed experiment, a local receipt is not independent
attestation. Only existing native trainer/continuity and frozen evaluation.
"""
from pathlib import Path
import math
from janus_model.extensions import living_timeline as l, native_continuity as c
from janus_model.extensions import temporal_address as t
from janus_model.extensions.tachyon_memory_value import features, FEATURES

PLAN = "janus.tachyon.causal_memory.plan.r14f.v1"


def freeze_plan(archive, archive_bytes, base_lr, parent_sha256, seed, steps):
    """Conservative pilot policy, NOT a learned TACHYON prediction."""
    feat = features(archive, archive_bytes)
    t.sha(parent_sha256)
    if (type(base_lr) not in (float, int) or not math.isfinite(base_lr)
            or not 0 < base_lr <= .01 or type(seed) is not int or not 1 <= seed < 2**31
            or seed == 1337 or type(steps) is not int or not 1 <= steps <= 320):
        raise ValueError("CAUSAL_TRIAL_BOUNDS")
    vals = dict(zip(FEATURES, feat["features"]))
    if (archive.get("training_status") != "REJECTED"
            or vals["unknown_preclip_fraction"] != 0
            or vals["observed_parameter_fraction"] != 1
            or vals["mean_preclip_norm"] <= 1.0):
        return {"status": "HOLD_PILOT_POLICY_NOT_APPLICABLE",
                "authority_delta": 0}
    # Frozen heuristic: a smaller learning rate after observed high preclip
    # norms in a rejected history. No inference that clipping caused regression.
    return t.seal({"schema": PLAN, "archive_sha256": archive["sha256"],
        "archive_feature_sha256": feat["sha256"], "archive_bytes": archive_bytes,
        "parent_checkpoint_sha256": parent_sha256, "seed": seed, "steps": steps,
        "control_lr": float(base_lr), "memory_lr": float(base_lr)*0.5,
        "intervention": "PREDECLARED_REJECTED_HIGH_NORM_LR_HALF_HEURISTIC",
        "scope": "PILOT_POLICY_NOT_LEARNED_PREDICTION",
        "authority_delta": 0, "promotion_authority": False})



def freeze_plan_from_pinned_archive(payload, *, expected, base_lr, parent_sha256, seed, steps):
    """Read original NIMB bytes against caller-provided independent pins.

    Pins must come from a separately verified remote readback and previous-run
    receipt, not the payload itself. This function checks bytes and scope only;
    it grants no execution, training, causal or promotion authority.
    """
    import gzip
    import hashlib
    from janus_model.extensions import nimb_gradient_memory as nimb
    from janus_model.train_registry import maat_decode_gradient_receipt

    scope = ("run", "attempt", "source_sha", "training_identity_sha256",
             "timeline_sha256", "training_receipt_sha256")
    if (type(expected) is not dict
            or set(expected) != set(scope) | {"archive_sha256", "payload_sha256"}):
        raise ValueError("CAUSAL_TRIAL_ARCHIVE_PINS")
    for key in ("training_identity_sha256", "timeline_sha256",
                "training_receipt_sha256", "archive_sha256", "payload_sha256"):
        t.sha(expected[key])
    if (type(payload) is not bytes or not 0 < len(payload) <= nimb.MAX_PACK
            or hashlib.sha256(payload).hexdigest() != expected["payload_sha256"]):
        raise ValueError("CAUSAL_TRIAL_ARCHIVE_BYTES")
    archive = nimb.unpack(payload)
    if (archive.get("sha256") != expected["archive_sha256"]
            or any(archive.get(key) != expected[key] for key in scope)):
        raise ValueError("CAUSAL_TRIAL_ARCHIVE_SCOPE")
    # Reuse the actual producer decoder; a matching outer digest alone is
    # not sufficient to establish row schema, stage, scope or authority.
    features(archive, len(payload))
    for index, row in enumerate(archive["rows"]):
        ordinal, offset = divmod(index, 2)
        slot = ("preclip", "terminal")[offset]
        encoded = gzip.compress(t.canonical(row) + b"\n", mtime=0)
        maat_decode_gradient_receipt(encoded, run=expected["run"],
            attempt=expected["attempt"], source=expected["source_sha"],
            identity=expected["training_identity_sha256"],
            ordinal=ordinal + 1, slot=slot)
    plan = freeze_plan(archive, len(payload), base_lr, parent_sha256, seed, steps)
    if not t.verified(plan):
        return plan
    return t.seal({**{k: v for k, v in plan.items() if k != "sha256"},
        "archive_payload_sha256": expected["payload_sha256"],
        "archive_source_pins": dict(expected),
        "archive_readback_scope": "PIN_MATCH_ONLY_REMOTE_AUTHORITY_NOT_ATTESTED"})


def _arm(root):
    root = Path(root)
    receipt = l.read_json(root/"training.json", 2_000_000)
    final, manifest, trace, _ = l.snapshot(root/"continuity")
    ident = manifest["identity"]
    if (receipt.get("schema") != "janus.model.training_receipt.v2"
            or receipt.get("status") not in ("PROMOTED", "REJECTED")
            or (receipt.get("continuity") or {}).get("receipt") != final
            or final["step"] != final["target"] or len(trace) != final["step"]
            or receipt.get("steps") != final["step"]
            or receipt.get("training_seed") != ident["seed"]
            or receipt.get("parent_checkpoint_sha256") != ident["parent"]):
        raise ValueError("CAUSAL_TRIAL_ARM_BINDING")
    return receipt, ident, trace, final


def compare_completed(plan, control_root, memory_root):
    """Validate matched native payloads; local result needs external attestation.
    Caller must prove plan predated both executions and archive was consumed.
    """
    if (not t.verified(plan) or plan.get("schema") != PLAN
            or plan.get("scope") != "PILOT_POLICY_NOT_LEARNED_PREDICTION"
            or plan.get("authority_delta") != 0 or plan.get("promotion_authority") is not False):
        raise ValueError("CAUSAL_TRIAL_PLAN")
    a, ai, at, af = _arm(control_root)
    b, bi, bt, bf = _arm(memory_root)
    if Path(control_root).resolve() == Path(memory_root).resolve():
        raise ValueError("CAUSAL_TRIAL_SAME_ARM")
    if ({k:v for k,v in ai.items() if k != "lr"} !=
            {k:v for k,v in bi.items() if k != "lr"}
            or ai["parent"] != plan["parent_checkpoint_sha256"]
            or ai["steps"] != plan["steps"] or ai["seed"] != plan["seed"]
            or ai["lr"] != plan["control_lr"] or bi["lr"] != plan["memory_lr"]
            or ai["lr"] == bi["lr"]
            or [x["batch_sha256"] for x in at] != [x["batch_sha256"] for x in bt]):
        raise ValueError("CAUSAL_TRIAL_UNMATCHED")
    for key in ("evaluation_contract_sha256", "evaluation_seeds", "anchor_sha256",
                "incumbent_eval_loss", "incumbent_anchor_eval_loss"):
        if a.get(key) is None or a.get(key) != b.get(key):
            raise ValueError("CAUSAL_TRIAL_EVAL_MISMATCH")
    def loss(r, key):
        v = r.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("CAUSAL_TRIAL_LOSS")
        return v
    delta = loss(a, "candidate_eval_loss") - loss(b, "candidate_eval_loss")
    anchor_delta = loss(a, "candidate_anchor_eval_loss") - loss(b, "candidate_anchor_eval_loss")
    return t.seal({"schema": "janus.tachyon.causal_memory.local_comparison.r14f.v1",
        "status": "HOLD_EXTERNAL_PROSPECTIVE_AND_CAUSAL_ATTESTATION",
        "plan_sha256": plan["sha256"], "control_receipt_sha256": c.filehash(Path(control_root)/"training.json"),
        "memory_receipt_sha256": c.filehash(Path(memory_root)/"training.json"),
        "control_continuity_sha256": af["sha256"], "memory_continuity_sha256": bf["sha256"],
        "adaptive_utility": delta, "anchor_utility": anchor_delta,
        "anchor_nonregression_at_zero_tolerance": anchor_delta >= 0,
        "control_gate": a["status"], "memory_gate": b["status"],
        "training_label_admitted": False, "authority_delta": 0,
        "promotion_authority": False, "delete_authority": False})


# TACHYON R1 — temporal information integrity and prospective evaluation.
# This is an informational/statistical capability, not a physical retrocausal claim.
from datetime import datetime, timezone
import re

TEMPORAL_EVENT_SCHEMA = "janus.tachyon.temporal_event.r1.v1"
TEMPORAL_VIEW_SCHEMA = "janus.tachyon.temporal_as_of_view.r1.v1"
PROSPECTIVE_PLAN_SCHEMA = "janus.tachyon.prospective_prediction.plan.r1.v1"
PROSPECTIVE_RESULT_SCHEMA = "janus.tachyon.prospective_prediction.result.r1.v1"
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _utc(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError("TACHYON_TIME:" + field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("TACHYON_TIME:" + field) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("TACHYON_TIMEZONE_REQUIRED:" + field)
    return parsed.astimezone(timezone.utc)


def validate_temporal_event(event):
    """Validate event-time vs knowledge-time provenance; never infer a carrier."""
    if not isinstance(event, dict) or not t.verified(event):
        raise ValueError("TACHYON_EVENT_SEAL")
    if event.get("schema") != TEMPORAL_EVENT_SCHEMA:
        raise ValueError("TACHYON_EVENT_SCHEMA")
    for key in ("event_id", "source_id"):
        if not isinstance(event.get(key), str) or not event[key].strip():
            raise ValueError("TACHYON_EVENT_ID:" + key)
    if not isinstance(event.get("source_commit"), str) or not _SHA1.fullmatch(event["source_commit"]):
        raise ValueError("TACHYON_EVENT_SOURCE_COMMIT")
    if not isinstance(event.get("evidence_sha256"), str) or not _SHA256.fullmatch(event["evidence_sha256"]):
        raise ValueError("TACHYON_EVENT_EVIDENCE_SHA")
    occurred = _utc(event.get("occurred_at"), "occurred_at")
    observed = _utc(event.get("observed_at"), "observed_at")
    recorded = _utc(event.get("recorded_at"), "recorded_at")
    if not occurred <= observed <= recorded:
        raise ValueError("TACHYON_EVENT_TIME_ORDER")
    return {"event_id": event["event_id"], "occurred": occurred,
            "observed": observed, "recorded": recorded}


def build_as_of_view(events, as_of):
    """Reconstruct only what JANUS had recorded by a frozen knowledge cutoff."""
    cutoff = _utc(as_of, "as_of")
    if not isinstance(events, (list, tuple)):
        raise ValueError("TACHYON_EVENTS_TYPE")
    included, withheld = [], []
    seen = set()
    for event in events:
        parsed = validate_temporal_event(event)
        if parsed["event_id"] in seen:
            raise ValueError("TACHYON_DUPLICATE_EVENT")
        seen.add(parsed["event_id"])
        if parsed["recorded"] <= cutoff and parsed["occurred"] <= cutoff:
            included.append(event)
        else:
            withheld.append(parsed["event_id"])
    included.sort(key=lambda row: (_utc(row["occurred_at"], "occurred_at"), row["event_id"]))
    return t.seal({
        "schema": TEMPORAL_VIEW_SCHEMA,
        "as_of": cutoff.isoformat().replace("+00:00", "Z"),
        "event_ids": [row["event_id"] for row in included],
        "withheld_event_ids": sorted(withheld),
        "included_count": len(included),
        "withheld_count": len(withheld),
        "scope": "KNOWLEDGE_AVAILABLE_BY_CUTOFF_ONLY",
        "retrocausal_inference": False,
        "training_admission": False,
        "promotion_authority": False,
        "authority_delta": 0,
    })


def freeze_prospective_prediction(prediction_id, *, issued_at, data_cutoff,
                                  target_window_start, target_window_end,
                                  probability, model_sha256):
    """Freeze a forecast before the target window; caller must preserve this receipt."""
    issued = _utc(issued_at, "issued_at")
    cutoff = _utc(data_cutoff, "data_cutoff")
    start = _utc(target_window_start, "target_window_start")
    end = _utc(target_window_end, "target_window_end")
    if not isinstance(prediction_id, str) or not prediction_id.strip():
        raise ValueError("TACHYON_PREDICTION_ID")
    if not cutoff <= issued < start <= end:
        raise ValueError("TACHYON_PREDICTION_TIME_ORDER")
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("TACHYON_PREDICTION_PROBABILITY")
    if not isinstance(model_sha256, str) or not _SHA256.fullmatch(model_sha256):
        raise ValueError("TACHYON_PREDICTION_MODEL_SHA")
    return t.seal({
        "schema": PROSPECTIVE_PLAN_SCHEMA,
        "prediction_id": prediction_id,
        "issued_at": issued.isoformat().replace("+00:00", "Z"),
        "data_cutoff": cutoff.isoformat().replace("+00:00", "Z"),
        "target_window_start": start.isoformat().replace("+00:00", "Z"),
        "target_window_end": end.isoformat().replace("+00:00", "Z"),
        "probability": float(probability),
        "model_sha256": model_sha256,
        "scope": "PROSPECTIVE_STATISTICAL_FORECAST",
        "training_admission": False,
        "promotion_authority": False,
        "authority_delta": 0,
    })


def score_prospective_prediction(plan, *, outcome, finalized_at, target_event=None):
    """Score only after the frozen target window; post-issue evidence cannot leak in."""
    if (not isinstance(plan, dict) or not t.verified(plan)
            or plan.get("schema") != PROSPECTIVE_PLAN_SCHEMA
            or plan.get("scope") != "PROSPECTIVE_STATISTICAL_FORECAST"
            or plan.get("training_admission") is not False
            or plan.get("promotion_authority") is not False
            or plan.get("authority_delta") != 0):
        raise ValueError("TACHYON_PREDICTION_PLAN")
    issued = _utc(plan["issued_at"], "issued_at")
    start = _utc(plan["target_window_start"], "target_window_start")
    end = _utc(plan["target_window_end"], "target_window_end")
    finalized = _utc(finalized_at, "finalized_at")
    if finalized < end or finalized <= issued:
        raise ValueError("TACHYON_PREDICTION_NOT_MATURE")
    if type(outcome) is not int or outcome not in (0, 1):
        raise ValueError("TACHYON_PREDICTION_OUTCOME")
    target_id = None
    if outcome == 1:
        if target_event is None:
            raise ValueError("TACHYON_POSITIVE_OUTCOME_NEEDS_EVENT")
        parsed = validate_temporal_event(target_event)
        if not (issued < parsed["occurred"] and start <= parsed["occurred"] <= end
                and issued < parsed["observed"] <= finalized
                and issued < parsed["recorded"] <= finalized):
            raise ValueError("TACHYON_TARGET_NOT_PROSPECTIVE")
        target_id = parsed["event_id"]
    elif target_event is not None:
        raise ValueError("TACHYON_NEGATIVE_OUTCOME_HAS_TARGET")
    p = float(plan["probability"])
    brier = (p - outcome) ** 2
    return t.seal({
        "schema": PROSPECTIVE_RESULT_SCHEMA,
        "prediction_plan_sha256": plan["sha256"],
        "prediction_id": plan["prediction_id"],
        "target_event_id": target_id,
        "outcome": outcome,
        "probability": p,
        "brier_score": brier,
        "finalized_at": finalized.isoformat().replace("+00:00", "Z"),
        "status": "SCORED_PROSPECTIVE_OBSERVATION",
        "scope": "SINGLE_CASE_SCORE_NOT_VALIDATED_PREDICTIVE_CAPABILITY",
        "training_admission": False,
        "promotion_authority": False,
        "authority_delta": 0,
    })


# Logical anchor: historical replay is issued NOW, never misrepresented as a
# prediction committed at the historical cutoff. The view with withheld IDs
# remains evaluator/audit-only; only the selected historical rows are inputs.
ANCHOR_SCHEMA = "janus.tachyon.temporal_anchor.replay.r1.v1"

def freeze_temporal_anchor(events, *, as_of, replay_issued_at, horizon_seconds):
    cutoff = _utc(as_of, "as_of")
    issued = _utc(replay_issued_at, "replay_issued_at")
    if (type(horizon_seconds) is not int or not 0 < horizon_seconds <= 7*86400
            or cutoff.timestamp()+horizon_seconds >= issued.timestamp()):
        raise ValueError("TACHYON_HISTORICAL_ANCHOR_ORDER")
    view = build_as_of_view(events, as_of)
    selected = set(view["event_ids"])
    # No withheld IDs, counts or their digests leave the historical projection.
    known = [row for row in events if row["event_id"] in selected]
    known.sort(key=lambda row: (_utc(row["recorded_at"], "recorded_at"), row["event_id"]))
    return t.seal({
        "schema": ANCHOR_SCHEMA,
        "as_of": view["as_of"],
        "replay_issued_at": issued.isoformat().replace("+00:00", "Z"),
        "horizon_seconds": horizon_seconds,
        "known_events_sha256": t.digest(known),
        "known_event_count": len(known),
        "known_event_ids": [row["event_id"] for row in known],
        "scope": "RETROSPECTIVE_KNOWLEDGE_CUTOFF_NOT_PROSPECTIVE_PRECOMMIT",
        "training_admission": False, "promotion_authority": False,
        "authority_delta": 0,
    })


# DIRAC x M2R R3.4: recovered BFaiN anchor invariant + oriented Genesis history.
# Donor: _embedded_janus_micro_agent_v26_0_dataloader_fix.py, lines 2701-2737,
# SHA256 8269ed5805e741dc2b70bac363d00e6382bc62675ccf662884e6057463b7686a.
# Historical twist_phase counted/decremented rejected proposals, not Z2 parity.
# Here signed traversal is a logical provenance convention, not physical SO(3).
DIRAC_SCHEMA = "janus.tachyon.dirac_m2r.r34"

def dirac_architecture_observation(anchor, requested, *, mi=None, gap=None, stale_cycles=None):
    """Recover the historical risk predicate without granting any shape change."""
    import math
    keys = {"n_layer", "n_head", "n_embd", "block_size"}
    for arch in (anchor, requested):
        if (type(arch) is not dict or set(arch) != keys
                or any(type(v) is not int or v <= 0 for v in arch.values())):
            raise ValueError("DIRAC_ARCHITECTURE")
    measured = (type(mi) in (float, int) and math.isfinite(mi)
                and type(gap) in (float, int) and math.isfinite(gap)
                and type(stale_cycles) is int and stale_cycles >= 0)
    risky = ((mi <= 1e-9 and gap > .75) or stale_cycles >= 3) if measured else None
    changed = requested != anchor
    return t.seal(dict(schema=DIRAC_SCHEMA+".architecture", anchor=anchor,
        requested=requested, legacy_risk=risky, metrics_measured=measured,
        legacy_would_anchor=changed and risky if measured else None,
        status=("UNCHANGED" if not changed else "HOLD_ARCHITECTURE_CHANGE"),
        architecture_change_authorized=False, authority_delta=0))

def _dirac_identity(identity):
    if (not t.verified(identity) or identity.get("schema") != DIRAC_SCHEMA+".identity"
            or identity.get("gradient_updates") != 0
            or identity.get("training_admission") is not False):
        raise ValueError("DIRAC_IDENTITY")
    for k in ("checkpoint_sha256","state_file_sha256","tensor_sha256","config_sha256"):
        t.sha(identity[k])
    if dirac_architecture_observation(identity["shape"], identity["shape"])["status"] != "UNCHANGED":
        raise ValueError("DIRAC_SHAPE")
    return identity["sha256"]

def dirac_begin(identity, anchor, *, case_id, choice, previous, origin="NATIVE_STABLE_CHOICE"):
    """Native stable selection or explicitly separate host-only real calibration."""
    parent = _dirac_identity(identity)
    if (not t.verified(anchor) or anchor.get("schema") != ANCHOR_SCHEMA
            or anchor.get("training_admission") is not False
            or anchor.get("promotion_authority") is not False or anchor.get("authority_delta") != 0
            or type(choice.get("index")) is not int or not 0 <= choice["index"] <= 2):
        raise ValueError("DIRAC_ANCHOR")
    if origin == "HOST_FIXED_24H_CALIBRATION":
        if choice != {"index":2,"policy":origin}:raise ValueError("DIRAC_CALIBRATION_POLICY")
    elif origin != "NATIVE_STABLE_CHOICE" or "scores" not in choice:
        raise ValueError("DIRAC_SELECTION_ORIGIN")
    t.key(case_id)
    t.sha(previous)
    return t.seal(dict(schema=DIRAC_SCHEMA+".outbound", parent_identity_sha256=parent,
        anchor_sha256=anchor["sha256"], case_id=case_id,
        selection_origin=origin, selection_sha256=t.digest(choice), previous_history_sha256=previous,
        orientation=1, winding=1, parity=1, status="OPEN",
        training_admission=False, promotion_authority=False, authority_delta=0))

def dirac_return(outbound, before, after, method):
    """Return evidence only after measured Native method execution and parent readback."""
    parent = _dirac_identity(before)
    if (not t.verified(outbound) or outbound.get("schema") != DIRAC_SCHEMA+".outbound"
            or outbound.get("selection_origin") not in ("NATIVE_STABLE_CHOICE","HOST_FIXED_24H_CALIBRATION")
            or outbound.get("status") != "OPEN" or outbound.get("orientation") != 1
            or outbound.get("winding") != 1 or outbound.get("parity") != 1
            or outbound.get("parent_identity_sha256") != parent
            or outbound.get("training_admission") is not False
            or outbound.get("promotion_authority") is not False
            or outbound.get("authority_delta") != 0
            or type(method) is not dict or not method.get("prompt_sha256")):
        raise ValueError("DIRAC_OPEN_OR_METHOD")
    if _dirac_identity(after) != parent:
        raise ValueError("DIRAC_PARENT_NOT_RETURNED")
    arch = dirac_architecture_observation(before["shape"], after["shape"])
    if arch["status"] != "UNCHANGED":
        raise ValueError("DIRAC_ARCHITECTURE_CHANGED")
    winding = outbound["winding"] - 1
    return t.seal(dict(schema=DIRAC_SCHEMA+".return", outbound_sha256=outbound["sha256"],
        parent_identity_sha256=parent, anchor_sha256=outbound["anchor_sha256"],
        selection_origin=outbound["selection_origin"],
        method_witness_sha256=t.digest(method), architecture=arch,
        orientation=-1, winding=winding, parity=winding % 2,
        status="IDENTITY_RETURN_OBSERVED", evidence_only=True,
        training_admission=False, promotion_authority=False, authority_delta=0))
