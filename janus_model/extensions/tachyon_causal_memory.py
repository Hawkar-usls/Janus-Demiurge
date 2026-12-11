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
