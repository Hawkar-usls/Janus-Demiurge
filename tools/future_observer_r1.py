"""FUTURE OBSERVER R1: fail-closed disclosure primitives and authenticated TACHYON readback.

Research-only. No dispatch, model training, promotion, or simulated observations.
Published TACHYON R3.7 forecasts are eligible only for public accuracy audit.
Live randomized disclosure remains gated on independent custody and exposure.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

UTC = dt.timezone.utc
SCHEMA = "janus.future_observer.disclosure.r1"
def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
def digest(raw):
    return hashlib.sha256(raw).hexdigest()
def load(path):
    raw = Path(path).read_bytes()
    if len(raw) > 1048576:
        raise ValueError("INPUT_TOO_LARGE")
    return json.loads(raw), raw
def utc(s):
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.utcoffset() is None:
        raise ValueError("NAIVE_TIMESTAMP")
    return d.astimezone(UTC)
def now():
    return dt.datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
def write_new(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(canonical(obj))
def assign(args):
    raise ValueError(GATE)

def resolve(args):
    raise ValueError("HOLD_UNAUTHENTICATED_OUTCOME_INTAKE_DISABLED_USE_AUDIT_TACHYON")

# Research primitives only. No local file or caller-provided flag can authorize a live trial.
# 64 distinct events, balanced assignment, one externally fixed batch. The external
# custody/anchor admission is intentionally not implemented by a self-attestation.
PILOT_N = 64
PILOT_ID = "future-observer-r1-pilot-01"
GATE = "HOLD_NO_CONFIDENTIAL_FORECAST_CUSTODY_OR_VERIFIED_EXPOSURE"

def commitment(event_id, forecast, nonce, *, pilot_id=PILOT_ID):
    from janus_model.extensions import temporal_address as temporal
    temporal.key(pilot_id)
    temporal.key(event_id)
    if type(nonce) is not bytes or len(nonce) != 32:
        raise ValueError("NONCE_MUST_BE_32_PRIVATE_BYTES")
    return temporal.digest({"domain": "JANUS_FUTURE_OBSERVER_R1_COMMIT",
                            "pilot": pilot_id, "event_id": event_id,
                            "forecast": forecast, "nonce": nonce.hex()})

def batch_digest(events, *, pilot_id=PILOT_ID):
    from janus_model.extensions import temporal_address as temporal
    temporal.key(pilot_id)
    if type(events) is not dict or len(events) != PILOT_N:
        raise ValueError("FIXED_BATCH_SIZE")
    for event_id, seal in events.items():
        temporal.key(event_id)
        temporal.sha(seal)
    if len(set(events.values())) != PILOT_N:
        raise ValueError("DUPLICATE_COMMITMENT")
    return temporal.digest({"pilot": pilot_id, "commitments": events})

def balanced_allocation(events, seed, *, pilot_id=PILOT_ID):
    """Pure allocation, not attestation of seed provenance or publication time.
    Live use requires a sealed manifest before a fixed, BLS-verified drand round,
    and one independently registered allocation. No CSPRNG retry loop.
    """
    if type(seed) is not bytes or len(seed) != 32:
        raise ValueError("SEED_MUST_BE_32_BYTES")
    manifest_hash = batch_digest(events, pilot_id=pilot_id)
    rank = {event_id: digest(canonical(["JANUS_FUTURE_OBSERVER_R1_ALLOC",
                                        manifest_hash, seed.hex(), event_id]))
            for event_id in events}
    if len(set(rank.values())) != PILOT_N:
        raise ValueError("ALLOCATION_COLLISION")
    ordered = sorted(rank, key=rank.get)
    return {event_id: ("SHOWN" if i < PILOT_N // 2 else "HIDDEN")
            for i, event_id in enumerate(ordered)}

def disclosure_envelope(events, seed, event_id, forecast, nonce, *, pilot_id=PILOT_ID):
    """Transport payload, not proof of observer exposure. HIDDEN never includes
    forecast or nonce. The caller must establish private custody externally."""
    arm = balanced_allocation(events, seed, pilot_id=pilot_id)[event_id]
    if commitment(event_id, forecast, nonce, pilot_id=pilot_id) != events[event_id]:
        raise ValueError("FORECAST_COMMITMENT_MISMATCH")
    result = {"pilot": pilot_id, "event_id": event_id, "arm": arm,
              "batch_sha256": batch_digest(events, pilot_id=pilot_id), "commitment": events[event_id],
              "exposure_verified": False, "causal_trial_admission": False,
              "training_admission": False, "promotion_authority": False}
    if arm == "SHOWN":
        result["forecast"] = forecast
    return result

def audit_tachyon(args):
    """Read-only retrospective audit of already prospectively frozen R3.7.
    Fetch source directly from GitHub, not from a submitted outcome JSON.
    This is a public forecast accuracy audit; never a hidden-arm trial.
    """
    from tools import tachyon_organic_forecast_r37 as r37
    from janus_model.extensions import temporal_address as temporal
    if not str(args.run_id).isdigit() or int(args.run_id) <= 0:
        raise ValueError("BAD_PRODUCER_RUN")
    run_id = int(args.run_id)
    run = r37.read(f"repos/{r37.CORE}/actions/runs/{run_id}")
    if (run.get("id") != run_id or run.get("path") != ".github/workflows/" + r37.FORECAST_WF
            or run.get("repository", {}).get("full_name") != r37.CORE
            or run.get("status") != "completed"):
        raise ValueError("PRODUCER_IDENTITY_MISMATCH")
    bundle = r37.load_forecast(run)
    if not bundle:
        raise ValueError("FORECAST_PROVENANCE_HOLD")
    forecast, artifact, start = bundle
    import re
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(artifact.get("digest", ""))):
        raise ValueError("ARTIFACT_DIGEST_REQUIRED")
    if forecast.get("production_authority") is not False or forecast.get("gs_delta") != 0:
        raise ValueError("FORECAST_AUTHORITY")
    end = start + dt.timedelta(seconds=r37.HORIZON)
    if r37.now() < end:
        raise ValueError("WINDOW_OPEN")
    rows = []
    for target in forecast["targets"]:
        wf = target["workflow"]
        probability = target["baseline"]["p_workflow_success"]
        outcome, status = r37.outcome(wf, start, end)
        row = {"workflow": wf, "status": status, "p_success": probability,
               "outcome_id": None, "outcome_metadata_sha256": None,
               "actual_success": None, "brier": None, "constant_half_brier": None}
        if outcome is not None:
            actual = int(outcome["conclusion"] == "success")
            row.update(outcome_id=outcome["id"], outcome_head=outcome["head_sha"],
                       outcome_created_at=outcome["created_at"],
                       outcome_updated_at=outcome["updated_at"],
                       outcome_metadata_sha256=temporal.digest(outcome),
                       actual_success=actual,
                       brier=(probability - actual) ** 2 if probability is not None else None,
                       constant_half_brier=0.25 if probability is not None else None)
        rows.append(row)
    scored = [row["brier"] for row in rows if row["brier"] is not None]
    receipt = temporal.seal({"schema": "janus.future_observer.tachyon_public_audit.r1",
        "producer_run": run_id, "producer_head": run["head_sha"],
        "forecast_sha256": forecast["sha256"], "artifact_id": artifact["id"],
        "artifact_zip_digest": artifact["digest"],
        "eligible_after_utc": r37.iso(start), "window_end_utc": r37.iso(end),
        "resolved_utc": r37.iso(r37.now()), "rows": rows,
        "n_scored": len(scored), "mean_brier": sum(scored) / len(scored) if scored else None,
        "source": "GITHUB_PLATFORM_API_READBACK",
        "independent_institution_attested": False, "public_forecast": True,
        "causal_trial_admission": False, "trial_status": GATE,
        "training_admission": False, "promotion_authority": False, "authority_delta": 0})
    write_new(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assign")
    for name in ("forecast", "event-id", "event-time", "output"):
        a.add_argument("--" + name, required=True)
    b = sub.add_parser("resolve")
    for name in ("assignment", "outcome", "output"):
        b.add_argument("--" + name, required=True)
    c = sub.add_parser("audit-tachyon")
    c.add_argument("--run-id", required=True)
    c.add_argument("--output", required=True)
    args = p.parse_args()
    {"assign": assign, "resolve": resolve, "audit-tachyon": audit_tachyon}[args.command](args)
if __name__ == "__main__":
    main()
