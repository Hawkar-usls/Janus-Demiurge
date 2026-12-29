"""FUTURE OBSERVER R1: append-only disclosure assignment and independent-outcome intake.

Research-only. No dispatch, model training, promotion, or simulated observations.
A source-bound forecast must already be frozen by TACHYON R3.7. This module
does not claim that a manually submitted outcome is independently attested.
"""
import argparse
import datetime as dt
import hashlib
import json
import secrets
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
    forecast, raw = load(args.forecast)
    if forecast.get("schema") != "janus.tachyon.organic.forecast.r37.v1":
        raise ValueError("NOT_TACHYON_R37_FORECAST")
    if forecast.get("training_admission") is not False or forecast.get("authority_delta") != 0:
        raise ValueError("FORECAST_AUTHORITY")
    # Do not interpret this as proof of original artifact provenance.
    if not isinstance(forecast.get("observed_before_utc"), str):
        raise ValueError("MISSING_FORECAST_TIME")
    if utc(forecast["observed_before_utc"]) > dt.datetime.now(UTC):
        raise ValueError("FUTURE_FORECAST_TIMESTAMP")
    if args.event_id.strip() == "" or len(args.event_id) > 128:
        raise ValueError("BAD_EVENT_ID")
    if utc(args.event_time) <= dt.datetime.now(UTC):
        raise ValueError("EVENT_NOT_FUTURE")
    arm = ("SHOWN", "HIDDEN")[secrets.randbelow(2)]
    receipt = {"schema": SCHEMA, "event_id": args.event_id,
               "event_time_utc": utc(args.event_time).isoformat().replace("+00:00", "Z"),
               "assigned_utc": now(), "arm": arm,
               "forecast_file_sha256": digest(raw),
               "forecast_declared_sha256": forecast.get("sha256"),
               "forecast_producer_run": forecast.get("producer_run"),
               "forecast_observed_before_utc": forecast["observed_before_utc"],
               "randomization": "OS_CSPRNG_UNAUDITED_ASSIGNMENT",
               "disclosure": forecast if arm == "SHOWN" else None,
               "outcome": "PENDING",
               "training_admission": False, "promotion_authority": False}
    write_new(args.output, receipt)
    print(json.dumps({"status": "ASSIGNED", "arm": arm, "receipt": str(args.output)}))
def resolve(args):
    receipt, raw = load(args.assignment)
    outcome, _ = load(args.outcome)
    if receipt.get("schema") != SCHEMA or receipt.get("outcome") != "PENDING":
        raise ValueError("INVALID_ASSIGNMENT")
    if not all(outcome.get(k) for k in ("event_id", "event_time_utc", "observed_utc", "source_uri", "source_sha256")):
        raise ValueError("MISSING_OUTCOME_PROVENANCE")
    if outcome["event_id"] != receipt["event_id"]:
        raise ValueError("EVENT_ID_MISMATCH")
    if utc(outcome["event_time_utc"]) != utc(receipt["event_time_utc"]):
        raise ValueError("EVENT_TIME_MISMATCH")
    if utc(outcome["observed_utc"]) < utc(outcome["event_time_utc"]):
        raise ValueError("OUTCOME_PREMATURE")
    if utc(outcome["event_time_utc"]) <= utc(receipt["assigned_utc"]):
        raise ValueError("ASSIGNMENT_AFTER_EVENT")
    if not isinstance(outcome.get("value"), (bool, int, float, str)):
        raise ValueError("BAD_OUTCOME_VALUE")
    resolved = {"schema": "janus.future_observer.outcome.r1",
                "assignment_sha256": digest(raw), "event_id": receipt["event_id"],
                "arm": receipt["arm"], "outcome": outcome,
                "verification": "SOURCE_DECLARED_NOT_INDEPENDENTLY_VERIFIED",
                "resolved_utc": now(), "training_admission": False,
                "promotion_authority": False}
    write_new(args.output, resolved)
    print(json.dumps({"status": "RECORDED_UNVERIFIED", "receipt": str(args.output)}))
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assign")
    for name in ("forecast", "event-id", "event-time", "output"):
        a.add_argument("--" + name, required=True)
    b = sub.add_parser("resolve")
    for name in ("assignment", "outcome", "output"):
        b.add_argument("--" + name, required=True)
    args = p.parse_args()
    (assign if args.command == "assign" else resolve)(args)
if __name__ == "__main__":
    main()
