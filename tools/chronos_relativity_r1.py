"""CHRONOS R1. Read-only observations. No training, routing or clock authority."""
import json
import math
from pathlib import Path
from statistics import mean, median

from janus_model.extensions.temporal_address import seal, verified
from tools.be_my_baby import update_lane
from tools.essence_v23_continuous_pulse import BASE, LANES, TARGET, iso
from tools.meta_registry_experience_intake_r1 import get, read_blob

REF = "07049ebb1c5544ccf31dceaf14a88f43b7e0b6f3"
PATH = "data/JANUS-CHRONOS-RELATIVITY-R1-2026-12-26.json"
C2 = 299792458 ** 2


def check(condition):
    if not condition:
        raise ValueError("CHRONOS_EVIDENCE_MISMATCH")


def grain(xyz_m, center_m, delta_phi, delta_speed_squared, *, frame, source, epoch):
    """Same frame and epoch as reference. Supply field differences, never infer from radius alone."""
    check(frame and source and epoch and len(xyz_m) == len(center_m) == 3)
    check(all(math.isfinite(x) for x in (*xyz_m, *center_m, delta_phi, delta_speed_squared)))
    radius = math.dist(xyz_m, center_m)
    fraction = (delta_phi - delta_speed_squared / 2) / C2
    check(math.isfinite(radius) and abs(fraction) < 1e-4)
    return dict(frame=frame, source=source, epoch=epoch, xyz_m=xyz_m, center_m=center_m,
                radius_m=radius, relative_rate=fraction, offset_seconds_per_day=86400*fraction)


def space(p):
    # Measured height difference only. Do not manufacture missing geocentric XYZ.
    t, lab = p["skytree"], p["lab"]
    rate = t["height_m"] * t["g_m_s2"] / C2
    check(abs(rate - t["reported_fraction"]) <= t["sigma"])
    z = (lab["frequency_gradient_per_mm"] - lab["theory_per_mm"]) / lab["uncertainty"]
    earth = p["earth_center"]
    center = -86400e6 * earth["age_lag_years"] / earth["age_years_approx"]
    moon = p["moon_surface"]["offset_us_day"]
    return dict(local_vertical=dict(frame=t["frame"], height_m=t["height_m"],
                source=t["source"], fraction=rate, seconds_per_day=rate*86400),
                lab_residual_sigma=z, model_us_day=dict(center=center, surface=0, moon=moon,
                span=moon-center), geocentric_track="HOLD_NO_COLOCATED_XYZ_EPOCH_VELOCITY")


def audit(lane):
    url = BASE + TARGET + "/actions/workflows/" + lane.workflow + "/runs?branch=main&per_page=50"
    runs = get(url)["workflow_runs"]
    samples, pairs = [], []
    check(len({r["id"] for r in runs}) == len(runs))
    for r in runs:
        check(r["head_branch"] == "main" and r["repository"]["full_name"] == TARGET)
        if r["status"] != "completed" or r["conclusion"] != "success" or r["run_attempt"] != 1:
            continue
        seconds = (iso(r["updated_at"]) - iso(r["created_at"])).total_seconds()
        if seconds > 0:
            samples.append(dict(id=r["id"], created=r["created_at"], end=r["updated_at"],
                                outcome="success", seconds=seconds, sha=r["head_sha"]))
    for target in samples:
        prior = sorted((s for s in samples if iso(s["end"]) < iso(target["created"])
                        and s["id"] < target["id"]), key=lambda s: s["id"])[-16:]
        if len(prior) < 3:
            continue
        pred = update_lane({}, prior, None)["forecast"]
        values = [s["seconds"] for s in prior]
        check(pred["LAST"] == values[-1] and pred["MEDIAN"] == median(values))
        pairs.append(dict(target=target["id"], prior=[s["id"] for s in prior],
                          errors={k: abs(v-target["seconds"]) for k, v in pred.items()}))
    mae = {k: mean(p["errors"][k] for p in pairs) for k in ("LAST", "MEDIAN")} if pairs else None
    return dict(lane=lane.name, url=url, observed=len(runs), excluded=len(runs)-len(samples),
                samples=samples, pairs=pairs, mae_seconds=mae)


def main():
    doc, digest = read_blob(PATH, REF)
    check(doc["id"] == "JANUS_CHRONOS_RELATIVITY_R1" and doc["protocol"]["authority"] is False)
    parent, parent_digest = read_blob(doc["yolo"]["parent"], doc["yolo"]["registry"])
    for key in ("clock_blind", "r3"):
        check(doc["historical"][key] == parent["evidence"][key])
    r3 = parent["evidence"]["r3"]
    gain = r3["arms"]["L"]["mean_utility_per_second"]/r3["arms"]["A"]["mean_utility_per_second"] - 1
    check(math.isclose(gain, r3["relative_utility_gain"], abs_tol=1e-8))
    physical = space(doc["physical"])
    print("SPACE", physical, "historical pilot only", gain, flush=True)
    lanes = [audit(lane) for lane in LANES]
    for row in lanes:
        print(row["lane"], row["observed"], len(row["pairs"]), row["mae_seconds"])
    receipt = seal(dict(schema="janus.chronos.relativity.r1.audit", registry_commit=REF,
                   registry_sha256=digest, parent_sha256=parent_digest, space=physical,
                   historical_pilot_gain=gain, lanes=lanes, authority=False, speedup_proven=False,
                   status="HOLD_PROSPECTIVE" if any(x["pairs"] for x in lanes) else "HOLD_NO_PAIRS",
                   metric="retrospective successful first attempts only, creation to update, not CPU time"))
    path = Path("chronos-relativity-r1.json")
    path.write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
    check(verified(json.loads(path.read_text(encoding="utf-8"))))
    print(receipt["status"], "canonical payload sha256", receipt["sha256"])


if __name__ == "__main__":
    main()
