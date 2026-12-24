#!/usr/bin/env python3
"""Analytic matched-circle feasibility for a rectangular flat 3-torus.
No observational detection or full cosmological model comparison is claimed.
"""
import argparse
import hashlib
import json
import math
import pathlib
import subprocess
from datetime import datetime, timezone

PROTOCOL = pathlib.Path("research/cosmos/torus_t3_1346_preregistration.json")
AGENT = pathlib.Path("scout_swarm/state/agents/SCOUT_COSMOS_04.json")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chi-gpc", type=float, default=13.9,
                   help="Assumed comoving distance to last scattering, Gpc; sensitivity parameter")
    p.add_argument("--output", default="runtime/cosmos/torus_t3_geometry_receipt.json")
    args = p.parse_args()
    if not math.isfinite(args.chi_gpc) or args.chi_gpc <= 0:
        p.error("chi-gpc must be finite and positive")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    agent = json.loads(AGENT.read_text(encoding="utf-8"))
    assert protocol["issue"] == 1346
    assert agent["agent_id"] == "SCOUT_COSMOS_04"
    lengths = protocol["hypothesis"]["claimed_lengths_Gpc"]
    if len(lengths) != 3 or any(not isinstance(x, (int, float)) or x <= 0 for x in lengths):
        raise ValueError("invalid side lengths")
    # All nonzero lattice translations: minimal translation length is min(Lx,Ly,Lz).
    # Matched circles occur only if |translation| < 2*chi.
    shortest = min(lengths)
    diameter = 2 * args.chi_gpc
    circles = shortest < diameter
    results = []
    for axis, L in zip(("x","y","z"), lengths):
        alpha = math.degrees(math.acos(L / diameter)) if L < diameter else None
        results.append({"axis":axis, "length_Gpc":L,
                        "antipodal_circle_radius_deg":alpha,
                        "circle_exists_for_axis":L < diameter})
    receipt = {
        "schema": "janus.cosmos.torus_t3.geometry_receipt.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "agent_id": agent["agent_id"],
        "agent_state_sha256": hashlib.sha256(AGENT.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "assumptions": {
            "spatial_topology":"rectangular flat T3 with pure translations",
            "lengths_are_comoving_Gpc": True,
            "chi_last_scattering_Gpc":args.chi_gpc,
            "chi_value_is_assumed_not_measured_by_this_run":True,
            "excluded_extensions":"orbifold identifications Z2, twists, nonstandard expansion"
        },
        "shortest_nonzero_translation_Gpc":shortest,
        "last_scattering_diameter_Gpc":diameter,
        "circle_visibility_threshold_chi_Gpc":shortest/2,
        "axes":results,
        "matched_circles_predicted":circles,
        "geometry_gate":"VISIBLE_CIRCLES_POSSIBLE" if circles else "NO_MATCHED_CIRCLES_PREDICTED",
        "scientific_verdict":"INCONCLUSIVE_NO_OBSERVATIONAL_MODEL_COMPARISON",
        "observation_used":False,
        "claim_ceiling":"Geometric feasibility only; does not reject or confirm toroidal cosmology.",
        "historical_agent_state_modified":False
    }
    output=pathlib.Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(receipt,indent=2,ensure_ascii=False))
if __name__ == "__main__":
    main()
