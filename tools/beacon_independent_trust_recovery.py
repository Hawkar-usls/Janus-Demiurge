"""R2.8F: known shared-source risk, read-only shadow diagnostics.
No independent-root attestation is available for the current BEACON paths.
A different collector, receipt hash or API endpoint is not a new root.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from tools.beacon_atomic_cas import DIR,bundle,verify,git
from tools.beacon_external_receiver import LINES,epoch,seal
from tools.beacon_sensory_metacognition import diagnose,CORROBORATED

# Current source topology, established by inspection of Witness instructions
# and Meta Registry's modules/witness_importer/bridge.py.
# This is a conservative architecture declaration, not remote attestation.
KNOWN_ROOTS={
    "EXTERNAL_WITNESS":frozenset(("GITHUB_ACTIONS_CONTROL_PLANE",)),
    "TRUSTED_META_REGISTRY_IMPORTER":frozenset(("GITHUB_ACTIONS_CONTROL_PLANE",)),
}
def source_relation(routes):
    roots=[KNOWN_ROOTS.get(k) for k in set(routes)]
    if len(roots)<2 or any(v is None for v in roots):
        return "INDEPENDENCE_UNKNOWN"
    if any(a & b for i,a in enumerate(roots) for b in roots[i+1:]):
        return "SHARED_PRIMARY_SOURCE"
    # Disjoint declared domains alone cannot establish actual independence.
    return "INDEPENDENCE_UNKNOWN"

def analyze_records(records):
    events=defaultdict(list)
    for uid,r in records.items():
        for line in LINES:
            q=r["crosscheck"][line]
            if q["status"] in CORROBORATED:
                events[(line,q["run_id"])].append((uid,epoch(q["completed_at"]),q["importer_receipt_sha256"]))
    conflicts=[]
    for (line,run),items in sorted(events.items()):
        times=sorted({v[1] for v in items})
        if len(times)>1:
            conflicts.append({"line":line,"run_id":run,"completion_epochs":times,
                              "uuids":sorted({v[0] for v in items})})
    route_status=source_relation(KNOWN_ROOTS)
    return {"corroboration_records":sum(map(len,events.values())),
            "distinct_line_runs":len(events),
            "distinct_importer_receipts":len({v[2] for vs in events.values() for v in vs}),
            "known_primary_domains":sorted(set().union(*KNOWN_ROOTS.values())),
            "source_relation":route_status,"conflicts":conflicts,
            "independent_recovery_admitted":False,
            "decision":"CONFLICT_HOLD" if conflicts else "INDEPENDENCE_HOLD",
            "required_external_evidence":"SEPARATELY_ATTESTED_PRIMARY_SOURCE_AND_CONFLICT_RESOLUTION",
            "root_independence_attested":None}

def evaluate(files,head):
    d=diagnose(files,head);s,_=verify(files)
    return seal({"schema":"janus.beacon.independent.trust.recovery.v1",
                 "state_commit":head,"receiver_root":s["sha256"],
                 "diagnostic_sha256":d["sha256"],"provenance":analyze_records(s["records"]),
                 "scope":"KNOWN_SOURCE_TOPOLOGY_NOT_ATTESTATION",
                 "authority":False,"learning_authorized":False,"production":False})

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);a=p.parse_args()
    print("BEACON_INDEPENDENT_TRUST_RECOVERY",json.dumps(evaluate(bundle(a.repo/DIR),git(a.repo,"rev-parse","HEAD")),sort_keys=True),flush=True)
if __name__=="__main__":main()
