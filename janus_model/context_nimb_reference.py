"""Archive research evidence references using existing NIMB temporal ledger.
No invented causal links, checkpoint promotion, or claims of payload retention.
"""
import argparse
import json
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.organism_virtual_context_review import fetch_pinned,validate_evidence

PIN="f70b468f9e5affda4862c910c0231409ab643575"
PATH="data/JANUS_ORGANISM_VIRTUAL_CONTEXT_EVIDENCE_20261207.json"
OUTCOMES={"atlas":"OBSERVED","real_knowledge":"OBSERVED","dynamic_receptors":"FAILURE","continuity":"OBSERVED"}

def build(record):
    summary,refs=validate_evidence(record)
    checkpoint=json.loads(record["evidence"][0]["raw_json"])
    ck=checkpoint.get("checkpoint",checkpoint.get("checkpoint_sha256"))
    t.sha(ck)
    ledger=t.Ledger()
    # A shared reference anchor, not an observed earlier training run.
    root=ledger.append("GENESIS","context/reference-anchor",{"parents":[],"checkpoint_sha256":ck,
        "evidence_sha256":t.digest({"kind":"REFERENCE_ANCHOR","checkpoint":ck,"registry_commit":PIN}),"outcome":"OBSERVED"})
    for x in sorted(refs,key=lambda x:x["name"]):
        ledger.append("FORK","context/evidence/"+x["name"],{"parents":[root["id"]],"checkpoint_sha256":ck,
             "evidence_sha256":x["receipt_sha256"],"outcome":OUTCOMES[x["name"]]})
    return ledger,t.seal({"schema":"janus.context.nimb.evidence.references.v1","journal_tip":ledger.tip,
        "reference_anchor":root["id"],"registry_commit":PIN,"registry_path":PATH,"summary":summary,"references":refs,
        "negative_branch_preserved":True,"checkpoint_payload_archived":False,"working_state_payload_archived":False,
        "full_receipt_count":summary["full_receipts_hash_verified"],"projection_count":summary["log_projections_not_full_receipts"],
        "logical_forks_are_evidence_grouping_not_causal_history":True,"production_admitted":False,"gs_delta":0})

def archive(record,out):
    ledger,receipt=build(record)
    out.mkdir(parents=True,exist_ok=False)
    for name,data in (("journal.json",ledger.document()),("receipt.json",receipt)):
        with (out/name).open("xb") as f:f.write(t.canonical(data)+b"\n")
    return receipt

def verify(record,out):
    expected,receipt=build(record)
    actual=json.loads((out/"receipt.json").read_bytes())
    if not t.verified(actual) or actual!=receipt:raise ValueError("RECEIPT_BINDING")
    loaded=t.load(out/"journal.json",receipt["journal_tip"])
    if loaded.document()!=expected.document():raise ValueError("JOURNAL_BINDING")
    if len(loaded.states)!=5 or len({v["branch"] for v in loaded.states.values()})!=5:raise ValueError("BRANCHES")
    negative=loaded.keys["context/evidence/dynamic_receptors"]
    if negative["value"]["outcome"]!="FAILURE":raise ValueError("NEGATIVE_LOST")
    return actual

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["archive","verify"]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();record=fetch_pinned(PIN,PATH)
    r=archive(record,a.out) if a.mode=="archive" else verify(record,a.out)
    print("NIMB_CONTEXT_REFERENCE_RECEIPT="+t.canonical(r).decode())
if __name__=="__main__":main()
