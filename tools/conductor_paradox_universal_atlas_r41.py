"""PARADOX R4.1: bounded read-only inherited atlas and historical witness exam."""
import hashlib
import json
import os
from pathlib import Path
from restored.paradox.mod_paradox import JanusParadox, ATLAS_R41_BLOB, FUNDAMENTUM_WITNESS_BLOB

def need(value, reason):
    if not value:
        raise ValueError(reason)

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()

def sha(value):
    return hashlib.sha256(value).hexdigest()

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and
         os.environ.get("GITHUB_REF")=="refs/heads/main", "PARADOX_R41_SCOPE")
    p = JanusParadox(None)
    a = p.universal_atlas()
    m = a["metrics"]
    ids = [e["id"] for e in a["entries"]]
    lookup = sum(len(p.universal_lookup(i))==1 and p.universal_lookup(i)[0]["id"]==i for i in ids)
    need(lookup==len(ids)==90, "PARADOX_R41_LOOKUP")
    need(len(p.research_topics())==70, "PARADOX_R41_PARENT")
    fermi = p.competing_hypotheses("fermi")
    need(len(fermi["candidates"])==4 and fermi["decision"]=="HOLD", "PARADOX_R41_HYPOTHESES")
    need(all(x["status"]=="UNVERIFIED_HISTORICAL_CANDIDATE" and x["provenance"] for x in fermi["candidates"]), "PARADOX_R41_CLAIM_BOUNDARY")
    need(len(p.related_topics("atlas:JACP"))>=2, "PARADOX_R41_GRAPH")
    witness = p.finite_resource_exam()
    need(witness["local_bijection_verified"] and all(v["decision"]=="COUNTEREXAMPLE_IN_RECORDED_WITNESS" for v in witness["alternatives"]), "PARADOX_R41_WITNESS")
    key = sha(canonical({"atlas":ATLAS_R41_BLOB,"witness":FUNDAMENTUM_WITNESS_BLOB,
                         "module":sha(Path("restored/paradox/mod_paradox.py").read_bytes()),
                         "exam":sha(Path(__file__).read_bytes())}))
    out = Path("demiurge/conductor/state/PARADOX_R41") / key / "result.json"
    if out.exists():
        previous = json.loads(out.read_bytes())
        digest = previous.pop("receipt_sha256")
        need(sha(canonical(previous))==digest and previous["key"]==key and previous["production_admission"] is False, "PARADOX_R41_RECEIPT_DRIFT")
        print("PARADOX_R41_REUSE", digest)
        return
    receipt = {"schema":"janus.paradox.r41.native_exam.v1","run":os.environ["GITHUB_RUN_ID"],
        "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"revision":os.environ.get("CYCLE_SOURCE_SHA",""),
        "key":key,"atlas_blob":ATLAS_R41_BLOB,"metrics":m,"lookup_pass":lookup,
        "fermi_hypotheses":fermi,"recorded_witness_analysis":witness,
        "scope":"real archived data and exact local enumeration; no independent replay of full PHP instance",
        "production_admission":False,"training_admission":False,"gradient_updates":0,"gs_delta":0}
    receipt["receipt_sha256"]=sha(canonical(receipt))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(receipt,f,ensure_ascii=False,sort_keys=True,indent=2)
        f.write("\n")
    print("PARADOX_R41",receipt["receipt_sha256"])

if __name__=="__main__":
    main()
