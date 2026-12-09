"""R1.7 admission: independently verify scheduled reflex before any learning.
Missing receipt is UNKNOWN; no agent birth or training in this gate."""
import json,pathlib,sys,hashlib
CID="28ea04dd7e64400a298d7925421198edab2bb9cc61bd7aaed5f9715d2d872e21"
DEST="Hawkar-usls/janus-distributed-ai-swarm"
def require(b,msg):
    if not b: raise ValueError(msg)
def gate(receipt,metadata):
    if receipt is None or metadata is None:
        return {"status":"HOLD_SCHEDULE_RECEIPT_UNAVAILABLE","learning_authorized":False}
    require(receipt["schema"]=="janus.organ.reflex.receipt.r16","schema")
    require(receipt["command_id"]==CID and receipt["source_run"]==48272714336,"command")
    require(receipt["target_repo"]==DEST and receipt["trigger"]=="schedule" and receipt["autonomous_schedule"] is True,"trigger")
    require(receipt["status"]=="PASS_REFERENCE_REFLEX" and receipt["production_admission"]=="HOLD","scope")
    require(receipt["learning_updates"]==0 and receipt["agent_wake"] is False and receipt["p_vs_np"]=="OPEN","ceiling")
    require(metadata["id"]==int(receipt["target_run"]) and metadata["head_sha"]==receipt["target_commit"],"run binding")
    require(metadata["head_repository"]["full_name"]==DEST and metadata["path"]==".github/workflows/demiurge-reflex-r16.yml","origin")
    require(metadata["event"]=="schedule" and metadata["status"]=="completed" and metadata["conclusion"]=="success","run not confirmed")
    return {"status":"PASS_SCHEDULE_GATE","learning_authorized":False,"next":"separate admitted bounded training pilot"}
def main():
    p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
    r=json.loads((p/"receipt.json").read_bytes()) if (p/"receipt.json").exists() else None
    m=json.loads((p/"run.json").read_bytes()) if (p/"run.json").exists() else None
    d=gate(r,m)
    d.update({"agent_wake":False,"training_updates":0,"production_admission":"HOLD","p_vs_np":"OPEN","gs_delta":0})
    out.write_text(json.dumps(d,indent=2)+"\n")
    print("METABOLISM_R17_GATE",json.dumps(d))
if __name__=="__main__":main()
