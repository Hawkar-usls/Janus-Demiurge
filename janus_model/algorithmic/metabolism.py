"""R1.9 bounded cross-organ DNA and composition. No dynamic code execution."""
import hashlib,json
from pathlib import Path
from janus_model.algorithmic.runtime import run as old_run,load as old_load,digest
from janus_model.algorithmic.topa_router import TOPAEpistemicRouter
ROOT=Path(__file__).resolve().parents[2]
def load():
    d=json.loads((ROOT/"protocol/ALGORITHMIC_DNA_R19.json").read_text())
    if d["schema"]!="janus.algorithmic.dna.v1" or d["home"] is not False or d["paid_budget"]!=0:raise ValueError("scope")
    g=old_load()
    if digest(g)!=d["parent_genome_sha256"]:raise ValueError("parent")
    s=d["candidate"];raw=(ROOT/s["local"]).read_bytes()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=s["blob"]:raise ValueError("source")
    return d,g
def run(req,loaded=None):
    d,g=load() if loaded is None else loaded
    if not isinstance(req,dict) or len(json.dumps(req,allow_nan=False).encode())>32000:raise ValueError("bound")
    kind=req.get("kind")
    if kind not in ("claim","gated_evidence"):return old_run(req,g)
    if set(req)!=({"kind","claim"} if kind=="claim" else {"kind","claim","reports"}) or not isinstance(req["claim"],dict):raise ValueError("shape")
    a=TOPAEpistemicRouter().assess(req["claim"]);result={"assessment":a}
    method="TOPA_ENVELOPE"
    if kind=="gated_evidence":
        method="TOPA_THEN_RASHOMON"
        # A schema pass is not authentication; the evidence claims remain caller assertions.
        result["evidence"]=old_run({"kind":"evidence","reports":req["reports"]},g)["result"] if a["admissible"] else {"status":"HOLD","value":None}
    r={"schema":"janus.algorithmic.r19.execution.v1","dna_sha256":digest(d),"request_sha256":digest(req),"method":method,"result":result,"authority":"BOUNDED_RESEARCH_EXECUTION","home":False,"world_truth":False}
    r["receipt_sha256"]=digest(r);return r
