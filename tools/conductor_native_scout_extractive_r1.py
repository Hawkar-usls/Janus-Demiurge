"""Read-only native Scout extractive research proposals; not full semantic synthesis."""
import hashlib,json,math,os,re,time
from pathlib import Path
import torch
from janus_model.train_registry import load_checkpoint
from janus_model.decision import continuation_avg_nll
from janus_model.extensions.temporal_address import seal
from janus_model.extensions.native_continuity import configure,filehash
ROOT=Path("scout_swarm/outbox/runs/49117481865")
OUT=Path("demiurge/conductor/state/NATIVE_SCOUT_EXTRACTIVE_R1/49117481865.json")
PARENT=Path("janus_model/checkpoints/promoted.pt")
def need(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    if OUT.exists():return
    files=sorted(ROOT.glob("SCOUT_*.json"));need(len(files)==17,"SCOUT_SOURCE_COUNT")
    configure();checkpoint=filehash(PARENT);model,_=load_checkpoint(PARENT,expected_sha256=checkpoint);model.eval()
    results=[];start=time.monotonic()
    with torch.no_grad():
        for f in files:
            d=json.loads(f.read_bytes());s=d["repository_snapshot"]
            need(d["agent_id"]==f.stem and d["model_preflight"]["status"]=="SKIPPED_POLICY" and
                 re.fullmatch("[0-9a-f]{40}",s["target_commit"]) and d["evidence_gate"]["repository_observation_bound_to_commit"] is True,"SNAPSHOT_BIND")
            candidates=[]
            prompt="Scout role: "+d["role"]+"\nFocus: "+str(d["focus"])[:120]+"\nResearch source: "
            for v in s["selected_sources"][:3]:
                excerpt=v["excerpt"][:80]
                if not excerpt.strip():continue
                nll=continuation_avg_nll(model,prompt,excerpt)
                need(math.isfinite(nll),"NATIVE_NONFINITE")
                candidates.append({"path":v["path"],"excerpt_sha256":hashlib.sha256(excerpt.encode()).hexdigest(),"excerpt_chars":len(excerpt),"nll":nll})
            need(candidates,"NO_CANDIDATES")
            results.append({"agent":d["agent_id"],"target_commit":s["target_commit"],"report_sha256":filehash(f),
                "proposals":candidates,"selected":min(candidates,key=lambda v:(v["nll"],v["path"])),
                "deterministic_baseline":candidates[0]["path"],"semantic_relevance_verified":False})
    need(filehash(PARENT)==checkpoint,"PARENT_MUTATION")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("x",encoding="utf8") as f:json.dump(seal({"schema":"janus.native.scout.extractive.r1","source_run":"49117481865",
        "run":os.environ["GITHUB_RUN_ID"],"checkpoint":checkpoint,"rows":results,"native_inference_count":len(results),
        "wall_seconds":time.monotonic()-start,"external_calls":0,"full_synthesis_verified":False,
        "status":"NATIVE_EXTRACTIVE_RESEARCH_PROPOSALS__UTILITY_HOLD","authority":False,"gs_delta":0}),f,sort_keys=True,allow_nan=False)
    print("NATIVE_SCOUT_EXTRACTIVE_R1",len(results),flush=True)
if __name__=="__main__":main()
