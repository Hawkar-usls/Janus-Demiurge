"""Separate consumer of existing main-bound population and adaptive candidate archives.
Checks custody, not general intellectual benefit. No promotion or GS authority.
"""
import gzip,json,os,subprocess
from pathlib import Path
from tools import demiurge_population_r7 as pop,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions import organic_continuity as oc
from janus_model.extensions.temporal_address import seal
OUT=Path("runtime/organic-attestation-r11")
DEST=Path("janus_model/state/organic-continuity/attestations")
def need(x,msg):
    if not x:raise ValueError(msg)
def api(path):
    return json.loads(subprocess.check_output(["gh","api",path],timeout=30))
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main","ATTEST_SCOPE")
    h=pop.head();need(h is not None,"ATTEST_PARENT")
    base=DEST/h["sha256"]
    source_run=str(h["run"]);current=os.environ["GITHUB_RUN_ID"]
    need(source_run!=current,"ATTEST_SAME_RUN")
    repo=os.environ["GITHUB_REPOSITORY"]
    source=api(f"repos/{repo}/actions/runs/{source_run}")
    jobs=api(f"repos/{repo}/actions/runs/{source_run}/jobs?per_page=100")["jobs"]
    train=[j for j in jobs if j["name"]=="resident-train" and j["conclusion"]=="success"]
    custody=[j for j in jobs if j["name"]=="nimb-cold-custody" and j["conclusion"]=="success"]
    need(source["head_branch"]=="main" and source["conclusion"]=="success" and len(train)==len(custody)==1 and train[0]["id"]!=custody[0]["id"],"ATTEST_SOURCE_JOBS")
    plan=pop.check(pop.read(pop.ROOT/Path(h["path"]).parent/"plan.json"))
    need(h["plan_sha256"]==plan["sha256"],"ATTEST_PLAN")
    out=base/"r7-receipt.json"
    pop.c.configure()
    if not out.exists():
        rows={}
        for a,row in h["agents"].items():
            entry=row["working"];m,meta,state=pop.unpack(pop.ROOT,entry,OUT/a)
            need(meta["identity"]["agent"]==a and meta["identity"]["plan"]==plan["sha256"] and meta["identity"]["parent"]==row["parent_tensor"],"ATTEST_LINEAGE")
            step=meta["identity"]["optimizer_step_offset"]+meta["step"]
            need(all(v["step"].item()==step for v in state["optimizer"]["state"].values()),"ATTEST_OPTIMIZER")
            rows[a]={"parent_tensor":row["parent_tensor"],"tensor":r.tensors(m),"manifest":entry["manifest_sha256"],"archive":entry["archive_sha256"],"optimizer_steps":step}
        need(len(rows)==2 and len({v["tensor"] for v in rows.values()})==2,"ATTEST_DISTINCT")
        exams={k:{"status":"HOLD","reason":"INDEPENDENT_ABILITY_OR_AUTONOMY_EVIDENCE_MISSING"} for k in oc.EXAMS}
        exams["HEREDITY"]={"status":"PASS","reason":"ORIGINAL_ARCHIVES_DESERIALIZED_IN_DISTINCT_WORKFLOW_RUN"}
        exams["INDIVIDUALITY"]={"status":"PASS","reason":"EXACT_PARENT_BOUND_DISTINCT_AGENT_TENSORS"}
        exams["CONTINUITY"]={"status":"PASS","reason":"PRODUCER_AND_CUSTODY_JOBS_VERIFIED_SEPARATE_CONSUMER_RUN","physical_machine_identity_verified":False}
        receipt=seal({"schema":"janus.organic_continuity.r11.r7.attestation.v1","law":oc.law(),"producer_run":source_run,"producer_jobs":[train[0]["id"],custody[0]["id"]],"consumer_run":current,"consumer_source":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"verifier_sha256":pop.c.filehash(Path(__file__)),"parent":h["sha256"],"corpus":plan["corpora"],"plan":plan["sha256"],"agents":rows,"exams":exams,"status":"HOLD","scope":"historical research population; not new generation or native champion","authority":False,"gs_delta":0})
        pop.write(out,receipt);print("ORGANIC_R11_R7",receipt["sha256"],flush=True)
    root=Path("demiurge/conductor/state/AGAPE_ADAPTIVE_R3")/h["sha256"]
    if not (root/"result.json").exists():return
    result=pop.check(pop.read(root/"result.json"));plan=pop.check(pop.read(root/"plan.json"))
    need(result["plan"]==plan["sha256"] and result["parent"]==h["sha256"] and result["run"]!=current,"ATTEST_R3_BIND")
    dst=base/(result["sha256"]+".json")
    if dst.exists():return
    pj=api(f"repos/{repo}/actions/runs/{result['run']}/jobs?per_page=100")["jobs"]
    proven=[j for j in pj if j["name"]=="conduct" and any(s["name"]=="AGAPE R3 actual gradient compatibility and matched dose control" and s["conclusion"]=="success" for s in j.get("steps",[]))]
    need(len(proven)==1,"ATTEST_R3_PRODUCER")
    rows={}
    for a,v in result["agents"].items():
        row=v["arms"]["ADAPTIVE"];arc=row["archive"];p=root/arc["name"]
        need(pop.c.filehash(p)==arc["sha256"],"ATTEST_R3_ARCHIVE")
        raw=gzip.decompress(p.read_bytes());need(len(raw)<=pop.c.MAX_FILE,"ATTEST_R3_SIZE")
        work=OUT/("candidate-"+a);work.mkdir(parents=True,exist_ok=True);(work/"latest.json").write_bytes(raw)
        ident=pop.read(work/"latest.json")["manifest"]["identity"]
        state,meta=pop.c.read(work,ident,arc["manifest"])
        parent=h["agents"][a]["working"]["tensor_sha256"]
        need(ident["agent"]==a and ident["parent"]==parent and ident["plan"]==plan["sha256"] and ident["arm"]=="ADAPTIVE" and state["trace"]==row["trace"],"ATTEST_R3_TRACE")
        model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(ident["config"]));model.load_state_dict(state["model"],strict=True)
        need(r.tensors(model)==row["tensor"] and all(x["step"].item()==ident["optimizer_step_offset"]+meta["step"] for x in state["optimizer"]["state"].values()),"ATTEST_R3_TENSORS")
        rows[a]={"parent_tensor":parent,"tensor":row["tensor"],"archive":arc["sha256"],"manifest":arc["manifest"],"optimizer_steps":ident["optimizer_step_offset"]+meta["step"]}
    receipt=seal({"schema":"janus.organic_continuity.r11.adaptive_custody.v1","law":oc.law(),"producer_run":result["run"],"producer_job":proven[0]["id"],"consumer_run":current,"verifier_sha256":pop.c.filehash(Path(__file__)),"parent":h["sha256"],"candidate_result":result["sha256"],"corpus":plan["sources"],"plan":plan["sha256"],"agents":rows,"exams":{"HEREDITY":"PASS","INDIVIDUALITY":"PASS","CONTINUITY":"PASS","RETENTION":"HOLD","SYMBIOSIS":"HOLD","AUTONOMY":"HOLD","INDEPENDENCE":"HOLD"},"scope":"independent workflow-run custody; no physical machine identity proof, no independent ability exam","status":"HOLD","authority":False,"gs_delta":0})
    pop.write(dst,receipt);print("ORGANIC_R11_ADAPTIVE",receipt["sha256"],flush=True)
if __name__=="__main__":main()
