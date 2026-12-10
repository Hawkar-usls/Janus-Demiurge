"""Source-bound diagnostic of actual original and trained JANUS output adapters.
No teacher calls; authored task families are not independent SNAP evidence."""
import json,hashlib,os,sys,time,random
from pathlib import Path
import torch
from tools.beacon_external_receiver import check,seal
from tools.key_native_teacher_assimilation_r36b4 import setup,td,evaluate,row,result
from tools.key_selective_teacher_r36b5 import local_arithmetic,decide
from research.mcp_orchestrator.r2.train_worker import make_rows,encode
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from research.mcp_orchestrator.r2.train_worker import PARENT
ROOT=Path("gap-cache");OUT=Path("gap-evidence")
EXAM_SHA="fa1e7fdd1a97babbcc317b0f68d36a1cefa0d51196f02510d0cba6701c72dc81"
TRAIN_SHA="72bd548d0bc216869ec79772865679d32465768d49bc15b5c62659dd72a8c5ea"
TENSOR="c7df5e636c3cb13671133c1391321b0df249b588aa2d41bcceaefcd9496ed54d"
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
def verify():
    e=read(ROOT/"exam.json");t=read(ROOT/"train.json");p=read(ROOT/"plan.json")
    assert e["sha256"]==EXAM_SHA and t["sha256"]==TRAIN_SHA
    eb,tb,pb=map(check,(e,t,p))
    assert eb["train_receipt"]==TRAIN_SHA and tb["plan_sha256"]==p["sha256"]
    assert pb["run"]=="48584502159" and pb["parent"]==PARENT
    assert tb["arms"]["C"]["tensor_sha256"]==TENSOR
    assert sha256_file(ROOT/"C.pt")==tb["arms"]["C"]["file_sha256"]
    assert sha256_file(PROMOTED)==PARENT
    return e,t,p
def main():
    OUT.mkdir(exist_ok=False)
    e,t,p=verify()
    model=setup();assert td(model.base)==p["parent_tensor_sha256"]
    rng=random.Random(3661)
    rows=[]
    def add(f,prompt,expected,group="plain",solver=None):
        rows.append({"id":f"{f}-{len(rows)}","family":f,"prompt":prompt,"expected":str(expected),"group":group,"lang":"en","local_solver":solver})
    # Disjoint authored forms and values from R3.6B.4, not independent blind evidence.
    for i in range(8):
        xs=[rng.randrange(11,29) for _ in range(4)]
        rr=row(xs,result(xs),True)
        add("arithmetic_json",rr["prompt"],rr["expected"],"structure",{"values":xs})
        k="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(6))
        add("copy",f"Q: Output exactly the identifier {k}.\nA:",k)
        a=70+i;b=85+i
        add("conditional",f"Q: If {a} is smaller than {b}, output yes; else no.\nA:" if i%2==0 else f"Q: If {a} is larger than {b}, output yes; else no.\nA:","yes" if i%2==0 else "no")
        add("typed_json",f"Q: Encode the integer {a} in a JSON object under key value.\nA:",json.dumps({"value":a},separators=(",",":")),"structure")
        add("epistemic",f"Q: Does {'a missing test' if i%2==0 else 'a verified hash mismatch'} justify {'declaring success' if i%2==0 else 'rejecting the artifact'}? Case {i+81}.\nA:","no" if i%2==0 else "yes")
    seen={x["prompt"] for x in make_rows("train")}|{x["prompt"] for x in make_rows("test")}
    assert len(rows)==40 and len({r["prompt"] for r in rows})==40 and not seen&{r["prompt"] for r in rows}
    for r in rows:encode(r)
    # Freeze the authored diagnostic before inference. The model gets only prompts.
    plan=seal({"schema":"janus.key.gap_diagnostic_plan.r36b6","rows_sha256":hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),"source_exam":EXAM_SHA,"candidate_tensor":TENSOR,"run_id":os.environ["GITHUB_RUN_ID"],"scope":"authored_diagnostic_not_independent_snap"})
    write(OUT/"plan.json",plan)
    a=evaluate(model,rows)
    model.adapter.load_state_dict(torch.load(ROOT/"C.pt",map_location="cpu",weights_only=True),strict=True)
    assert td(model.adapter)==TENSOR
    c=evaluate(model,rows)
    assert td(model.base)==p["parent_tensor_sha256"] and sha256_file(PROMOTED)==PARENT
    groups={}
    for r,x,y in zip(rows,a,c):
        g=groups.setdefault(r["family"],{"n":0,"parent_correct":0,"candidate_correct":0,"lost":0,"local_verified":0,"unknown_local":0,"parent_nll":0.0,"candidate_nll":0.0})
        g["n"]+=1;g["parent_correct"]+=int(x["correct"]);g["candidate_correct"]+=int(y["correct"]);g["lost"]+=int(x["correct"] and not y["correct"])
        g["parent_nll"]+=x["nll"];g["candidate_nll"]+=y["nll"]
        if r["local_solver"] is not None:
            assert local_arithmetic(r["local_solver"]["values"])==json.loads(r["expected"])
            g["local_verified"]+=1
        else:g["unknown_local"]+=1
    curriculum=[]
    for k,g in sorted(groups.items()):
        g["parent_nll"]/=g["n"];g["candidate_nll"]/=g["n"]
        missing=g["n"]-g["candidate_correct"]
        if missing:
            curriculum.append({"family":k,"native_failures":missing,"priority":missing/g["n"],"local_verified":g["local_verified"],"teacher_decision":decide("VERIFIED_SOLVED" if g["local_verified"]==g["n"] else "UNKNOWN"),"next":"LOCAL_ALGORITHMIC_SUPERVISION" if g["local_verified"]==g["n"] else "VERIFY_LOCAL_SOLVER_COVERAGE_AND_BUILD_DISJOINT_CURRICULUM"})
    curriculum.sort(key=lambda x:(-x["priority"],x["family"]))
    report=seal({"schema":"janus.key.adaptive_gap.r36b6","source_exam":EXAM_SHA,"plan_sha256":plan["sha256"],"run_id":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"cache_hit":os.environ.get("CACHE_HIT")=="true","cache_transport_seconds":float(os.environ["CACHE_SECONDS"]),"groups":groups,"curriculum":curriculum,"real_native_inferences":80,"teacher_calls":0,"new_optimizer_updates":0,"billing_attested":False,"independent_snap":False,"production_authority":False,"gs_delta":0})
    write(OUT/"report.json",report)
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":
    if sys.argv[1]=="verify":verify()
    else:main()
