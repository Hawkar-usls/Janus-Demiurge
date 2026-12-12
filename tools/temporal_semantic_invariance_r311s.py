"""R3.11S: matched objective intervention on actual NIMB parent.
Historical development exam, no production authority or synthetic measurements.
"""
import json,os,sys,time,math
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions import nimb_transduction_custody as custody
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer,JanusTinyTransformer
from tools import temporal_transduction_r311p as pilot
from tools import temporal_potentiality_r311 as diagnostic
ROOT=Path("runtime/semantic-invariance-r311s")
NEW_IDS=("48957150679","48957168310","48957189003")
ARMS=("CE","SEMANTIC","SEMANTIC_BIAS")
LAMBDA=.01
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(name,obj):ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def freeze(root):
    p,o=custody.validate(root/custody.DEST)
    s=read(pilot.STATE);need(s["seal"]==t.digest({k:v for k,v in s.items() if k!="seal"}),"STATE")
    events={e["run"]:e for e in s["history"]}
    fresh,refs=pilot.tasks(NEW_IDS,events)
    need(max(map(int,[r["run"] for r in p["test_refs"]]))<min(map(int,NEW_IDS)),"CHRONOLOGY")
    need(not {q["id"] for q in p["train"]+p["test"]}&{q["id"] for q in fresh},"OVERLAP")
    need(not {x for q in p["train"]+p["test"] for x in q["prompts"]}&{x for q in fresh for x in q["prompts"]},"PROMPT_OVERLAP")
    contract=native.contract_identity(native.DEFAULT_ANCHOR)
    c=read("runtime/corpus/corpus_manifest.json")
    need(c["evaluation_contract_sha256"]==contract["contract_sha256"] and c["anchor_is_training_source"] is False,"MAAT")
    for q in p["train"]+p["test"]+fresh:need(all(len(ByteTokenizer.encode(x,bos=True))<=128 for x in q["prompts"]),"CONTEXT")
    plan=t.seal({"schema":"janus.semantic_invariance.r311s.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parent":custody.PARENT,"source_plan":p["sha256"],"source_observation":o["sha256"],"train":p["train"],"development":p["test"],"later":fresh,"later_refs":refs,"schedule":p["schedule"],"arms":list(ARMS),"lr":p["lr"],"seed":p["seed"],"steps_each":8,"total_updates":24,"lambda":LAMBDA,"evaluation_contract":contract,"holdout_sha256":native.sha256_file(Path("runtime/corpus/holdout.txt")),"anchor_sha256":native.sha256_file(Path(native.DEFAULT_ANCHOR)),"scope":"objective-only comparison, same no-prefix prompts; historical opened development and three later receipt groups, not blind or independent generalization","authority":False})
    write("plan.json",plan);print("R311S_FROZEN",plan["sha256"],flush=True)
def execute(root):
    import torch
    from torch.nn import functional as F
    p=read(ROOT/"plan.json");old,_=custody.validate(root/custody.DEST)
    need(t.verified(p) and p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and p["source_plan"]==old["sha256"] and p["parent"]==custody.PARENT and p["schedule"]==old["schedule"] and p["train"]==old["train"] and p["steps_each"]==8 and p["total_updates"]==24 and p["lambda"]==LAMBDA and p["lr"]==old["lr"] and p["seed"]==old["seed"],"PLAN")
    need(p["holdout_sha256"]==native.sha256_file(Path("runtime/corpus/holdout.txt")) and p["anchor_sha256"]==native.sha256_file(Path(native.DEFAULT_ANCHOR)),"CORPUS")
    torch.set_num_threads(2);torch.manual_seed(p["seed"])
    source=root/custody.DEST/"parent.pt";base,_=native.load_checkpoint(source,expected_sha256=p["parent"])
    hold=native.tokens("runtime/corpus/holdout.txt");anchor=native.tokens(native.DEFAULT_ANCHOR)
    def protection(model):
        return [native.eval_loss(model,stream,p["evaluation_contract"][k]["batches"],p["evaluation_contract"][k]["batch_size"],p["evaluation_contract"][k]["seed"]) for k,stream in (("adaptive",hold),("anchor",anchor))]
    majority={f:sum(q["expected_within_limit"] for q in p["train"] if q["family"]==f)>sum(not q["expected_within_limit"] for q in p["train"] if q["family"]==f) for f in ("adaptive","anchor")}
    def exam(model,tasks):
        rows=diagnostic.score(model,tasks);n=len(rows)
        return {"strict":sum(q["exact_both_orders"] for q in rows),"semantic":sum(sum(q["correct_logit_margins"])>0 for q in rows),"mean_abs_semantic":sum(abs(sum(q["correct_logit_margins"])/2) for q in rows)/n,"mean_abs_bias":sum(abs((q["correct_logit_margins"][0]-q["correct_logit_margins"][1])/2) for q in rows)/n,"family_baseline":sum(q["expected_within_limit"]==majority[q["family"]] for q in tasks),"tasks":n,"rows":rows}
    before=protection(base);baseline={k:exam(base,p[k]) for k in ("development","later")}
    results={}
    for arm in ARMS:
        torch.manual_seed(p["seed"]);m=JanusTinyTransformer(base.config);m.load_state_dict(base.state_dict(),strict=True);m.train()
        opt=torch.optim.AdamW(m.parameters(),lr=p["lr"],weight_decay=.01);losses=[];ns=0
        for ids in p["schedule"]:
            tick=time.monotonic_ns();opt.zero_grad();terms=[]
            for i in ids:
                q=p["train"][i];d=[]
                for prompt in q["prompts"]:
                    x=torch.tensor([ByteTokenizer.encode(prompt,bos=True)],dtype=torch.long);z,_=m(x);d.append(z[0,-1,65]-z[0,-1,66])
                y=1. if q["expected_within_limit"] else -1.;s=(d[0]-d[1])/2;b=(d[0]+d[1])/2
                terms.append((F.softplus(-y*d[0])+F.softplus(y*d[1]))/2 if arm=="CE" else F.softplus(-y*s)+(LAMBDA*b.square() if arm=="SEMANTIC_BIAS" else 0))
            loss=torch.stack(terms).mean();need(torch.isfinite(loss).item(),"LOSS")
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();need(all(torch.isfinite(v).all().item() for v in m.parameters()),"TENSORS")
            ns+=time.monotonic_ns()-tick;losses.append(float(loss.detach()))
        after=protection(m);gate=native.promotion_gate(candidate_loss=after[0],incumbent_loss=before[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=before[1])
        dest=ROOT/(arm.lower()+".pt");native.save_checkpoint(dest,m,{"experiment":"R311S","arm":arm,"plan_sha256":p["sha256"],"production_authority":False})
        results[arm]={"candidate_sha256":native.sha256_file(dest),"steps":len(losses),"active_ns":ns,"losses":losses,"protected_losses":after,"original_maat_gate":gate,"exams":{k:exam(m,p[k]) for k in ("development","later")}}
    need(native.sha256_file(source)==p["parent"],"PARENT_CHANGED")
    out=t.seal({"schema":"janus.semantic_invariance.r311s.observation.v1","run":p["run"],"attempt":p["attempt"],"plan_sha256":p["sha256"],"parent":p["parent"],"baseline":baseline,"protected_before":before,"arms":results,"gradient_updates":sum(v["steps"] for v in results.values()),"confirmed_capability":None,"independent_admission":False,"authority":False,"gs_delta":0})
    write("observation.json",out)
    print("R311S_RESULT",json.dumps({"sha256":out["sha256"],"updates":out["gradient_updates"],"baseline":{k:{x:y for x,y in v.items() if x!="rows"} for k,v in baseline.items()},"arms":{a:{"gate":v["original_maat_gate"]["promote"],"exams":{k:{x:y for x,y in w.items() if x!="rows"} for k,w in v["exams"].items()}} for a,v in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__": {"freeze":freeze,"execute":execute}[sys.argv[1]](Path(sys.argv[2]))
