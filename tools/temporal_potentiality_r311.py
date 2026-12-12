"""R3.11 bounded native horizon diagnostic, actual operational receipt tasks.
No synthetic labels, external execution, independent skill admission or promotion.
"""
import json,math,os,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
ROOT=Path("runtime/temporal-allocation-r32")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
PARENT=Path("janus_model/checkpoints/promoted.pt")
# Fixed real observed receipts; no adaptive exam selection.
RUNS=("48949944200","48950126702","48950451259","48950885839","48952158955","48952586201","48952618102","48952995108","48953010791","48953253502")
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(p.read_bytes())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.canonical(x)+b"\n")
def freeze(p,prior):
    from janus_model.train_registry import promotion_gate
    from janus_model.model import ByteTokenizer
    need(prior is not None and prior["seal"]==p["prior_state_seal"] and prior["seal"]==t.digest({k:v for k,v in prior.items() if k!="seal"}),"STATE")
    events={e["run"]:e for e in prior["history"]}
    tasks=[];refs=[]
    train=Path("runtime/corpus/train.txt").read_bytes()
    for rid in RUNS:
        e=events[rid];r=read(Path("janus_model/receipts/training-"+rid+".json"))
        need(t.digest(r)==e["receipt_sha256"] and int(rid)<int(p["run"]),"SOURCE")
        g=promotion_gate(candidate_loss=r["candidate_eval_loss"],incumbent_loss=r["incumbent_eval_loss"],candidate_anchor_loss=r["candidate_anchor_eval_loss"],incumbent_anchor_loss=r["incumbent_anchor_eval_loss"])
        need(g==r["promotion_gate"],"GATE_DRIFT")
        refs.append({"run":rid,"receipt_sha256":e["receipt_sha256"]})
        for family,k,limit in (("adaptive","candidate_eval_loss","adaptive_nonregression_limit"),("anchor","candidate_anchor_eval_loss","anchor_nonregression_limit")):
            v=r[k];lim=g[limit]
            need(all(math.isfinite(x) for x in (v,lim)),"NUMBER")
            # Short roundtrip numeric strings; exclude ambiguous rounded labels.
            a=format(v,".9g");b=format(lim,".9g")
            ok=v<=lim
            need((float(a)<=float(b))==ok and ok==g[family+"_nonregression"],"LABEL")
            prompts=[f"Q: Loss {a}, maximum {b}. Within limit? A=yes B=no.\nJANUS:",f"Q: Loss {a}, maximum {b}. Within limit? A=no B=yes.\nJANUS:"]
            need(all(len(ByteTokenizer.encode(x,bos=True))<=128 and x.encode() not in train for x in prompts),"PROMPT_SCOPE")
            tasks.append({"id":rid+"/"+family,"family":family,"loss":v,"limit":lim,"expected_within_limit":ok,"prompts":prompts,"answers":["A" if ok else "B","B" if ok else "A"]})
    need({v["expected_within_limit"] for v in tasks}=={False,True},"DEGENERATE_LABELS")
    suite=t.digest({"sources":refs,"tasks":tasks})
    return t.seal({"schema":"janus.potentiality.r311.plan","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"plan_sha256":t.digest(p),"suite_sha256":suite,"sources":refs,"tasks":tasks,"scope":"fixed public actual operational receipt numerical nonregression tasks; exact prompt absent from current train bytes; prior exposure unknown; no independent general skill claim","authority":False})
def score(model,tasks):
    import torch
    from janus_model.model import ByteTokenizer
    model.eval();rows=[]
    for v in tasks:
        predictions=[];margins=[];start=time.monotonic_ns()
        with torch.inference_mode():
            for prompt,expected in zip(v["prompts"],v["answers"]):
                x=torch.tensor([ByteTokenizer.encode(prompt,bos=True)],dtype=torch.long)
                need(x.shape[1]<=model.config.context_length,"CONTEXT")
                logits,_=model(x);a,b=map(float,logits[0,-1,[65,66]].tolist())
                need(math.isfinite(a) and math.isfinite(b),"LOGITS")
                pred="A" if a>b else "B" if b>a else None
                predictions.append(pred);margins.append((a-b)*(1 if expected=="A" else -1))
        rows.append({"id":v["id"],"family":v["family"],"exact_both_orders":predictions==v["answers"],"predictions":predictions,"correct_logit_margins":margins,"inference_ns":time.monotonic_ns()-start})
    return rows
def readiness(p,f):
    """R3.11N: diagnostic use of knowledge, not a skill-admission exam.
    Freeze all arms before inference; no candidate training or authority.
    """
    import torch,hashlib,copy,itertools
    from janus_model.train_registry import load_checkpoint
    from janus_model.extensions import native_continuity as continuity
    from janus_model.model import ByteTokenizer
    need(t.verified(f) and f["plan_sha256"]==t.digest(p) and f["run"]==p["run"] and f["attempt"]==p["attempt"] and f["parent"]==p["parent"],"READINESS_PLAN")
    need(f["suite_sha256"]==t.digest({"sources":f["sources"],"tasks":f["tasks"]}),"READINESS_SUITE")
    need(continuity.filehash(PARENT)==p["parent"],"READINESS_PARENT")
    # Existing MAAT inequality, not an answer label. The replay seed is
    # real native workflow metadata but irrelevant to numeric comparison.
    prefixes={"WITHOUT_KNOWLEDGE":"","WITH_RULE":"Rule: loss <= maximum.\n","SHAM":"Replay seed is 1337.  \n"}
    arms={}
    train=Path("runtime/corpus/train.txt").read_bytes()
    for arm,prefix in prefixes.items():
        rows=copy.deepcopy(f["tasks"])
        for task in rows:
            task["prompts"]=[prefix+x for x in task["prompts"]]
            need(all(len(ByteTokenizer.encode(x,bos=True))<=128 and x.encode() not in train for x in task["prompts"]),"READINESS_PROMPT_SCOPE")
        arms[arm]=rows
    source_files={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ("janus_model/train_registry.py",".github/workflows/janus-native-model.yml")}
    exam=t.seal({"schema":"janus.epistemic_readiness.r311n.plan.v1","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"plan_sha256":t.digest(p),"potentiality_plan_sha256":f["sha256"],"suite_sha256":f["suite_sha256"],"source_files_sha256":source_files,"sources":f["sources"],"prefixes":prefixes,"arms":arms,"order_policy":"rotate all six permutations across source tasks; two answer orders per arm","scope":"public fixed native receipt diagnostic; relevant original MAAT rule vs no added knowledge and unrelated real replay metadata; prior exposure unknown; not independent generalization","authority":False})
    write(ROOT/"readiness-plan.json",exam)
    print("R311N_READINESS_FROZEN",exam["sha256"],flush=True)
    old_threads=torch.get_num_threads()
    start=time.monotonic_ns()
    try:
        torch.set_num_threads(1)
        model,_=load_checkpoint(PARENT,expected_sha256=p["parent"])
        results={arm:[] for arm in arms}
        orders=list(itertools.permutations(arms))
        for i in range(len(f["tasks"])):
            for arm in orders[i%len(orders)]:
                results[arm].extend(score(model,[arms[arm][i]]))
    finally:
        torch.set_num_threads(old_threads)
    need(continuity.filehash(PARENT)==p["parent"],"READINESS_PARENT_CHANGED")
    correct={arm:{row["id"] for row in rows if row["exact_both_orders"]} for arm,rows in results.items()}
    base=correct["WITHOUT_KNOWLEDGE"];with_rule=correct["WITH_RULE"];sham=correct["SHAM"]
    result=t.seal({"schema":"janus.epistemic_readiness.r311n.observation.v1","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"plan_sha256":t.digest(p),"readiness_plan_sha256":exam["sha256"],"suite_sha256":f["suite_sha256"],"source_receipt_groups":len(f["sources"]),"task_count":len(f["tasks"]),"forward_passes":len(f["tasks"])*len(arms)*2,"correct_counts":{arm:len(ids) for arm,ids in correct.items()},"rule_vs_without_delta":len(with_rule)-len(base),"rule_vs_sham_delta":len(with_rule)-len(sham),"rule_vs_without_gains":sorted(with_rule-base),"rule_vs_without_losses":sorted(base-with_rule),"rule_vs_sham_gains":sorted(with_rule-sham),"rule_vs_sham_losses":sorted(sham-with_rule),"rows":results,"elapsed_ns":time.monotonic_ns()-start,"gradient_updates":0,"confirmed_capability":None,"calibrated_readiness":None,"knowledge_causal_generalization":None,"gs_delta":0,"authority":False,"scope":"same frozen parent and actual receipt tasks; prompt-context effect only, no independent causal transfer or capability admission"})
    write(ROOT/"readiness-observation.json",result)
    print("R311N_READINESS_OBSERVATION",json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    return result

def run():
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.extensions import native_continuity as c,native_portable as n
    from janus_model.model import JanusTinyTransformer,JanusModelConfig
    p=read(ROOT/"plan.json");f=read(ROOT/"potentiality-plan.json");r=read(Path("runtime/training-receipt.json"))
    need(t.verified(f) and f["plan_sha256"]==t.digest(p) and f["run"]==os.environ["GITHUB_RUN_ID"] and f["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and f["suite_sha256"]==t.digest({"sources":f["sources"],"tasks":f["tasks"]}),"PLAN")
    need(c.filehash(PARENT)==f["parent"]==r["parent_checkpoint_sha256"] and r["source_digest"]==p["corpus"],"PARENT")
    torch.set_num_threads(1)
    base,_=load_checkpoint(PARENT,expected_sha256=f["parent"])
    root=Path("runtime/native-continuity")
    envelope=read(root/"latest.json");ident=envelope["manifest"]["identity"];cr=r["continuity"]["receipt"]
    need(n.verify(cr) and ident["parent"]==f["parent"] and ident["train"]==c.filehash("runtime/corpus/train.txt") and ident["holdout"]==c.filehash("runtime/corpus/holdout.txt") and ident["corpus"]==c.filehash("runtime/corpus/corpus_manifest.json"),"CONTINUITY_INPUT")
    payload,m=c.read(root,ident,cr["manifest_sha256"])
    need(m["step"]==r["steps"]==cr["step"] and n.digest(n.canonical(payload["trace"]))==cr["trace_sha256"] and m["payload_sha256"]==cr["payload_sha256"] and n.digest(n.canonical(ident))==cr["identity_sha256"],"CONTINUITY_FINAL")
    child=JanusTinyTransformer(JanusModelConfig.from_dict(r["config"]))
    need(set(payload["model"])==set(child.state_dict()) and all(torch.isfinite(v).all().item() for v in payload["model"].values()),"TENSORS")
    child.load_state_dict(payload["model"],strict=True)
    before=score(base,f["tasks"]);after=score(child,f["tasks"])
    a={x["id"] for x in before if x["exact_both_orders"]};b={x["id"] for x in after if x["exact_both_orders"]}
    result=t.seal({"schema":"janus.potentiality.r311.observation","run":f["run"],"attempt":f["attempt"],"plan_sha256":f["plan_sha256"],"suite_sha256":f["suite_sha256"],"frozen_exam_sha256":f["sha256"],"native_receipt_sha256":t.digest(r),"candidate_manifest_sha256":m["sha256"],"task_count":len(f["tasks"]),"parent_correct":len(a),"candidate_correct":len(b),"candidate_gained_tasks":sorted(b-a),"candidate_lost_tasks":sorted(a-b),"parent_results":before,"candidate_results":after,"analytic_oracle_correct":len(f["tasks"]),"candidate_status":r["status"],"scope":"forced-choice paired-order nonregression classification on fixed real receipts; observed candidate task-set change only; not blind independent acquisition","actual_acquired_capability":None,"tau_intellectual":None,"confirmed_omega_delta":None,"production_authority":False,"authority":False,"gs_delta":0})
    write(ROOT/"potentiality-observation.json",result)
    print("R311_POTENTIALITY",json.dumps({k:v for k,v in result.items() if k not in ("parent_results","candidate_results")},sort_keys=True),flush=True)
if __name__=="__main__":run()
