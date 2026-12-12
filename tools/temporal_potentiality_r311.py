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
def resonance_source(p,prior,exam):
    """Select the immediate actual promoted ancestor by lineage, never score."""
    import subprocess,hashlib
    need(prior and prior["seal"]==p["prior_state_seal"] and prior["seal"]==t.digest({k:v for k,v in prior.items() if k!="seal"}),"RESONANCE_STATE")
    for e in reversed(prior["history"]):
        if int(e["run"])>=int(p["run"]) or e["candidate_status"]!="PROMOTED":continue
        receipt=read(Path("janus_model/receipts/training-"+e["run"]+".json"))
        need(t.digest(receipt)==e["receipt_sha256"] and receipt["status"]=="PROMOTED" and receipt["promotion_gate"]["promote"] is True,"RESONANCE_RECEIPT")
        if receipt["candidate_checkpoint_sha256"]!=p["parent"]:continue
        ancestor=t.sha(receipt["parent_checkpoint_sha256"])
        need(ancestor==e["parent"] and ancestor!=p["parent"],"RESONANCE_PARENT")
        # Native checkout has full history. Bounded local git reads, no provider.
        commits=subprocess.check_output(["git","log","-n","12","--format=%H","--",PARENT.as_posix()],text=True,timeout=30).splitlines()
        for commit in commits:
            try:raw=subprocess.check_output(["git","show",commit+":"+PARENT.as_posix()],stderr=subprocess.DEVNULL,timeout=30)
            except subprocess.CalledProcessError:continue
            if hashlib.sha256(raw).hexdigest()!=ancestor:continue
            target=ROOT/"resonance-ancestor.pt";target.write_bytes(raw)
            plan=t.seal({"schema":"janus.epistemic_resonance.r311o.plan.v1","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"ancestor":ancestor,"ancestor_git_commit":commit,"promotion_run":e["run"],"promotion_receipt_sha256":e["receipt_sha256"],"readiness_plan_sha256":exam["sha256"],"suite_sha256":exam["suite_sha256"],"scope":"direct verified predecessor; same frozen tasks and arm prompts, both model files authenticated; no inferred causal skill acquisition","authority":False})
            write(ROOT/"resonance-plan.json",plan)
            return plan,target
        return None,None
    return None,None

def summarize_arms(results):
    """Strict accuracy plus diagnostics of position preference and semantic margin."""
    out={}
    for arm,rows in results.items():
        strict=sum(x["exact_both_orders"] for x in rows)
        margins=[m for x in rows for m in x["correct_logit_margins"]]
        # Both orderings must favor the correct answer. The mean signed margin
        # is an auxiliary diagnostic only and does not replace exact accuracy.
        out[arm]={"strict_correct":strict,"single_order_correct":sum(m>0 for m in margins),"forward_passes":len(margins),"mean_signed_margin":sum(margins)/len(margins),"same_letter_both_orders":sum(x["predictions"][0]==x["predictions"][1] and x["predictions"][0] is not None for x in rows),"always_A_pairs":sum(x["predictions"]==["A","A"] for x in rows),"always_B_pairs":sum(x["predictions"]==["B","B"] for x in rows)}
    return out

def resonance_measure(p,exam,plan,ancestor_path,current,results,score_arms):
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.extensions import native_continuity as continuity
    need(t.verified(plan) and plan["readiness_plan_sha256"]==exam["sha256"] and plan["parent"]==p["parent"],"RESONANCE_BIND")
    start=time.monotonic_ns()
    old,_=load_checkpoint(ancestor_path,expected_sha256=plan["ancestor"])
    previous=score_arms(old)
    need(continuity.filehash(ancestor_path)==plan["ancestor"] and continuity.filehash(PARENT)==p["parent"],"RESONANCE_FILE_CHANGED")
    a,b=summarize_arms(previous),summarize_arms(results)
    n=len(exam["arms"]["WITH_RULE"])
    groups={}
    # Keep source receipt as grouping unit (two correlated tasks per receipt).
    for i,v in enumerate(exam["arms"]["WITH_RULE"]):
        key=v["id"].split("/")[0]
        row=groups.setdefault(key,{"tasks":0,"rule_vs_without_interaction":0,"rule_vs_sham_interaction":0})
        row["tasks"]+=1
        for ctrl,k in (("WITHOUT_KNOWLEDGE","rule_vs_without_interaction"),("SHAM","rule_vs_sham_interaction")):
            row[k]+=(int(results["WITH_RULE"][i]["exact_both_orders"])-int(results[ctrl][i]["exact_both_orders"]))-(int(previous["WITH_RULE"][i]["exact_both_orders"])-int(previous[ctrl][i]["exact_both_orders"]))
    interaction={k:sum(g[k] for g in groups.values())/n for k in ("rule_vs_without_interaction","rule_vs_sham_interaction")}
    result=t.seal({"schema":"janus.epistemic_resonance.r311o.observation.v1","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"ancestor":plan["ancestor"],"resonance_plan_sha256":plan["sha256"],"readiness_plan_sha256":exam["sha256"],"current_readiness_sha256":current["sha256"],"suite_sha256":exam["suite_sha256"],"task_count":n,"source_groups":groups,"ancestor_summary":a,"current_summary":b,"ancestor_rows":previous,"interaction":interaction,"ancestor_forward_passes":n*6,"current_forward_passes_reused":n*6,"extra_wall_ns":time.monotonic_ns()-start,"gradient_updates":0,"confirmed_capability":None,"causal_maturation":None,"authority":False,"gs_delta":0,"scope":"descriptive prompt-rule interaction across direct historical checkpoints; public tasks, no matched acquisition intervention, no independent generalization or calibrated VOI"})
    write(ROOT/"resonance-observation.json",result)
    print("R311O_RESONANCE",json.dumps({k:v for k,v in result.items() if k!="ancestor_rows"},sort_keys=True),flush=True)
    return result

def readiness(p,f,prior=None):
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
    resonance_plan,ancestor_path=None,None
    try:
        resonance_plan,ancestor_path=resonance_source(p,prior,exam)
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
        print("R311O_SOURCE_HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    old_threads=torch.get_num_threads()
    start=time.monotonic_ns()
    try:
        torch.set_num_threads(1)
        model,_=load_checkpoint(PARENT,expected_sha256=p["parent"])
        def score_arms(model):
            rows={arm:[] for arm in arms}
            orders=list(itertools.permutations(arms))
            for i in range(len(f["tasks"])):
                for arm in orders[i%len(orders)]:
                    rows[arm].extend(score(model,[arms[arm][i]]))
            return rows
        results=score_arms(model)
    finally:
        torch.set_num_threads(old_threads)
    need(continuity.filehash(PARENT)==p["parent"],"READINESS_PARENT_CHANGED")
    correct={arm:{row["id"] for row in rows if row["exact_both_orders"]} for arm,rows in results.items()}
    base=correct["WITHOUT_KNOWLEDGE"];with_rule=correct["WITH_RULE"];sham=correct["SHAM"]
    result=t.seal({"schema":"janus.epistemic_readiness.r311n.observation.v1","run":p["run"],"attempt":p["attempt"],"parent":p["parent"],"plan_sha256":t.digest(p),"readiness_plan_sha256":exam["sha256"],"suite_sha256":f["suite_sha256"],"source_receipt_groups":len(f["sources"]),"task_count":len(f["tasks"]),"forward_passes":len(f["tasks"])*len(arms)*2,"correct_counts":{arm:len(ids) for arm,ids in correct.items()},"position_diagnostic":summarize_arms(results),"rule_vs_without_delta":len(with_rule)-len(base),"rule_vs_sham_delta":len(with_rule)-len(sham),"rule_vs_without_gains":sorted(with_rule-base),"rule_vs_without_losses":sorted(base-with_rule),"rule_vs_sham_gains":sorted(with_rule-sham),"rule_vs_sham_losses":sorted(sham-with_rule),"rows":results,"elapsed_ns":time.monotonic_ns()-start,"gradient_updates":0,"confirmed_capability":None,"calibrated_readiness":None,"knowledge_causal_generalization":None,"gs_delta":0,"authority":False,"scope":"same frozen parent and actual receipt tasks; prompt-context effect only, no independent causal transfer or capability admission"})
    write(ROOT/"readiness-observation.json",result)
    print("R311N_READINESS_OBSERVATION",json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    if resonance_plan is not None:
        try:
            torch.set_num_threads(1)
            resonance_measure(p,exam,resonance_plan,ancestor_path,result,results,score_arms)
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            print("R311O_RESONANCE_HOLD",type(exc).__name__,str(exc)[:160],flush=True)
        finally:
            torch.set_num_threads(old_threads)
            ancestor_path.unlink(missing_ok=True)
    else:print("R311O_RESONANCE_HOLD_NO_VERIFIED_ANCESTOR",flush=True)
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
