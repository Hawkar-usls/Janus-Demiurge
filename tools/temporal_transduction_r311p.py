"""R3.11P: bounded source-derived knowledge assimilation pilot.
Original native model, frozen MAAT evaluation, isolated candidate weights.
No production writes or independent capability claim.
"""
import json,os,random,sys,time,hashlib
from pathlib import Path
from janus_model.extensions import temporal_address as t
from tools import temporal_potentiality_r311 as original
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer
ROOT=Path("runtime/transduction-r311p")
PARENT=Path("janus_model/checkpoints/promoted.pt")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
EXPECTED_PARENT="a3c65fdefddc34333ebc4f0c6c878d3d7fe7f8f0ec98b4e47d1fb11d7715b6b7"
TRAIN_IDS=original.RUNS
TEST_IDS=("48953273966","48953290223","48953337303","48953812357","48953830676","48953856746","48954389059","48954438769","48954608461","48955274054","48955296692","48956084532","48956105049")
PREFIXES={"RULE":"Rule: loss <= maximum.\n","SHAM":"Replay seed is 1337.  \n","CONTROL":""}
STEPS=8
LR=.000015
SEED=1337
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):original.write(p,v)
def filehash(p):return native.sha256_file(Path(p))
def tasks(ids,events):
    out=[];refs=[]
    for rid in ids:
        e=events[rid];path=Path("janus_model/receipts/training-"+rid+".json");r=read(path)
        need(t.digest(r)==e["receipt_sha256"] and r["parent_checkpoint_sha256"]==e["parent"] and r["status"]==e["candidate_status"],"RECEIPT")
        g=native.promotion_gate(candidate_loss=r["candidate_eval_loss"],incumbent_loss=r["incumbent_eval_loss"],candidate_anchor_loss=r["candidate_anchor_eval_loss"],incumbent_anchor_loss=r["incumbent_anchor_eval_loss"])
        need(g==r["promotion_gate"],"MAAT_CONTRACT")
        refs.append({"run":rid,"receipt_sha256":e["receipt_sha256"],"corpus":e["corpus"]})
        for family,k in (("adaptive","candidate_eval_loss"),("anchor","candidate_anchor_eval_loss")):
            a=format(r[k],".9g");b=format(g[family+"_nonregression_limit"],".9g")
            ok=g[family+"_nonregression"];need((float(a)<=float(b))==ok,"LABEL")
            qs=[f"Q: Loss {a}, maximum {b}. Within limit? A=yes B=no.\nJANUS:",f"Q: Loss {a}, maximum {b}. Within limit? A=no B=yes.\nJANUS:"]
            out.append({"id":rid+"/"+family,"family":family,"prompts":qs,"answers":["A","B"] if ok else ["B","A"],"expected_within_limit":ok})
    return out,refs
def freeze():
    s=read(STATE);need(s["seal"]==t.digest({k:v for k,v in s.items() if k!="seal"}),"STATE")
    need(filehash(PARENT)==EXPECTED_PARENT,"PINNED_PARENT_CHANGED")
    h={e["run"]:e for e in s["history"]}
    need(not set(TRAIN_IDS)&set(TEST_IDS) and max(map(int,TRAIN_IDS))<min(map(int,TEST_IDS)),"SPLIT")
    train,train_refs=tasks(TRAIN_IDS,h);test,test_refs=tasks(TEST_IDS,h)
    need(all({q["expected_within_limit"] for q in rows}=={True,False} for rows in (train,test)),"LABEL_COVERAGE")
    need(not {x for q in train for x in q["prompts"]}&{x for q in test for x in q["prompts"]},"PROMPT_OVERLAP")
    for q in train:
        for prefix in PREFIXES.values():need(all(len(ByteTokenizer.encode(prefix+x,bos=True))<=128 for x in q["prompts"]),"TRAIN_LENGTH")
    for q in test:need(all(len(ByteTokenizer.encode(x,bos=True))<=128 for x in q["prompts"]),"TEST_LENGTH")
    c=read("runtime/corpus/corpus_manifest.json");contract=native.contract_identity(native.DEFAULT_ANCHOR)
    need(c["evaluation_contract_sha256"]==contract["contract_sha256"] and c["anchor_is_training_source"] is False,"PROTECTION_CONTRACT")
    # Fixed schedule; every arm sees identical source tasks and answer orders.
    rng=random.Random(SEED);schedule=[rng.sample(range(len(train)),4) for _ in range(STEPS)]
    plan=t.seal({"schema":"janus.epistemic_transduction.r311p.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parent":EXPECTED_PARENT,"source_state_seal":s["seal"],"train":train,"test":test,"train_refs":train_refs,"test_refs":test_refs,"prefixes":PREFIXES,"schedule":schedule,"steps_per_arm":STEPS,"total_gradient_limit":STEPS*len(PREFIXES),"lr":LR,"seed":SEED,"holdout_sha256":filehash("runtime/corpus/holdout.txt"),"corpus_manifest_sha256":filehash("runtime/corpus/corpus_manifest.json"),"anchor_sha256":filehash(native.DEFAULT_ANCHOR),"evaluation_contract":contract,"scope":"historical chronological receipt split; opened R311A tasks retired to training; later receipt groups are held out from this pilot optimizer but historical model exposure unknown; no independent generalization","authority":False})
    write(ROOT/"plan.json",plan);print("R311P_FROZEN",plan["sha256"],flush=True)
def execute():
    import torch
    from torch.nn import functional as F
    from janus_model.model import JanusTinyTransformer
    plan=read(ROOT/"plan.json")
    need(t.verified(plan) and plan["run"]==os.environ["GITHUB_RUN_ID"] and plan["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and plan["parent"]==filehash(PARENT)==EXPECTED_PARENT,"PLAN_BIND")
    need(plan["steps_per_arm"]==STEPS and plan["total_gradient_limit"]==24 and plan["prefixes"]==PREFIXES and plan["lr"]==LR and plan["seed"]==SEED,"BUDGET")
    need(plan["holdout_sha256"]==filehash("runtime/corpus/holdout.txt") and plan["corpus_manifest_sha256"]==filehash("runtime/corpus/corpus_manifest.json") and plan["anchor_sha256"]==filehash(native.DEFAULT_ANCHOR),"EVAL_BIND")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    base,_=native.load_checkpoint(PARENT,expected_sha256=EXPECTED_PARENT)
    contract=plan["evaluation_contract"];hold=native.tokens("runtime/corpus/holdout.txt");anchor=native.tokens(native.DEFAULT_ANCHOR)
    def protection(model):
        return [native.eval_loss(model,stream,contract[k]["batches"],contract[k]["batch_size"],contract[k]["seed"]) for k,stream in (("adaptive",hold),("anchor",anchor))]
    def summarize(rows):
        return {"strict_correct":sum(q["exact_both_orders"] for q in rows),"paired_margin_correct":sum(sum(q["correct_logit_margins"])>0 for q in rows),"always_A":sum(q["predictions"]==["A","A"] for q in rows),"always_B":sum(q["predictions"]==["B","B"] for q in rows),"rows":rows}
    before=protection(base);baseline=summarize(original.score(base,plan["test"]))
    results={};start=time.monotonic_ns()
    for arm,prefix in PREFIXES.items():
        torch.manual_seed(SEED)
        model=JanusTinyTransformer(base.config);model.load_state_dict(base.state_dict(),strict=True)
        model.train();opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
        losses=[];active=0
        for ids in plan["schedule"]:
            tick=time.monotonic_ns();opt.zero_grad();terms=[]
            for i in ids:
                q=plan["train"][i]
                for prompt,ans in zip(q["prompts"],q["answers"]):
                    x=torch.tensor([ByteTokenizer.encode(prefix+prompt,bos=True)],dtype=torch.long)
                    logits,_=model(x)
                    terms.append(F.cross_entropy(logits[0,-1,[65,66]].reshape(1,2),torch.tensor([0 if ans=="A" else 1])))
            loss=torch.stack(terms).mean();need(torch.isfinite(loss).item(),"LOSS")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            need(all(torch.isfinite(v).all().item() for v in model.parameters()),"WEIGHTS")
            losses.append(float(loss.detach()));active+=time.monotonic_ns()-tick
        # No knowledge prefix or sham at evaluation. No optimizer sees test labels.
        after=protection(model);result=summarize(original.score(model,plan["test"]))
        gate=native.promotion_gate(candidate_loss=after[0],incumbent_loss=before[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=before[1])
        dest=ROOT/(arm.lower()+"-candidate.pt")
        native.save_checkpoint(dest,model,{"experiment":"R311P","plan_sha256":plan["sha256"],"arm":arm,"production_authority":False})
        results[arm]={"steps":len(losses),"training_losses":losses,"active_ns":active,"candidate_sha256":filehash(dest),"protected_losses":after,"original_maat_gate":gate,"test_without_context":result}
        write(ROOT/(arm.lower()+"-receipt.json"),t.seal({"run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"arm":arm,"result":results[arm],"authority":False}))
    need(filehash(PARENT)==EXPECTED_PARENT,"PARENT_MUTATED")
    value=lambda a:results[a]["test_without_context"]["strict_correct"]
    out=t.seal({"schema":"janus.epistemic_transduction.r311p.observation.v1","run":plan["run"],"attempt":plan["attempt"],"parent":EXPECTED_PARENT,"plan_sha256":plan["sha256"],"train_groups":len(plan["train_refs"]),"test_groups":len(plan["test_refs"]),"test_tasks":len(plan["test"]),"baseline_without_context":baseline,"baseline_protected_losses":before,"arms":results,"rule_minus_control":value("RULE")-value("CONTROL"),"rule_minus_sham":value("RULE")-value("SHAM"),"rule_minus_parent":value("RULE")-baseline["strict_correct"],"gradient_updates":sum(v["steps"] for v in results.values()),"wall_ns":time.monotonic_ns()-start,"confirmed_capability":None,"independent_admission":False,"authority":False,"gs_delta":0,"scope":"isolated bounded native pilot; source-derived supervised labels, no invented data; no independent skill or knowledge-specific causal generalization"})
    write(ROOT/"observation.json",out)
    print("R311P_RESULT",json.dumps({"sha256":out["sha256"],"gradient_updates":out["gradient_updates"],"baseline":baseline["strict_correct"],"strict":{a:value(a) for a in results},"gates":{a:r["original_maat_gate"]["promote"] for a,r in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":
    {"freeze":freeze,"execute":execute}[sys.argv[1]]()
