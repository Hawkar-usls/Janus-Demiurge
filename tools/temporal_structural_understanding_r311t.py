"""R3.11T: matched structural-number pilot on original frozen transformer.
Real receipt operands; two orientations and exact reformatting are derived views,
not additional independent observations. Never expose family or label to model.
"""
import json,os,sys,time,random,hashlib
from decimal import Decimal
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer
ROOT=Path("runtime/structural-understanding-r311t")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
PARENT=Path("janus_model/checkpoints/promoted.pt")
PARENT_SHA="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
STATE_SEAL="68f5e45e610a29e657fb4d5952121752ede1db7c5fa6621e38fd9adba84b058d"
ARMS=(("RAW_POINTWISE",False,False),("RAW_CNN",False,True),("ALIGNED_POINTWISE",True,False),("ALIGNED_CNN",True,True))
STEPS=6
SEED=1337
LR=.0003
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def fixed(x):
    d=Decimal(x);need(d.is_finite() and d>=0,"DECIMAL")
    a,_,b=format(d,"f").partition(".")
    need(len(a)<=3 and len(b)<=20,"DECIMAL_BOUND")
    z=a.zfill(3)+"."+b.ljust(20,"0")
    need(Decimal(z)==d,"DECIMAL_EXACT")
    return z
def view(a,b,aligned,scientific=False):
    def token(v):
        raw=format(Decimal(v),"E" if scientific else "f")
        if aligned:raw=fixed(raw)
        need(len(raw)<=28,"NUMBER_LENGTH")
        return raw.ljust(28)
    s="X:"+token(a)+" Y:"+token(b)+" X<Y?\nJANUS:"
    ids=ByteTokenizer.encode(s,bos=True)
    need(len(ids)<=128,"CONTEXT")
    return ids
def freeze(hrain):
    source=hrain/"tools/janus_verified_source.py"
    raw=source.read_bytes()
    need(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="19f6fef7923cfbf16436e3d7ecfa202d6ed07465","HRAIN_PIN")
    sys.path.insert(0,str(source.parent.resolve()))
    from janus_verified_source import pointer_get
    s=read(STATE)
    need(s["seal"]==STATE_SEAL==t.digest({k:v for k,v in s.items() if k!="seal"}),"STATE_PIN")
    need(native.sha256_file(PARENT)==PARENT_SHA,"PARENT_PIN")
    events=s["history"];need(len(events)==27,"COHORT")
    groups={"train":events[:20],"test":events[20:]};data={};seen={};excluded=[]
    train_corpora={e["corpus"] for e in groups["train"]}
    need(not train_corpora&{e["corpus"] for e in groups["test"]},"CORPUS_SPLIT")
    for split,evs in groups.items():
        rows=[]
        for e in evs:
            rid=e["run"];r=read(Path("janus_model/receipts/training-"+rid+".json"))
            need(t.digest(r)==e["receipt_sha256"] and r["parent_checkpoint_sha256"]==e["parent"] and r["status"]==e["candidate_status"],"RECEIPT_BIND")
            g=native.promotion_gate(candidate_loss=r["candidate_eval_loss"],incumbent_loss=r["incumbent_eval_loss"],candidate_anchor_loss=r["candidate_anchor_eval_loss"],incumbent_anchor_loss=r["incumbent_anchor_eval_loss"])
            need(g==r["promotion_gate"],"MAAT_ORACLE")
            for family,field in (("adaptive","candidate_eval_loss"),("anchor","candidate_anchor_eval_loss")):
                ap="/"+field;bp="/promotion_gate/"+family+"_nonregression_limit"
                a=str(pointer_get(r,ap));b=str(pointer_get(r,bp));x,y=Decimal(a),Decimal(b)
                need(x.is_finite() and y.is_finite(),"FINITE")
                if x==y:
                    excluded.append({"id":rid+"/"+family,"reason":"EQUAL_OPERANDS"});continue
                need((x<y)==g[family+"_nonregression"],"LABEL")
                pair=tuple(sorted((fixed(a),fixed(b))))
                if pair in seen:
                    excluded.append({"id":rid+"/"+family,"reason":"DUPLICATE_OPERAND_PAIR","prior":seen[pair]});continue
                seen[pair]=rid+"/"+family
                rows.append({"id":rid+"/"+family,"run":rid,"family":family,"receipt_sha256":e["receipt_sha256"],"corpus":e["corpus"],"pointers":[ap,bp],"a":a,"b":b,"a_less_b":x<y})
        data[split]=rows
    need(len(data["train"])>=24 and len(data["test"])>=8,"INSUFFICIENT_REAL_PAIRS")
    for rows in data.values():
        for q in rows:
            for _,aligned,_ in ARMS:
                for sci in (False,True):
                    need(len(view(q["a"],q["b"],aligned,sci))==len(view(q["b"],q["a"],aligned,sci)),"MATCHED_LENGTH")
    manifest=read("runtime/corpus/corpus_manifest.json");contract=native.contract_identity(native.DEFAULT_ANCHOR)
    need(manifest["evaluation_contract_sha256"]==contract["contract_sha256"] and manifest["anchor_is_training_source"] is False,"PROTECTION")
    rng=random.Random(SEED)
    schedule=[rng.sample(range(len(data["train"])),4) for _ in range(STEPS)]
    plan=t.seal({"schema":"janus.structural_understanding.r311t.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parent":PARENT_SHA,"state_seal":STATE_SEAL,"data":data,"excluded":excluded,"schedule":schedule,"arms":[list(x) for x in ARMS],"steps_each":STEPS,"total_updates":24,"seed":SEED,"lr":LR,"hrain_pointer_source_blob":"19f6fef7923cfbf16436e3d7ecfa202d6ed07465","evaluation_contract":contract,"holdout_sha256":native.sha256_file(Path("runtime/corpus/holdout.txt")),"anchor_sha256":native.sha256_file(native.DEFAULT_ANCHOR),"scope":"fixed historical 20/7 receipt-group split; some prior examined tasks; actual numeric values only; balanced orientations are equivalent derived queries, not new source samples; aligned formatting imposes decimal canonicalization, no comparison answer in model input","authority":False})
    write("plan.json",plan);print("R311T_FROZEN",plan["sha256"],flush=True)
def execute():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from tools.json_structural_intelligence_r12 import Candidate
    p=read(ROOT/"plan.json")
    need(t.verified(p) and p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and p["parent"]==native.sha256_file(PARENT)==PARENT_SHA and p["state_seal"]==STATE_SEAL and p["arms"]==[list(x) for x in ARMS] and p["steps_each"]==STEPS and p["total_updates"]==24 and len(p["schedule"])==STEPS and p["seed"]==SEED and p["lr"]==LR,"PLAN")
    need(p["holdout_sha256"]==native.sha256_file(Path("runtime/corpus/holdout.txt")) and p["anchor_sha256"]==native.sha256_file(native.DEFAULT_ANCHOR),"EVAL_INPUTS")
    torch.set_num_threads(2)
    base,_=native.load_checkpoint(PARENT,expected_sha256=PARENT_SHA)
    hold=native.tokens("runtime/corpus/holdout.txt");anchor=native.tokens(native.DEFAULT_ANCHOR)
    def protected(model):
        return [native.eval_loss(model,stream,p["evaluation_contract"][k]["batches"],p["evaluation_contract"][k]["batch_size"],p["evaluation_contract"][k]["seed"]) for k,stream in (("adaptive",hold),("anchor",anchor))]
    baseline=protected(base);results={}
    def batch(rows,aligned,sci=False):
        ids=[];labels=[]
        for q in rows:
            ids.extend([view(q["a"],q["b"],aligned,sci),view(q["b"],q["a"],aligned,sci)])
            y=int(q["a_less_b"]);labels.extend([y,1-y])
        return torch.tensor(ids,dtype=torch.long),torch.tensor(labels,dtype=torch.long)
    def exam(m,rows,aligned):
        m.eval()
        with torch.inference_mode():
            predictions=[]
            for sci in (False,True):
                x,y=batch(rows,aligned,sci);z=m(x);need(torch.isfinite(z).all().item(),"EXAM_FINITE")
                predictions.append(z.argmax(-1).tolist())
            labels=y.tolist();details=[]
            for i,q in enumerate(rows):
                a,b=predictions[0][2*i:2*i+2],predictions[1][2*i:2*i+2]
                expected=labels[2*i:2*i+2]
                details.append({"id":q["id"],"family":q["family"],"run":q["run"],"expected":expected,"decimal":a,"scientific":b,"strict_decimal":a==expected,"strict_scientific":b==expected,"both_formats":a==b==expected})
            n=len(rows)
            return {"source_pairs":n,"receipt_groups":len({q["run"] for q in rows}),"decimal_correct":sum(a==b for a,b in zip(predictions[0],labels)),"scientific_correct":sum(a==b for a,b in zip(predictions[1],labels)),"strict_decimal":sum(q["strict_decimal"] for q in details),"strict_scientific":sum(q["strict_scientific"] for q in details),"strict_both_formats":sum(q["both_formats"] for q in details),"constant_orientation_baseline":n,"constant_label_baseline":n,"deterministic_decimal_oracle":2*n,"rows":details}
    for name,aligned,local in ARMS:
        torch.manual_seed(SEED)
        b,_=native.load_checkpoint(PARENT,expected_sha256=PARENT_SHA)
        m=Candidate(b,local);m.head=nn.Linear(b.config.d_model,2)
        frozen={k:v.clone() for k,v in b.state_dict().items()}
        params=[v for v in m.parameters() if v.requires_grad]
        opt=torch.optim.AdamW(params,lr=LR);losses=[];active=0
        before=exam(m,p["data"]["test"],aligned)
        m.train()
        for indices in p["schedule"]:
            tick=time.monotonic_ns();rows=[p["data"]["train"][i] for i in indices];x,y=batch(rows,aligned)
            z=m(x);loss=F.cross_entropy(z,y)
            native.maat_guarded_step(m,opt,z,loss,len(losses)+1)
            losses.append(float(loss.detach()));active+=time.monotonic_ns()-tick
        need(all(torch.equal(v,b.state_dict()[k]) for k,v in frozen.items()),"FROZEN_BACKBONE")
        after=protected(m.model)
        gate=native.promotion_gate(candidate_loss=after[0],incumbent_loss=baseline[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=baseline[1])
        outpath=ROOT/(name.lower()+".pt")
        torch.save({"schema":"janus.structural_understanding.research.v1","parent":PARENT_SHA,"arm":name,"plan_sha256":p["sha256"],"adapter":m.model.adapter.state_dict(),"head":m.head.state_dict(),"authority":False},outpath)
        results[name]={"parameters":sum(v.numel() for v in params),"updates":len(losses),"active_ns":active,"losses":losses,"initial_exam":before,"exam":exam(m,p["data"]["test"],aligned),"protected_losses":after,"original_maat_gate":gate,"candidate_sha256":native.sha256_file(outpath),"base_frozen":True}
        print("R311T_ARM",name,json.dumps({k:v for k,v in results[name].items() if k not in ("exam","initial_exam")}|{"exam":{k:v for k,v in results[name]["exam"].items() if k!="rows"}},sort_keys=True),flush=True)
    need(len({r["parameters"] for r in results.values()})==1 and native.sha256_file(PARENT)==PARENT_SHA,"MATCHED_OR_PARENT")
    result=t.seal({"schema":"janus.structural_understanding.r311t.observation.v1","run":p["run"],"attempt":p["attempt"],"plan_sha256":p["sha256"],"parent":PARENT_SHA,"train_pairs":len(p["data"]["train"]),"test_pairs":len(p["data"]["test"]),"protected_before":baseline,"arms":results,"gradient_updates":sum(v["updates"] for v in results.values()),"confirmed_capability":None,"authority":False,"gs_delta":0,"scope":"frozen native transformer and isolated research head; historical split, exact reformatting and swap views are not independent evidence; canonical formatting invariance imposed by parser; no native skill or promotion"})
    write("observation.json",result);print("R311T_RESULT",json.dumps({"sha256":result["sha256"],"updates":result["gradient_updates"],"arms":{k:{"exam":{a:b for a,b in v["exam"].items() if a!="rows"},"maat":v["original_maat_gate"]["promote"]} for k,v in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze(Path(sys.argv[2]))
    else:execute()
