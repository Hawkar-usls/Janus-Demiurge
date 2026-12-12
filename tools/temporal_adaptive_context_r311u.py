"""R3.11U: learned context budget for original R1.2 structural JSON classifier.
Historical source-pinned development pilot. No promotion or threshold relaxation.
"""
import json,math,os,random,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer
from tools import json_structural_intelligence_r12 as original
ROOT=Path("runtime/adaptive-context-r311u")
PARENT=Path("runtime/r311u-parent.pt")
PARENT_SHA="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
BUDGETS=(64,96,128)
SEED=1337
CLASS_STEPS=12
POLICY_STEPS=12
PRICE=.05
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def enc(v):return json.dumps(v,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode("ascii")
def components(row):
    c=json.loads(row["context"])
    return enc(row["key"]),enc(c["parent"]),[enc(x) for x in c["siblings"]],c["depth"]
def clip(v,n):
    if len(v)<=n:return v
    need(n>=5,"CHANNEL_LIMIT")
    h=(n-1)//2
    return v[:h]+b"~"+v[-(n-1-h):]
def pack(row,budget):
    need(budget in BUDGETS,"BUDGET")
    key,parent,sibs,depth=components(row)
    # Keep explicit channel labels and omission indicators. Only the original
    # key, parent path and sibling names; never target values/types/descendants.
    overhead=len(b"K=;P=;D=;S=;O=")+len(str(depth))+len(str(len(sibs)))+4
    cap=budget-overhead
    need(cap>=20,"METADATA_LIMIT")
    kc=min(len(key),max(5,cap//3));pc=min(len(parent),max(5,cap//3))
    spare=cap-kc-pc
    extra=min(len(key)-kc,spare);kc+=extra;spare-=extra
    extra=min(len(parent)-pc,spare);pc+=extra;spare-=extra
    k=clip(key,kc) if len(key)>kc else key
    p=clip(parent,pc) if len(parent)>pc else parent
    selected=[]
    for value in sibs:
        add=len(value)+(1 if selected else 0)
        if add<=spare:selected.append(value);spare-=add
    omitted=len(sibs)-len(selected)
    raw=b"K="+k+b";P="+p+b";D="+str(depth).encode()+b";S="+b",".join(selected)+b";O="+str(omitted).encode()
    z=list(raw)+[ByteTokenizer.EOS]
    need(len(z)<=budget,"PACK_BOUND")
    return [ByteTokenizer.BOS]*(budget-len(z))+z,{"key_full":len(key)==kc,"parent_full":len(parent)==pc,"siblings_retained":len(selected),"siblings_total":len(sibs),"content_bytes":len(raw),"processed_tokens":budget}
def features(row):
    k,p,s,d=components(row)
    # Shape-only features; target type, document id, held outcomes excluded.
    return [math.log1p(len(k))/8,math.log1p(len(p))/8,math.log1p(len(s))/8,math.log1p(sum(map(len,s)))/10,math.log1p(max(map(len,s),default=0))/8,math.log1p(d)/5]
def freeze(registry):
    need(native.sha256_file(PARENT)==PARENT_SHA,"PARENT")
    data={k:[] for k in original.PINS};sources=[];seen=set()
    for group,paths in original.PINS.items():
        for path,pin in paths.items():
            raw=(registry/path).read_bytes()
            need(original.blob(raw)==pin and len(raw)<500000,"SOURCE_PIN")
            doc=original.parse(raw);ch=original.sha(original.encode(doc).encode())
            need(ch not in seen,"DUPLICATE");seen.add(ch)
            rows=original.fields(doc)
            for r in rows:
                need(original.kind(original.resolve(doc,r["pointer"]))==r["type"],"POINTER")
                r["document"]=path
                for b in BUDGETS:pack(r,b)
            data[group].extend(rows);sources.append({"path":path,"blob":pin,"canonical_sha256":ch,"split":group,"fields":len(rows)})
    keys={r["key"] for r in data["train"]}
    for rows in data.values():
        for r in rows:r["key_seen"]=r["key"] in keys
    contract=native.contract_identity(native.DEFAULT_ANCHOR)
    cm=read("runtime/corpus/corpus_manifest.json")
    need(cm["evaluation_contract_sha256"]==contract["contract_sha256"] and cm["anchor_is_training_source"] is False,"PROTECTED_CONTRACT")
    plan=t.seal({"schema":"janus.adaptive_context.r311u.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parent":PARENT_SHA,"sources":sources,"data_sha256":t.digest(data),"budgets":list(BUDGETS),"classifier_updates":CLASS_STEPS,"policy_updates":POLICY_STEPS,"price":PRICE,"seed":SEED,"policy_features":6,"policy_target":"actual per-budget development CE plus normalized processed-token price","evaluation_contract":contract,"holdout_sha256":native.sha256_file(Path("runtime/corpus/holdout.txt")),"anchor_sha256":native.sha256_file(Path(native.DEFAULT_ANCHOR)),"scope":"historical R1.2 split already inspected; dev trains budget policy, held is diagnostic only; no relaxation of MAAT","authority":False})
    write("field-evidence.json",data);write("plan.json",plan);print("R311U_FROZEN",plan["sha256"],flush=True)
def execute():
    plan=read(ROOT/"plan.json");data=read(ROOT/"field-evidence.json")
    need(t.verified(plan) and plan["run"]==os.environ["GITHUB_RUN_ID"] and plan["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and plan["parent"]==native.sha256_file(PARENT)==PARENT_SHA and plan["data_sha256"]==t.digest(data) and plan["budgets"]==list(BUDGETS) and plan["classifier_updates"]==CLASS_STEPS and plan["policy_updates"]==POLICY_STEPS and plan["price"]==PRICE and plan["seed"]==SEED,"PLAN")
    need(plan["holdout_sha256"]==native.sha256_file(Path("runtime/corpus/holdout.txt")) and plan["anchor_sha256"]==native.sha256_file(Path(native.DEFAULT_ANCHOR)),"EVAL_BIND")
    torch.set_num_threads(2);torch.manual_seed(SEED);rng=random.Random(SEED)
    base,_=native.load_checkpoint(PARENT,expected_sha256=PARENT_SHA);need(base.config.context_length>=max(BUDGETS),"NATIVE_CONTEXT")
    before={k:v.detach().clone() for k,v in base.state_dict().items()}
    model=original.Candidate(base,True)
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.0003)
    train=data["train"];losses=[];train_tokens=0;start=time.monotonic_ns()
    for step in range(CLASS_STEPS):
        b=BUDGETS[step%len(BUDGETS)]
        rows=rng.choices(train,k=8)
        x=torch.tensor([pack(r,b)[0] for r in rows]);y=torch.tensor([r["type"] for r in rows])
        model.train();z=model(x);loss=F.cross_entropy(z,y)
        native.maat_guarded_step(model,opt,z,loss,step+1);losses.append(float(loss.detach()));train_tokens+=x.numel()
    classifier_ns=time.monotonic_ns()-start
    model.eval()
    def observe(rows,choices,legacy=False):
        # Group by actual tensor length; record measured total classifier time.
        out=torch.empty((len(rows),len(original.TYPES)));meta=[None]*len(rows);start=time.monotonic_ns()
        with torch.inference_mode():
            for b in sorted(set(choices)):
                ids=[i for i,v in enumerate(choices) if v==b]
                for j in range(0,len(ids),8):
                    ix=ids[j:j+8];xs=[]
                    for i in ix:
                        if legacy:
                            xs.append(original.tensor(rows[i],"structure"))
                            k,p,s,_=components(rows[i])
                            meta[i]={"key_full":len(ByteTokenizer.encode(original.encode(rows[i]["key"]),eos=True))<=32,"parent_full":None,"siblings_retained":None,"siblings_total":len(s),"processed_tokens":96}
                        else:
                            x,m=pack(rows[i],b);xs.append(x);meta[i]=m
                    z=model(torch.tensor(xs));need(torch.isfinite(z).all().item(),"LOGITS")
                    out[ix]=torch.softmax(z,-1)
        return out,meta,time.monotonic_ns()-start
    dev=data["dev"];dy=torch.tensor([r["type"] for r in dev]);dev_probs=[];dev_cost=0
    for b in BUDGETS:
        prob,_,ns=observe(dev,[b]*len(dev));dev_probs.append(prob);dev_cost+=ns
    targets=torch.stack([-v[torch.arange(len(dev)),dy].clamp_min(1e-12).log()+PRICE*b/max(BUDGETS) for b,v in zip(BUDGETS,dev_probs)],dim=1)
    x=torch.tensor([features(r) for r in dev],dtype=torch.float32)
    torch.manual_seed(SEED+1);policy=nn.Sequential(nn.Linear(6,8),nn.Tanh(),nn.Linear(8,len(BUDGETS)))
    po=torch.optim.AdamW(policy.parameters(),lr=.01);prng=random.Random(SEED+1);pl=[];start=time.monotonic_ns()
    for step in range(POLICY_STEPS):
        ids=prng.choices(range(len(dev)),k=32);z=policy(x[ids]);loss=F.smooth_l1_loss(z,targets[ids])
        native.maat_guarded_step(policy,po,z,loss,step+1);pl.append(float(loss.detach()))
    policy_ns=time.monotonic_ns()-start
    policy.eval()
    # Freeze policy and fixed development-best comparator before held inference.
    best=BUDGETS[int(targets.mean(0).argmin())]
    candidate=ROOT/"candidate.pt"
    torch.save({"parent":PARENT_SHA,"adapter":model.model.adapter.state_dict(),"head":model.head.state_dict(),"policy":policy.state_dict(),"plan_sha256":plan["sha256"],"authority":False},candidate)
    policy_frozen=t.seal({"schema":"janus.adaptive_context.r311u.policy.v1","plan_sha256":plan["sha256"],"candidate_sha256":native.sha256_file(candidate),"fixed_dev_best":best,"dev_target_means":targets.mean(0).tolist(),"policy_parameters":sum(v.numel() for v in policy.parameters()),"authority":False})
    write("policy-frozen.json",policy_frozen)
    held=data["held"];hy=torch.tensor([r["type"] for r in held])
    start=time.monotonic_ns()
    with torch.inference_mode():pred=policy(torch.tensor([features(r) for r in held]));need(torch.isfinite(pred).all().item(),"POLICY_FINITE");chosen=[BUDGETS[i] for i in pred.argmin(-1).tolist()]
    routing_ns=time.monotonic_ns()-start
    rule=[]
    for r in held:
        rule.append(next((b for b in BUDGETS if all(pack(r,b)[1][v] for v in ("key_full","parent_full"))),max(BUDGETS)))
    results={};details={}
    def evaluate(name,choices,legacy=False):
        prob,meta,ns=observe(held,choices,legacy)
        nll=-prob[torch.arange(len(held)),hy].clamp_min(1e-12).log()
        m=original.metrics(prob,held)
        m.update({"mean_budget":sum(choices)/len(choices),"processed_tokens":sum(choices),"budget_counts":{str(b):choices.count(b) for b in BUDGETS},"classifier_wall_ns":ns,"routing_wall_ns":routing_ns if name=="LEARNED" else None,"mean_objective":float((nll+PRICE*torch.tensor(choices)/max(BUDGETS)).mean()),"key_full_count":sum(v["key_full"] for v in meta),"parent_full_count":sum(v["parent_full"] is True for v in meta) if not legacy else None,"siblings_retained":sum(v["siblings_retained"] for v in meta) if not legacy else None})
        results[name]=m
        details[name]=[{"document":r["document"],"pointer":r["pointer"],"budget":b,"predicted":int(z),"true":r["type"],"nll":float(l),"coverage":v} for r,b,z,l,v in zip(held,choices,prob.argmax(-1),nll,meta)]
    for b in BUDGETS:evaluate("FIXED_"+str(b),[b]*len(held))
    evaluate("FIXED_DEV_BEST",[best]*len(held));evaluate("RULE",rule);evaluate("LEARNED",chosen);evaluate("LEGACY_SUFFIX_OOD",[96]*len(held),True)
    need(all(torch.equal(v,base.state_dict()[k]) for k,v in before.items()) and native.sha256_file(PARENT)==PARENT_SHA,"BACKBONE_MUTATED")
    hold=native.tokens("runtime/corpus/holdout.txt");anchor=native.tokens(native.DEFAULT_ANCHOR)
    def protected(m):
        return [native.eval_loss(m,stream,plan["evaluation_contract"][k]["batches"],plan["evaluation_contract"][k]["batch_size"],plan["evaluation_contract"][k]["seed"]) for k,stream in (("adaptive",hold),("anchor",anchor))]
    orig=protected(base);after=protected(model.model)
    gate=native.promotion_gate(candidate_loss=after[0],incumbent_loss=orig[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=orig[1])
    out=t.seal({"schema":"janus.adaptive_context.r311u.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"policy_sha256":policy_frozen["sha256"],"field_counts":{k:len(v) for k,v in data.items()},"document_counts":{k:len({r["document"] for r in v}) for k,v in data.items()},"train_class_counts":{original.TYPES[k]:sum(r["type"]==k for r in train) for k in range(len(original.TYPES))},"classifier_updates":len(losses),"policy_updates":len(pl),"classifier_loss":losses,"policy_loss":pl,"classifier_training_ns":classifier_ns,"policy_training_ns":policy_ns,"development_measurement_ns":dev_cost,"classifier_train_tokens":train_tokens,"results":results,"details":details,"protected_before":orig,"protected_candidate":after,"original_maat_gate":gate,"base_frozen":True,"authority":False,"confirmed_capability":None,"gs_delta":0,"scope":"historical masked JSON type pilot; actual observations, no invented labels; cost penalty token proxy, not full lifecycle economics; legacy suffix evaluation distribution shift; no admission"})
    write("observation.json",out)
    print("R311U_RESULT",json.dumps({"sha256":out["sha256"],"classifier_updates":len(losses),"policy_updates":len(pl),"policy_parameters":policy_frozen["policy_parameters"],"fixed_dev_best":best,"original_maat_gate":gate["promote"],"results":{k:{x:v[x] for x in ("accuracy","balanced_accuracy","mean_budget","mean_objective","processed_tokens","budget_counts","parent_full_count","key_full_count","classifier_wall_ns","routing_wall_ns")} for k,v in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze(Path(sys.argv[2]))
    elif sys.argv[1]=="execute":execute()
    else:raise ValueError("MODE")
