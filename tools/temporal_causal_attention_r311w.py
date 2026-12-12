"""R3.11W: frozen representation, class-aware readout, matched context masking.
Real source-pinned fields. Masking effects are model-specific, not truth or proof.
"""
import json,os,sys,random,math,time,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as native
from janus_model.model import ByteTokenizer
from tools import json_structural_intelligence_r12 as orig
from tools import temporal_adaptive_context_r311u as u
from tools import temporal_contextual_intelligence_r311v as v
ROOT=Path("runtime/causal-attention-r311w")
PARENT=Path("runtime/r311u-parent.pt")
CHANNELS=("key","parent","depth","siblings")
SEED=1337
STEPS=12
BATCH=32
WINDOW=128
MASK=63
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(name,x):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(x)+b"\n")
def views(row):
    # Reconstruct original R311U packing, then check byte-for-byte equality.
    key,parent,sibs,depth=u.components(row)
    cap=WINDOW-(len(b"K=;P=;D=;S=;O=")+len(str(depth))+len(str(len(sibs)))+4)
    kc=min(len(key),max(5,cap//3));pc=min(len(parent),max(5,cap//3))
    spare=cap-kc-pc
    extra=min(len(key)-kc,spare);kc+=extra;spare-=extra
    extra=min(len(parent)-pc,spare);pc+=extra;spare-=extra
    selected=[]
    for val in sibs:
        add=len(val)+(1 if selected else 0)
        if add<=spare:selected.append(val);spare-=add
    parts=(("key",b"K=",u.clip(key,kc) if len(key)>kc else key),("parent",b";P=",u.clip(parent,pc) if len(parent)>pc else parent),("depth",b";D=",str(depth).encode()),("siblings",b";S=",b",".join(selected)))
    raw=b"";spans={}
    for name,label,payload in parts:
        raw+=label;spans[name]=list(range(len(raw),len(raw)+len(payload)));raw+=payload
    raw+=b";O="+str(len(sibs)-len(selected)).encode()
    full,meta=u.pack(row,WINDOW)
    pad=WINDOW-len(raw)-1
    need(full==[ByteTokenizer.BOS]*pad+list(raw)+[ByteTokenizer.EOS],"PACK_REPLAY")
    spans={k:[i+pad for i in inds if full[i+pad]!=MASK] for k,inds in spans.items()}
    result={"FULL":full};audit={}
    for name in CHANNELS:
        a=spans[name];others=[i for k,inds in spans.items() if k!=name for i in inds]
        z=full.copy()
        for i in a:z[i]=MASK
        result[name]=z
        seed=int(hashlib.sha256((row["document"]+"\0"+row["pointer"]+"\0"+name).encode()).hexdigest()[:16],16)
        if a and len(others)>=len(a):
            b=random.Random(seed).sample(others,len(a));w=full.copy()
            for i in b:w[i]=MASK
            result[name+"_CONTROL"]=w
            audit[name]={"target_bytes":len(a),"control_bytes":len(b),"matched":True}
        else:audit[name]={"target_bytes":len(a),"control_bytes":0,"matched":False}
    return result,audit,meta
def freeze(archive,registry):
    p,d,o=v.source_archive(archive)
    need(native.sha256_file(PARENT)==u.PARENT_SHA,"PARENT")
    for source in p["sources"]:
        name=source["path"];raw=(registry/name).read_bytes()
        need(orig.blob(raw)==orig.PINS[source["split"]][name]==source["blob"],"SOURCE_PIN")
        doc=orig.parse(raw);actual={q["pointer"]:q for q in orig.fields(doc)}
        subset=[q for q in d[source["split"]] if q["document"]==name]
        need(len(subset)==len(actual),"SOURCE_COUNT")
        for q in subset:
            a=actual[q["pointer"]];need(all(a[k]==q[k] for k in ("key","context","type","path_pattern")) and orig.kind(orig.resolve(doc,q["pointer"]))==q["type"],"POINTER_BIND")
    feasible={}
    held_out={}
    for group,rows in d.items():
        feasible[group]=[];held_out[group]=[]
        for i,row in enumerate(rows):
            route=v.evidence_floor(row,WINDOW)
            if route["window"]==WINDOW:
                views(row);feasible[group].append(i)
            else:held_out[group].append(i)
    train=[d["train"][i] for i in feasible["train"]]
    support=Counter(q["type"] for q in train)
    need(len(support)>=2 and len(train)>=BATCH,"TRAIN_SUPPORT")
    rng=random.Random(SEED)
    schedule=[rng.choices(range(len(train)),k=BATCH) for _ in range(STEPS)]
    plan=t.seal({"schema":"janus.causal_attention.r311w.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source_plan":p["sha256"],"source_observation":o["sha256"],"source_archive_sha256":v.ZIP_SHA,"data_sha256":t.digest(d),"parent":u.PARENT_SHA,"window":WINDOW,"channels":list(CHANNELS),"mask_byte":MASK,"eligible_indices":feasible,"overflow_indices":held_out,"train_support":{str(k):n for k,n in support.items()},"schedule":schedule,"seed":SEED,"steps_each":STEPS,"arms":["CE","CLASS_BALANCED"],"lr":.003,"authority":False,"scope":"historical field-type development; frozen native representation, 24 readout updates only; no calibration or fresh independent exam"})
    write("plan.json",plan);print("R311W_FROZEN",plan["sha256"],flush=True)
def execute(archive):
    p,d,o=v.source_archive(archive);f=read(ROOT/"plan.json")
    need(t.verified(f) and f["run"]==os.environ["GITHUB_RUN_ID"] and f["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and f["source_plan"]==p["sha256"] and f["source_observation"]==o["sha256"] and f["data_sha256"]==t.digest(d) and f["parent"]==native.sha256_file(PARENT)==u.PARENT_SHA and f["steps_each"]==STEPS and f["window"]==WINDOW and f["mask_byte"]==MASK and f["seed"]==SEED and len(f["schedule"])==STEPS,"PLAN")
    torch.set_num_threads(2);torch.manual_seed(SEED)
    base,_=native.load_checkpoint(PARENT,expected_sha256=u.PARENT_SHA)
    base.requires_grad_(False);base.eval()
    need(base.config.context_length>=WINDOW,"WINDOW")
    old={k:x.clone() for k,x in base.state_dict().items()}
    def encode(xs):
        start=time.monotonic_ns();all_h=[]
        with torch.no_grad():
            for j in range(0,len(xs),8):
                idx=torch.tensor(xs[j:j+8],dtype=torch.long);n=idx.shape[1]
                h=base.token(idx)+base.pos(torch.arange(n))[None,:,:]
                mask=torch.triu(torch.full((n,n),float("-inf")),diagonal=1)
                h=base.norm(base.blocks(h,mask=mask))[:,-1,:]
                need(torch.isfinite(h).all().item(),"FEATURE_FINITE");all_h.append(h)
        return torch.cat(all_h),time.monotonic_ns()-start
    train=[d["train"][i] for i in f["eligible_indices"]["train"]]
    held=[d["held"][i] for i in f["eligible_indices"]["held"]]
    ty=torch.tensor([r["type"] for r in train]);hy=torch.tensor([r["type"] for r in held])
    support=Counter(ty.tolist())
    need({str(k):n for k,n in support.items()}==f["train_support"],"SUPPORT")
    tv=[views(r)[0]["FULL"] for r in train]
    vv=[views(r) for r in held]
    th,train_ns=encode(tv);hh,held_ns=encode([q[0]["FULL"] for q in vv])
    variant={}
    for channel in CHANNELS:
        ids=[i for i,q in enumerate(vv) if q[1][channel]["target_bytes"]>0]
        if ids:
            h,ns=encode([vv[i][0][channel] for i in ids]);variant[channel]=(ids,h,ns)
        ids=[i for i,q in enumerate(vv) if q[1][channel]["matched"]]
        if ids:
            h,ns=encode([vv[i][0][channel+"_CONTROL"] for i in ids]);variant[channel+"_CONTROL"]=(ids,h,ns)
    restored,restore_ns=encode([q[0]["FULL"] for q in vv])
    need(torch.equal(hh,restored),"RESTORE_FEATURE_DRIFT")
    keys=defaultdict(Counter);paths=defaultdict(Counter);prior=Counter()
    for q in train:keys[q["key"]][q["type"]]+=1;paths[q["path_pattern"]][q["type"]]+=1;prior[q["type"]]+=1
    def baseline(mode):
        probs=[]
        for q in held:
            c=keys.get(q["key"],prior) if mode!="PRIOR" else prior
            if mode=="PATH":c=paths.get(q["path_pattern"],c)
            z=torch.tensor([c[k]+.5 for k in range(len(orig.TYPES))]);probs.append(z/z.sum())
        return orig.metrics(torch.stack(probs),held)
    baselines={m:baseline(m) for m in ("PRIOR","KEY","PATH")}
    weights=torch.tensor([1/math.sqrt(support[k]) if support[k] else 0. for k in range(len(orig.TYPES))]);weights=weights/weights[weights>0].mean()
    results={};details={}
    for arm in f["arms"]:
        torch.manual_seed(SEED);head=nn.Linear(base.config.d_model,len(orig.TYPES))
        opt=torch.optim.AdamW(head.parameters(),lr=f["lr"]);losses=[];start=time.monotonic_ns()
        for ids in f["schedule"]:
            z=head(th[ids]);loss=F.cross_entropy(z,ty[ids],weight=weights if arm=="CLASS_BALANCED" else None)
            native.maat_guarded_step(head,opt,z,loss,len(losses)+1);losses.append(float(loss.detach()))
        ns=time.monotonic_ns()-start;head.eval()
        with torch.no_grad():
            logits=head(hh);pr=logits.softmax(-1);correct=pr.argmax(-1)==hy;loss_full=F.cross_entropy(logits,hy,reduction="none")
            need(torch.equal(logits,head(restored)),"RESTORE_LOGIT_DRIFT")
            result={"metrics":orig.metrics(pr,held),"prediction_histogram":dict(Counter(str(x) for x in pr.argmax(-1).tolist())),"updates":len(losses),"train_wall_ns":ns,"losses":losses,"head_parameters":sum(x.numel() for x in head.parameters()),"channels":{}}
            for c in CHANNELS:
                if c not in variant:continue
                ids,h,wall=variant[c];z=head(h);l=F.cross_entropy(z,hy[ids],reduction="none");hit=z.argmax(-1)==hy[ids]
                delta=l-loss_full[ids];target_by_id={i:(float(dl),bool(ok)) for i,dl,ok in zip(ids,delta,hit)}
                row={"n":len(ids),"mean_delta_nll":float(delta.mean()),"lost_correct":int((correct[ids]&~hit).sum()),"gained_correct":int((~correct[ids]&hit).sum()),"target_forward_ns":wall,"matched":None}
                pair=c+"_CONTROL"
                if pair in variant:
                    ix,ch,wall=variant[pair];cz=head(ch);cl=F.cross_entropy(cz,hy[ix],reduction="none");cd=cl-loss_full[ix]
                    diff=[target_by_id[i][0]-float(value) for i,value in zip(ix,cd)]
                    groups=defaultdict(list)
                    for i,value in zip(ix,diff):groups[held[i]["document"]].append(value)
                    row["matched"]={"n":len(ix),"mean_target_minus_control_delta_nll":sum(diff)/len(diff),"per_document":{k:{"n":len(a),"mean":sum(a)/len(a)} for k,a in groups.items()},"control_forward_ns":wall,"scope":"equal changed byte count, other structural content, not proven irrelevant"}
                    details[arm+":"+c]=[{"document":held[i]["document"],"pointer":held[i]["pointer"],"target_delta_nll":target_by_id[i][0],"control_delta_nll":float(value),"full_correct":bool(correct[i]),"target_correct":target_by_id[i][1],"target_bytes":vv[i][1][c]["target_bytes"]} for i,value in zip(ix,cd)]
                result["channels"][c]=row
        dest=ROOT/(arm.lower()+".pt");torch.save({"parent":u.PARENT_SHA,"head":head.state_dict(),"plan_sha256":f["sha256"],"authority":False},dest);result["candidate_sha256"]=native.sha256_file(dest);results[arm]=result
    need(all(torch.equal(x,base.state_dict()[k]) for k,x in old.items()) and native.sha256_file(PARENT)==u.PARENT_SHA,"BASE_MUTATION")
    out=t.seal({"schema":"janus.causal_attention.r311w.observation.v1","run":f["run"],"attempt":f["attempt"],"plan_sha256":f["sha256"],"train_fields":len(train),"held_fields":len(held),"overflow_held":len(f["overflow_indices"]["held"]),"train_support":f["train_support"],"unsupported_types":[orig.TYPES[k] for k in range(len(orig.TYPES)) if k not in support],"baselines":baselines,"arms":results,"details":details,"gradient_updates":sum(x["updates"] for x in results.values()),"base_frozen":True,"restored_logits_exact":True,"feature_cost_ns":{"train":train_ns,"held":held_ns,"restore":restore_ns},"native_language_route_changed":False,"original_maat_admission":None,"semantic_sufficiency":None,"causal_capability":None,"authority":False,"gs_delta":0,"scope":"readout diagnostic; masked interventions on historical fields, not learned attention, matched mask size is not a semantic placebo; no production promotion"})
    write("observation.json",out)
    print("R311W_RESULT",json.dumps({k:out[k] for k in ("sha256","train_fields","held_fields","overflow_held","train_support","unsupported_types","gradient_updates","base_frozen","restored_logits_exact")}|{"baselines":{k:{"accuracy":a["accuracy"],"balanced_accuracy":a["balanced_accuracy"]} for k,a in baselines.items()},"arms":{k:{"accuracy":a["metrics"]["accuracy"],"balanced_accuracy":a["metrics"]["balanced_accuracy"],"prediction_histogram":a["prediction_histogram"],"channels":a["channels"]} for k,a in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="freeze":freeze(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=="execute":execute(Path(sys.argv[2]))
    else:raise ValueError("MODE")
