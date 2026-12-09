"""R2.5E: protected native semantic source matching, not downstream causal utility."""
from __future__ import annotations
import argparse,collections,hashlib,html,json,math,os,random,re,subprocess,time
from pathlib import Path
from urllib.parse import urlsplit
from tools.beetle_runtime_consumer import triage,STATUS
ROOT=Path("runtime/r25e"); HIST=Path("beetle-history")
PIN="c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
CK=Path("janus_model/checkpoints/promoted.pt")
CKSHA="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
SPLITS={"train":(1,52,160,48),"validation":(53,65,48,16),"test":(66,86,64,24)}
SEEDS=[11,23,37]; RANK=8; STEPS=240; BATCH=16; LR=.003
def req(ok,msg):
    if not ok: raise ValueError(msg)
def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    with p.open("x",encoding="utf-8") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    return sha(p.read_bytes())
def normal(s):return " ".join(html.unescape(s).split())
def words(s):return set(re.findall(r"[a-z0-9]{3,}",s.casefold()))
def slot(s,n):
    b=s.encode()[:n].decode("utf-8",errors="ignore").encode()
    return (b+b" "*(n-len(b))).decode()
def source_url(s):
    u=urlsplit(s);p=u.path.rstrip("/")
    if u.hostname in ("arxiv.org","www.arxiv.org","export.arxiv.org"):
        p=re.sub(r"v[0-9]+$","",p.replace("/pdf/","/abs/").removesuffix(".pdf"))
    return (u.hostname or "").lower()+p
def identity(i):
    t=normal(i.get("title") or "");s=normal(i.get("summary") or "")
    u=source_url(i.get("url") or "")
    return {("url",u),("title",t.casefold()),("summary",sha(s.casefold().encode())),("candidate",i.get("candidate_id",""))}
def clean_summary(i):
    t=normal(i.get("title") or "");s=normal(i.get("summary") or "")
    if s.casefold().startswith(t.casefold()):s=s[len(t):].lstrip(" :-|.")
    return s
def overlap(t,s):
    a,b=words(t),words(s)
    return len(a&b)/max(1,len(a))
def prompt(t,s):return "T:"+slot(t,36)+"\nS:"+slot(s,70)+"\nMatch Y/N:"
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    req(subprocess.check_output(["git","-C",str(HIST),"rev-parse","HEAD"],text=True).strip()==PIN,"PIN")
    req(sha(CK.read_bytes())==CKSHA,"CHECKPOINT")
    base=HIST/"data/beetle-runtime";inbox=HIST/"data/beetle-inbox/batches"
    receipts=sorted((read(p),p) for p in []) # no fabricated observations
    receipts=[(read(p),p) for p in (base/"receipts").glob("*.json")]
    receipts.sort(key=lambda q:q[0]["sequence"])
    req([r["sequence"] for r,p in receipts]==list(range(1,109)),"RECEIPT_SEQUENCE")
    packets={}; history=[]
    for r,p in receipts:
        seq=r["sequence"];bid=r["batch_id"];raw=(inbox/(bid+".json")).read_bytes()
        rr=(base/"results"/(bid+".json")).read_bytes();result=json.loads(rr)
        req(sha(raw)==r["input_sha256"]==result["input_sha256"] and sha(rr)==r["result_sha256"],"RECEIPT_CONTENT")
        req(r["status"]==result["status"]==STATUS and r["authority_delta"]==0 and result["sequence"]==seq and result["batch_id"]==bid,"RECEIPT_SCOPE")
        packet=json.loads(raw)
        entry={"batch_id":bid,"sequence":seq,"sha256":sha(raw)}
        req(triage(packet,entry,r["processor_sha256"])==result,"ORIGINAL_TRIAGE_REPLAY")
        packets[seq]=packet["items"];history.append({"sequence":seq,"batch":bid,"input_sha256":sha(raw),"receipt_sha256":sha(p.read_bytes())})
    reserved=set()
    for seq in range(87,109):
        for i in packets[seq]:reserved.update(identity(i))
    used=set(reserved); counts={}; allsets={}; exclusions=collections.Counter()
    for name,(lo,hi,cap,minn) in SPLITS.items():
        rows=[]
        for seq in range(lo,hi+1):
            for i in packets[seq]:
                if len(rows)>=cap:break
                t=normal(i.get("title") or "");s=clean_summary(i)
                if len(t.encode())<20 or len(s.encode())<70 or not i.get("candidate_id") or not i.get("url"):
                    exclusions["short_or_missing"]+=1;continue
                if i.get("epistemic_status")!="DISCOVERY_INBOX__UNVERIFIED__NO_PROOF_AUTHORITY":
                    exclusions["scope"]+=1;continue
                keys=identity(i)
                if keys&used:
                    exclusions["duplicate_or_prior_holdout"]+=1;continue
                # reserve visible title/summary bytes as well, to prevent input collisions across splits
                keys|={("title_slot",slot(t,36).casefold()),("summary_slot",slot(s,70).casefold())}
                if keys&used:
                    exclusions["visible_duplicate"]+=1;continue
                used.update(keys)
                rows.append({"sequence":seq,"candidate_id":i["candidate_id"],"context_id":i["context_id"],"url":i["url"],
                             "title":t,"summary":s,"title_slot":slot(t,36),"summary_slot":slot(s,70),
                             "source_summary_sha256":sha((i.get("summary") or "").encode()),
                             "source_status":i["epistemic_status"],"source_batch_sha256":history[seq-1]["input_sha256"]})
            if len(rows)>=cap:break
        allsets[name]=rows;counts[name]=len(rows)
    eligible=all(counts[n]>=v[3] for n,v in SPLITS.items())
    datasets={}
    if eligible:
        for name,src in allsets.items():
            pairs=[]
            for i,r in enumerate(src):
                negatives=[q for q in src if q["candidate_id"]!=r["candidate_id"] and q["summary_slot"]!=r["summary_slot"]]
                neg=min(negatives,key=lambda q:(-overlap(r["title_slot"],q["summary_slot"]),q["candidate_id"]))
                pairs.append({"id":r["candidate_id"],"source":r,"negative_id":neg["candidate_id"],"negative_summary":neg["summary_slot"],
                    "positive_prompt":prompt(r["title"],r["summary"]),"negative_prompt":prompt(r["title"],neg["summary_slot"]),
                    "blank_prompt":prompt(r["title"],"")})
            file=ROOT/(name+".json");datasets[name]={"sha256":write(file,pairs),"pairs":len(pairs)}
        allprompts=[]
        for n in SPLITS:
            ps={p[k] for p in read(ROOT/(n+".json")) for k in ("positive_prompt","negative_prompt")}
            req(not any(ps&q for q in allprompts),"CROSS_SPLIT_PROMPT");allprompts.append(ps)
    plan={"schema":"janus.r25e.semantic_plan.v1","run_id":os.getenv("GITHUB_RUN_ID"),"source_pin":PIN,"checkpoint_sha256":CKSHA,
          "source_counts":counts,"eligible":eligible,"datasets":datasets,"excluded_source_identity_keys":len(reserved),
          "excluded_sequences":[87,108],"exclusions":dict(exclusions),"history_sha256":write(ROOT/"history.json",history),
          "labels":"source identity correspondence, not truth or utility","rank":RANK,"steps":STEPS,"seeds":SEEDS}
    plan["seal"]=sha(canonical(plan));write(ROOT/"plan.json",plan)
    print("R25E_PLAN",json.dumps(plan,sort_keys=True),flush=True)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("eligible="+str(eligible).lower()+"\n")
    if not eligible:write(ROOT/"result.json",{"status":"HOLD_INSUFFICIENT_DISJOINT_REAL_SOURCES","counts":counts,"training":False,"GS_delta_awarded":0})
def load_plan():
    p=read(ROOT/"plan.json");h=p.pop("seal");req(sha(canonical(p))==h,"PLAN_HASH")
    req(p["eligible"] and p["run_id"]==os.getenv("GITHUB_RUN_ID"),"PLAN_BINDING")
    return p,h
def dataset(p,name):
    f=ROOT/(name+".json");req(sha(f.read_bytes())==p["datasets"][name]["sha256"],"DATASET_HASH")
    return read(f)
def runtime():
    import torch
    from janus_model.model import ByteTokenizer,parameter_count
    from janus_model.train_registry import load_checkpoint
    torch.set_num_threads(1);torch.manual_seed(1337);torch.use_deterministic_algorithms(True)
    model,_=load_checkpoint(CK,expected_sha256=CKSHA);model.eval()
    for param in model.parameters():param.requires_grad_(False)
    req(model.config.context_length==128,"CONTEXT")
    return torch,model,ByteTokenizer,parameter_count(model)
def features(torch,model,tok,prompts):
    H=[];Z=[]
    with torch.no_grad():
        for i in range(0,len(prompts),16):
            part=prompts[i:i+16];xs=[tok.encode(s,bos=True) for s in part]
            req(len(set(map(len,xs)))==1 and len(xs[0])<=128,"CONTEXT_LENGTH")
            captured=[]
            def hook(m,a,out):captured.append(out[:,-1,:].detach().clone())
            h=model.norm.register_forward_hook(hook)
            try:logits,_=model(torch.tensor(xs,dtype=torch.long))
            finally:h.remove()
            req(len(captured)==1,"NATIVE_HIDDEN")
            H.append(captured[0]);Z.append(logits[:,-1,[ord("N"),ord("Y")]].detach())
    return torch.cat(H),torch.cat(Z)
def pack(torch,model,tok,rows,blank=False):
    pp=[p["blank_prompt"] if blank else p[k] for p in rows for k in ("positive_prompt","negative_prompt")]
    h,z=features(torch,model,tok,pp);y=torch.tensor([1,0]*len(rows))
    return h,z,y
def adapter(torch,seed,d):
    torch.manual_seed(seed)
    m=torch.nn.Sequential(torch.nn.Linear(d,RANK,bias=False),torch.nn.Linear(RANK,2,bias=False))
    torch.nn.init.normal_(m[0].weight,0,.02);torch.nn.init.zeros_(m[1].weight)
    return m
def tensorhash(m):
    return sha(b"".join(t.detach().cpu().contiguous().numpy().tobytes() for t in m.state_dict().values()))
def metrics(torch,logits,y):
    import torch.nn.functional as F
    ok=(logits.argmax(1)==y);loss=F.cross_entropy(logits,y,reduction="none")
    return {"accuracy":float(ok.float().mean()),"correct":int(ok.sum()),"paired_correct":int(ok.reshape(-1,2).all(1).sum()),
            "pairs":len(y)//2,"nll":float(loss.mean()),"correct_items":ok.tolist()}
def train():
    import copy
    p,seal=load_plan();torch,model,tok,params=runtime()
    train_rows=dataset(p,"train");val_rows=dataset(p,"validation")
    actual=pack(torch,model,tok,train_rows);actual_v=pack(torch,model,tok,val_rows)
    blank=pack(torch,model,tok,train_rows,True);blank_v=pack(torch,model,tok,val_rows,True)
    # Old production scorer's exact diagnostic output; adapter is only used on explicit specialist route.
    from janus_model.decision import continuation_avg_nll
    old_prompt="\nCHOICE="
    with torch.no_grad():old_before=[continuation_avg_nll(model,old_prompt,k) for k in ("NO_ACTION","PROTECT_MODULE_AUTHORITY_CONTRACT")]
    results=[]
    for seed in SEEDS:
        for arm,data,val in (("semantic",actual,actual_v),("title_only",blank,blank_v)):
            h,z,y=data;vh,vz,vy=val;m=adapter(torch,seed,h.shape[1]);initial=tensorhash(m)
            opt=torch.optim.AdamW(m.parameters(),lr=LR);rng=torch.Generator().manual_seed(seed)
            best=float("inf");saved=None;best_step=0;losses=[]
            start=time.perf_counter()
            for step in range(1,STEPS+1):
                idx=torch.randint(0,len(y),(BATCH,),generator=rng)
                opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(z[idx]+m(h[idx]),y[idx])
                req(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
                if step==1 or step%20==0:
                    with torch.no_grad():v=float(torch.nn.functional.cross_entropy(vz+m(vh),vy))
                    losses.append({"step":step,"train":float(loss.detach()),"validation":v})
                    if v<best:best=v;saved=copy.deepcopy(m.state_dict());best_step=step
            m.load_state_dict(saved);trained=tensorhash(m);req(initial!=trained,"UNCHANGED_ADAPTER")
            path=ROOT/f"{arm}-{seed}.pt";torch.save(m.state_dict(),path)
            results.append({"arm":arm,"seed":seed,"initial_tensor_sha256":initial,"trained_tensor_sha256":trained,
                 "file":path.name,"file_sha256":sha(path.read_bytes()),"steps":STEPS,"best_step":best_step,"validation_nll":best,
                 "trainable_parameters":sum(q.numel() for q in m.parameters()),"seconds":time.perf_counter()-start,"losses":losses})
    with torch.no_grad():old_after=[continuation_avg_nll(model,old_prompt,k) for k in ("NO_ACTION","PROTECT_MODULE_AUTHORITY_CONTRACT")]
    req(old_before==old_after and sha(CK.read_bytes())==CKSHA,"PARENT_RETENTION")
    # lexical threshold on validation only
    val_scores=[overlap(x["source"]["title_slot"],s) for x in val_rows for s in (x["source"]["summary_slot"],x["negative_summary"])]
    thresholds=sorted(set([0.0,1.01]+val_scores+[x+1e-8 for x in val_scores]))
    def lex(t):return sum((v>=t)==bool(i%2==0) for i,v in enumerate(val_scores))
    threshold=max(thresholds,key=lambda t:(lex(t),-t))
    report={"schema":"janus.r25e.frozen_candidates.v1","plan_sha256":seal,"parent":CKSHA,"native_parameters":params,
            "results":results,"lexical_threshold":threshold,"old_native_scores_before":old_before,"old_native_scores_after":old_after,
            "original_model_parameters_frozen":True,"test_opened_by_trainer":False}
    report["seal"]=sha(canonical(report));write(ROOT/"trained.json",report)
    print("R25E_TRAIN",json.dumps(report,sort_keys=True),flush=True)
def exam():
    p,ph=load_plan();torch,model,tok,params=runtime()
    frozen=read(ROOT/"trained.json");fh=frozen.pop("seal");req(fh==sha(canonical(frozen)) and frozen["plan_sha256"]==ph,"CANDIDATE_FREEZE")
    rows=dataset(p,"test");h,z,y=pack(torch,model,tok,rows);bh,bz,by=pack(torch,model,tok,rows,True)
    # Permute the actual summary slots independently of labels, after freeze.
    texts=[s for x in rows for s in (x["source"]["summary_slot"],x["negative_summary"])]
    rng=random.Random(725);rng.shuffle(texts)
    shuffled=[prompt(x["source"]["title"],texts[2*i+j]) for i,x in enumerate(rows) for j in (0,1)]
    sh,sz=features(torch,model,tok,shuffled)
    base=metrics(torch,z,y);base_blank=metrics(torch,bz,by)
    threshold=frozen["lexical_threshold"]
    lex_pred=[int(overlap(x["source"]["title_slot"],s)>=threshold) for x in rows for s in (x["source"]["summary_slot"],x["negative_summary"])]
    lex_ok=[v==int(t) for v,t in zip(lex_pred,y.tolist())]
    lex={"correct":sum(lex_ok),"paired_correct":sum(lex_ok[i] and lex_ok[i+1] for i in range(0,len(lex_ok),2)),"pairs":len(rows)}
    scores={}
    for r in frozen["results"]:
        f=ROOT/r["file"];req(sha(f.read_bytes())==r["file_sha256"],"CANDIDATE_FILE")
        m=adapter(torch,r["seed"],h.shape[1]);m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True));m.eval()
        req(tensorhash(m)==r["trained_tensor_sha256"],"CANDIDATE_TENSOR")
        with torch.no_grad():
            if r["arm"]=="semantic":
                full=metrics(torch,z+m(h),y);blank=metrics(torch,bz+m(bh),by);sham=metrics(torch,sz+m(sh),y)
                scores.setdefault(r["seed"],{})["semantic"]={"full":full,"blank":blank,"shuffled":sham}
            else:scores.setdefault(r["seed"],{})["title_only"]=metrics(torch,bz+m(bh),by)
    for seed,v in scores.items():
        a=v["semantic"]["full"];b=v["semantic"]["blank"];s=v["semantic"]["shuffled"];t=v["title_only"]
        v["lost_vs_frozen"]=sum(x and not q for x,q in zip(base["correct_items"],a["correct_items"]))
        v["gained_vs_frozen"]=sum(q and not x for x,q in zip(base["correct_items"],a["correct_items"]))
        v["qualified"]=a["paired_correct"]>max(base["paired_correct"],b["paired_correct"],s["paired_correct"],t["paired_correct"],lex["paired_correct"]) and v["lost_vs_frozen"]==0
    from janus_model.extensions import temporal_address as nimb
    ledger=nimb.Ledger()
    g=ledger.append("GENESIS","r25e-frozen-parent",{"parents":[],"checkpoint_sha256":CKSHA,"evidence_sha256":ph,"outcome":"OBSERVED"})
    for r in frozen["results"]:
        ledger.append("FORK",f"r25e-{r['arm']}-{r['seed']}",{"parents":[g["id"]],"checkpoint_sha256":CKSHA,"evidence_sha256":r["file_sha256"],"outcome":"OBSERVED"})
    write(ROOT/"nimb.json",ledger.document());req(nimb.load(ROOT/"nimb.json",ledger.tip).document()==ledger.document(),"NIMB_REPLAY")
    report={"schema":"janus.r25e.semantic_result.v1","run_id":os.getenv("GITHUB_RUN_ID"),"plan_sha256":ph,"trained_sha256":fh,
      "parent":CKSHA,"native_parameters":params,"train_pairs":p["source_counts"]["train"],"validation_pairs":p["source_counts"]["validation"],"test_pairs":len(rows),
      "frozen_semantic":base,"frozen_blank":base_blank,"lexical":lex,"seeds":scores,"qualified_seeds":sum(v["qualified"] for v in scores.values()),
      "actual_adapter_weight_files":len(frozen["results"]),"nimb_replay":True,"nimb_tip":ledger.tip,
      "parent_unchanged":sha(CK.read_bytes())==CKSHA,"old_sample_exact":frozen["old_native_scores_before"]==frozen["old_native_scores_after"],
      "independent_ego_snap":False,"causal_utility_established":False,"production_promotion":False,"paid_calls":0,"GS_delta_awarded":0,
      "scientific_status":"HOLD","limits":["Source title-summary identity matching only; no causal outcome labels.","Historical heldout, not independent prospective custody. Source texts real; task and negative pair construction authored.","Low-rank readout on original hidden states; separate route, not integrated language model LoRA.","No comprehensive old skill or original SAMURAI independent exam."]}
    report["seal"]=sha(canonical(report));write(ROOT/"result.json",report);print("R25E_RESULT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","train","exam"]);a=p.parse_args();{"prepare":prepare,"train":train,"exam":exam}[a.stage]()
