"""One-shot R8.6A1 structural-byte diagnostic of four original native states.
No training, new production authority, retrieval at inference, or broad skill claim.
"""
import gzip,hashlib,json,os,subprocess,time
from collections import Counter
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p
from tools import native_hereditary_optimization_r58 as h
ROOT=h.ROOT
OUT=Path("runtime/r86a")
REG=Path("registry-r86a")
PIN="ae6f9e3305679c1c76e78471a432d3b1ddd593d6"
OLD=("8f545dc50c8e765a65e1b9702e5b37591443943c","b2ad1348090cbab013dba63b7bae9692034b3d9c")
DOCS={
"RESOURCE":("data/JANUS-DEMIURGE-RESOURCE-NERVOUS-SYSTEM-ROADMAP-R83-2026-12-12.json","43f72172ab3da514688a20d4c7a0810f4589b69f"),
"POPULATION":("data/JANUS-DEMIURGE-R7-CONTINUOUS-NEURAL-POPULATION-2026-12-12.json","b0d4ed303b6802ca9b442d343e6504dd196e91d2"),
"MOONLIGHT":("data/JANUS-BEETHOVEN-MOONLIGHT-SONATA-ADAPTIVE-INTELLIGENCE-R1-2026-12-12.json","47413ece5562a05dd11cf5805d205af104db756a"),
"FISH":("data/JANUS-SCOOTER-HOW-MUCH-IS-THE-FISH-RESOURCE-VALUE-R1-2026-12-12.json","4994116f5a5cf86fa52f985054f878ff4f2d43b4")}
REPLAY={20261215:("fa502fae9261bfd95be9fc4b646b637840f14c05","72d7b94ff8ca4ec4d4b5cd69375d9419899e7a4073cc862860b7f629ff8a448f"),20261216:("4859853759dde6405857558cade1e04b45829178","61a5a897f182671a3654faa79fd31b0615bac0c6257bba24846ac9ea47df35c3")}
SYMBOLS=list(b"{}[]:,")
CAP=24
def need(ok,msg):
    if not ok:raise ValueError(msg)
def git(*args,cwd=None):
    return subprocess.check_output(["git",*args],cwd=cwd,timeout=40)
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def read(path):return json.loads(path.read_bytes())
def write(path,obj):c.atomic(path,p.canonical(obj)+b"\n")
def punctuation(raw):
    inside=False;escape=False
    for i,b in enumerate(raw):
        if inside:
            if escape:escape=False
            elif b==92:escape=True
            elif b==34:inside=False
        elif b==34:inside=True
        elif b in SYMBOLS:yield i,b
    need(not inside and not escape,"R86A_JSON_STRING")
def restore_replay(seed,result,plan):
    label=str(seed)+"-REPLAY";folder=ROOT/"r60-gradient"
    row=read(folder/(label+".json"));expected_blob,receipt=REPLAY[seed]
    need(p.verify(row) and row["sha256"]==receipt and row["plan_sha256"]==plan["sha256"] and row["gate"]["promote"] and row["additional_improved"],"R86A_REPLAY_RECEIPT")
    summary=next(a for a in result["arms"] if a["arm"]=="REPLAY" and a["seed"]==seed)
    need(summary=={k:v for k,v in row.items() if k!="measurements"},"R86A_REPLAY_SUMMARY")
    archive=(folder/(label+".continuity.json.gz")).read_bytes()
    need(len(archive)<c.MAX_FILE and blob(archive)==expected_blob,"R86A_ARCHIVE")
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(archive)) as f:raw=f.read(c.MAX_FILE+1)
    need(0<len(raw)<=c.MAX_FILE,"R86A_EXPANSION")
    dest=OUT/label;dest.mkdir();c.atomic(dest/"latest.json",raw)
    m=read(dest/"latest.json")["manifest"];ident=m["identity"];rec=row["continuity"]
    state,manifest=c.read(dest,ident,rec["manifest_sha256"])
    need(manifest["payload_sha256"]==rec["payload_sha256"] and manifest["step"]==12 and p.digest(p.canonical(state["trace"]))==rec["trace_sha256"],"R86A_REPLAY_PAYLOAD_TRACE")
    need(ident["implementation"]["model.py"]==c.filehash("janus_model/model.py"),"R86A_MODEL_IMPL")
    model,_=n.load_checkpoint(ROOT/"candidate.pt",expected_sha256=h.CANDIDATE)
    need(ident["config"]==model.config.to_dict(),"R86A_CONFIG")
    opt=torch.optim.AdamW(model.parameters(),lr=row["lr"],weight_decay=.01);g=torch.Generator()
    trace=c.restore(dest,ident,rec["manifest_sha256"],model,opt,g)
    need(len(trace)==12 and len(opt.state)==28 and all(torch.equal(v,model.state_dict()[k]) for k,v in state["model"].items()) and p.digest(p.pack(opt.state_dict())[1])==p.digest(p.pack(state["optimizer"])[1]),"R86A_RESTORE")
    return model.eval().requires_grad_(False),{"archive_blob":expected_blob,"payload_sha256":rec["payload_sha256"],"manifest_sha256":rec["manifest_sha256"],"trace_sha256":rec["trace_sha256"],"optimizer_states":len(opt.state),"trace_steps":len(trace),"model_tensors":len(state["model"])}
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R86A_SCOPE")
    t=time.process_time();wall=time.monotonic()
    c.configure();OUT.mkdir(parents=True,exist_ok=False)
    parent=Path("janus_model/checkpoints/promoted.pt");active=Path("janus_model/state/JANUS_MODEL_STATE.json")
    active_hash=c.filehash(active)
    need(c.filehash(parent)==h.PARENT and read(active)["checkpoint_sha256"]==h.PARENT,"R86A_PARENT")
    need(git("rev-parse","HEAD",cwd=REG).decode().strip()==PIN,"R86A_REG")
    # Old snapshot path absence is a narrow provenance check, not lifetime nonexposure.
    for old in OLD:need(git("cat-file","-t",old,cwd=REG).strip()==b"commit","R86A_OLD_TREE")
    models={};custody={}
    models["G65"]=n.load_checkpoint(parent,expected_sha256=h.PARENT)[0].eval().requires_grad_(False)
    models["R54"]=n.load_checkpoint(ROOT/"candidate.pt",expected_sha256=h.CANDIDATE)[0].eval().requires_grad_(False)
    custody["G65"]={"checkpoint_sha256":h.PARENT};custody["R54"]={"checkpoint_sha256":h.CANDIDATE}
    ctx=models["G65"].config.context_length
    need(32<=ctx<=256,"R86A_CONTEXT")
    rows=[];sources=[]
    for family,(path,expected) in DOCS.items():
        raw=(REG/path).read_bytes()
        need(len(raw)<=200000 and blob(raw)==expected,"R86A_SOURCE")
        json.loads(raw)
        need(all(not git("ls-tree",old,"--",path,cwd=REG) for old in OLD),"R86A_OLD_PATH")
        points=list(punctuation(raw));groups={}
        for i,b in points:
            if i<ctx:continue
            groups.setdefault(b,[]).append(i)
        # Choose actual positions by immutable source/position hash, no model outputs.
        prev=None;last={}
        for i,b in points:
            last[i]=prev;prev=b
        counts={}
        for b in SYMBOLS:
            indices=sorted(groups.get(b,[]),key=lambda i:hashlib.sha256(raw[i-ctx:i]+str(i).encode()).hexdigest())[:CAP]
            counts[chr(b)]=len(indices)
            for i in indices:
                prefix=raw[i-ctx:i]
                rows.append({"family":family,"offset":i,"label":b,"prefix":list(prefix),"prefix_sha256":p.digest(prefix),"last_structural":last[i]})
        sources.append({"family":family,"path":path,"git_blob":expected,"source_sha256":p.digest(raw),"counts":counts})
    need(len(rows)>=200 and all(sum(z["counts"].values())>=40 for z in sources),"R86A_SUPPORT")
    result=read(ROOT/"r60-gradient/result.json");rp=read(ROOT/"r60-gradient/plan.json")
    need(p.verify(result) and p.verify(rp) and result["sha256"]=="3a5269c49c48bd4be1bcd611159d260dc953e8cf9664c58a3f6ba4f01033c387" and result["plan_sha256"]==rp["sha256"] and result["eligible_across_both_seeds"]==["REPLAY"],"R86A_R60")
    for seed in REPLAY:
        name="REPLAY_"+str(seed);models[name],custody[name]=restore_replay(seed,result,rp)
    need(all(n.parameter_count(m)==446208 and m.config.to_dict()==models["G65"].config.to_dict() for m in models.values()),"R86A_ARCH")
    plan=p.seal({"schema":"janus.native.structural_diagnostic.r86a1.plan.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"registry":PIN,"old_path_absence_refs":list(OLD),"sources":sources,"checkpoints":custody,"context":ctx,"cap_per_symbol_document":CAP,"symbols":SYMBOLS,"rows":[{k:v for k,v in x.items() if k!="prefix"} for x in rows],"scope":"conditional next-byte structural diagnostic on actual JSON punctuation; path absent in two historical registry revisions, semantic overlap and lifetime exposure unknown. Not independent skill exam; no final holdout opened.","authority":False})
    write(OUT/"plan.json",plan);print("R86A1_PLAN",plan["sha256"],len(rows),flush=True)
    predictions={name:[] for name in models}
    with torch.inference_mode():
        for name,model in models.items():
            for start in range(0,len(rows),16):
                group=rows[start:start+16]
                x=torch.tensor([z["prefix"] for z in group],dtype=torch.long)
                logits=model(x)[0][:,-1,:]
                need(torch.isfinite(logits).all().item(),"R86A_LOGITS")
                best=logits.argmax(-1).tolist();restricted=logits[:,SYMBOLS].argmax(-1).tolist()
                predictions[name].extend({"all_vocab":a,"structural_only":SYMBOLS[b]} for a,b in zip(best,restricted))
    def scores(name,ids):
        counts=Counter(rows[i]["label"] for i in ids);out={}
        for field in ("all_vocab","structural_only"):
            pred=lambda i:predictions[name][i][field] if name!="LAST_STRUCTURAL" else rows[i]["last_structural"]
            hit=Counter(rows[i]["label"] for i in ids if pred(i)==rows[i]["label"])
            out[field]={"correct":sum(hit.values()),"n":len(ids),"accuracy":sum(hit.values())/len(ids),"macro_recall":sum(hit[b]/v for b,v in counts.items())/len(counts),"by_symbol":{chr(b):{"correct":hit[b],"n":v} for b,v in counts.items()}}
        return out
    names=list(models)+["LAST_STRUCTURAL"]
    metrics={name:{"overall":scores(name,list(range(len(rows)))),"by_source":{family:scores(name,[i for i,z in enumerate(rows) if z["family"]==family]) for family in DOCS}} for name in names}
    need(c.filehash(parent)==h.PARENT and c.filehash(active)==active_hash,"R86A_IMMUTABLE")
    receipt=p.seal({"schema":"janus.native.structural_diagnostic.r86a1.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"source_commit":plan["source_commit"],"metrics":metrics,"predictions":predictions,"task_count":len(rows),"cpu_seconds":time.process_time()-t,"wall_seconds":time.monotonic()-wall,"gradient_updates":0,"independent_ego":None,"production_promotion":False,"authority":False,"gs_delta":0,"scope":"diagnostic only; punctuation conditional sample selected from observed JSON, not proof of semantic binding, independent skill gain or unseen lifetime records; no gradient, no external AI"})
    write(OUT/"result.json",receipt)
    print("R86A1_RESULT",receipt["sha256"],json.dumps({k:v["overall"] for k,v in metrics.items()}),flush=True)
if __name__=="__main__":main()
