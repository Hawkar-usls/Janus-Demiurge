"""R3.11X: prospective routing feasibility audit of exact archived W readouts.
No optimization if evidence use is not demonstrated; no production authority.
"""
import hashlib,json,os,sys,time,zipfile,io
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as native
from tools import temporal_adaptive_context_r311u as u
from tools import temporal_contextual_intelligence_r311v as v
from tools import json_structural_intelligence_r12 as orig
ROOT=Path("runtime/adaptive-causal-attention-r311x")
REG="f2982a8e0ed8e347b3337a11851a4ad4f2ce9f82"
PINS={
"AGAPE":("JANUS-AGAPE-SIMPTOMAT-R2.5B-CAUSAL-KNOWLEDGE-ANTICIPATION-RESULT-2026-12-10-v1.0.json","8df9218daba3401f7f1d77c17f9988c90e7de5c4"),
"TOPA":("data/TOPA-SPIDER-CAUSALITY-DARK-NODES-v2.0.json","23b3b1173b026e8d2094ad93a8c28cf42307eed9"),
"OSIRIS":("data/JANUS-OSIRIS-TARDIGRADE-CRYPTOBIOSIS-R13-2026-12-11-v1.0.json","eada856378dc3ac1b0f0aa95aff2e2da759ed821"),
"HRAIN":("data/JANUS-HRAIN-INAIHR-NATIVE-EXPLICIT-JSON-LINKS-REAL-CORPUS-BROWSER-GATE-2026-10-27-v1.json","38be6eaebee60bdd67369aca9b08058333ec4b45"),
"G3":("data/JANUS-G3-INHERITANCE-AND-JSON-CURRICULUM-RESULT-20261204.json","a57d22fc7e454dccd6880c07d35914c7b5d4e713")}
PLAN="a6a24ef186098331252a0ee3466c9bd716384563cb181e912f7486f2efc5db9d"
OBS="202287010632becf76d5fbba1ec163d54f8021770587f9073ba18d2a68b5a966"
ZIP="48c5daa1e13a54e58f2b0b91508aa9728ffa4be19fa917ee9066e08571da4789"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def write(name,x):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(x)+b"\n")
def sha(raw):return hashlib.sha256(raw).hexdigest()
def archive(path):
    raw=path.read_bytes();need(len(raw)==122739 and sha(raw)==ZIP,"ZIP")
    files={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            p=Path(info.filename)
            need(not p.is_absolute() and ".." not in p.parts and chr(92) not in info.filename and (info.external_attr>>16)&0o170000!=0o120000,"ZIP_PATH")
            if info.is_dir():continue
            need(p.name in {"plan.json","observation.json","ce.pt","class_balanced.pt"} and p.name not in files and 0<info.file_size<=16_000_000,"ZIP_LAYOUT")
            files[p.name]=z.read(info)
    need(len(files)==4,"ZIP_COUNT")
    p=json.loads(files["plan.json"]);o=json.loads(files["observation.json"])
    need(t.verified(p) and t.verified(o) and p["sha256"]==PLAN and o["sha256"]==OBS and o["plan_sha256"]==PLAN and p["parent"]==u.PARENT_SHA and p["run"]==o["run"]=="48967743296" and p["authority"] is False and o["authority"] is False,"SOURCE_BIND")
    for arm in ("CE","CLASS_BALANCED"):need(sha(files[arm.lower()+".pt"])==o["arms"][arm]["candidate_sha256"],"HEAD_BYTES")
    return p,o,files
def main():
    wp,up,registry,hrain=map(Path,sys.argv[1:5])
    p,o,files=archive(wp);_,data,_=v.source_archive(up)
    need(p["data_sha256"]==t.digest(data) and native.sha256_file(u.PARENT)==u.PARENT_SHA,"DATA_PARENT")
    src=hrain/"tools/janus_verified_source.py"
    need(orig.blob(src.read_bytes())==v.HRAIN_BLOB,"HRAIN_PIN")
    sys.path.insert(0,str(src.parent.resolve()))
    from janus_verified_source import pointer_get
    old_paths={k for group in orig.PINS.values() for k in group}
    need(not old_paths&{x[0] for x in PINS.values()},"DOCUMENT_OVERLAP")
    rows=[];sources=[];overflow=[];seen=set()
    for family,(path,blob) in PINS.items():
        raw=(registry/path).read_bytes();need(orig.blob(raw)==blob and len(raw)<=500000,"SOURCE")
        doc=orig.parse(raw);digest=orig.sha(orig.encode(doc).encode());need(digest not in seen,"DUPLICATE");seen.add(digest)
        fields=orig.fields(doc)
        need(len(fields)<=4096,"FIELD_BUDGET")
        sources.append({"family":family,"path":path,"blob":blob,"canonical_sha256":digest,"fields":len(fields)})
        for q in fields:
            need(orig.kind(pointer_get(doc,q["pointer"]))==q["type"],"POINTER_BIND")
            q["document"]=path;q["family"]=family;q["key_seen"]=False
            valid=v.evidence_floor(q,64)["admissible"]
            if valid:rows.append((q,valid))
            else:overflow.append({"document":path,"pointer":q["pointer"],"status":"REQUEST_STRUCTURAL_FRAGMENT","semantic_sufficiency":None})
    need(0<len(rows)<=10000,"TOTAL_FIELD_BUDGET")
    train=[data["train"][i] for i in p["eligible_indices"]["train"]]
    keys={};paths={};prior=Counter()
    for q in train:
        keys.setdefault(q["key"],Counter())[q["type"]]+=1
        paths.setdefault(q["path_pattern"],Counter())[q["type"]]+=1
        prior[q["type"]]+=1
    for q,_ in rows:q["key_seen"]=q["key"] in keys
    plan=t.seal({"schema":"janus.adaptive_causal_attention.r311x.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source_plan":PLAN,"source_observation":OBS,"source_registry_commit":REG,"parent":u.PARENT_SHA,"sources":sources,"eligible_sha256":t.digest(rows),"overflow":overflow,"budgets":[64,96,128],"control":"smallest structural feasible vs maximum vs fixed train-only key/path","gate":"require full class support in original training and positive balanced accuracy versus key/path on each new family before considering policy training; no training authorized by this audit","authority":False})
    write("plan.json",plan);print("R311X_FROZEN",plan["sha256"],flush=True)
    torch.set_num_threads(2)
    base,_=native.load_checkpoint(u.PARENT,expected_sha256=u.PARENT_SHA);base.eval()
    heads={}
    for name in ("CE","CLASS_BALANCED"):
        checkpoint=torch.load(io.BytesIO(files[name.lower()+".pt"]),map_location="cpu",weights_only=True)
        need(checkpoint["parent"]==u.PARENT_SHA and checkpoint["plan_sha256"]==PLAN and checkpoint["authority"] is False,"HEAD_BIND")
        h=nn.Linear(base.config.d_model,len(orig.TYPES));h.load_state_dict(checkpoint["head"],strict=True);h.eval();heads[name]=h
    items=[q for q,_ in rows];y=torch.tensor([q["type"] for q in items]);support=Counter(y.tolist())
    def metrics(probs,indices):
        selected=[items[i] for i in indices];return orig.metrics(probs[indices],selected)
    groups={f:[i for i,q in enumerate(items) if q["family"]==f] for f in PINS}
    baselines={}
    for name in ("KEY","PATH"):
        probs=[]
        for q in items:
            c=keys.get(q["key"],prior)
            if name=="PATH":c=paths.get(q["path_pattern"],c)
            z=torch.tensor([c[k]+.5 for k in range(len(orig.TYPES))]);probs.append(z/z.sum())
        pr=torch.stack(probs);baselines[name]={"all":orig.metrics(pr,items),"families":{k:metrics(pr,i) for k,i in groups.items() if i}}
    # Read every admissible view once, then reuse identical features for both heads.
    observations={name:{} for name in heads};cost={};started=time.monotonic_ns()
    with torch.inference_mode():
        for b in u.BUDGETS:
            ids=[i for i,(_,valid) in enumerate(rows) if b in valid]
            start=time.monotonic_ns();hs=[]
            for j in range(0,len(ids),8):
                ix=ids[j:j+8];idx=torch.tensor([u.pack(items[i],b)[0] for i in ix]);n=idx.shape[1]
                h=base.token(idx)+base.pos(torch.arange(n))[None,:,:]
                mask=torch.triu(torch.full((n,n),float("-inf")),diagonal=1)
                hs.append(base.norm(base.blocks(h,mask=mask))[:,-1,:])
            cost[str(b)]={"fields":len(ids),"allocated_tokens":len(ids)*b,"encoder_ns":time.monotonic_ns()-start}
            if ids:
                features=torch.cat(hs)
                for name,head in heads.items():
                    z=head(features);need(torch.isfinite(z).all().item(),"FINITE")
                    observations[name][b]={i:q.tolist() for i,q in zip(ids,z.softmax(-1))}
    results={}
    for name,views in observations.items():
        choices={"MIN_FEASIBLE":[valid[0] for _,valid in rows],"MAX_FEASIBLE":[valid[-1] for _,valid in rows]}
        routes={}
        for policy,bs in choices.items():
            pr=torch.tensor([views[b][i] for i,b in enumerate(bs)])
            routes[policy]={"metrics":orig.metrics(pr,items),"families":{k:metrics(pr,i) for k,i in groups.items() if i},"tokens":sum(bs),"prediction_histogram":dict(Counter(str(x) for x in pr.argmax(-1).tolist()))}
        deltas=[];correct_gain=0;correct_loss=0
        for i,(q,valid) in enumerate(rows):
            a=torch.tensor(views[valid[0]][i]);b=torch.tensor(views[valid[-1]][i]);label=q["type"]
            gain=float(-a[label].clamp_min(1e-12).log()+b[label].clamp_min(1e-12).log())
            before=int(a.argmax())==label;after=int(b.argmax())==label
            correct_gain+=int(after and not before);correct_loss+=int(before and not after)
            deltas.append({"family":q["family"],"document":q["document"],"pointer":q["pointer"],"min_budget":valid[0],"max_budget":valid[-1],"nll_improvement":gain,"correct_before":before,"correct_after":after})
        results[name]={"routes":routes,"extra_context_gained_correct":correct_gain,"extra_context_lost_correct":correct_loss,"mean_nll_improvement":sum(x["nll_improvement"] for x in deltas)/len(deltas),"rows":deltas}
    need(native.sha256_file(u.PARENT)==u.PARENT_SHA,"PARENT_CHANGED")
    unsupported=[orig.TYPES[k] for k in range(len(orig.TYPES)) if not prior[k]]
    out=t.seal({"schema":"janus.adaptive_causal_attention.r311x.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"sources":sources,"eligible_fields":len(rows),"overflow_fields":len(overflow),"source_type_support":{orig.TYPES[k]:n for k,n in support.items()},"unsupported_train_types":unsupported,"baselines":baselines,"arms":results,"encoder_cost":cost,"wall_ns":time.monotonic_ns()-started,"gradient_updates":0,"policy_training_status":"HOLD_UNSUPPORTED_TRAIN_CLASSES" if unsupported else "HOLD_INDEPENDENT_COMPETENCE_REVIEW","semantic_sufficiency":None,"acquisition_value":None,"authority":False,"gs_delta":0,"scope":"new documents relative to previous experiment split only; historical base exposure unknown; differences are window interventions, not proof of knowledge acquisition; no fresh labels used to fit routing"})
    write("observation.json",out)
    print("R311X_RESULT",json.dumps({"sha256":out["sha256"],"eligible_fields":len(rows),"overflow_fields":len(overflow),"support":out["source_type_support"],"unsupported":unsupported,"policy_training_status":out["policy_training_status"],"baselines":{k:{x:a["all"][x] for x in ("accuracy","balanced_accuracy")} for k,a in baselines.items()},"arms":{k:{"routes":{n:{"accuracy":r["metrics"]["accuracy"],"balanced_accuracy":r["metrics"]["balanced_accuracy"],"tokens":r["tokens"]} for n,r in a["routes"].items()},"gain":a["extra_context_gained_correct"],"loss":a["extra_context_lost_correct"],"mean_nll_improvement":a["mean_nll_improvement"]} for k,a in results.items()},"gradient_updates":0},sort_keys=True),flush=True)
if __name__=="__main__":main()
