"""R4.3 cross-runner state handoff, with separate semantic and continuity scores.
Only a controlled synthetic canary; never promotes or overwrites native weights.
"""
import argparse
import json
from pathlib import Path
import torch
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal
from janus_model.cognitive_nervous_system_r4 import features
from janus_model.cognitive_virtual_memory_r42 import pair_pages,truth,prompt,train,head_for

def tasks():
    for length in (4,8,16):
        for i in range(8):
            for side,pages in enumerate(pair_pages(940000+length*1000+i,length)):
                yield f"{length}:{i}:{side}",pages

def checked_model():
    torch.set_num_threads(2)
    checkpoint=sha256_file(PROMOTED)
    model,_=load_checkpoint(PROMOTED,expected_sha256=checkpoint)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model,checkpoint

def envelope(data):
    return {**data,"sha256":seal(data)}

def unpack(obj):
    body={k:v for k,v in obj.items() if k!="sha256"}
    if obj.get("sha256")!=seal(body):raise ValueError("HASH_MISMATCH")
    return body

@torch.no_grad()
def advance(model,head,pages,mode,start,end,state,parent):
    if mode not in ("EXACT","LEARNED"):raise ValueError("MODE")
    if not 0<=start<=end<=len(pages) or state not in (0,1):raise ValueError("STATE")
    rows=[]
    for i in range(start,end):
        p=pages[i]
        if p["next"]!=(i+1 if i+1<len(pages) else None):raise ValueError("ROUTE")
        before=state
        if mode=="EXACT":
            state ^= int(p["data"][-1]);sensor=None
        else:
            v,_,n=features(model,prompt(state,p))
            state=int(head(v).argmax())
            sensor={"tokens":n,"rms":float(v.square().mean().sqrt()),"peak":float(v.abs().max())}
        row=envelope({"index":i,"page_sha256":seal(p),"address":p["address"],"before":before,"after":state,"sensor":sensor,"parent":parent})
        parent=row["sha256"];rows.append(row)
    return state,parent,rows

def validate_handoff(obj,task,pages,mode,checkpoint,head_hash,anchor):
    if obj.get("sha256")!=anchor:raise ValueError("ANCHOR_MISMATCH")
    b=unpack(obj)
    stop=len(pages)//2
    if (b["task"],b["mode"],b["checkpoint"],b["head_hash"],b["pages_sha256"],b["next"])!=(task,mode,checkpoint,head_hash,seal(pages),stop):
        raise ValueError("HANDOFF_BINDING")
    if len(b["rows"])!=stop:raise ValueError("PREFIX_LENGTH")
    parent=None;state=0
    for i,r in enumerate(b["rows"]):
        x=unpack(r)
        if (x["index"],x["page_sha256"],x["address"],x["parent"],x["before"])!=(i,seal(pages[i]),pages[i]["address"],parent,state) or type(x["after"]) is not int or x["after"] not in (0,1):
            raise ValueError("PREFIX_CHAIN")
        state=x["after"];parent=r["sha256"]
    if b["state"]!=state or b["tip"]!=parent:raise ValueError("TIP_MISMATCH")
    return b

def write(path,obj):
    with path.open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2,sort_keys=True)

def produce(out):
    model,checkpoint=checked_model()
    head,training=train(model)
    out.mkdir(parents=True,exist_ok=False)
    hp=out/"head.pt"
    torch.save({"state_dict":head.state_dict(),"checkpoint":checkpoint},hp)
    hh=sha256_file(hp)
    handoffs=[]
    for task,pages in tasks():
        for mode in ("EXACT","LEARNED"):
            stop=len(pages)//2
            state,tip,rows=advance(model,head,pages,mode,0,stop,0,None)
            handoffs.append(envelope({"task":task,"mode":mode,"checkpoint":checkpoint,"head_hash":hh,
                  "pages_sha256":seal(pages),"next":stop,"state":state,"tip":tip,"rows":rows}))
    write(out/"handoffs.json",handoffs)
    manifest=envelope({"schema":"janus.cognitive_continuity.r43.handoff","checkpoint":checkpoint,"head_hash":hh,
        "handoffs_sha256":sha256_file(out/"handoffs.json"),"anchors":{x["task"]+"|"+x["mode"]:x["sha256"] for x in handoffs},
        "training":training})
    write(out/"manifest.json",manifest)
    print("HANDOFF_MANIFEST_SHA256="+sha256_file(out/"manifest.json"))

def consume(in_dir,out,manifest_hash):
    if sha256_file(in_dir/"manifest.json")!=manifest_hash:raise ValueError("MANIFEST_ANCHOR")
    manifest=unpack(json.loads((in_dir/"manifest.json").read_text()))
    model,checkpoint=checked_model()
    hp=in_dir/"head.pt";hh=sha256_file(hp)
    if manifest["checkpoint"]!=checkpoint or manifest["head_hash"]!=hh or manifest["handoffs_sha256"]!=sha256_file(in_dir/"handoffs.json"):
        raise ValueError("ARTIFACT_BINDING")
    saved=torch.load(hp,map_location="cpu",weights_only=True)
    if saved["checkpoint"]!=checkpoint:raise ValueError("HEAD_PARENT")
    head=head_for(model);head.load_state_dict(saved["state_dict"],strict=True);head.eval()
    data=json.loads((in_dir/"handoffs.json").read_text())
    handoffs={(x["task"],x["mode"]):x for x in data}
    expected={(task,mode) for task,_ in tasks() for mode in ("EXACT","LEARNED")}
    if len(data)!=len(expected) or set(handoffs)!=expected:raise ValueError("HANDOFF_COVERAGE")
    scores={m:{"tasks":0,"continuity_matches":0,"semantic_correct":0,"resumed_pages":0,"prefix_pages_replayed_in_resume":0,"reference_pages":0} for m in ("EXACT","LEARNED")}
    journal=[]
    for task,pages in tasks():
        for mode in scores:
            obj=handoffs[(task,mode)]
            b=validate_handoff(obj,task,pages,mode,checkpoint,hh,manifest["anchors"][task+"|"+mode])
            resumed,tip,rows=advance(model,head,pages,mode,b["next"],len(pages),b["state"],b["tip"])
            # Independent uninterrupted control; never used to repair resumed result.
            full,fulltip,fullrows=advance(model,head,pages,mode,0,len(pages),0,None)
            same=(resumed==full and tip==fulltip and b["rows"]+rows==fullrows)
            c=scores[mode];c["tasks"]+=1;c["continuity_matches"]+=int(same);c["semantic_correct"]+=int(resumed==truth(pages));c["resumed_pages"]+=len(rows);c["reference_pages"]+=len(fullrows)
            journal.append(envelope({"task":task,"mode":mode,"handoff_sha256":obj["sha256"],"continued_tip":tip,"continuity_match":same,"semantic_correct":resumed==truth(pages),"suffix":rows}))
    if sha256_file(PROMOTED)!=checkpoint:raise ValueError("PARENT_DRIFT")
    result=envelope({"schema":"janus.cognitive_continuity.r43","status":"CONTROLLED_CROSS_RUNNER_EXAM","checkpoint":checkpoint,"head_hash":hh,
        "producer_manifest_sha256":manifest_hash,"scores":scores,"semantic_gate":scores["LEARNED"]["semantic_correct"]>=44,
        "continuity_gate":all(c["continuity_matches"]==c["tasks"] for c in scores.values()),
        "synthetic_tasks":True,"production_admitted":False,"durable_nimb":False,"paid_provider_calls":0,
        "journal_sha256":seal(journal)})
    out.mkdir(parents=True,exist_ok=False)
    write(out/"receipt.json",result);write(out/"journal.json",journal)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["produce","consume"]);p.add_argument("--out",type=Path,required=True);p.add_argument("--input",type=Path);p.add_argument("--manifest-sha256")
    a=p.parse_args()
    if a.mode=="produce":produce(a.out)
    else:consume(a.input,a.out,a.manifest_sha256)
