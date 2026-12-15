"""R1 transfer: reuse exact R4.5 learned heads, without retraining.
Real public JSON boolean facts, externally normalized; not language understanding.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path
import torch
from janus_model.semantic_homeostasis_r45 import native,heads,walk,tasks,unpack,validate_prefix
from janus_model.cognitive_virtual_memory_r42 import truth
from janus_model.cognitive_innervation_r2 import seal
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.real_knowledge_bridge_r46 import LEFT,RIGHT,EYE,LINK,LENS,FULL,local_fetch

RUN=47851961520
HEAD="5cb3c98f4e3d7f0f2e3b0c5d4163fc15888139597c71c316f141539f5f7348f1"
RECEIPT="1401067def794d6642ad5b10c61b143efa31aad43fe67d435cc68181e5ec21f8"
OLD_FIELDS={(LEFT,EYE,"/authority/proof_authority"),(LEFT,EYE,"/authority/direct_mutation"),
 (LEFT,FULL,"/authority/read_only"),(LEFT,FULL,"/integrity/manifest_required"),
 (RIGHT,EYE,"/authority/proof_authority"),(RIGHT,EYE,"/authority/direct_mutation"),
 (RIGHT,LENS,"/readOnly/no_repo_mutation"),(RIGHT,LENS,"/coverage/public_only")}

def verified_heads(m,ck,prefix,result):
    receipt=unpack(json.loads((result/"receipt.json").read_text()))
    if seal(receipt)!=RECEIPT or receipt["checkpoint"]!=ck or receipt["head"]!=HEAD or receipt["candidate_vcs_pages"]!=32:
        raise ValueError("SOURCE_RECEIPT_HOLD")
    manifest=unpack(json.loads((prefix/"manifest.json").read_text()))
    if manifest["checkpoint"]!=ck or manifest["head"]!=HEAD or sha256_file(prefix/"heads.pt")!=HEAD or sha256_file(prefix/"prefix.json")!=manifest["prefix_sha"] or manifest["calibration"]!=receipt["calibration"]:
        raise ValueError("HEAD_BINDING_HOLD")
    saved=torch.load(prefix/"heads.pt",map_location="cpu",weights_only=True)
    if saved["checkpoint"]!=ck:raise ValueError("PARENT_HOLD")
    h=heads(m);h.load_state_dict(saved["state_dict"],strict=True);h.eval()
    for p in h.parameters():p.requires_grad_(False)
    return h,manifest["calibration"]

def bool_fields(doc,path=""):
    if type(doc) is bool:yield path,doc
    elif isinstance(doc,dict):
        for k,v in sorted(doc.items()):
            yield from bool_fields(v,path+"/"+k.replace("~","~0").replace("/","~1"))
    elif isinstance(doc,list):
        for i,v in enumerate(doc):yield from bool_fields(v,path+"/"+str(i))

def collect(atlas,left,right):
    sys.path.insert(0,str(atlas/"tools"))
    from janus_mindmap_query import load_catalog
    from janus_verified_source import verified_json
    _,rows=load_catalog(atlas/"assets/janus-json-atlas")
    by={(r["repository"],r["path"]):r for r in rows}
    pools={LEFT:[],RIGHT:[]}
    for repo,path in ((LEFT,EYE),(RIGHT,EYE),(LEFT,LINK),(RIGHT,LENS),(LEFT,FULL)):
        rec=by[(repo,path)];root=left if repo==LEFT else right
        doc,proof=verified_json(rec,lambda url:local_fetch(rec,root,url))
        for ptr,value in bool_fields(doc):
            if (repo,path,ptr) in OLD_FIELDS:continue
            pools[repo].append({"repo":repo,"path":path,"pointer":ptr,"value":value,"source_sha256":proof["sha256"],"source_commit":proof["sourceCommit"]})
    for repo,items in pools.items():
        if {x["value"] for x in items}!={True,False}:raise ValueError("CLASS_COVERAGE_HOLD")
    return pools

def make_route(facts):
    return [{"address":("LEFT_HRAIN:" if f["repo"]==LEFT else "RIGHT_INAIHR:")+f["source_sha256"]+f["pointer"],
       "next":i+1 if i+1<len(facts) else None,
       "data":(f["pointer"]+" "+f["path"])[:76].ljust(76)+";BIT="+str(int(f["value"]))} for i,f in enumerate(facts)]

def pairs(pools,length,count=8):
    rng=random.Random(20261207+length);seen=set()
    for i in range(count):
        for attempt in range(1000):
            a=[rng.choice(pools[LEFT if j%2==0 else RIGHT]) for j in range(length)]
            # All facts are actual source values; replace an earlier fact with
            # another verified field of opposite value, never mutate a source.
            j=rng.randrange(length-1);replacement=rng.choice([f for f in pools[a[j]["repo"]] if f["value"]!=a[j]["value"]])
            b=list(a);b[j]=replacement
            key=seal([a,b]);reverse=seal([b,a])
            if key in seen or reverse in seen:continue
            seen.update((key,reverse));break
        else:raise ValueError("PAIR_COVERAGE")
        yield a,b

def run(args):
    m,ck=native();h,cal=verified_heads(m,ck,args.prefix,args.result)
    pools=collect(args.atlas,args.left,args.right)
    before={k:v.detach().clone() for k,v in h.state_dict().items()}
    retention=0;retention_calls=0
    for _,ps in tasks():
        r=walk(m,h,cal,ps);retention+=int(not r["held"] and r["state"]==truth(ps));retention_calls+=r["calls"]
    scores={};journal=[]
    for n in (4,8,16):
        group={k:{"tasks":0,"correct":0,"pairs_correct":0,"native_calls":0,"attention_pairs_upper_bound":0,"held":0} for k in ("REUSED_HEADS","NO_STATE","EXACT")}
        for i,(a,b) in enumerate(pairs(pools,n)):
            ap,bp=make_route(a),make_route(b)
            if ap[-1]!=bp[-1] or truth(ap)==truth(bp):raise ValueError("COUNTERFACTUAL")
            for mode,c in group.items():
                oks=[]
                for side,(facts,ps) in enumerate(((a,ap),(b,bp))):
                    expected=truth(ps)
                    if mode=="EXACT":
                        ans=expected;held=False;calls=cost=0
                    elif mode=="REUSED_HEADS":
                        r=walk(m,h,cal,ps);ans=r["state"];held=r["held"];calls=r["calls"];cost=r["cost"]
                    else:
                        # Every page is processed with the same neural module
                        # but the previous semantic state is intentionally reset.
                        rs=[walk(m,h,cal,[p]) for p in ps]
                        ans=rs[-1]["state"];held=any(r["held"] for r in rs);calls=sum(r["calls"] for r in rs);cost=sum(r["cost"] for r in rs)
                    ok=not held and ans==expected;oks.append(ok)
                    c["tasks"]+=1;c["correct"]+=int(ok);c["held"]+=int(held);c["native_calls"]+=calls;c["attention_pairs_upper_bound"]+=cost
                    journal.append({"length":n,"pair":i,"side":side,"mode":mode,"sources":facts,"answer":ans,"expected":expected,"correct":ok,"held":held})
                c["pairs_correct"]+=int(all(oks))
        scores[str(n)]=group
    if sha256_file(PROMOTED)!=ck or any(not torch.equal(v,h.state_dict()[k]) for k,v in before.items()):raise ValueError("RETENTION_MUTATION")
    r={"schema":"janus.intellectual_metabolism.transfer.r1","source_run":RUN,"source_receipt_sha256":RECEIPT,
       "source_head_sha256":HEAD,"checkpoint":ck,"training_steps":0,"retention_correct":retention,"retention_total":64,
       "retention_native_calls":retention_calls,"new_field_counts":{k:len(v) for k,v in pools.items()},"scores":scores,
       "fixed_bit_protocol":True,"external_source_selection_and_normalization":True,"source_documents_shared_with_r46":True,
       "previous_r46_fields_excluded":True,"new_domain_generalization":False,"independent_snap":False,
       "live_organ_calls":0,"production_admitted":False,"gs_delta":0,"paid_provider_calls":0,"journal_sha256":seal(journal)}
    r["sha256"]=seal(r);args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"receipt.json").write_text(json.dumps(r,sort_keys=True,indent=2))
    (args.out/"journal.json").write_text(json.dumps(journal,sort_keys=True,indent=2))
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prefix","result","atlas","left","right","out"):p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
