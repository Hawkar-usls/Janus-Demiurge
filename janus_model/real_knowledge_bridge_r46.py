"""Real cross-hemisphere source readout: exact source data, explicit logical
questions, and a separate neural literal-boolean comparison experiment.
No claim of autonomous general semantic comprehension."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import torch
from janus_model.semantic_homeostasis_r45 import native,fit,calibrate,walk
from janus_model.cognitive_innervation_r2 import seal
from janus_model.checkpoint_admission import PROMOTED,sha256_file

LEFT="Hawkar-usls/Hrain"
RIGHT="Hawkar-usls/iNaiHR"
EYE=".janus/EYE_INTERHEMISPHERE_LINK.json"
LINK=".janus/HRAIN_INAIHR_JANUS_SYNTH_LINK_V1.json"
LENS=".janus/JANUS_PUBLIC_JSON_CONSTELLATION_SEMANTIC_LENS_V1.json"
FULL=".janus/HRAIN_FULL_MEMORY_SURFACE_CONTRACT.json"

def local_fetch(record,root,url):
    expected="https://raw.githubusercontent.com/"+record["repository"]+"/"+record["sourceCommit"]+"/"
    if not url.startswith(expected):raise ValueError("SOURCE_URL")
    head=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True,timeout=10).strip()
    if head!=record["sourceCommit"]:raise ValueError("SOURCE_REVISION")
    raw=subprocess.check_output(["git","-C",str(root),"show",head+":"+record["path"]],timeout=10)
    return raw

def main(atlas,left,right,out):
    sys.path.insert(0,str(atlas/"tools"))
    from janus_mindmap_query import load_catalog
    from janus_verified_source import verified_json,pointer_get
    manifest,rows=load_catalog(atlas/"assets/janus-json-atlas")
    by={(r["repository"],r["path"]):r for r in rows}
    roots={LEFT:left,RIGHT:right}
    sources={}
    for repo,path in ((LEFT,EYE),(RIGHT,EYE),(LEFT,LINK),(RIGHT,LENS),(LEFT,FULL)):
        r=by[(repo,path)]
        doc,proof=verified_json(r,lambda url,r=r:local_fetch(r,roots[r["repository"]],url))
        sources[(repo,path)]=(doc,proof)
    def value(repo,path,ptr):
        doc,proof=sources[(repo,path)]
        return pointer_get(doc,ptr),{"repo":repo,"path":path,"pointer":ptr,"source_commit":proof["sourceCommit"],"source_sha256":proof["sha256"],"bytes":proof["bytes"]}
    # Actual knowledge joins, evaluated deterministically and cited to exact fields.
    specs=[
        ("Both EYE bridges identify the opposite hemisphere",[(LEFT,EYE,"/peer"),(RIGHT,EYE,"/mediator")],["RIGHT_INAIHR","LEFT_HRAIN"]),
        ("Both EYE contracts deny proof authority",[(LEFT,EYE,"/authority/proof_authority"),(RIGHT,EYE,"/authority/proof_authority")],[False,False]),
        ("HRAiN's synthesis consumer is iNaiHR and iNaiHR names its local atlas client",[(LEFT,LINK,"/consumer/repository"),(RIGHT,LENS,"/sharedVerifiedAssets/readOnlyNativeClient")],[RIGHT,"./assets/janus-native-atlas.js"]),
        ("Both atlas surfaces declare read-only controls",[(LEFT,FULL,"/authority/read_only"),(RIGHT,LENS,"/readOnly/no_repo_mutation")],[True,True])
    ]
    joins=[]
    for q,fields,expected in specs:
        data=[value(*f) for f in fields]
        joins.append({"question":q,"values":[x[0] for x in data],"sources":[x[1] for x in data],"exact_match": [x[0] for x in data]==expected})
    # Compare real literal boolean values, not semantic equivalence of different
    # negated policy names. Normalize to R4.5 fixed BIT protocol outside the model.
    lfields=[(LEFT,EYE,"/authority/proof_authority"),(LEFT,EYE,"/authority/direct_mutation"),
             (LEFT,FULL,"/authority/read_only"),(LEFT,FULL,"/integrity/manifest_required")]
    rfields=[(RIGHT,EYE,"/authority/proof_authority"),(RIGHT,EYE,"/authority/direct_mutation"),
             (RIGHT,LENS,"/readOnly/no_repo_mutation"),(RIGHT,LENS,"/coverage/public_only")]
    m,ck=native();h,tr=fit(m);cal=calibrate(m,h)
    results=[];correct=accepted=0;expected_counts={0:0,1:0};cost=calls=0;tip=None
    for l in lfields:
        for r in rfields:
            facts=[value(*l),value(*r)]
            ps=[]
            for i,(v,p) in enumerate(facts):
                if type(v) is not bool:raise ValueError("EXPECTED_BOOLEAN")
                # Fixed width public field-name text. The model receives the
                # verified boolean as a normalized bit, not the answer.
                context=(p["pointer"]+" "+p["path"])[:76].ljust(76)
                ps.append({"address":("LEFT_HRAIN:" if i==0 else "RIGHT_INAIHR:")+p["source_sha256"]+p["pointer"],"next":1 if i==0 else None,"data":context+";BIT="+str(int(v))})
            expected=int(facts[0][0]!=facts[1][0]);expected_counts[expected]+=1
            a=walk(m,h,cal,ps)
            ok=not a["held"] and a["state"]==expected
            correct+=int(ok);accepted+=int(not a["held"]);calls+=a["calls"];cost+=a["cost"]
            row={"question":"Are the two literal boolean values different?","sources":[x[1] for x in facts],"expected":expected,"answer":a["state"],"held":a["held"],"correct":ok,"steps":a["rows"],"parent":tip}
            row["sha256"]=seal(row);tip=row["sha256"];results.append(row)
    if sha256_file(PROMOTED)!=ck:raise ValueError("CHECKPOINT_DRIFT")
    result={"schema":"janus.real_knowledge_bridge.r46","status":"REAL_SOURCE_LITERAL_COMPARISON_CANARY",
        "indexed_json":len(rows),"verified_documents":len(sources),"exact_knowledge_joins_correct":sum(x["exact_match"] for x in joins),
        "exact_knowledge_joins_total":len(joins),"neural_literal_comparison_correct":correct,"neural_literal_comparison_accepted":accepted,
        "neural_literal_comparison_total":len(results),"expected_counts":expected_counts,"native_forward_calls":calls,
        "attention_pairs_upper_bound":cost,"physical_context":m.config.context_length,"checkpoint":ck,"training":tr,
        "real_source_values_normalized_externally":True,"fixed_bit_protocol":True,"general_semantic_reasoning_proven":False,
        "live_bicameral_exchange":False,"durable_nimb":False,"production_admitted":False,"paid_provider_calls":0,
        "joins":joins,"journal":results,"journal_tip":tip}
    result["sha256"]=seal(result)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({k:v for k,v in result.items() if k not in ("journal","joins")},sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--atlas",type=Path,required=True);p.add_argument("--left",type=Path,required=True);p.add_argument("--right",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.atlas,a.left,a.right,a.out)
