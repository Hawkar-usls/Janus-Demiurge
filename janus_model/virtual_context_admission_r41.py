"""R4.1 real public atlas traversal. Source integrity is not scientific truth."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import torch
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal
from janus_model.cognitive_nervous_system_r4 import features

def sha(raw):return hashlib.sha256(raw).hexdigest()

def load_relations(root,records):
    base=root/"assets/janus-json-relations"
    m=json.loads((base/"manifest.json").read_bytes())
    cat=sha((root/"assets/janus-json-atlas/manifest.json").read_bytes())
    if m["schema"]!="janus.hrain.json_explicit_relations.v1" or m["sourceCatalogSha256"]!=cat or m["sourceCatalogJsonCount"]!=len(records) or m["authority"]["readOnly"] is not True or m["authority"]["writeAuthority"] is not False:
        raise ValueError("RELATION_MANIFEST_HOLD")
    by={r["id"]:r for r in records}
    edges=[]
    for s in m["shards"]:
        if not re.fullmatch(r"assets/janus-json-relations/shards/\d+\.json",s["path"]):raise ValueError("SHARD_PATH")
        raw=(root/s["path"]).read_bytes()
        if sha(raw)!=s["sha256"]:raise ValueError("RELATION_HASH")
        d=json.loads(raw)
        if d["catalogSha256"]!=cat or d["readOnly"] is not True or d["semanticHypothesesAreEvidence"] is not False or d["repository"]!=s["repository"] or len(d["edges"])!=s["count"]:raise ValueError("RELATION_SHARD")
        for e in d["edges"]:
            a,b=by[e["sourceId"]],by[e["targetId"]]
            if e["relationClass"]!="EXPLICIT_SOURCE_REFERENCE" or a["gitBlobSha"]!=e["sourceGitBlobSha"] or b["sourceCommit"]!=e["targetSnapshotCommit"]:raise ValueError("EDGE_BINDING")
            edges.append(e)
    if len(edges)!=m["directEdges"]:raise ValueError("EDGE_COUNT")
    return m,edges

def allowed(r):
    return r["sizeBytes"]<=100000 and not re.search(r"holdout|sealed|blind|r3[._-]?9|secret|credential|token|private",r["path"],re.I)

def chains(edges,by,limit=12):
    out=defaultdict(list)
    for e in edges:
        if allowed(by[e["sourceId"]]) and allowed(by[e["targetId"]]):
            out[e["sourceId"]].append(e)
    found=[]
    for a in sorted(out):
        root_count=0
        for e in out[a]:
            for f in out.get(e["targetId"],[]):
                if len({a,e["targetId"],f["targetId"]})!=3:continue
                found.append((e,f));root_count+=1
                if len(found)>=limit:return found
                if root_count>=2:break
            if root_count>=2:break
    return found

def verify_edge(edge,source,doc,proof,pointer_get,target=None):
    if proof["sha256"]!=edge["sourceSha256"] or proof["gitBlobSha"]!=edge["sourceGitBlobSha"]:
        raise ValueError("EDGE_SOURCE_DRIFT")
    from janus_full_json_relations import extract_references,decode_reference,REF
    value=pointer_get(doc,edge["jsonPointer"])
    if not isinstance(value,str):raise ValueError("EDGE_POINTER_TYPE")
    refs,truncated=extract_references(value)
    if truncated or not any(x["jsonPointer"]=="" and x["authoredUrl"]==edge["authoredUrl"] for x in refs):
        raise ValueError("EDGE_POINTER_DRIFT")
    # Upstream regex ends at .json\\b and can match the prefix of
    # a longer invalid URL (e.g. a.json.evil). Preserve punctuation
    # in prose but reject URL-like continuations instead of accepting a prefix.
    if not any(m.group(0)==edge["authoredUrl"] and not re.match(r"[/?#%+~_-]|\.[A-Za-z0-9]",value[m.end():]) for m in REF.finditer(value)):
        raise ValueError("EDGE_URL_BOUNDARY_HOLD")
    if target is None:raise ValueError("EDGE_TARGET_REQUIRED")
    parsed=decode_reference(edge["authoredUrl"])
    if parsed is None:raise ValueError("EDGE_URL_INVALID")
    repo,rev,path=parsed
    if (repo,path)!=(target["repository"],target["path"]) or rev not in ("main",target["sourceCommit"]):
        raise ValueError("EDGE_TARGET_DRIFT")
    if rev=="main" and edge["referenceMode"]!="BRANCH_MAIN_REBOUND_TO_SNAPSHOT":
        raise ValueError("EDGE_REFERENCE_MODE_DRIFT")
    return {"source":edge["sourceId"],"target":edge["targetId"],"pointer":edge["jsonPointer"],"sha256":proof["sha256"],"reference_mode":edge["referenceMode"]}

def main(hrain,inaihr,out):
    sys.path.insert(0,str(hrain/"tools"))
    from janus_mindmap_query import load_catalog,navigate
    from janus_verified_source import verified_json,pointer_get
    start=time.monotonic()
    manifest,records=load_catalog(hrain/"assets/janus-json-atlas")
    relation_manifest,edges=load_relations(hrain,records)
    # Verify the right hemisphere uses the same shared public atlas interface.
    right=(inaihr/"assets/janus-native-atlas.js").read_text()
    if "assets/janus-json-atlas/manifest.json" not in right or "assets/janus-json-relations/manifest.json" not in right:raise ValueError("RIGHT_ATLAS_CONTRACT_HOLD")
    by={r["id"]:r for r in records}
    candidates=chains(edges,by)
    if not candidates:raise ValueError("NO_ELIGIBLE_TWO_HOP")
    torch.set_num_threads(2)
    checkpoint=sha256_file(PROMOTED);model,_=load_checkpoint(PROMOTED,expected_sha256=checkpoint);model.eval()
    cache={};journal=[];parent=None;completed=0;native_correct=0;native_calls=0;pair_cost=0;holds=0
    def read(id):
        if id not in cache:cache[id]=verified_json(by[id])
        return cache[id]
    for e,f in candidates:
        a,b,c=e["sourceId"],e["targetId"],f["targetId"]
        row={"route":[a,b,c],"parent_sha256":parent}
        try:
            da,pa=read(a);db,pb=read(b);dc,pc=read(c)
            links=[verify_edge(e,by[a],da,pa,pointer_get,by[b]),verify_edge(f,by[b],db,pb,pointer_get,by[c])]
            assoc=navigate(manifest,records,focus=c,limit=1,related=3)["mindmap"]["related"]
            # Actual source-derived yes/no property; class balance is not guaranteed.
            # Not a proof of multi-hop reasoning: deterministic route is supplied.
            question="Is final JSON object? A:yes B:no. Choose:"
            v,logits,n=features(model,question+" "+("object" if isinstance(dc,dict) else "non-object"))
            expected=0 if isinstance(dc,dict) else 1
            prediction=int(logits[[65,66]].argmax())
            native_correct+=int(prediction==expected);native_calls+=1;pair_cost+=n*n
            row.update({"status":"VERIFIED_TWO_HOP_SOURCE_ROUTE","links":links,"terminal_sha256":pc["sha256"],
                        "terminal_source_commit":pc["sourceCommit"],"verified_source_bytes":[pa["bytes"],pb["bytes"],pc["bytes"]],
                        "associative_candidates":[{"id":x["id"],"edgeType":x["edgeType"]} for x in assoc],
                        "native_format_probe":{"expected":expected,"selected":prediction,"input_tokens":n,"rms":float(v.square().mean().sqrt()),"peak":float(v.abs().max())}})
            completed+=1
        except Exception as exc:
            row.update({"status":"HOLD","reason":type(exc).__name__});holds+=1
            # Only diagnostic exception class and a safe machine code; never raw source content.
            reason=str(exc)
            safe=reason if re.fullmatch(r"[A-Z][A-Z0-9_]{2,96}",reason) else "DETAIL_REDACTED"
            print(json.dumps({"route_hold":row["route"],"exception":type(exc).__name__,"reason_code":safe},sort_keys=True))
        row["sha256"]=seal(row);parent=row["sha256"];journal.append(row)
    if sha256_file(PROMOTED)!=checkpoint:raise ValueError("CHECKPOINT_DRIFT")
    result={"schema":"janus.virtual_context_admission.r4.1","status":"SOURCE_NAVIGATION_CANARY" if completed else "HOLD",
       "indexed_json":len(records),"indexed_repositories":manifest["repositoryCount"],"verified_relation_rows":len(edges),
       "relation_catalog_complete":relation_manifest["complete"],"held_relation_sources":relation_manifest["heldFiles"],
       "candidate_routes":len(candidates),"verified_two_hop_routes":completed,"route_holds":holds,
       "native_format_probe_correct":native_correct,"native_calls":native_calls,"attention_pairs_upper_bound":pair_cost,
       "elapsed_seconds":time.monotonic()-start,"physical_context":model.config.context_length,"checkpoint_sha256":checkpoint,
       "native_route_selection":False,"native_multihop_reasoning_proven":False,"right_interface_static_contract_only":True,
       "source_content_logged":False,"production_admitted":False,"paid_provider_calls":0,"journal":journal}
    result["sha256"]=seal(result)
    with out.open("x",encoding="utf-8") as h:json.dump(result,h,indent=2,sort_keys=True)
    print(json.dumps({k:v for k,v in result.items() if k!="journal"},sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hrain",type=Path,required=True);p.add_argument("--inaihr",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.hrain,a.inaihr,a.out)
