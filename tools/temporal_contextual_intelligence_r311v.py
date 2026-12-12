"""R3.11V: evidence-floor contract and archived policy audit.
No model training, promotion, or inference authority. Context completeness is
not semantic sufficiency. Staged fragments contain structural metadata only.
"""
import hashlib,json,sys,os,time,zipfile,io
from collections import Counter
from pathlib import Path
from janus_model.extensions import temporal_address as t
from tools import temporal_adaptive_context_r311u as prior
from tools import json_structural_intelligence_r12 as original
ROOT=Path("runtime/contextual-intelligence-r311v")
PLAN="bb84af116596b3cdbbbfa9d161fcfa0df4ed61f4408c951bab83ea4d4f83af48"
OBS="5a8cc7d7e8eba3321c8bb5de312d4ef510603e61e88fef47472e4baeb3af7abc"
ZIP_SHA="410110e6a80e6a4641f8b3b5323e34d3e5b82f9a16b5f85c4060b15c02ef9e26"
HRAIN_BLOB="19f6fef7923cfbf16436e3d7ecfa202d6ed07465"
HARD_WINDOW=128
MAX_FRAGMENTS=4
def need(ok,why):
    if not ok:raise ValueError(why)
def write(name,x):
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(x)+b"\n")
def source_archive(path):
    raw=path.read_bytes()
    need(len(raw)==257596 and hashlib.sha256(raw).hexdigest()==ZIP_SHA,"ARCHIVE_PIN")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files={}
        for info in z.infolist():
            p=Path(info.filename)
            need(not p.is_absolute() and ".." not in p.parts and chr(92) not in info.filename and (info.external_attr>>16)&0o170000!=0o120000,"ZIP_PATH")
            if info.is_dir():continue
            need(p.name in {"plan.json","field-evidence.json","observation.json","policy-frozen.json","candidate.pt"} and p.name not in files and 0<info.file_size<=16_000_000,"ZIP_MEMBER")
            files[p.name]=z.read(info)
        need(len(files)==5,"ARCHIVE_LAYOUT")
    p=json.loads(files["plan.json"]);d=json.loads(files["field-evidence.json"]);o=json.loads(files["observation.json"]);f=json.loads(files["policy-frozen.json"])
    need(t.verified(p) and t.verified(o) and t.verified(f) and p["sha256"]==PLAN and o["sha256"]==OBS and p["run"]==o["run"]=="48966720749" and p["attempt"]==o["attempt"]=="1" and o["plan_sha256"]==f["plan_sha256"]==PLAN and o["policy_sha256"]==f["sha256"] and p["data_sha256"]==t.digest(d) and hashlib.sha256(files["candidate.pt"]).hexdigest()==f["candidate_sha256"],"SOURCE_BIND")
    return p,d,o
def evidence_floor(row,preferred):
    """Hard feasibility overrides cost preference. No semantic sufficiency claim."""
    need(preferred in prior.BUDGETS,"SOFT_WINDOW")
    admissible=[b for b in prior.BUDGETS if all(prior.pack(row,b)[1][k] for k in ("key_full","parent_full"))]
    if not admissible:return {"status":"REQUEST_STRUCTURAL_FRAGMENT","admissible":[],"window":None}
    chosen=next((b for b in admissible if b>=preferred),admissible[-1])
    return {"status":"STRUCTURAL_FLOOR_MET","admissible":admissible,"window":chosen}
def staged(row,doc,pointer_get,source):
    # Verify original exact parent pointer but never read or transmit target value.
    parent_pointer=row["pointer"].rsplit("/",1)[0]
    parent=pointer_get(doc,parent_pointer)
    need(isinstance(parent,dict) and row["key"] in parent,"PARENT_CONTAINER")
    k,pattern,sibs,depth=prior.components(row)
    expected=[prior.enc(x) for x in sorted(parent) if x!=row["key"]]
    need(sibs==expected and depth==parent_pointer.count("/"),"SIBLING_SOURCE")
    # Only structural metadata; no target value, type, child data, or parent values.
    payload=t.canonical({"key":row["key"],"parent_pattern":json.loads(pattern),"depth":depth})
    # One BOS/EOS per fragment, exact ASCII bytes, no truncation or silent eviction.
    parts=[payload[i:i+HARD_WINDOW-2] for i in range(0,len(payload),HARD_WINDOW-2)]
    request={"source":source,"parent_pointer":parent_pointer,"field_pointer":row["pointer"],"required":["key","parent_pattern","depth"],"missing_relation":"masked field type remains unobserved","scope":"structural metadata only; no target value or type request","authority":False}
    if len(parts)>MAX_FRAGMENTS:return {"status":"HOLD_HARD_RESOURCE_LIMIT","request":request,"required_fragments":len(parts),"semantic_sufficiency":None}
    fragments=[{"ordinal":i,"bytes":part.decode("ascii"),"sha256":hashlib.sha256(part).hexdigest(),"tokens":len(part)+2} for i,part in enumerate(parts)]
    need(b"".join(x["bytes"].encode("ascii") for x in fragments)==payload,"REASSEMBLY")
    return {"status":"VERIFIED_STRUCTURAL_FRAGMENT_AVAILABLE","request":request,"fragments":fragments,"payload_sha256":hashlib.sha256(payload).hexdigest(),"processed_tokens_if_consumed":sum(x["tokens"] for x in fragments),"semantic_sufficiency":None}
def main():
    archive,registry,hrain=map(Path,sys.argv[1:4])
    p,d,o=source_archive(archive)
    src=hrain/"tools/janus_verified_source.py";need(original.blob(src.read_bytes())==HRAIN_BLOB,"HRAIN_PIN")
    sys.path.insert(0,str(src.parent.resolve()))
    from janus_verified_source import pointer_get
    sources={};docs={};rows={}
    for entry in p["sources"]:
        name=entry["path"];need(original.PINS[entry["split"]][name]==entry["blob"],"SOURCE_ALLOWLIST")
        raw=(registry/name).read_bytes();need(original.blob(raw)==entry["blob"],"SOURCE_PIN")
        doc=original.parse(raw);need(original.sha(original.encode(doc).encode())==entry["canonical_sha256"],"CANONICAL_SOURCE")
        docs[name]=doc;sources[name]={"repository":"Hawkar-usls/janus-meta-registry","commit":"97f4e22bd15bfb4cb390576102b7a5882b42e56c","path":name,"git_blob":entry["blob"]}
        rows[name]={r["pointer"]:r for r in original.fields(doc)}
    plan=t.seal({"schema":"janus.contextual_intelligence.r311v.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source_plan":PLAN,"source_observation":OBS,"archive_sha256":ZIP_SHA,"hard_window":HARD_WINDOW,"max_fragments":MAX_FRAGMENTS,"mandatory":["key","parent_pattern","depth"],"optional":["sibling_names"],"scope":"archived held diagnostic; structural feasibility only; no prediction authority, no optimizer","authority":False})
    write("plan.json",plan)
    held=d["held"];details=o["details"]["LEARNED"];need(len(held)==len(details)==507,"HELD_COUNT")
    start=time.monotonic_ns();out=[];hist={name:dict(Counter(x["predicted"] for x in records)) for name,records in o["details"].items()}
    # Coverage and classification assessed separately; never infer truth from complete context.
    for row,old in zip(held,details):
        name=row["document"];actual=rows[name][row["pointer"]]
        need(all(row[k]==actual[k] for k in ("key","context","type","path_pattern")) and old["document"]==name and old["pointer"]==row["pointer"] and old["true"]==row["type"],"FIELD_BIND")
        window=old["budget"];_,meta=prior.pack(row,window)
        need(meta==old["coverage"],"COVERAGE_REPLAY")
        route=evidence_floor(row,window)
        overflow=None
        if route["window"] is None:overflow=staged(row,docs[name],pointer_get,sources[name])
        out.append({"document":name,"pointer":row["pointer"],"soft_window":window,"route":route,"overflow":overflow,"previous_prediction":old["predicted"],"semantic_sufficiency":None,"authority":False})
    counts=Counter(x["route"]["status"] for x in out);choices=Counter(str(x["route"]["window"]) for x in out if x["route"]["window"] is not None)
    tokens=sum(x["route"]["window"] or 0 for x in out)
    recovered=[x for x in out if x["overflow"] and x["overflow"]["status"]=="VERIFIED_STRUCTURAL_FRAGMENT_AVAILABLE"]
    result=t.seal({"schema":"janus.contextual_intelligence.r311v.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"held_fields":len(out),"route_counts":dict(counts),"window_counts":dict(choices),"old_prediction_histograms":hist,"train_type_counts":dict(Counter(original.TYPES[x["type"]] for x in d["train"])),"upgraded_windows":sum(x["route"]["window"] is not None and x["route"]["window"]>x["soft_window"] for x in out),"single_window_token_allocation":tokens,"staged_available":len(recovered),"staged_tokens_if_consumed":sum(x["overflow"]["processed_tokens_if_consumed"] for x in recovered),"actual_neural_tokens":0,"gradient_updates":0,"elapsed_ns":time.monotonic_ns()-start,"semantic_sufficiency_confirmed":0,"classification_with_new_route":None,"full_lifecycle_cost":None,"original_maat_gate":o["original_maat_gate"],"rows":out,"authority":False,"gs_delta":0,"scope":"verified structural request and fragment preparation, not actual neural use or live GRAF delivery; historical source readback only"})
    write("observation.json",result)
    print("R311V_RESULT",json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
if __name__=="__main__":main()
