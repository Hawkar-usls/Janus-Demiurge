"""ZERN0 R3 bounded structural-key selector. Real ORAEC glyph words; no semantic authority."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import urllib.request

SOURCE_PIN = "b83a0ee5fae27a40d4c0a2a9a8c9c2973d45e9cd"
CORE_PIN = "a3636bdfcb4e29355b475307aa0019d2004ba549"
CORE_BLOB = "ac03917dc0668c1e8794ea246d9dc5e20cf061a1"
PARENT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
METHODS = ("B0_UNIGRAM", "B1_DIRECTIONAL_CONTEXT_COUNT", "M1_DIRECTIONAL_PPMI_SVD")
SHORT = ("freq", "context", "svd")
FILES = {"train": ["oraec693.json","oraec420.json","oraec298.json","oraec848.json","oraec956.json","oraec392.json","oraec995.json","oraec875.json","oraec739.json","oraec910.json","oraec640.json","oraec379.json","oraec768.json","oraec678.json","oraec887.json","oraec985.json","oraec962.json","oraec180.json"], "dev": ["oraec547.json","oraec583.json","oraec728.json","oraec599.json","oraec803.json","oraec901.json"], "test": ["oraec680.json","oraec291.json","oraec872.json","oraec960.json","oraec782.json","oraec539.json"]}
LABELS = "ABC"
CAP = 24
CONTEXT = 128

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def write(path, value):
    with path.open("xb") as f:
        f.write(canon(value))

def load(path):
    return json.loads(path.read_bytes())

def prompts(case, rates):
    options = [f"{name}:{pct}%:{g}" for name,pct,g in zip(SHORT,rates,case["predictions"])]
    prefix = f"{case['left']} ? {case['right']} choose key (past %): "
    result = []
    for k in range(3):
        order = [(i+k)%3 for i in range(3)]
        prompt = prefix+" ".join(f"{label}={options[j]}" for label,j in zip(LABELS,order))+". Answer:"
        result.append((order,prompt))
    return result

def valid_glyph(s):
    return isinstance(s,str) and bool(s.strip()) and any(0x13000<=ord(c)<=0x1342f for c in s) and all(c.isspace() or 0x13000<=ord(c)<=0x1345f for c in s)

def read_sources(core):
    groups = {k:[] for k in FILES}
    reveal = {}
    provenance = []
    for split,names in FILES.items():
        for name in names:
            url = f"https://raw.githubusercontent.com/oraec/corpus_raw_data/{SOURCE_PIN}/{name}"
            with urllib.request.urlopen(url,timeout=20) as response:
                raw = response.read(2_000_001)
            require(len(raw)<=2_000_000,"SOURCE_SIZE")
            doc = json.loads(raw)[name[:-5]]
            require(doc["credits"]["license"]=="cc-by-sa-4.0","SOURCE_LICENSE")
            rows = []
            count=0
            missing=0
            for si,sentence in enumerate(doc["sentences"]):
                segment=[]
                def flush():
                    if segment:
                        rows.append({"row":len(rows),"tokens":list(segment)})
                        segment.clear()
                for ti,tok in enumerate(sentence.get("token",[])):
                    g=tok.get("hiero")
                    if not valid_glyph(g):
                        missing+=1
                        flush()
                        continue
                    g=g.strip()
                    key=core.opaque_token(g)
                    require(key not in reveal or reveal[key]==g,"GLYPH_HASH_COLLISION")
                    reveal[key]=g
                    segment.append({"token":key,"status":"certain","source_sentence":si,"source_word":ti})
                    count+=1
                flush()
            groups[split].append({"doc":name,"rows":rows})
            provenance.append({"file":name,"split":split,"url":url,"sha256":sha(raw),"credits":doc["credits"],"encoded_words":count,"gaps":missing})
    require(len({x["file"] for x in provenance})==30,"SOURCE_MEMBERSHIP")
    return groups,reveal,provenance

def ranked_cases(core,docs,model,reveal):
    """Expose the existing evaluator's per-mask rankings, and later check aggregate equality."""
    import numpy as np
    vocab=model["vocab"]
    V=len(vocab)
    require(V>0 and model["features"],"NO_TRAIN_VOCAB_OR_CONTEXT")
    N=max(1,model["train_target_total"])
    C=max(1,len(model["features"]))
    prior=np.array([math.log((model["freq"][t]+1)/(N+V)) for t in vocab],dtype=np.float64)
    den=np.array([model["row_context_totals"].get(t,0)+C for t in vocab],dtype=np.float64)
    uni=sorted(range(V),key=lambda i:(-model["freq"][vocab[i]],vocab[i]))[0]
    result=[]
    for d,row,toks,i,item in core.iter_positions(docs):
        if item["status"]!="certain" or item["token"] not in model["vidx"]:
            continue
        feats=[model["cidx"][c] for c in core.directional_context(toks,i) if c in model["cidx"]]
        if not feats:
            continue
        counts=prior.copy()
        for cj in feats:
            counts+=np.log((model["counts"][:,cj]+1)/den)
        ppmi=model["reconstructed"][:,feats].mean(axis=1)
        choices=[uni,core.sorted_rank_indices(counts,vocab)[0],core.sorted_rank_indices(ppmi,vocab)[0]]
        loc=[d["doc"],item["source_sentence"],item["source_word"]]
        ident=sha(canon(loc))
        record={"id":ident,"left":reveal[toks[i-1]["token"]] if i>0 else "-",
                "right":reveal[toks[i+1]["token"]] if i+1<len(toks) else "-",
                "predictions":[reveal[vocab[x]] for x in choices]}
        result.append((record,{"id":ident,"location":loc,"actual":reveal[item["token"]]}))
    require(len({x[0]["id"] for x in result})==len(result),"MASK_ID_COLLISION")
    return result

def compare_core(core,docs,model,reveal):
    result=core.evaluate(docs,model)
    rows=ranked_cases(core,docs,model,reveal)
    require(len(rows)==result["evaluable_test_masks"],"CORE_MASK_REPLAY")
    for i,name in enumerate(METHODS):
        n=len(rows)
        observed=sum(c["predictions"][i]==r["actual"] for c,r in rows)/n if n else None
        require(observed==result["metrics"][name]["top1_accuracy"],"CORE_RANK_REPLAY")
    return result,rows

def prepare(reg,out):
    core_dir=reg/"research"/"linear_a"
    require(subprocess.check_output(["git","-C",str(reg),"rev-parse","HEAD"],text=True).strip()==CORE_PIN,"CORE_COMMIT")
    file=core_dir/"janus_linear_a_r4_self_supervised_structural_learning_v0_1.py"
    raw=file.read_bytes()
    require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==CORE_BLOB,"CORE_BLOB")
    sys.path.insert(0,str(core_dir))
    import janus_linear_a_r4_self_supervised_structural_learning_v0_1 as core
    groups,reveal,provenance=read_sources(core)
    model=core.build_train_model(groups["train"],min_freq=5,rank=32)
    dev,_=compare_core(core,groups["dev"],model,reveal)
    test,rows=compare_core(core,groups["test"],model,reveal)
    require(dev["evaluable_test_masks"]>0,"NO_DEV_SUPPORT")
    rates=[round(100*dev["metrics"][k]["top1_accuracy"]) for k in METHODS]
    best_dev=max(range(3),key=lambda i:(dev["metrics"][METHODS[i]]["top1_accuracy"],-i))
    disagree=[(c,r) for c,r in rows if len(set(c["predictions"]))>1]
    eligible=[(c,r) for c,r in disagree if all(len(p.encode())+2<=CONTEXT for _,p in prompts(c,rates))]
    subset=sorted(eligible,key=lambda x:x[0]["id"])[:CAP]
    projection={"schema":"zern0.r3.key_projection","license":"CC BY-SA 4.0","dev_accuracy_pct":rates,"rows":[x[0] for x in subset]}
    gold={"schema":"zern0.r3.reference","projection_sha256":sha(canon(projection)),
          "sources":provenance,"core_commit":CORE_PIN,"core_blob":CORE_BLOB,
          "train_vocab":len(model["vocab"]),"train_target_total":int(model["train_target_total"]),
          "dev":dev,"test":test,"full_core_replay":True,"dev_best":best_dev,
          "disagreement_masks":len(disagree),"fit_masks":len(eligible),"sample_n":len(subset),
          "references":[dict(r,predictions=c["predictions"]) for c,r in subset]}
    out.mkdir(parents=True,exist_ok=False)
    write(out/"projection.json",projection)
    write(out/"reference.json",gold)
    print("ZERN0_R3_FREEZE",len(subset),gold["projection_sha256"],"vocab",gold["train_vocab"],flush=True)
    print("ZERN0_R3_CORE",json.dumps({"dev":dev,"test":test,"disagreement":len(disagree),"fit":len(eligible)}),flush=True)

def native(inp,out):
    from janus_model.model import ByteTokenizer
    from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    from tools.tachyon_temporal_anchor_r2 import selection
    from tools.god_dialogue_generation_recovery import weights_digest
    import torch
    p=load(inp)
    require(set(p)=={"schema","license","dev_accuracy_pct","rows"} and p["schema"]=="zern0.r3.key_projection","INPUT_SCHEMA")
    require(len(p["rows"])<=CAP and len(p["dev_accuracy_pct"])==3,"INPUT_BOUNDS")
    require(all(type(a)==int and 0<=a<=100 for a in p["dev_accuracy_pct"]),"DEV_PCT")
    ck=preflight(PROMOTED,expected_sha256=PARENT)
    m,_=load_checkpoint(PROMOTED,expected_sha256=ck)
    m.eval().requires_grad_(False)
    torch.set_num_threads(2)
    before=weights_digest(m)
    rows=[]
    with torch.no_grad():
        for c in p["rows"]:
            require(set(c)=={"id","left","right","predictions"} and len(c["predictions"])==3,"CASE_SCHEMA")
            require(all(valid_glyph(x) for x in c["predictions"]) and all(x=="-" or valid_glyph(x) for x in (c["left"],c["right"])),"GLYPH_SCHEMA")
            scores=[]; hashes=[]
            for order,prompt in prompts(c,p["dev_accuracy_pct"]):
                require(len(ByteTokenizer.encode(prompt,bos=True))+1<=m.config.context_length,"NO_TRUNCATION")
                row=[0.0]*3
                for label,index in zip(LABELS,order):
                    require(len(ByteTokenizer.encode(label,eos=False))==1,"LABEL_BYTES")
                    row[index]=continuation_avg_nll(m,prompt,label)
                require(all(math.isfinite(x) for x in row),"NONFINITE")
                scores.append(row);hashes.append(sha(prompt.encode()))
            rows.append(dict(id=c["id"],scores=scores,prompt_sha256=hashes,choice=selection(scores)))
    after=weights_digest(m)
    require(before==after and sha256_file(PROMOTED)==ck and all(p.grad is None for p in m.parameters()),"MODEL_MUTATED")
    report={"schema":"zern0.r3.native","run_id":os.environ["GITHUB_RUN_ID"],"projection_sha256":sha(inp.read_bytes()),
            "checkpoint_sha256":ck,"weights_before_sha256":before,"weights_after_sha256":after,
            "gradient_updates":0,"training_authorized":False,"promotion_authorized":False,"independent_exam":False,
            "reference_provided":False,"forward_calls":9*len(rows),"rows":rows}
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,report)
    print("ZERN0_R3_NATIVE",len(rows),report["forward_calls"],ck,flush=True)

def choice_replay(scores):
    require(len(scores)==3 and all(len(r)==3 and all(math.isfinite(v) for v in r) for r in scores),"SCORES")
    means=[statistics.mean(r[i] for r in scores) for i in range(3)]
    rank=sorted(range(3),key=lambda i:(means[i],i))
    votes=[min(range(3),key=lambda i:(r[i],i)) for r in scores]
    gap=means[rank[1]]-means[rank[0]]
    return {"index":rank[0] if votes.count(rank[0])>=2 and gap>=.01 else None,
            "forced_index":rank[0],"margin":gap,"votes":votes,"mean_nll":means}

def grade(proj,ref,native_file,out):
    p,g,n=map(load,(proj,ref,native_file))
    digest=sha(proj.read_bytes())
    require(digest==g["projection_sha256"]==n["projection_sha256"],"INPUT_BINDING")
    require(n["run_id"]==os.environ["GITHUB_RUN_ID"] and n["checkpoint_sha256"]==PARENT,"RUN_BINDING")
    require(n["gradient_updates"]==0 and n["weights_before_sha256"]==n["weights_after_sha256"] and not n["reference_provided"],"MODEL_READONLY")
    require(len(p["rows"])==len(g["references"])==len(n["rows"]) and n["forward_calls"]==9*len(n["rows"]),"CASE_ACCOUNTING")
    results=[]
    for c,truth,a in zip(p["rows"],g["references"],n["rows"]):
        require(c["id"]==truth["id"]==a["id"] and c["predictions"]==truth["predictions"],"ID_BINDING")
        require([sha(x.encode()) for _,x in prompts(c,p["dev_accuracy_pct"])]==a["prompt_sha256"],"PROMPT_BINDING")
        require(choice_replay(a["scores"])==a["choice"],"CHOICE_REPLAY")
        hits=[x==truth["actual"] for x in c["predictions"]]
        i=a["choice"]["index"]; forced=a["choice"]["forced_index"]
        results.append(dict(id=c["id"],location=truth["location"],left=c["left"],right=c["right"],
            predictions=c["predictions"],actual=truth["actual"],hits=hits,native_choice=i,
            native_forced_choice=forced,native_correct=i is not None and hits[i],
            native_forced_correct=hits[forced],margin=a["choice"]["margin"]))
    ncase=len(results)
    method_correct=[sum(r["hits"][i] for r in results) for i in range(3)]
    out.parent.mkdir(parents=True,exist_ok=True)
    report={"schema":"zern0.r3.graded","status":"DEVELOPMENT_DIAGNOSTIC_ONLY_HOLD" if ncase else "NO_EVALUABLE_SELECTOR_CASES_HOLD",
            "projection_sha256":digest,"native_sha256":sha(native_file.read_bytes()),"reference_sha256":sha(ref.read_bytes()),
            "run_id":n["run_id"],"checkpoint_sha256":n["checkpoint_sha256"],"weights_before_sha256":n["weights_before_sha256"],
            "weights_after_sha256":n["weights_after_sha256"],"gradient_updates":0,"reference_provided_to_native":False,
            "full_core_replay":g["full_core_replay"],"train_vocab":g["train_vocab"],"train_target_total":g["train_target_total"],
            "dev":g["dev"],"test":g["test"],"disagreement_masks":g["disagreement_masks"],"fit_masks":g["fit_masks"],"sample_n":ncase,
            "method_correct":dict(zip(METHODS,method_correct)),"dev_best_method":METHODS[g["dev_best"]],
            "dev_best_correct":method_correct[g["dev_best"]],"native_correct":sum(r["native_correct"] for r in results),
            "native_forced_correct":sum(r["native_forced_correct"] for r in results),"native_abstentions":sum(r["native_choice"] is None for r in results),
            "oracle_correct":sum(any(r["hits"]) for r in results),"sample_files":sorted({r["location"][0] for r in results}),
            "training_authorized":False,"promotion_authorized":False,"independent_exam":False,
            "claim_ceiling":"Structural word restoration from real text; fixed key choice only, no arbitrary key invention or semantic translation; no independent pretraining exclusion; no MAAT or SURVIVE substitution.",
            "results":results}
    write(out,report)
    print("ZERN0_R3_GRADE",json.dumps({k:v for k,v in report.items() if k not in ("results","dev","test")}),flush=True)

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("prepare"); a.add_argument("--registry",type=Path,required=True); a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("native"); a.add_argument("--input",type=Path,required=True); a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("grade")
    for x in ("projection","reference","native","out"): a.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    if a.mode=="prepare":prepare(a.registry,a.out)
    elif a.mode=="native":native(a.input,a.out)
    else:grade(a.projection,a.reference,a.native,a.out)
if __name__=="__main__":
    main()
