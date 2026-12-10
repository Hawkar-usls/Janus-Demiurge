"""Distributed content indexing over pinned public HRAiN registry projection.
Latent semantic retrieval is a development experiment, not native comprehension."""
import collections,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from tools.beacon_external_receiver import seal,check
P=Path("projection/assets/hrain-registry-index.json")
ROOT=Path("source")
PIN="1800e8c9d35b13a6cf5be18156ddc0cd58e46ec8"
PROJ="6c9259c43d89569b11351bf8579a3775025fa2f0"
HRAIN="e4ae91372babf8206b2dfed07ff8f1d85d2626d4"
D=512
K=3
CASES=[
 ("pipeline","ROWAN PIPELINE 42969641041","data/rowan/health/receipts/ROWAN-PIPELINE-42969641041-3fa4fad5124cd4ee.json",None),
 ("provider","ROWAN S2 42969641041","data/rowan/receipts/ROWAN-S2-42969641041-1790c5f868ccadf1.json",None),
 ("eye","EYE TRAINING RECEIPT","EYE/generated/EYE-TRAINING-RECEIPT.json",None),
 ("ocean","COUSTEAU SOUTHERN ARGO 90 TWO STAGE","data/JANUS-COUSTEAU-SOUTHERN-ARGO-90-TWO-STAGE-YEAR-SELECTOR-2026-11-09-v1.0.json",None),
 ("content_pipeline","completed mutants coordination status grace credit cap violations","data/rowan/health/receipts/ROWAN-PIPELINE-42969641041-3fa4fad5124cd4ee.json",["completed_mutants",8]),
 ("content_provider","BBC1 YEAST Tsuboyama 2023 mutation G53A pTM lDDT credits charged","data/rowan/receipts/ROWAN-S2-42969641041-1790c5f868ccadf1.json",["cases",0,"mutation","G53A"]),
 ("content_eye","deterministic whole repository ingest no foundation model weight update hard indexing errors","EYE/generated/EYE-TRAINING-RECEIPT.json",["counts","files_indexed",6095]),
 ("content_ocean","separate float ids by year tune choice on 2023 evaluate year 2024 ridge nearest5","data/JANUS-COUSTEAU-SOUTHERN-ARGO-90-TWO-STAGE-YEAR-SELECTOR-2026-11-09-v1.0.json",["result","cohorts","2024",51]),
 ("negative_1","zurblex fuzzyparam 482736",None,None),
 ("negative_2","vexquor narmul 769053",None,None),
 ("negative_3","xyzzoptic plinwesh 915207",None,None)]
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def write(p,x):p.write_bytes(canon(x)+b"\n")
def git(root,*args):return subprocess.check_output(["git","-C",str(root),*args],timeout=30)
def safe(path):
    return isinstance(path,str) and len(path)<500 and path.endswith(".json") and not re.search(r"(holdout|sealed|blind|secret|credential|token|private[_-]?key)",path,re.I) and all(x not in ("",".","..",".git") for x in path.split("/")) and "\\" not in path
def load():
    assert git(Path("projection"),"rev-parse","HEAD").decode().strip()==PROJ
    assert git(ROOT,"rev-parse","HEAD").decode().strip()==PIN
    p=json.loads(P.read_bytes());assert p["sourceCommit"]==PIN and p["nodeCount"]==len(p["nodes"])==210
    assert p["mutationPolicy"]["interfaceWriteAuthority"] is False and p["mutationPolicy"]["interfaceDeleteAuthority"] is False
    nodes=[n for n in p["nodes"] if n.get("path")]
    assert len(nodes)==208 and len({n["path"] for n in nodes})==208
    return p,nodes
def source(n):
    path=n["path"]
    if not safe(path) or n.get("readOnly") is not True or n.get("deleteAllowed") is not False:raise ValueError("POLICY")
    p=ROOT/path
    if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(ROOT.resolve()) or p.stat().st_size>262144:raise ValueError("SIZE_OR_PATH")
    raw=p.read_bytes()
    if sha(raw)!=n["sourceSha256"]:raise ValueError("SOURCE_HASH")
    return json.loads(raw)
def tokens(s):return re.findall(r"[a-z0-9]+|[а-яёіїєґ]+",s.lower())
def vector(s):
    t=tokens(s)[:20000];v=np.zeros(D,dtype=np.float64)
    for w in t:
        j=int.from_bytes(hashlib.sha256(w.encode()).digest()[:4],"big")%D;v[j]+=1
    v=np.log1p(v);norm=np.linalg.norm(v)
    return v/norm if norm else v
def flatten(obj):
    # JSON property names and scalar values are data, not instructions.
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(" ", " "))[:60000]
def seed(i):
    p,nodes=load();out=Path("semantic-shard");out.mkdir(exist_ok=False)
    rows=[];vs=[];excluded=collections.Counter();start=time.monotonic()
    for j,n in enumerate(nodes):
        if j%3!=i:continue
        try:d=source(n)
        except (ValueError,KeyError,TypeError,OSError):excluded["UNAVAILABLE_OR_UNSAFE"]+=1;continue
        text=" ".join(str(n.get(k,"")) for k in ("label","summary","lineageKey","path"))+" "+flatten(d)
        v=vector(text)
        if not np.any(v):excluded["EMPTY"]+=1;continue
        rows.append({"path":n["path"],"source_sha256":n["sourceSha256"],"id":n["id"]});vs.append(v)
    assert rows
    np.save(out/"vectors.npy",np.stack(vs),allow_pickle=False)
    write(out/"rows.json",rows)
    cp=seal({"schema":"janus.key.semantic_shard.r36b13","shard":i,"source":PIN,"projection_sha256":sha(P.read_bytes()),"rows":len(rows),"excluded":dict(excluded),"rows_sha256":sha((out/"rows.json").read_bytes()),"vectors_sha256":sha((out/"vectors.npy").read_bytes()),"elapsed_seconds":time.monotonic()-start,"authority_delta":0})
    write(out/"receipt.json",cp);print(json.dumps(cp,sort_keys=True))
def metrics(rank):
    rr=[];facts=0
    for cid,q,gold,ptr in CASES:
        hits=rank(q)
        rr.append({"id":cid,"hits":hits,"gold":gold,"correct":gold in hits if gold else not hits})
    return {"correct":sum(r["correct"] for r in rr),"cases":rr,"positive_hits":sum(r["correct"] and r["gold"] is not None for r in rr),"negative_abstentions":sum(r["correct"] and r["gold"] is None for r in rr)}
def exam():
    p,nodes=load();out=Path("semantic-exam");out.mkdir(exist_ok=False)
    assert git(Path("hrain"),"rev-parse","HEAD").decode().strip()==HRAIN
    sys.path.insert(0,str(Path("hrain/tools").resolve()))
    import hrain_conversation_context as h
    assert Path(h.__file__).resolve()==Path("hrain/tools/hrain_conversation_context.py").resolve()
    h.validate_projection(p)
    rows=[];mat=[];groups=[];receipts=[]
    for i in range(3):
        d=Path(f"shards/r36b13-shard-{i}");c=json.loads((d/"receipt.json").read_bytes());b=check(c)
        assert b["shard"]==i and b["source"]==PIN and b["projection_sha256"]==sha(P.read_bytes())
        assert b["rows_sha256"]==sha((d/"rows.json").read_bytes()) and b["vectors_sha256"]==sha((d/"vectors.npy").read_bytes())
        r=json.loads((d/"rows.json").read_bytes());v=np.load(d/"vectors.npy",allow_pickle=False)
        assert v.shape==(len(r),D) and len(r)==b["rows"] and np.isfinite(v).all()
        bypath={n["path"]:n for n in nodes}
        assert all(z["path"] in bypath and z["source_sha256"]==bypath[z["path"]]["sourceSha256"] for z in r)
        groups.append((len(rows),len(rows)+len(r)));rows.extend(r);mat.append(v);receipts.append(c["sha256"])
    assert len({r["path"] for r in rows})==len(rows)
    X=np.concatenate(mat);assert len(X)>32
    # Unsupervised corpus-only fit, no query labels. Global bounded SVD,
    # exact shard-local top-k merge under a common score scale.
    u,s,vt=np.linalg.svd(X,full_matrices=False);basis=vt[:32].T
    z=X@basis;zn=np.linalg.norm(z,axis=1);z=z/np.maximum(zn[:,None],1e-12)
    np.save(out/"basis.npy",basis,allow_pickle=False)
    def top(scores,threshold):
        local=[]
        for lo,hi in groups:
            local.extend(sorted(((-float(scores[j]),rows[j]["path"]) for j in range(lo,hi) if scores[j]>=threshold))[:K])
        return [path for _,path in sorted(local)[:K]]
    def lexical(q):return top(X@vector(q),.16)
    def latent(q):
        v=vector(q);a=v@basis;n=np.linalg.norm(a)
        if n<.05:return []
        # Lexical guard limits hash-collision-only hallucinations.
        cosine=z@(a/n);lex=X@v
        return top(np.where(lex>=.08,.7*cosine+.3*lex,-1),.20)
    def hr(q):return [x["path"] for x in h.select_nodes(p,q,limit=K)]
    scores={"hrain_original":metrics(hr),"hashed_lexical":metrics(lexical),"latent_semantic":metrics(latent)}
    facts=[];bypath={n["path"]:n for n in nodes}
    for cid,q,gold,ptr in CASES:
        if ptr is None:continue
        hits=latent(q)
        if gold not in hits:facts.append({"id":cid,"status":"RETRIEVAL_MISS"});continue
        value=source(bypath[gold])
        for key in ptr[:-1]:value=value[key]
        facts.append({"id":cid,"status":"PASS" if value==ptr[-1] else "FAIL","source_sha256":bypath[gold]["sourceSha256"]})
    # Actual iNaiHR public semantic-lens contract, not its browser runtime.
    lens=json.loads(Path("inaihr/.janus/JANUS_PUBLIC_JSON_CONSTELLATION_SEMANTIC_LENS_V1.json").read_bytes())
    assert lens["schema"]=="janus.inaihr.hrain.public_json_constellation_semantic_lens.v1" and lens["readOnly"]["no_contents_write"] is True and lens["readOnly"]["no_provider_billing"] is True
    report=seal({"schema":"janus.key.distributed_semantic.r36b13","source":PIN,"projection":PROJ,"hrain":HRAIN,"run_id":os.environ["GITHUB_RUN_ID"],"indexed_sources":len(rows),"projected_sources":208,"shards":receipts,"latent_dimensions":32,"basis_sha256":sha((out/"basis.npy").read_bytes()),"scores":scores,"exact_pointer_checks":facts,"inaihr_contract_verified":True,"inaihr_runtime_executed":False,"native_answer_accuracy_measured":False,"predictive_prefetch_attested":False,"new_native_weight_updates":0,"independent_snap":False,"external_model_calls":0,"production_authority":False,"gs_delta":0})
    write(out/"report.json",report)
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":
    if sys.argv[1]=="seed":seed(int(sys.argv[2]))
    else:exam()
