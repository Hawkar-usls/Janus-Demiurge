"""Clock-blind research head on original native training traces; no production writes."""
import base64, hashlib, io, json, math, os, random, statistics as st, sys, urllib.request, urllib.parse, zipfile
from pathlib import Path

ROOT=Path("runtime/clock-blind-r1")
REPO="Hawkar-usls/Janus-Demiurge"
BLOCK=16
LIMIT=16
def canon(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):
    return hashlib.sha256(x).hexdigest()
def sealed(x):
    return x.get("sha256")==sha(canon({k:v for k,v in x.items() if k!="sha256"}))
def require(b,msg):
    if not b: raise ValueError(msg)
def save(name,x):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_bytes(canon(x)+b"\n")
def read(name):
    return json.loads((ROOT/name).read_bytes())
class ArtifactRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old=urllib.parse.urlsplit(req.full_url)
        new=urllib.parse.urlsplit(newurl)
        require(new.scheme=="https" and not new.username and not new.password,"UNSAFE_REDIRECT")
        if new.hostname!=old.hostname:
            host=new.hostname or ""
            require(host.endswith(".blob.core.windows.net") or host.endswith(".actions.githubusercontent.com") or host.endswith(".githubusercontent.com"),"REDIRECT_HOST")
        redirected=super().redirect_request(req,fp,code,msg,headers,newurl)
        if redirected is not None and new.hostname!=old.hostname:
            for header in ("Authorization","Cookie","Proxy-Authorization"):
                redirected.remove_header(header)
        return redirected

def api(path,limit=4_000_000):
    require(path.startswith("/repos/"+REPO+"/"),"API_SCOPE")
    req=urllib.request.Request("https://api.github.com"+path,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","User-Agent":"JANUS-clock-blind-r1"})
    with urllib.request.build_opener(ArtifactRedirect()).open(req,timeout=60) as f:
        data=f.read(limit+1)
    require(len(data)<=limit,"API_BOUND")
    return data
def obj(path): return json.loads(api(path))
def scalar(node):
    require(node["t"]=="scalar","SCALAR")
    return node["v"]
def field(node,key):
    require(node["t"]=="dict","DICT")
    matches=[v for k,v in node["v"] if scalar(k)==key]
    require(len(matches)==1,"FIELD")
    return matches[0]
def zip_json(z,suffix,max_size):
    names=[n for n in z.namelist() if n==suffix or n.endswith("/"+suffix)]
    require(len(names)==1 and z.getinfo(names[0]).file_size<=max_size,"ZIP_FIELD:"+suffix)
    return json.loads(z.read(names[0]))
def trace_rows(z,rid):
    receipt=zip_json(z,"training-receipt.json",2_000_000)
    continuity=receipt["continuity"]["receipt"]
    require(sealed(continuity),"CONTINUITY_SEAL")
    w=zip_json(z,"native-continuity/latest.json",16_000_000)
    m=w["manifest"]
    require(sealed(m) and m["sha256"]==continuity["manifest_sha256"],"MANIFEST")
    require(sha(canon(m["identity"]))==continuity["identity_sha256"],"IDENTITY")
    payload=base64.b64decode(w["payload"],validate=True)
    require(len(payload)==m["payload_bytes"] and sha(payload)==m["payload_sha256"]==continuity["payload_sha256"],"PAYLOAD")
    node=field(m["tree"],"trace")
    require(node["t"]=="list","TRACE_TYPE")
    trace=[]
    for i,r in enumerate(node["v"],1):
        step=scalar(field(r,"step")); loss=scalar(field(r,"loss_hex")); batch=scalar(field(r,"batch_sha256"))
        require(step==i and math.isfinite(float.fromhex(loss)) and len(batch)==64,"TRACE_ROW")
        trace.append({"step":step,"loss_hex":loss,"batch_sha256":batch})
    require(sha(canon(trace))==continuity["trace_sha256"] and len(trace)==m["step"]==continuity["step"]==continuity["target"],"TRACE_BINDING")
    spans={}
    for p in z.namelist():
        if "/neural-activity/" not in "/"+p or not p.rsplit("/",1)[-1].startswith("TRAIN_STEP-") or not p.endswith(".json"): continue
        require(z.getinfo(p).file_size<=4096,"SPAN_BOUND")
        a=json.loads(z.read(p))
        require(sealed(a) and a["schema"]=="janus.neural.activity.span.v1" and str(a["run_id"])==str(rid) and str(a["attempt"])=="1" and a["operation"]=="TRAIN_STEP" and a["state_reference_sha256"]==continuity["identity_sha256"],"SPAN_BINDING")
        n=a["ordinal"]; ns=a["elapsed_monotonic_ns"]
        require(type(n) is int and n not in spans and type(ns) is int and ns>0 and abs(a["end_utc_ns"]-a["start_utc_ns"]-ns)<=50_000_000,"SPAN_CLOCK")
        spans[n]=ns
    require(set(spans)==set(range(1,len(trace)+1)),"INCOMPLETE_SPANS")
    # No wall time, clock metadata, identifiers, timestamps or CPU time in features.
    losses=[float.fromhex(x["loss_hex"]) for x in trace]
    def features(xs):
        return [st.mean(xs),st.pstdev(xs),xs[-1]-xs[0],st.mean(abs(a-b) for a,b in zip(xs,xs[1:])),len(set(xs))/len(xs)]
    rows=[]
    for i in range(BLOCK,len(trace)-BLOCK+1,BLOCK):
        old=losses[i-BLOCK:i]; new=losses[i:i+BLOCK]
        y=sum(spans[k] for k in range(i+1,i+BLOCK+1))/1e9
        require(y>0 and math.isfinite(y),"TARGET")
        rows.append({"pro":features(old),"retro":features(new),"label":y,"loss_change":new[-1]-old[-1]})
    return rows,{"receipt_sha256":sha(canon(receipt)),"trace_sha256":continuity["trace_sha256"],"spans":len(spans),"blocks":len(rows),"parent":receipt["parent_checkpoint_sha256"],"corpus":receipt["source_digest"],"status":receipt["status"],"anchor_delta":receipt["candidate_anchor_eval_loss"]-receipt["incumbent_anchor_eval_loss"],"adaptive_delta":receipt["candidate_eval_loss"]-receipt["incumbent_eval_loss"]}
def collect():
    runs=obj("/repos/"+REPO+"/actions/workflows/janus-native-model.yml/runs?branch=main&status=completed&per_page=60")["workflow_runs"]
    admitted=[]; rejected=[]; seen_corpus=set()
    for run in runs:
        if len(admitted)>=LIMIT: break
        rid=run["id"]
        if run["conclusion"]!="success" or run["run_attempt"]!=1 or run["head_branch"]!="main": continue
        try:
            arts=obj("/repos/"+REPO+"/actions/runs/"+str(rid)+"/artifacts?per_page=100")["artifacts"]
            choices=[a for a in arts if a["name"]=="janus-native-model-"+str(rid) and not a["expired"] and 0<a["size_in_bytes"]<=60_000_000]
            require(len(choices)==1,"ARCHIVE_NOT_AVAILABLE")
            a=choices[0]
            raw=api("/repos/"+REPO+"/actions/artifacts/"+str(a["id"])+"/zip",60_000_000)
            if a.get("digest"): require(a["digest"]=="sha256:"+sha(raw),"ARTIFACT_DIGEST")
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                rows,receipt=trace_rows(z,rid)
            require(len(rows)>=4,"BLOCK_COUNT")
            require(receipt["corpus"] not in seen_corpus,"DUPLICATE_CORPUS")
            seen_corpus.add(receipt["corpus"])
            admitted.append((run["created_at"],rid,rows,dict(receipt,artifact=a["id"],artifact_sha256=sha(raw),run_id=rid)))
        except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as e:
            rejected.append({"run_id":rid,"reason":str(e)[:160]})
    admitted.sort(key=lambda a:(a[0],a[1]))
    # No adjacent block from the same run may cross the split.
    provenance={"schema":"janus.tachyon.clock_blind.r1.sources","admitted":[a[3] for a in admitted],"rejected":rejected,"source_runs":len(admitted),"target":"sum of original TRAIN_STEP monotonic spans, not wall time","external_llm_calls":0,"synthetic_rows":0}
    save("provenance.json",provenance)
    print("CLOCK_BLIND_SOURCE_AUDIT",json.dumps({"admitted":len(admitted),"rejected":len(rejected),"reasons":dict(__import__("collections").Counter(x["reason"] for x in rejected))},sort_keys=True),flush=True)
    if len(admitted)<8:
        save("train.json",{"status":"HOLD_INSUFFICIENT_REAL_RUNS","rows":[]})
        save("features.json",{"status":"HOLD_INSUFFICIENT_REAL_RUNS","rows":[]})
        save("labels.json",{"status":"HOLD_INSUFFICIENT_REAL_RUNS","rows":[]})
        return
    n=max(3,len(admitted)//3); train=admitted[:-n]; test=admitted[-n:]
    tr=[{k:r[k] for k in ("pro","retro","label")} for _,_,rows,_ in train for r in rows]
    f=[]; labels=[]
    for g,(_,_,rows,_) in enumerate(test):
        for i,r in enumerate(rows):
            key=f"{g}:{i}"
            f.append({"key":key,"pro":r["pro"],"retro":r["retro"]})
            labels.append({"key":key,"label":r["label"],"loss_change":r["loss_change"]})
    save("train.json",{"status":"READY","rows":tr,"groups":len(train)})
    save("features.json",{"status":"READY","rows":f})
    save("labels.json",{"status":"READY","rows":labels,"groups":len(test)})
def fit(rows,key):
    X=[r[key] for r in rows]; Y=[math.log(r["label"]) for r in rows]
    mu=[st.mean(v) for v in zip(*X)]; sd=[max(st.pstdev(v),1e-8) for v in zip(*X)]
    ym=st.mean(Y); ys=max(st.pstdev(Y),1e-8)
    rng=random.Random(124); W=[[rng.uniform(-.15,.15) for _ in mu] for _ in range(6)]
    b=[0.]*6; v=[rng.uniform(-.15,.15) for _ in b]; c=0.
    for epoch in range(80):
        order=list(range(len(X))); rng.shuffle(order)
        for i in order:
            x=[max(-8,min(8,(a-m)/s)) for a,m,s in zip(X[i],mu,sd)]
            h=[math.tanh(sum(a*t for a,t in zip(w,x))+bi) for w,bi in zip(W,b)]
            y=sum(a*t for a,t in zip(v,h))+c
            err=max(-3,min(3,y-(Y[i]-ym)/ys)); lr=.005
            old=v[:]
            for j in range(len(b)):
                v[j]-=lr*err*h[j]
                d=err*old[j]*(1-h[j]**2)
                for k in range(len(x)): W[j][k]-=lr*(d*x[k]+.001*W[j][k])
                b[j]-=lr*d
            c-=lr*err
    return {"mu":mu,"sd":sd,"ym":ym,"ys":ys,"W":W,"b":b,"v":v,"c":c}
def predict(m,x):
    z=[max(-8,min(8,(a-b)/s)) for a,b,s in zip(x,m["mu"],m["sd"])]
    h=[math.tanh(sum(a*t for a,t in zip(w,z))+bi) for w,bi in zip(m["W"],m["b"])]
    return math.exp(max(-20,min(20,m["ym"]+m["ys"]*(sum(a*t for a,t in zip(m["v"],h))+m["c"]))))
def train():
    a=read("train.json"); f=read("features.json")
    if a["status"]!="READY" or f["status"]!="READY":
        save("predictions.json",{"status":"HOLD","rows":[]}); save("weights.json",{"status":"HOLD"}); return
    require(not (ROOT/"labels.json").exists(),"HOLDOUT_LABEL_LEAK")
    rows=a["rows"]; models={k:fit(rows,k) for k in ("pro","retro")}
    baseline=st.median(r["label"] for r in rows)
    # Train-only nearest-neighbour rule, independent for each information set.
    def nearest(k,x):
        m=models[k]; d=lambda r:sum(((a-b)/s)**2 for a,b,s in zip(r[k],x,m["sd"]))
        return st.median(r["label"] for r in sorted(rows,key=d)[:max(3,int(math.sqrt(len(rows))))])
    output=[]
    for r in f["rows"]:
        require(set(r)=={"key","pro","retro"},"FEATURE_LEAK")
        output.append({"key":r["key"],"count_baseline":baseline,**{k:predict(models[k],r[k]) for k in models},**{k+"_knn":nearest(k,r[k]) for k in models}})
    save("weights.json",{"status":"RESEARCH_ONLY","models":models,"training_rows":len(rows)})
    save("predictions.json",{"status":"PREDICTIONS_FROZEN","rows":output,"features_sha256":sha(canon(f))})
def evaluate():
    p=read("predictions.json"); labels=read("labels.json"); source=read("provenance.json")
    if p["status"]!="PREDICTIONS_FROZEN":
        save("result.json",{"status":"HOLD_INSUFFICIENT_REAL_RUNS","source_runs":source["source_runs"],"gs_delta":0}); print((ROOT/"result.json").read_text(),flush=True); return
    by={r["key"]:r for r in labels["rows"]}
    require(len(by)==len(labels["rows"])==len(p["rows"]) and set(by)=={r["key"] for r in p["rows"]},"PAIRING")
    keys=["count_baseline","pro","retro","pro_knn","retro_knn"]
    groups={}
    for r in p["rows"]:
        y=by[r["key"]]["label"]; g=r["key"].split(":")[0]
        groups.setdefault(g,[]).append({k:abs(math.log(r[k]/y)) for k in keys})
    scores={k:st.mean(st.mean(v[k] for v in rows) for rows in groups.values()) for k in keys}
    paired={k:[st.mean(v["count_baseline"]-v[k] for v in rows) for rows in groups.values()] for k in ("pro","retro")}
    # Three axes: measured operation duration, internally reconstructed duration,
    # and real but non-admitted learning dynamics. Never infer growth from elapsed seconds.
    triplets=[]
    for r in p["rows"]:
        label=by[r["key"]]
        triplets.append({"key":r["key"],"objective_operation_seconds":label["label"],
                         "predicted_seconds":r["pro"],"reconstructed_seconds":r["retro"],
                         "training_loss_change":label["loss_change"],
                         "admitted_capability_gain":None,
                         "growth_status":"BLOCK_LOSS_CHANGE_NOT_HELDOUT_CAPABILITY"})
    save("temporal_self_awareness.json",{"schema":"janus.tachyon.temporal_self_awareness.r1","scope":"historical native training operation blocks","triplets":triplets,
          "run_level_candidate_evaluation":source["admitted"],"production_admission":False,"gs_delta":0})
    print("TEMPORAL_SELF_AWARENESS",json.dumps({"measured_blocks":len(triplets),"source_runs":source["source_runs"],"growth_admitted":False},sort_keys=True),flush=True)
    save("result.json",{"status":"REAL_HISTORICAL_SHADOW_EXAM__INDEPENDENT_FRESH_REPLICATION_HOLD","source_runs":source["source_runs"],"holdout_groups":len(groups),"holdout_blocks":len(by),"group_weighted_mean_absolute_log_error":scores,"paired_group_gain_vs_count":paired,"all_baselines_beaten":{k:scores[k]<min(scores["count_baseline"],scores[k+"_knn"]) for k in ("pro","retro")},"predictions_sha256":sha(canon(p)),"labels_sha256":sha(canon(labels)),"candidate_training_dynamics_not_admitted_growth":source["admitted"],"no_production_weight_changes":True,"gs_delta":0,"claim_ceiling":"completed historical TRAIN_STEP call durations; prospective prefix vs retrospective reconstruction; not phenomenal time, wall duration or newly acquired capability"})
    print((ROOT/"result.json").read_text())
if __name__=="__main__":
    {"collect":collect,"train":train,"evaluate":evaluate}[sys.argv[1]]()
