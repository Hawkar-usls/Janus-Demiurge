"""Historical chronological learning from durable native receipts. No live authority."""
import collections,gzip,hashlib,json,math,os,random,re,subprocess,sys,time
from pathlib import Path
from tools.key_massive_memory_r36b11 import canonical,records,sha,xml_pages
from tools.beacon_external_receiver import seal,check
PIN="dcecb5633dc8e3b05d4ae022d65df7569efc3a72"
RX=re.compile(r"janus_model/receipts/training-([1-9][0-9]{0,19})\.json")
METRICS=("candidate_eval_loss","incumbent_eval_loss","candidate_anchor_eval_loss","incumbent_anchor_eval_loss")
OUT=Path("failure-evidence")
def git(*args):return subprocess.check_output(["git",*args],timeout=180)
def write(p,v):p.write_bytes(canonical(v)+b"\n")
def collect():
    OUT.mkdir(exist_ok=False)
    state=json.loads(git("show",PIN+":janus_model/state/JANUS_MODEL_STATE.json"))
    tree={}
    for line in git("ls-tree","-r",PIN,"--","janus_model/receipts").decode().splitlines():
        a,p=line.split("\t",1)
        if RX.fullmatch(p):tree[p]=a.split()[2]
    assert 0<len(tree)<=3000
    # First-parent Git order records the publication order, NOT run-ID order.
    # A path changed multiple times is not admitted as immutable.
    events=collections.defaultdict(list);commit=None
    for line in git("log","--first-parent","--reverse","--full-history","--format=@%H","--name-only","--diff-filter=AM",PIN,"--","janus_model/receipts").decode().splitlines():
        if line.startswith("@"):commit=line[1:]
        elif line in tree and commit:events[line].append(commit)
    ordered=[p for p,commits in events.items() if len(commits)==1]
    # dict insertion order follows Git log; multiple receipts published together
    # are not independent chronological next-attempt examples.
    count=collections.Counter(events[p][0] for p in ordered)
    rejects=collections.Counter();valid=[];window=collections.deque(maxlen=8)
    allrows=0
    with gzip.open(OUT/"native-receipts.jsonl.gz","wb") as out, (OUT/"native-receipts.jsonl").open("wb") as plain:
        for p in ordered:
            rid=RX.fullmatch(p)[1]
            try:
                raw=Path(p).read_bytes()
                if len(raw)>250000:raise ValueError("SIZE")
                if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=tree[p]:raise ValueError("BLOB")
                r=json.loads(raw);g=r["promotion_gate"]
                if r["schema"]!="janus.model.training_receipt.v2":raise ValueError("LEGACY")
                if r["status"] not in ("PROMOTED","REJECTED") or g["promote"] is not (r["status"]=="PROMOTED"):raise ValueError("GATE")
                if not all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>=0 for k in METRICS):raise ValueError("METRIC")
                if not all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in ("source_digest","evaluation_contract_sha256")):raise ValueError("HASH")
                if r["claim_ceiling"]["own_weights_trained"] is not True or r["claim_ceiling"]["general_intelligence_proven"] is not False:raise ValueError("CLAIM")
                if r["evaluation_contract"]["contract_sha256"]!=r["evaluation_contract_sha256"]:raise ValueError("CONTRACT")
                if r["status"]=="PROMOTED" and not all(g[k] is True for k in ("adaptive_ok","anchor_ok","verified_improvement_gate")):raise ValueError("PROMOTION")
                if type(r["steps"]) is not int or r["steps"]<=0:raise ValueError("STEPS")
                row={"run_id":rid,"publication_commit":events[p][0],"receipt_sha256":sha(raw),"source_digest":r["source_digest"],"contract":r["evaluation_contract_sha256"],"status":r["status"],"steps":r["steps"],"adaptive_delta":r[METRICS[0]]-r[METRICS[1]],"anchor_delta":r[METRICS[2]]-r[METRICS[3]]}
                line=canonical(row)+b"\n";out.write(line);plain.write(line);allrows+=1
                # Features exclusively from previous validated receipts, no
                # current source, steps, losses, gate, run id or seed as inputs.
                if count[events[p][0]]!=1:
                    window.clear();rejects["MULTI_PUBLICATION"]+=1;continue
                if len(window)>=4 and all(v["contract"]==row["contract"] for v in window):
                    prior=list(window);last=prior[-1]
                    clip=lambda v:max(-1,min(1,v))
                    x={"importance":sum(v["status"]=="REJECTED" for v in prior)/len(prior),"prompt_len":len(prior)*10,"steps":min(last["steps"],1000)/10,"seed_mod":0,"cpu":50+50*clip(last["adaptive_delta"]),"ram":50+50*clip(last["anchor_delta"]),"gpu":0,"event_type":"DEFAULT","style":"default"}
                    valid.append({"run_id":rid,"source_digest":row["source_digest"],"contract":row["contract"],"prior_ids":[v["run_id"] for v in prior],"features":x,"y":int(row["status"]=="REJECTED")})
                window.append(row)
            except (ValueError,TypeError,KeyError,AttributeError,OSError):
                rejects["INVALID_OR_LEGACY"]+=1;window.clear()
    # Preserve only normalized receipts, not raw text or model samples.
    assert allrows>0
    write(OUT/"collection.json",{"snapshot":PIN,"state_attempt_count":state["attempt_count"],"state_rejection_count":state["rejection_count"],"tree_receipt_count":len(tree),"immutable_history_paths":len(ordered),"missing_or_changed_paths":len(tree)-len(ordered),"validated_receipts":allrows,"excluded":dict(rejects),"model_rows":len(valid),"class_counts":dict(collections.Counter(v["y"] for v in valid)),"scope":"historical main Git first-parent publication order; not independent source truth"})
    write(OUT/"features.json",valid)
def dump_exam():
    import bz2,tempfile
    from habitat_beetle import jsonl_page
    root=OUT.resolve();raw=root/"native-receipts.jsonl";z=root/"native-receipts.jsonl.gz"
    count=0;digest=hashlib.sha256()
    for x in records(z,max_bytes=64*1024*1024):
        digest.update(canonical(x["record"])+b"\n");count+=1
    assert digest.hexdigest()==sha(raw.read_bytes())
    cur=0;seen=0;h=hashlib.sha256()
    while True:
        p=jsonl_page(root,raw.name,cursor=cur,max_records=100,mode="jsonl")
        for x in p["records"]:h.update(canonical(x)+b"\n");seen+=1
        if p["eof"]:break
        assert p["next_cursor"]>cur;cur=p["next_cursor"]
    assert seen==count and h.hexdigest()==digest.hexdigest()
    # Streaming stress is synthetic and distinct from actual historic receipts.
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);large=tmp/"large.jsonl.bz2"
        target=32768;body="x"*1024
        with bz2.open(large,"wb") as f:
            for i in range(target):f.write(canonical({"id":i,"text":body})+b"\n")
        n=0;maxoffset=0;start=time.perf_counter()
        for x in records(large,max_bytes=64*1024*1024):
            assert x["record"]["id"]==n;n+=1;maxoffset=x["next_offset"]
        assert n==target
        elapsed=time.perf_counter()-start
        w=tmp/"wiki.json.gz"
        with gzip.open(w,"wb") as f:f.write(b'[\n{"id":"Q1"},\n{"id":"Q2"}\n]\n')
        assert [x["record"]["id"] for x in records(w,"wikidata")]==["Q1","Q2"]
        c=tmp/"cirrus.jsonl";c.write_bytes(b'{"index":{"_id":"1"}}\n{"title":"Example"}\n')
        assert next(records(c,"cirrus"))["record"]=={"title":"Example"}
        x=tmp/"pages.xml.bz2"
        with bz2.open(x,"wb") as f:f.write(b'<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/"><page><title>Example</title><id>1</id><revision><id>2</id><text>sample</text></revision></page></mediawiki>')
        pages=[];assert xml_pages(x,pages.append)==1 and pages[0]["revision_id"]=="2"
        tests={}
        for name,data,mode in [("truncated_array",b'[\n{"x":1},\n',"wikidata"),("bad_pair",b'{"index":{}}\n',"cirrus"),("duplicate_key",b'{"x":1,"x":2}\n',"jsonl"),("nonfinite",b'{"x":NaN}\n',"jsonl")]:
            p=tmp/"bad.jsonl";p.write_bytes(data)
            try:list(records(p,mode))
            except ValueError:tests[name]=True
            else:tests[name]=False
        try:list(records(large,max_bytes=100))
        except ValueError:tests["decompression_budget"]=True
        else:tests["decompression_budget"]=False
        assert all(tests.values())
    write(OUT/"dump-exam.json",{"actual_records":seen,"actual_normalized_bytes":raw.stat().st_size,"original_beetle_page_parity":True,"synthetic_records":n,"synthetic_uncompressed_bytes":maxoffset,"synthetic_decode_seconds":elapsed,"wikidata_fixture":True,"cirrus_fixture":True,"xml_fixture":True,"controls":tests,"full_wikipedia_downloaded":False,"network_input":False})
def train():
    from tachyon_engine import TachyonEngine
    import agape_r1 as ag
    rows=json.loads((OUT/"features.json").read_bytes());collection=json.loads((OUT/"collection.json").read_bytes())
    # Single consistent evaluation contract; select largest cohort without outcomes.
    contract=collections.Counter(x["contract"] for x in rows).most_common(1)[0][0] if rows else None
    rows=[x for x in rows if x["contract"]==contract]
    n=len(rows);a=int(n*.7);b=int(n*.85)
    tr,va,te=rows[:a],rows[a:b],rows[b:]
    # Never train on held-out rows. Purge repeated source digests across splits.
    used={r["source_digest"] for r in tr};va=[r for r in va if r["source_digest"] not in used];used.update(r["source_digest"] for r in va);te=[r for r in te if r["source_digest"] not in used]
    tr=tr[-2000:]
    counts={k:dict(collections.Counter(x["y"] for x in v)) for k,v in (("train",tr),("validation",va),("test",te))}
    report={"schema":"janus.key.failure_prediction.r36b11","snapshot":PIN,"collection":collection,"contract":contract,"split_counts":counts,"predicts":"next persisted native training rejection, not counterfactual benefit of unseen strategies","features":"previous settled receipt observations only","historical_replay":True,"independent_prospective_exam":False,"external_model_calls":0,"production_authority":False,"gs_delta":0,"trained":False}
    if len(tr)<50 or min(len(va),len(te))<10 or len({r["y"] for r in tr})<2:
        report["status"]="HOLD_INSUFFICIENT_DIVERSE_HISTORY";write(OUT/"prediction.json",seal(report));print(json.dumps(report,sort_keys=True));return
    def ax(r):
        x=r["features"];return ag.features(" ".join(f"{k}={v:.2f}" for k,v in sorted(x.items()) if type(v) in (int,float)))
    model=TachyonEngine(model_path=str((OUT/"tachyon.joblib").resolve()))
    assert not model.trained
    for r in tr:model.add_sample(r["features"],{"quality":r["y"],"time":0,"size":0,"score":r["y"]})
    assert model.train()
    agm=ag.init(36);before=sha(canonical(agm));rng=random.Random(36)
    for epoch in range(12):
        rr=tr[:];rng.shuffle(rr)
        for r in rr:ag.update(agm,ax(r),r["y"],.015)
    assert sha(canonical(agm))!=before
    write(OUT/"agape-weights.json",agm)
    reloaded=TachyonEngine(model_path=str((OUT/"tachyon.joblib").resolve()))
    prevalence=sum(r["y"] for r in tr)/len(tr)
    def predictions(rs):
        t=[];g=[]
        for r in rs:
            x=model.predict_outcome(r["features"]);y=reloaded.predict_outcome(r["features"])
            assert x==y and x is not None and math.isfinite(x["quality"])
            t.append(max(0,min(1,x["quality"])));g.append(ag.forward(agm,ax(r))[1])
        return {"always_reject":[1.]*len(rs),"train_prevalence":[prevalence]*len(rs),"rolling_prior":[r["features"]["importance"] for r in rs],"tachyon":t,"agape":g,"symbiosis":[(p+q)/2 for p,q in zip(t,g)]}
    def metrics(rs,ps):
        return {k:{"brier":sum((p-r["y"])**2 for p,r in zip(v,rs))/len(rs),"accuracy":sum((p>=.5)==bool(r["y"]) for p,r in zip(v,rs))/len(rs),"logloss":sum(-r["y"]*math.log(max(p,1e-12))-(1-r["y"])*math.log(max(1-p,1e-12)) for p,r in zip(v,rs))/len(rs)} for k,v in ps.items()}
    vm=metrics(va,predictions(va));selected=min(vm,key=lambda k:(vm[k]["brier"],k))
    tm=metrics(te,predictions(te))
    diverse=all(len({r["y"] for r in rs})==2 for rs in (va,te))
    better=selected in ("tachyon","agape","symbiosis") and tm[selected]["brier"]<min(tm[k]["brier"] for k in ("always_reject","train_prevalence","rolling_prior"))
    report.update(trained=True,validation=vm,test=tm,selected_on_validation=selected,diverse_holdouts=diverse,weights={"tachyon_sha256":sha((OUT/"tachyon.joblib").read_bytes()),"agape_sha256":sha((OUT/"agape-weights.json").read_bytes())},status="HISTORICAL_CANDIDATE_HOLD_PROSPECTIVE" if diverse and better else "REJECT_OR_HOLD_BASELINES")
    write(OUT/"prediction.json",seal(report));print(json.dumps(report,sort_keys=True))
if __name__=="__main__":{"collect":collect,"dump":dump_exam,"train":train}[sys.argv[1]]()
