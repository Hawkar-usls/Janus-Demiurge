"""CINEMA -> proposal -> bounded acquired algorithmic calibration; no provider calls."""
import os,json,random,base64,hashlib
from pathlib import Path
from urllib.request import Request,build_opener
from tools.key_cat_log_daily import NoRedirect,sha,write_once,REPO
from janus_model.algorithmic.cinema_interaction import oracle,train,predict,raw_baseline,valid
def source(pin):
    url="https://api.github.com/repos/"+pin["repository"]+"/contents/"+pin["path"]+"?ref="+pin["ref"]
    with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"JANUS-CINEMA-EXAM","Accept":"application/vnd.github+json"}),timeout=20) as r:obj=json.load(r)
    raw=base64.b64decode(obj["content"])
    if obj["sha"]!=pin["blob"] or hashlib.sha256(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=pin["blob"]:raise ValueError("pin")
    d=json.loads(raw);receipt=d.pop("receipt_sha256")
    if sha(d)!=receipt or receipt!=pin["receipt_sha256"] or d["external_receipt"]["receipt_sha256"]!=pin["external_receipt_sha256"] or d["film_id"]!=1011:raise ValueError("receipt")
    if not any(x["mechanism_id"]==pin["mechanism_id"] and x["state"]=="PROPOSAL_ONLY" for x in d["rubicon"]["candidates"]):raise ValueError("proposal")
def cases(seed,n,seen,large=False):
    rng=random.Random(seed);out=[];counts={k:0 for k in ("DECREASE","STABLE","INCREASE","UNKNOWN")}
    for _ in range(300000):
        if all(v==n for v in counts.values()):return out
        a=rng.randint(11,60) if large else rng.randint(2,20);b=rng.randint(11,60) if large else rng.randint(2,20)
        r={"before":rng.randint(0,a*2),"after":rng.randint(0,b*2),"before_minutes":a,"after_minutes":b,"comparable":rng.random()>.12,"complete":rng.random()>.12}
        if rng.random()<.04:r["after_minutes"]=0
        h=sha(r)
        if h in seen:continue
        y=oracle(r)
        if counts[y]>=n:continue
        counts[y]+=1;seen.add(h);out.append((r,y))
    raise ValueError("case bound")
def score(rows,fn):
    labels={k:{"n":0,"correct":0} for k in ("DECREASE","STABLE","INCREASE","UNKNOWN")}
    for r,y in rows:
        labels[y]["n"]+=1;labels[y]["correct"]+=int(fn(r)==y)
    return {"n":len(rows),"correct":sum(v["correct"] for v in labels.values()),"labels":labels}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    pin=json.loads(Path("protocol/CINEMA_REVANCHE_INTERACTION_R21.json").read_text());source(pin);seen=set();fit=cases(21001,120,seen);test=cases(21002,100,seen,True)
    model=train(fit);out=Path("runtime/cinema-r21");out.mkdir(parents=True,exist_ok=True);(out/"MODEL.json").write_text(json.dumps(model,indent=2))
    result={"raw_count_baseline":score(test,raw_baseline),"learned_rate_model":score(test,lambda r:predict(r,model)),"exact_rule":score(test,oracle)}
    rid=os.environ["GITHUB_RUN_ID"];token=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    archive={"schema":"janus.nimb.cinema.interaction.v1","source":pin,"model":model,"training_sha256":sha(fit),"training_count":len(fit),"run_id":rid};archive["receipt_sha256"]=sha(archive)
    write_once("metabolism","cinema-r21-interaction-model-"+rid,archive,token)
    d={"schema":"janus.cinema.r21.assimilation.exam.v1","run_id":rid,"source_commit":os.environ["GITHUB_SHA"],"proposal":pin,"training":len(fit),"holdout":len(test),"holdout_sha256":sha(test),"result":result,"model_sha256":sha(model),"model_archive_sha256":archive["receipt_sha256"],"provider_calls":0,"paid_budget":0,"full_film_viewed":False,"native_neural_weights_changed":False,"home":False,"independent_snap":False,"gs_delta":None}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("EXAM",json.dumps(d));print("RECEIPT",write_once("metabolism","cinema-r21-interaction-"+rid,d,token))
if __name__=="__main__":main()
