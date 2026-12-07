"""Autonomous two-generation search, pre-materialization forecast, sealed test and durable archive."""
import json,os,random,time,statistics,platform,base64
from pathlib import Path
from janus_model.algorithmic.forge import genome,neighbors,ROOTS,materialize,work_proxy
from janus_model.algorithmic.homeostasis import direct
from tools.algorithmic_r26 import make
from tools.algorithmic_r27 import make_new
from tools.algorithmic_r21_queue import request
from tools.key_cat_log_daily import sha,write_once,REPO
def profile(fn,rows):
    times=[];errors=[]
    for _,r,y,h in rows:
        ts=[]
        for _ in range(7):
            t=time.perf_counter_ns();v=fn(r);ts.append(time.perf_counter_ns()-t)
            if type(v) is not bool or v!=y:
                errors.append(h);break
        if len(ts)==7:times.append(int(statistics.median(ts)))
    return {"n":len(rows),"errors":len(errors),"error_cases":errors[:8],"total_ns":sum(times)}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    cfg=json.loads(Path("protocol/ALGORITHMIC_FORGE_R28.json").read_text());token=os.environ["KEY_HISTORY_WRITE_TOKEN"];rid=os.environ["GITHUB_RUN_ID"]
    history=[]
    for p in cfg["prior_receipts"]:
        obj=json.loads(request("https://api.github.com/repos/"+REPO+"/contents/"+p["path"]+"?ref="+p["ref"],token))
        d=json.loads(base64.b64decode(obj["content"]));h=d.pop("receipt_sha256")
        if h!=p["sha256"] or sha(d)!=h or any(x["mode"]!="direct" for x in d["gate"].values()):raise ValueError("prior receipt")
        history.append({"sha256":h,"runtime":d["runtime"],"baseline":"direct"})
    seen=set();make(2601,180,seen);make(2602,240,seen)
    for seed,n in [(2701,160),(2702,120),(2703,240)]:make_new(seed,n,seen)
    splits=[make_new(seed,n,seen) for seed,n in [(2801,120),(2802,120),(2803,100),(2804,180)]]
    result={};out=Path("runtime/r28");out.mkdir(parents=True,exist_ok=True)
    for family in ("team","eye"):
        fit1,fit2,cal,test=[[x for x in a if x[0]==family] for a in splits];root=genome(family,ROOTS[family]);base=lambda r:direct(family,r);rng=random.Random(2805)
        archive={};forecasts=[]
        def add(g,parent,round,rows,baseline):
            if g["id"] in archive:return
            ratio=sum(work_proxy(root,r) for _,r,_,_ in rows)/max(1,sum(work_proxy(g,r) for _,r,_,_ in rows))
            p={"id":g["id"],"round":round,"parent":parent,"predicted_speed_ratio_proxy":ratio,"predicted_ns_proxy":baseline["total_ns"]/max(ratio,1e-9),"scope":"structural operation proxy before materialization"}
            forecasts.append(p);archive[g["id"]]={"genome":g,"lineage":p,"status":"GENERATED"}
        b1=profile(base,fit1);assert b1["errors"]==0
        add(root,"R27_DIRECT",1,fit1,b1)
        for g in neighbors(root):add(g,root["id"],1,fit1,b1)
        # Freeze forecasts before materializing this generation.
        (out/(family+"-forecast1.json")).write_text(json.dumps(forecasts,indent=2))
        order=list(archive);rng.shuffle(order)
        for i in order:
            a=archive[i];a["fit1"]=profile(materialize(a["genome"]),fit1)
            a["status"]="FIT1_PASS" if not a["fit1"]["errors"] else "REJECT_CORRECTNESS"
        valid=[i for i in order if not archive[i]["fit1"]["errors"]]
        b2=profile(base,fit2);assert b2["errors"]==0
        if valid:
            parent=min(valid,key=lambda i:archive[i]["fit1"]["total_ns"])
            # Explore neighbors of the measured winner; also root-neighbor escape if necessary.
            seeds=[parent]+[i for i in sorted(valid,key=lambda i:archive[i]["fit1"]["total_ns"]) if i!=parent][:1]
            for i in seeds:
                for g in neighbors(archive[i]["genome"]):add(g,i,2,fit2,b2)
        (out/(family+"-forecast2.json")).write_text(json.dumps(forecasts,indent=2))
        order=list(archive);rng.shuffle(order)
        for i in order:
            a=archive[i]
            if a["status"]=="REJECT_CORRECTNESS":continue
            a["fit2"]=profile(materialize(a["genome"]),fit2)
            a["status"]="FIT2_PASS" if not a["fit2"]["errors"] else "REJECT_CORRECTNESS"
        eligible=[a for a in archive.values() if a["status"]=="FIT2_PASS"]
        chosen=min(eligible,key=lambda a:a["fit2"]["total_ns"]) if eligible else None
        bc=profile(base,cal);assert not bc["errors"]
        if chosen:
            chosen["calibration"]=profile(materialize(chosen["genome"]),cal)
        passing=bool(chosen and not chosen["calibration"]["errors"] and chosen["calibration"]["total_ns"]<=bc["total_ns"]*(1-cfg["calibration_min_gain"]))
        selection={"candidate":chosen["genome"]["id"] if chosen else None,"gate":"CANDIDATE" if passing else "R27_DIRECT","calibration_baseline":bc}
        (out/(family+"-selection.json")).write_text(json.dumps(selection,indent=2))
        # Sealed test: evaluate the selected fit candidate and baseline even when calibration vetoes admission.
        bt=profile(base,test);assert not bt["errors"]
        ct=profile(materialize(chosen["genome"]),test) if chosen else None
        accept=bool(passing and ct and not ct["errors"] and ct["total_ns"]<=bt["total_ns"]*(1-cfg["holdout_min_gain"]))
        for a in archive.values():
            if a["status"]=="FIT2_PASS":a["status"]="NOT_SELECTED"
        if chosen:chosen["status"]="RESEARCH_CANDIDATE" if accept else "HOLD_NO_VERIFIED_GAIN"
        result[family]={"generated":len(archive),"rounds":2,"archive":list(archive.values()),"selection":selection,"holdout_baseline":bt,"holdout_candidate":ct,"preferred":chosen["genome"] if accept else "R27_DIRECT","accepted":accept,"oracle_cases":len(fit1)+len(fit2)+len(cal)+len(test)}
    d={"schema":"janus.algorithmic.r28.forge.v1","run_id":rid,"source_commit":os.environ["GITHUB_SHA"],"parent_receipts":history,"results":result,"timing":{"repetitions":7,"clock":"perf_counter_ns","statistic":"per-case median","platform":platform.platform(),"cold_start":False},"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("RESULT",json.dumps({k:{x:v for x,v in a.items() if x!="archive"} for k,a in result.items()}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r28-"+rid,d,token))
if __name__=="__main__":main()
