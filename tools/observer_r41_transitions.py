"""Real HAPT chronological observations. Frozen Native Model; no gradient authority.
Reference/fit/gate/test subjects never overlap. All complete 10s episodes on
the acquisition clock for fit/gate/test; no label-conditioned test selection, padding or splicing.
Reference groups are unordered computational batches of actual labelled 2s windows, never scored as time episodes.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from collections import Counter, defaultdict

ROOT=Path("runtime/revision")
URL="https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip"
CHECKPOINT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
NS=2_000_000_000
BASE=(.60,.33,.35,.05,NS)
ROLES={"reference":list(range(1,15)),"fit":list(range(15,18)),
       "gate":list(range(18,21)),"test":list(range(21,31))}
OLD={"repeat":3,"expiry":3,"margin":1.01}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return sha(canonical(x))
def read(name):
    x=json.loads((ROOT/(name+".json")).read_bytes())
    need(x["sha256"]==digest({k:v for k,v in x.items() if k!="sha256"}),"SEAL_"+name)
    return x
def save(name,**x):
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/(name+".json")).open("xb") as f:f.write(canonical({**x,"sha256":digest(x)})+b"\n")

def acquire():
    import numpy as np
    from urllib.request import urlopen
    from zipfile import ZipFile
    with urlopen(URL,timeout=180) as f:
        need(f.geturl().startswith("https://archive.ics.uci.edu/"),"ORIGIN")
        raw=f.read(150_000_001)
    need(0<len(raw)<=150_000_000,"SIZE")
    need(sha(raw)=="4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09","ARCHIVE_DRIFT")
    z=ZipFile(io.BytesIO(raw))
    names=z.namelist()
    if not any(n.endswith("RawData/labels.txt") for n in names):
        nested=[n for n in names if n.endswith(".zip")]
        need(len(nested)==1 and z.getinfo(nested[0]).file_size<=150_000_000,"NESTED")
        z=ZipFile(io.BytesIO(z.read(nested[0])));names=z.namelist()
    need(len(names)==len(set(names)),"DUP_NAMES")
    labelname=[n for n in names if n.endswith("RawData/labels.txt")]
    need(len(labelname)==1,"LABEL_SOURCE")
    prefix=labelname[0].removesuffix("labels.txt")
    labels=np.loadtxt(io.BytesIO(z.read(labelname[0])),dtype=int,ndmin=2)
    need(labels.shape[1]==5 and set(labels[:,1])==set(range(1,31)) and set(labels[:,2])==set(range(1,13)),"LABEL_SCHEMA")
    roles={p:k for k,v in ROLES.items() for p in v}
    records=[];members={};occ=Counter();ref_atoms=defaultdict(list)
    def measure(sample):
        sid=sha(sample.astype("<f8").tobytes());occ[sid]+=1
        m=sample.mean(0)
        x=(np.stack([np.sign(m)*np.log1p(abs(m)),np.log1p(sample.std(0)),
              np.log1p(abs(sample).mean(0)),np.log1p(np.sqrt((sample**2).mean(0)))],axis=1).ravel()/8).tolist()
        return sid,x
    for exp,subject in sorted({(int(a),int(b)) for a,b in labels[:,:2]}):
        parts=[]
        for sensor in ("acc","gyro"):
            name=f"{prefix}{sensor}_exp{exp:02d}_user{subject:02d}.txt"
            need(0<z.getinfo(name).file_size<12_000_000,"MEMBER_BOUND")
            b=z.read(name);members[name]=sha(b)
            x=np.loadtxt(io.BytesIO(b),ndmin=2)
            need(x.shape[1]==3 and np.isfinite(x).all(),"SENSOR_SHAPE")
            parts.append(x)
        need(parts[0].shape==parts[1].shape,"SENSOR_ALIGNMENT")
        data=np.hstack(parts);truth=np.full(len(data),-2,dtype=int)
        for _,_,activity,lo,hi in labels[(labels[:,0]==exp)&(labels[:,1]==subject)]:
            # Keep the interior only. Avoid the ambiguous inclusive boundary
            # and indexing-origin sample at either end of a published label.
            need(0<=lo<hi<=len(data) and np.all(truth[lo+1:hi]==-2),"LABEL_INTERVAL")
            truth[lo+1:hi]=int(activity-1) if activity<=6 else -1
        if roles[subject]=="reference":
            # Keep every complete nonoverlapping 2s window strictly inside a
            # stable published interval, even when a 10s episode cannot fit.
            for _,_,activity,lo,hi in labels[(labels[:,0]==exp)&(labels[:,1]==subject)]:
                if activity>6:continue
                for off in range(int(lo)+1,int(hi)-99,100):
                    need(np.all(truth[off:off+100]==activity-1),"REFERENCE_LABEL")
                    sid,x=measure(data[off:off+100])
                    ref_atoms[int(activity)-1].append((dict(subject=subject,exp=exp,start=off,id=sid),x))
            continue
        for start in range(0,len(data)-499,500):
            ids=[];features=[];targets=[]
            for j in range(5):
                off=start+j*100;sample=data[off:off+100]
                sid,x=measure(sample);ids.append(sid);features.append(x)
                lab=truth[off:off+100]
                targets.append(int(lab[0]) if np.all(lab==lab[0]) else -2)
            key=digest([exp,subject,start,ids])
            records.append((dict(key=key,role=roles[subject],subject=subject,
                                 exp=exp,start=start,ids=ids,x=features),targets))
    excluded=Counter();rows=[];dev={};tune={};answers={}
    for row,y in records:
        role=row["role"];key=row["key"]
        if any(occ[s]!=1 for s in row["ids"]):
            excluded[role]+=1;continue
        if role=="test":answers[key]=y
        else:dev[key]=-1;tune[key]=y
        rows.append(row)
    # R3 projection expects batches of five. Reference windows are only a
    # labelled neighbor bank; no time semantics or cross-interval episode.
    support={}
    for activity in range(6):
        original=ref_atoms[activity]
        clean=[(m,x) for m,x in original if occ[m["id"]]==1]
        excluded["reference_windows"]+=len(original)-len(clean)
        support[str(activity)]=5*(len(clean)//5)
        for i in range(0,len(clean)-4,5):
            batch=clean[i:i+5];refs=[m for m,x in batch];ids=[m["id"] for m in refs]
            key=digest(["reference",activity,refs])
            rows.append(dict(key=key,role="reference",subject=refs[0]["subject"],
                             reference_members=refs,ids=ids,x=[x for m,x in batch]))
            dev[key]=activity
    print("HAPT_REFERENCE_SUPPORT",support)
    need(min(support.values())>=100,"CLASS_SUPPORT")
    need(len(rows)==len({r["key"] for r in rows}) and
         {m["subject"] for r in rows if r["role"]=="reference" for m in r["reference_members"]}==set(ROLES["reference"])
         and all(sum(r["subject"]==s for r in rows if r["role"]!="reference")>5 for s in range(15,31)),"SUPPORT")
    need(digest([r for r in rows if r["role"]=="test"])=="a48b92cdec3c293ad0700eefafa5cee688802c51800054c0270c046ec6bdccd2"
         and digest(answers)=="d73e0490b22b0481dc571d63ff69590190ff6eb9ecb2893dd33446d6cc3561d8" and len(answers)==774,"TEST_DRIFT")
    need(set(answers).isdisjoint(dev) and set(tune)<=set(dev),"SPLIT")
    save("inputs",rows=rows)
    save("development",labels=dev)
    save("tuning",labels=tune)
    save("answers",labels=answers)
    save("source",archive_sha256=sha(raw),doi="10.24432/C54G7M",url=URL,
         label_file_sha256=sha(z.read(labelname[0])),members=members,roles=ROLES,
         duplicate_quarantine=dict(excluded),reference_support=support,projection=digest(rows),development=digest(dev),
         tuning=digest(tune),labels=digest(answers),checkpoint=CHECKPOINT,
         clock="50Hz acquisition samples; fixed nonoverlapping 500-sample episodes outside reference; reference 100-sample stable windows",
         recovery_of="52925222347",test_projection_sha256=digest([r for r in rows if r["role"]=="test"]),
         source_run=os.environ["GITHUB_RUN_ID"],source_commit=os.environ["GITHUB_SHA"])
    print("HAPT_SOURCE",sha(raw),len(rows),len(answers),dict(excluded))

def runs(row,rule=None,trace=False):
    from janus_model.extensions.complementarity import QuantumObserver
    observer=QuantumObserver();active=None;prior=None;streak=age=0
    path=[];log=[]
    for j,p in enumerate(row["points"]):
        votes=tuple(.75*a+.25*b for a,b in zip(p["prism"],p["native"]))
        event=observer.revise((j+1)*NS,row["ids"][j],votes,BASE)
        smooth=event["scores"];old=active
        rival=votes.index(max(votes));unique=votes.count(max(votes))==1
        joint=str(rival) in p["acc"] and str(rival) in p["gyro"]
        if rule is None:active=event["choice"]
        elif active is None:
            leader=smooth.index(max(smooth))
            if smooth.count(max(smooth))==1 and smooth[leader]>=BASE[0]+BASE[3]*event["leader_entropy_bits"]:
                active=leader
        else:
            # A fast observation that contradicts the slower temporal aggregate
            # can reopen the choice only with joint support or repeated evidence.
            strong=unique and rival!=active and votes[rival]>=rule["floor"] and votes[rival]-votes[active]>=rule["margin"]
            adverse=strong or smooth.index(max(smooth))!=active or smooth[active]<BASE[1]
            if adverse:
                age+=1
                streak=(streak+1 if prior==rival else 1) if strong else 0
                prior=rival if strong else None
                if (strong and ((joint and votes[rival]-votes[active]>=rule["joint"]) or streak>=rule["repeat"])) or age>=rule["expiry"]:
                    active=None
            else:age=streak=0;prior=None
        need(old is None or active in (None,old),"DIRECT_SWAP")
        path.append(active)
        if trace:log.append(dict(input_sha256=row["ids"][j],sample=row["start"]+(j+1)*100,
                                 votes=votes,scores=smooth,choice=active,revoked=old is not None and active is None))
        if active is None:age=streak=0;prior=None
    return path,log

def cohorts(path,y):
    if y[0]>=0 and path[0]==y[0]:
        if all(v==y[0] for v in y):
            return "stable"
        if y[-1]>=0 and y[-2]==y[-1] and y[-1]!=y[0]:
            return "changed"
    return "other"

def metrics(rows,labels,arm):
    c=Counter();by=defaultdict(list)
    for r in rows:
        y=labels[r["key"]];p=r["paths"][arm]
        v=[(0 if x is None else 1 if x==k else -2) for x,k in zip(p,y) if k>=0]
        if v:by[r["subject"]].append(sum(v)/len(v))
        group=cohorts(p,y)
        c[group]+=1
        if group=="stable":
            c["stable_retained"]+=int(p[-1]==y[0])
            c["stable_spoiled"]+=int(p[-1] not in (None,y[0]))
            c["stable_reopened"]+=int(any(k is None for k in p[1:]))
        if group=="changed":
            c["changed_corrected"]+=int(p[-1]==y[-1])
            c["changed_stale"]+=int(p[-1]==y[0])
            c["changed_wave"]+=int(p[-1] is None)
        if y[0]>=0 and p[0] is not None and p[0]!=y[0] and all(k==y[0] for k in y):
            c["initial_wrong"]+=1;c["wrong_corrected"]+=int(p[-1]==y[0])
    need(by,"NO_LABELLED_WINDOWS")
    return dict(macro_score=sum(sum(v)/len(v) for v in by.values())/len(by),subjects=len(by),**c)

def paths(row,rule,trace=False):
    from tools import observer_r4_evidence as old
    old.NS=NS;old.BASE=BASE
    p,t=runs(row,rule,trace)
    r3=runs(row)[0]
    r4=old.play(row,OLD)[0]
    lock=[next((x for x in r3[:i+1] if x is not None),None) for i in range(5)]
    return dict(key=row["key"],subject=row["subject"],exp=row["exp"],start=row["start"],
                trace=t,paths=dict(r41=p,r3=r3,r4=r4,locked=lock))

def learn():
    source=read("source");dev=read("tuning")["labels"]
    need(digest(dev)==source["tuning"] and not (ROOT/"answers.json").exists(),"TUNING_BIND")
    view=read("views")
    rows=view["rows"];fit=[r for r in rows if r["role"]=="fit"];gate=[r for r in rows if r["role"]=="gate"]
    def evalrule(rule,cohort):
        return metrics([paths(r,rule) for r in cohort],dev,"r41")
    options=[dict(repeat=n,expiry=e,floor=f,margin=m,joint=j) for n,e in ((1,2),(2,2),(2,3))
             for f,m,j in ((.45,.10,.25),(.55,.15,.35),(.65,.20,.45),(.55,.25,1.01))]
    trials=[evalrule(rule,fit) for rule in options]
    def quality(t):
        return (t["macro_score"]+t.get("stable_retained",0)/max(1,t.get("stable",0))
                +t.get("changed_corrected",0)/max(1,t.get("changed",0))
                +t.get("wrong_corrected",0)/max(1,t.get("initial_wrong",0)))
    rule=options[max(range(len(options)),key=lambda i:quality(trials[i]))]
    val=[paths(r,rule) for r in gate]
    save("policy",rule=rule,baseline=BASE,inherited=OLD,trials=list(zip(options,trials)),
         gate={a:metrics(val,dev,a) for a in val[0]["paths"]},views_sha256=view["sha256"],
         source_sha256=source["sha256"],checkpoint=CHECKPOINT,training_authorized=False,promotion_allowed=False)

def predict():
    policy=read("policy");views=read("views")
    need(not (ROOT/"answers.json").exists() and policy["views_sha256"]==views["sha256"]
         and policy["source_sha256"]==read("source")["sha256"],"FORECAST_SCOPE")
    rows=[paths(r,policy["rule"],True) for r in views["rows"] if r["role"]=="test"]
    need(set(r["subject"] for r in rows)==set(ROLES["test"]),"TEST_SUBJECTS")
    save("predictions",rows=rows,policy_sha256=policy["sha256"],tested=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"])

def grade():
    source,policy,pred=read("source"),read("policy"),read("predictions")
    y,rows=read("answers")["labels"],pred["rows"]
    need(digest(y)==source["labels"] and set(y)=={r["key"] for r in rows} and len(y)==len(rows)
         and pred["policy_sha256"]==policy["sha256"] and policy["source_sha256"]==source["sha256"]
         and pred["tested"]==source["source_commit"]==os.environ["GITHUB_SHA"]
         and pred["run"]==source["source_run"]==os.environ["GITHUB_RUN_ID"],"GRADE_BIND")
    seen=set()
    for r in rows:
        need(r["subject"] in ROLES["test"] and len(r["trace"])==len(y[r["key"]])==5,"TEST_SCOPE")
        for j,o in enumerate(r["trace"]):
            a=r["paths"]["r41"];old=a[j-1] if j else None
            need(o["input_sha256"] not in seen and o["sample"]==r["start"]+(j+1)*100
                 and o["choice"]==a[j] and o["revoked"]==(old is not None and a[j] is None)
                 and (old is None or a[j] in (old,None)),"TRACE")
            seen.add(o["input_sha256"])
    result={a:metrics(rows,y,a) for a in rows[0]["paths"]}
    def better(data):
        a=data["r41"];b=data["r3"];c=data["r4"]
        return (a.get("stable",0)>=10 and a.get("changed",0)>=5
                and a.get("changed_corrected",0)>max(b.get("changed_corrected",0),c.get("changed_corrected",0))
                and a.get("stable_retained",0)>=max(b.get("stable_retained",0),c.get("stable_retained",0))
                and a.get("stable_spoiled",0)<=min(b.get("stable_spoiled",0),c.get("stable_spoiled",0))
                and a["macro_score"]>=max(b["macro_score"],c["macro_score"]))
    save("report",source_sha256=source["sha256"],policy_sha256=policy["sha256"],
         predictions_sha256=pred["sha256"],run=pred["run"],tested=pred["tested"],checkpoint=CHECKPOINT,
         predicted=len(rows),distinct_windows=len(seen),metrics=result,gate=policy["gate"],
         status="SHADOW_ADVANTAGE" if better(policy["gate"]) and better(result) else "HOLD_NO_ROBUST_ADVANTAGE",
         training_authorized=False,promotion_allowed=False,gradient_updates=0,
         scope="Real labelled state change and stable episodes; no identification of physical sensor noise.")
    print("OBSERVER_R41",json.dumps(read("report"),sort_keys=True))

def project():
    from tools import observer_r3_prism_chronos as r3
    need(not (ROOT/"answers.json").exists() and digest(read("development")["labels"])==read("source")["development"],"PROJECTION_SCOPE")
    r3.ROOT=ROOT;r3.project()

if __name__=="__main__":
    {"acquire":acquire,"project":project,"learn":learn,"predict":predict,"grade":grade}[sys.argv[1]]()
