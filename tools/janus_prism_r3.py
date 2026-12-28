"""PRISM R3: participant-disjoint empirical selective adaptation on real EMG.
R2 ACC/GYRO internal keys are legacy aliases for electrode groups 1–4/5–8.
Research only; no Native weights, production authorization or sealed MAAT access.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
from tools import janus_prism_r2 as r2
from tools import janus_prism_r1 as r1
from janus_model.algorithmic.rashomon import resolve
from janus_model.extensions.temporal_address import digest

SCHEMA = "janus.prism.emg.r3"
URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
PARENT_SEAL = "a47c7a84cf8f559ff3ebf238e53b675fbb80917531f41737dd3e90a1e2b3d30d"
PARENT_CODE = "67e9fa6fd8fa1b5ef127553ab46ee1e1b0e2cb34fcc05a13af5a2704aa3c8fb5"
WINDOW = 128
ROLES = ("reference","calibration","router","gate","test")
ARMS = ("SIMPLE","ADAPTIVE","GUARDED","HARD_INTERSECTION","FIXED_UNION","HOLD","VIEW1","VIEW2","DUPLICATE_VIEW1","JOINT","JOINT_NEAREST")
def context():
    r1.need(r1.sha(Path(r2.__file__).read_bytes())==PARENT_CODE and r1.sha(Path(r1.__file__).read_bytes())==r2.PARENT_CODE,"PARENT_CODE")
    return dict(code_sha256=r1.sha(Path(__file__).read_bytes()),parent_code_sha256=PARENT_CODE,parent_result_seal=PARENT_SEAL,
        checkout_sha=os.environ["JANUS_EXPERIMENT_SHA"],run_id=os.environ["GITHUB_RUN_ID"],run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],**r2.AUTH)
def write(out,name,**body):
    return r1.write(out/(name+".json"),dict(schema=SCHEMA+"."+name,**context(),**body))
def read(root,name):
    p=r1.read(root/(name+".json"))
    r1.need(p["schema"]==SCHEMA+"."+name and all(p[k]==v for k,v in context().items()),"IDENTITY_"+name)
    return p
def projection(rows):
    return [{k:v for k,v in r.items() if k!="y"} for r in rows]
def eligible(rows):
    return [r for r in rows if 1<=r["y"]<=6]
def partition():
    ids=sorted(range(1,37),key=lambda s:hashlib.sha256(f"PRISM-R3-EMG-20261228:{s}".encode()).hexdigest())
    return dict(zip(ROLES,[ids[:12],ids[12:18],ids[18:24],ids[24:30],ids[30:]]))
def acquire_source():
    with urlopen(Request(URL,headers={"User-Agent":"JANUS-PRISM-R3-public-research"}),timeout=120) as response:
        r1.need(response.geturl().startswith("https://archive.ics.uci.edu/"),"ORIGIN")
        raw=response.read(40_000_001)
    r1.need(0<len(raw)<=40_000_000,"ARCHIVE_SIZE")
    z=ZipFile(io.BytesIO(raw));records={};members={};index=0;tails=0
    for name in sorted(z.namelist()):
        m=re.search(r"(?:^|/)(\d{2})/([12])_raw_data_[^/]+\.txt$",name,re.I)
        if not m:continue
        s,trial=map(int,m.groups());r1.need((s,trial) not in records and 1<=s<=36,"RECORDING_ID")
        r1.need(0<z.getinfo(name).file_size<=12_000_000,"MEMBER_SIZE")
        data=z.read(name);lines=data.splitlines()[1:]
        r1.need(len(lines)>=10000,"RECORDING_SHAPE")
        n=len(lines)//WINDOW;tails+=len(lines)%WINDOW
        blocks=[];valid_ids=[];malformed_rows=0
        for w in range(n):
            block=lines[w*WINDOW:(w+1)*WINDOW]
            bad=sum(len(line.split())!=10 for line in block)
            if bad:
                malformed_rows+=bad
            else:
                blocks.extend(block);valid_ids.append(w)
        r1.need(bool(valid_ids),"NO_VALID_WINDOWS")
        arr=np.loadtxt(io.BytesIO(b"\n".join(blocks)),dtype=np.float64)
        r1.need(arr.shape==(len(valid_ids)*WINDOW,10) and np.isfinite(arr).all(),"RECORDING_SHAPE")
        yy=arr[:,9];r1.need(np.isin(yy,np.arange(8)).all(),"CLASS_RANGE")
        a=arr[:,1:9].reshape(len(valid_ids),WINDOW,8)
        # Label-free fixed windows; 3 physical signal summaries per electrode.
        stats=np.log1p(np.stack([np.abs(a).mean(1),np.sqrt((a*a).mean(1)),a.std(1)],axis=2))/8
        xx=stats.reshape(len(valid_ids),24);r1.need(np.isfinite(xx).all(),"FEATURE_FINITE")
        labels=yy.reshape(len(valid_ids),WINDOW)
        rows=[]
        for w,x,y in zip(valid_ids,xx,labels):
            rows.append(dict(i=index+w,subject=s,x=x.tolist(),y=int(y[0]) if (y==y[0]).all() else -1))
        index+=n
        records[s,trial]=rows
        members[name]=dict(sha256=r1.sha(data),samples=len(lines),windows=n,valid_windows=len(valid_ids),
            malformed_rows_in_complete_windows=malformed_rows,malformed_windows=n-len(valid_ids))
    z.close()
    r1.need(set(records)=={(s,t) for s in range(1,37) for t in (1,2)},"RECORDING_POPULATION")
    roles=partition();rows={};audit={};seen=set()
    for role,ids in roles.items():
        allrows=[r for (s,t),rr in records.items() if s in ids for r in rr]
        # Exact cross-role feature overlap excluded irrespective of class.
        keep=[r for r in allrows if digest(r["x"]) not in seen]
        seen.update(digest(r["x"]) for r in allrows)
        rows[role]=keep
        audit[role]=dict(subjects=ids,all_windows=len(allrows),kept=len(keep),eligible=len(eligible(keep)),
            duplicate_excluded=len(allrows)-len(keep),features_sha256=digest(projection(keep)),labels_commitment=digest([(r["i"],r["y"]) for r in keep]))
        r1.need(set(r["subject"] for r in eligible(keep))==set(ids),"ROLE_SUBJECT_SUPPORT")
    meta=dict(url=URL,archive_sha256=r1.sha(raw),archive_bytes=len(raw),members=members,tail_samples_excluded=tails,
        citation="Krilova, Kastalskiy, Kazantsev, Makarov & Lobov (2018), EMG Data for Gestures, UCI, doi:10.24432/C5ZP5C, CC BY 4.0",
        window_samples=WINDOW,modalities={"ACC":"EMG electrodes 1–4","GYRO":"EMG electrodes 5–8"},
        features="mean absolute value, RMS, population SD; log1p/8; fixed nonoverlapping windows; class labels 1–6 only if uniform",
        independence="Disjoint subjects across 5 roles; electrode groups share bracelet, physiology and preprocessing; not independent failure modes; public historical Native exposure unknown")
    return rows,meta,audit

def acquire(out):
    rows,meta,audit=acquire_source()
    write(out,"training",source=meta,role_audit={k:audit[k] for k in ROLES[:3]},rows={k:eligible(rows[k]) for k in ROLES[:3]})
    write(out,"validation",source_sha256=meta["archive_sha256"],role_audit=audit["gate"],rows=eligible(rows["gate"]))
    write(out,"test",source_sha256=meta["archive_sha256"],role_audit={k:v for k,v in audit["test"].items() if k not in ("eligible","labels_commitment")},rows=projection(rows["test"]))

def learn(inp,out):
    p=read(inp,"training");ref,cal,router=[p["rows"][k] for k in ROLES[:3]]
    for k in ROLES[:3]:
        r1.need(set(r["subject"] for r in p["rows"][k])==set(partition()[k]),"TRAIN_ROLE")
    t=r2.quantile(ref,cal);rr=list(r2.candidates(ref,router,t))
    table=r2.fit_policy(rr,{r["i"]:str(r["y"]) for r in router})
    write(out,"policy",source_sha256=p["source"]["archive_sha256"],training_sha256=p["sha256"],role_audit=p["role_audit"],
        thresholds=t,table=table,table_sha256=digest(table),router_counts=dict(Counter(r2.route(r,table)[1] for r in rr)),ref=ref)

def validate(policy,inp,out):
    p=read(policy,"policy");g=read(inp,"validation")
    r1.need(g["source_sha256"]==p["source_sha256"] and p["table_sha256"]==digest(p["table"]) and set(r["subject"] for r in g["rows"])==set(partition()["gate"]),"GATE_BINDING")
    truth={r["i"]:str(r["y"]) for r in g["rows"]};bins=defaultdict(list)
    for r in r2.candidates(p["ref"],g["rows"],p["thresholds"]):
        simple,_=r2.action_set(r,"INTERSECT");adapt,actual,key,_=r2.route(r,p["table"])
        if adapt==simple:continue
        y=truth[r["i"]];bins[key+"|"+actual].append((r["subject"],r2.loss(simple,y)-r2.loss(adapt,y),int(y in simple and y not in adapt)))
    checks={}
    for key,v in sorted(bins.items()):
        by=defaultdict(list)
        for s,gain,harm in v:by[s].append(gain)
        means={str(s):Fraction(sum(a),len(a)) for s,a in by.items()}
        macro=sum(means.values())/len(means)
        harmed=sum(x[2] for x in v)
        ok=len(v)>=40 and len(by)>=3 and macro>=Fraction(1,10) and min(means.values())>=0 and harmed==0
        checks[key]=dict(rows=len(v),subjects=len(by),subject_mean_gain={s:float(q) for s,q in means.items()},
            macro_gain_tenths=float(macro),additional_truth_exclusions=harmed,admitted=ok)
    write(out,"gate",policy_sha256=p["sha256"],validation_sha256=g["sha256"],role_audit=g["role_audit"],checks=checks,
        admissions=sorted(k for k,v in checks.items() if v["admitted"]))

def choose(r,p,g):
    simple,sa=r2.action_set(r,"INTERSECT");adapt,aa,key,_=r2.route(r,p["table"])
    gatekey=key+"|"+aa;override=adapt!=simple and gatekey in g["admissions"]
    chosen=adapt if override else simple
    arms=dict(SIMPLE=simple,ADAPTIVE=adapt,GUARDED=chosen,HARD_INTERSECTION=r["inter"],FIXED_UNION=r2.action_set(r,"UNION")[0],
        HOLD=sorted(r2.CLASSES),VIEW1=r["a"],VIEW2=r["g"],DUPLICATE_VIEW1=sorted(set(r["a"])&set(r["a"])),
        JOINT=r["joint"],JOINT_NEAREST=[r["top"]["XY"]])
    rec=dict(arms=arms,gate_key=gatekey,override=override,action=aa if override else sa)
    if rec["action"]=="HOLD":
        reports=[dict(value=c,root=v,verified=False,kind="CALIBRATED_COMPATIBILITY_NOT_TRUTH") for v,k in (("EMG_1_4","a"),("EMG_5_8","g")) for c in r[k]]
        result=resolve(reports)
        r1.need(result["status"]=="HOLD" and result["reports"]==reports and result["unverified_count"]==len(reports),"RASHOMON_AUTHORITY")
        rec["rashomon"]=dict(status=result["status"],reports=reports)
    return rec

def predict(policy,gate,inp,out):
    p=read(policy,"policy");g=read(gate,"gate");x=read(inp,"test")
    r1.need(g["policy_sha256"]==p["sha256"] and p["source_sha256"]==x["source_sha256"] and p["table_sha256"]==digest(p["table"]),"PREDICT_BIND")
    r1.need(all(set(r)=={"i","subject","x"} for r in x["rows"]) and digest(x["rows"])==x["role_audit"]["features_sha256"] and set(r["subject"] for r in x["rows"])==set(partition()["test"]),"TEST_FEATURES")
    rows=[dict(**r,**choose(r,p,g)) for r in r2.candidates(p["ref"],x["rows"],p["thresholds"])]
    write(out,"predictions",policy_sha256=p["sha256"],gate_sha256=g["sha256"],test_sha256=x["sha256"],source_sha256=x["source_sha256"],role_audit=x["role_audit"],rows=rows,test_labels_available=False)

def grade(policy,gate,inp,out):
    p=read(policy,"policy");g=read(gate,"gate");q=read(inp,"predictions")
    actual,meta,audit=acquire_source()
    r1.need(q["source_sha256"]==p["source_sha256"]==meta["archive_sha256"] and q["policy_sha256"]==p["sha256"]==g["policy_sha256"] and q["gate_sha256"]==g["sha256"] and q["test_labels_available"] is False,"GRADE_BIND")
    r1.need(p["role_audit"]=={k:audit[k] for k in ROLES[:3]} and g["role_audit"]==audit["gate"] and q["role_audit"]=={k:v for k,v in audit["test"].items() if k not in ("eligible","labels_commitment")},"SOURCE_REPLAY")
    r1.need([r["i"] for r in q["rows"]]==[r["i"] for r in actual["test"]],"ALL_WINDOW_PREDICTIONS")
    truth={r["i"]:str(r["y"]) for r in eligible(actual["test"])}
    for r,a in zip(q["rows"],actual["test"]):
        r1.need(r["subject"]==a["subject"] and set(r["inter"])==set(r["a"])&set(r["g"]) and set(r["union"])==set(r["a"])|set(r["g"]),"SET_REPLAY")
        r1.need(all(r[k]==v for k,v in choose(r,p,g).items()),"GUARDED_REPLAY")
    rows=[r for r in q["rows"] if r["i"] in truth]
    metrics={k:r2.measure(rows,truth,k) for k in ARMS}
    per={str(s):{k:r2.measure([r for r in rows if r["subject"]==s],truth,k) for k in ARMS} for s in partition()["test"]}
    macro={k:sum(v[k]["loss_tenths"] for v in per.values())/len(per) for k in ARMS}
    a=metrics["GUARDED"];b=metrics["SIMPLE"];overrides=sum(r["override"] for r in rows)
    primary=dict(strictly_beats_simple_macro=macro["GUARDED"]<macro["SIMPLE"],
        no_worse_than_adaptive_macro=macro["GUARDED"]<=macro["ADAPTIVE"],
        no_additional_truth_exclusions=all(not(truth[r["i"]] in r["arms"]["SIMPLE"] and truth[r["i"]] not in r["arms"]["GUARDED"]) for r in rows),
        no_more_wrong_singletons=a["wrong_singleton"]<=b["wrong_singleton"],
        no_subject_macro_regression=all(v["GUARDED"]["loss_tenths"]<=v["SIMPLE"]["loss_tenths"] for v in per.values()),
        nonzero_admitted_override=overrides>0)
    r1.need(metrics["VIEW1"]==metrics["DUPLICATE_VIEW1"],"DUPLICATE_CONTROL")
    result=write(out,"result",source=meta,roles=audit,policy_sha256=p["sha256"],policy_table=p["table"],
        thresholds=p["thresholds"],gate_sha256=g["sha256"],gate_checks=g["checks"],admissions=g["admissions"],prediction_sha256=q["sha256"],
        prediction_file_sha256=r1.sha((inp/"predictions.json").read_bytes()),all_test_predictions=len(q["rows"]),evaluated=len(rows),
        eligible_overrides=overrides,all_window_overrides=sum(r["override"] for r in q["rows"]),actions=dict(Counter(r["action"] for r in rows)),
        metrics=metrics,per_subject=per,subject_macro_loss_tenths=macro,primary_checks=primary,
        diagnostic_success=all(primary.values()),status="RESEARCH_ONLY_INDEPENDENT_REVIEW_HOLD",
        limitations="Public corpus; unseen relative to R1/R2, unknown Native prior exposure. Raw electrode groups not independent roots. Gate evidence empirical, not proof of future benefit. No Native training or MAAT exam.")
    raw=json.dumps(result,sort_keys=True,separators=(",",":"),ensure_ascii=True)
    chunks=[raw[i:i+3500] for i in range(0,len(raw),3500)]
    for i,c in enumerate(chunks):print(f"PRISM_R3_CHUNK {i+1}/{len(chunks)} "+c,flush=True)
    print("PRISM_R3_SUMMARY "+json.dumps(dict(seal=result["sha256"],checks=primary,metrics=metrics,macro=macro,admissions=g["admissions"],overrides=overrides),sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("acquire","learn","validate","predict","grade"))
    for flag in ("input","policy","gate","out"):p.add_argument("--"+flag,type=Path)
    a=p.parse_args()
    if a.stage=="acquire":acquire(a.out)
    elif a.stage=="learn":learn(a.input,a.out)
    elif a.stage=="validate":validate(a.policy,a.input,a.out)
    elif a.stage=="predict":predict(a.policy,a.gate,a.input,a.out)
    else:grade(a.policy,a.gate,a.input,a.out)
if __name__=="__main__":main()
