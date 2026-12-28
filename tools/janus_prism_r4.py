"""PRISM R4: learn observable conditional advantage on real WISDM phone recordings.
Inherit R1–R3, freeze interpretable decision tree and R3-style independent gate.
No Native training, production authority, or MAAT access.
"""
import argparse
from collections import defaultdict, Counter
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
from tools import janus_prism_r3 as r3
from tools import janus_prism_r2 as r2
from tools import janus_prism_r1 as r1
from janus_model.algorithmic.rashomon import resolve
from janus_model.extensions.temporal_address import digest

SCHEMA="janus.prism.wisdm.r4"
PARENT_CODE="e5cf110e0eedc4c15ebe220ab93afe9aa45a2c755fc6f3b3d5e26306688115ab"
PARENT_RESULT="5cd20fd74e9d0d4d23e9dee049c71c934e9cc7b5e159c48c1635e8064f8bbc2d"
URL="https://archive.ics.uci.edu/ml/machine-learning-databases/00507/wisdm-dataset.zip"
FALLBACK="https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"
NS=10_000_000_000
VALID_CODES={bytes([c]) for c in b"ABCDEFGHIJKLMOPQRS"}
ROLES=("reference","calibration","router","gate","test")
FIXED=("HOLD","SAFE_INTERSECTION","SAFE_UNION","SAFE_ACC","SAFE_GYRO","SAFE_JOINT")
ALL=FIXED+("R2_ADAPTIVE",)
ARMS=ALL+("SIMPLE","TREE_UNGUARDED","R3_GUARDED","R4_GUARDED","HARD_INTERSECTION","DUPLICATE_ACC")
FEATURES=("acc_count","gyro_count","intersection_count","union_count","joint_count","nearest_agreement","joint_agrees_acc","joint_agrees_gyro")
def ctx():
    r1.need(r1.sha(Path(r3.__file__).read_bytes())==PARENT_CODE and r1.sha(Path(r2.__file__).read_bytes())==r3.PARENT_CODE and r1.sha(Path(r1.__file__).read_bytes())==r2.PARENT_CODE,"PARENT_ID")
    return dict(code_sha256=r1.sha(Path(__file__).read_bytes()),parent_code_sha256=PARENT_CODE,parent_result_seal=PARENT_RESULT,
        checkout_sha=os.environ["JANUS_EXPERIMENT_SHA"],run_id=os.environ["GITHUB_RUN_ID"],run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],**r2.AUTH)
def write(out,name,**body):return r1.write(out/(name+".json"),dict(schema=SCHEMA+"."+name,**ctx(),**body))
def read(root,name):
    p=r1.read(root/(name+".json"))
    r1.need(p["schema"]==SCHEMA+"."+name and all(p[k]==v for k,v in ctx().items()),"IDENTITY_"+name)
    return p
def partition():
    ids=sorted(range(1600,1651),key=lambda s:hashlib.sha256(f"PRISM-R4-WISDM-20261228:{s}".encode()).hexdigest())
    return dict(zip(ROLES,[ids[:17],ids[17:25],ids[25:33],ids[33:41],ids[41:]]))
def fetch():
    for url in (URL,FALLBACK):
        try:
            with urlopen(Request(url,headers={"User-Agent":"JANUS-PRISM-R4-public-research"}),timeout=180) as response:
                r1.need(response.geturl().startswith("https://archive.ics.uci.edu/"),"ORIGIN")
                raw=response.read(380_000_001)
            r1.need(0<len(raw)<=380_000_000,"ARCHIVE_BOUND")
            return raw,url
        except OSError:
            if url==FALLBACK:raise
def parse_sensor(data,subject):
    bins=defaultdict(dict);bad=duplicates=valid=0;conflicts=set();last=None;steps=[]
    lines=data.splitlines()
    for line in lines:
        f=line.strip().rstrip(b";").split(b",")
        try:
            if len(f)!=6 or int(f[0])!=subject or f[1] not in VALID_CODES:raise ValueError()
            t=int(f[2]);x=tuple(float(v) for v in f[3:]);y=f[1].decode()
            if t<=0 or not all(math.isfinite(v) for v in x):raise ValueError()
        except (ValueError,OverflowError):
            bad+=1;continue
        k=t//NS;prior=bins[k].get(t)
        if prior is not None:
            duplicates+=1
            if prior!=(x,y):conflicts.add(k)
            continue
        bins[k][t]=(x,y);valid+=1
        if last is not None and 0<t-last<NS:steps.append(t-last)
        last=t
    r1.need(len(steps)>100 and 10_000_000<=float(np.median(steps))<=200_000_000,"TIMESTAMP_NS_NOT_VERIFIED")
    out={}
    for k,b in bins.items():
        if k in conflicts or len(b)<100 or max(b)-min(b)<5_000_000_000:continue
        seq=[b[t] for t in sorted(b)]
        a=np.asarray([x for x,y in seq],dtype=np.float64)
        # Per-axis mean (signed log), std, mean absolute value and RMS; 12 per view.
        mean=a.mean(0);x=np.stack([np.sign(mean)*np.log1p(np.abs(mean)),np.log1p(a.std(0)),np.log1p(np.abs(a).mean(0)),np.log1p(np.sqrt((a*a).mean(0)))],axis=1).reshape(12)/8
        r1.need(np.isfinite(x).all(),"FEATURE_NUMERIC")
        out[k]=(x.tolist(),sorted({y for _,y in seq}),len(seq))
    return out,dict(physical_lines=len(lines),valid_unique_samples=valid,malformed_rows=bad,duplicate_timestamp_rows=duplicates,
        conflicting_bins=len(conflicts),all_bins=len(bins),usable_bins=len(out),median_positive_step_ns=float(np.median(steps)))
def acquire_source():
    raw,url=fetch();z=ZipFile(io.BytesIO(raw));archive_sha=r1.sha(raw);size=len(raw)
    nested=[n for n in z.namelist() if n.lower().endswith("wisdm-dataset.zip")]
    if nested:
        r1.need(len(nested)==1 and z.getinfo(nested[0]).file_size<=380_000_000,"NESTED_BOUND")
        inner=z.read(nested[0]);z.close();z=ZipFile(io.BytesIO(inner));del inner
    del raw
    files={};members={};rows_by=defaultdict(list);idx=0;subject_audit={}
    for n in z.namelist():
        m=re.search(r"(?:^|/)raw/phone/(accel|gyro)/data_(\d{4})_\1_phone\.txt$",n,re.I)
        if not m:continue
        s=int(m[2]);v=m[1].lower()
        r1.need((s,v) not in files and 1600<=s<=1650,"MEMBER_ID")
        files[s,v]=n
    r1.need(set(files)=={(s,v) for s in range(1600,1651) for v in ("accel","gyro")},"POPULATION")
    for s in range(1600,1651):
        streams={}
        for v in ("accel","gyro"):
            n=files[s,v];r1.need(0<z.getinfo(n).file_size<=25_000_000,"MEMBER_BOUND")
            data=z.read(n);streams[v],receipt=parse_sensor(data,s);members[n]=dict(sha256=r1.sha(data),**receipt)
        aa,gg=streams["accel"],streams["gyro"]
        common=sorted(set(aa)&set(gg))
        subject_audit[str(s)]=dict(acc_bins=len(aa),gyro_bins=len(gg),matched_bins=len(common))
        for k in common:
            a,al,_=aa[k];g,gl,_=gg[k]
            y=ord(al[0])-64 if len(al)==len(gl)==1 and al==gl and al[0] in "ABCDEF" else -1
            rows_by[s].append(dict(i=idx,subject=s,x=a+g,y=y));idx+=1
    z.close()
    roles=partition();rows={};audit={};seen=set()
    for role,ids in roles.items():
        full=[r for s in ids for r in rows_by[s]]
        keep=[r for r in full if digest(r["x"]) not in seen];seen.update(digest(r["x"]) for r in full)
        rows[role]=keep
        el=r3.eligible(keep)
        r1.need(set(r["subject"] for r in el)==set(ids),"ROLE_SUBJECT_SUPPORT_"+role)
        audit[role]=dict(subjects=ids,matched_windows=len(full),kept=len(keep),eligible=len(el),duplicate_excluded=len(full)-len(keep),features_sha256=digest(r3.projection(keep)),labels_commitment=digest([(r["i"],r["y"]) for r in keep]))
    meta=dict(url=url,archive_sha256=archive_sha,archive_bytes=size,members=members,subject_audit=subject_audit,
        citation="Weiss, G. (2019), WISDM Smartphone and Smartwatch Activity and Biometrics Dataset, UCI, doi:10.24432/C5HK59, CC BY 4.0",
        alignment="Same phone clock; common fixed 10-second timestamp bins, >=100 distinct measurements per sensor, span >=5s; all matching usable windows projected before eligibility; no aligning by label.",
        eligible="Both view labels uniform and identical, A–F only; no activity/timestamp/subject used as policy feature.",
        features="12 per sensor: signed log1p(mean), log1p SD, mean absolute, RMS, divided by 8; no imputation.",
        independence="New Fordham WISDM corpus distinct from R1 PenDigits, R2 UCI HAR and R3 EMG; disjoint subjects; shared phone/activity/clock not independent failure roots; Native historical exposure unknown")
    return rows,meta,audit
def acquire(out):
    rows,meta,audit=acquire_source()
    write(out,"training",source=meta,roles={k:audit[k] for k in ROLES[:3]},rows={k:r3.eligible(rows[k]) for k in ROLES[:3]})
    write(out,"validation",source_sha256=meta["archive_sha256"],role=audit["gate"],rows=r3.eligible(rows["gate"]))
    test_audit={k:v for k,v in audit["test"].items() if k not in ("eligible","labels_commitment")}
    x=write(out,"test",source_sha256=meta["archive_sha256"],role=test_audit,rows=r3.projection(rows["test"]))
    write(out,"exam-labels",source=meta,roles=audit,test_sha256=x["sha256"],labels=[dict(i=r["i"],subject=r["subject"],y=r["y"]) for r in rows["test"]])

def arms(r,table):
    safe=lambda a:a if a else sorted(r2.CLASSES)
    return dict(HOLD=sorted(r2.CLASSES),SAFE_INTERSECTION=r2.action_set(r,"INTERSECT")[0],SAFE_UNION=r2.action_set(r,"UNION")[0],SAFE_ACC=safe(r["a"]),SAFE_GYRO=safe(r["g"]),SAFE_JOINT=safe(r["joint"]),R2_ADAPTIVE=r2.route(r,table)[0])
def features(r):
    t=r["top"]
    return dict(zip(FEATURES,[len(r["a"]),len(r["g"]),len(r["inter"]),len(r["union"]),len(r["joint"]),int(t["ACC"]==t["GYRO"]),int(t["XY"]==t["ACC"]),int(t["XY"]==t["GYRO"])]))
def support(rows):return len(rows)>=40 and len({r["subject"] for r in rows})>=3
def macro(rows,name):
    by=defaultdict(list)
    for r in rows:by[r["subject"]].append(r["loss"][name])
    return sum(Fraction(sum(v),len(v)) for v in by.values())/len(by)
def best(rows,choices):
    return min(choices,key=lambda k:(macro(rows,k),choices.index(k)))
def fit_tree(rows,baseline,depth=0,path="ROOT"):
    choices=(baseline,)+tuple(x for x in ALL if x!=baseline)
    pick=best(rows,choices);risk=macro(rows,pick)
    leaf=dict(path=path,action=pick,rows=len(rows),subjects=len({r["subject"] for r in rows}),train_macro=float(risk),train_gain=float(macro(rows,baseline)-risk),loss_by_action={x:float(macro(rows,x)) for x in choices})
    if depth==2:return leaf
    # Evaluate actual observations only, macro risk across subjects, not windows.
    winner=None
    for f in FEATURES:
        for t in sorted({r["f"][f] for r in rows})[:-1]:
            l=[r for r in rows if r["f"][f]<=t];h=[r for r in rows if r["f"][f]>t]
            if not support(l) or not support(h):continue
            a,b=best(l,choices),best(h,choices)
            if a==b:continue
            by=defaultdict(list)
            for group,action in ((l,a),(h,b)):
                for r in group:by[r["subject"]].append(r["loss"][action])
            split=sum(Fraction(sum(v),len(v)) for v in by.values())/len(by)
            gain=risk-split
            if gain>=Fraction(1,10) and (winner is None or gain>winner[0]):winner=(gain,f,t,l,h)
    if winner:
        gain,f,t,l,h=winner
        return dict(path=path,feature=f,threshold=t,train_split_gain=float(gain),left=fit_tree(l,baseline,depth+1,path+"|"+f+"<="+str(t)),right=fit_tree(h,baseline,depth+1,path+"|"+f+">"+str(t)))
    return leaf
def leaf_for(tree,f):
    while "feature" in tree:tree=tree["left"] if f[tree["feature"]]<=tree["threshold"] else tree["right"]
    return tree
def learn(inp,out):
    p=read(inp,"training")
    ref,cal,router=[p["rows"][k] for k in ROLES[:3]]
    for k in ROLES[:3]:r1.need(set(r["subject"] for r in p["rows"][k])==set(partition()[k]),"TRAIN_ROLE")
    t=r2.quantile(ref,cal);rr=list(r2.candidates(ref,router,t));truth={r["i"]:str(r["y"]) for r in router}
    table=r2.fit_policy(rr,truth)
    observations=[dict(subject=r["subject"],f=features(r),loss={k:r2.loss(v,truth[r["i"]]) for k,v in arms(r,table).items()}) for r in rr]
    baseline=best(observations,FIXED);tree=fit_tree(observations,baseline)
    write(out,"policy",source_sha256=p["source"]["archive_sha256"],train_sha256=p["sha256"],roles=p["roles"],
        ref=ref,thresholds=t,table=table,table_sha256=digest(table),baseline=baseline,baseline_fit_risks={k:float(macro(observations,k)) for k in FIXED},tree=tree,tree_sha256=digest(tree))
def gates(bins):
    checks={}
    for key,items in sorted(bins.items()):
        by=defaultdict(list)
        for s,gain,harm in items:by[s].append(gain)
        means={str(s):Fraction(sum(a),len(a)) for s,a in by.items()}
        avg=sum(means.values())/len(means);harm=sum(z[2] for z in items)
        # R3 unchanged 40/3, macro gain >= 0.1, each subject nonnegative, no new truth exclusions.
        fail=[]
        if len(items)<40:fail.append("ROWS")
        if len(by)<3:fail.append("SUBJECTS")
        if avg<Fraction(1,10):fail.append("GAIN")
        if min(means.values())<0:fail.append("SUBJECT_REGRESSION")
        if harm:fail.append("TRUTH_EXCLUSION")
        checks[key]=dict(rows=len(items),subjects=len(by),macro_gain=float(avg),subject_gain={s:float(m) for s,m in means.items()},additional_truth_exclusions=harm,admitted=not fail,rejection_reasons=fail)
    return checks
def paired(r,base,alternate,y):
    return (r["subject"],r2.loss(base,y)-r2.loss(alternate,y),int(y in base and y not in alternate))
def validate(policy,inp,out):
    p=read(policy,"policy");g=read(inp,"validation")
    r1.need(p["source_sha256"]==g["source_sha256"] and set(r["subject"] for r in g["rows"])==set(partition()["gate"]) and p["tree_sha256"]==digest(p["tree"]),"GATE_BIND")
    truth={r["i"]:str(r["y"]) for r in g["rows"]};b4=defaultdict(list);b3=defaultdict(list)
    for r in r2.candidates(p["ref"],g["rows"],p["thresholds"]):
        a=arms(r,p["table"]);l=leaf_for(p["tree"],features(r));simple=a[p["baseline"]];adapt=a[l["action"]]
        if adapt!=simple:b4[l["path"]+"|"+l["action"]].append(paired(r,simple,adapt,truth[r["i"]]))
        cand,act,key,_=r2.route(r,p["table"])
        if cand!=a["SAFE_INTERSECTION"]:b3[key+"|"+act].append(paired(r,a["SAFE_INTERSECTION"],cand,truth[r["i"]]))
    c4=gates(b4);c3=gates(b3)
    write(out,"gate",policy_sha256=p["sha256"],validation_sha256=g["sha256"],role=g["role"],checks=c4,admissions=sorted(k for k,v in c4.items() if v["admitted"]),r3_checks=c3,r3_admissions=sorted(k for k,v in c3.items() if v["admitted"]))
def decide(r,p,g):
    a=arms(r,p["table"]);l=leaf_for(p["tree"],features(r));base=a[p["baseline"]];alt=a[l["action"]];key=l["path"]+"|"+l["action"]
    override=alt!=base and key in g["admissions"]
    cand,act,k,_=r2.route(r,p["table"])
    r3chosen=cand if cand!=a["SAFE_INTERSECTION"] and k+"|"+act in g["r3_admissions"] else a["SAFE_INTERSECTION"]
    a.update(SIMPLE=base,TREE_UNGUARDED=alt,R3_GUARDED=r3chosen,R4_GUARDED=alt if override else base,HARD_INTERSECTION=r["inter"],DUPLICATE_ACC=sorted(set(r["a"])&set(r["a"])) or sorted(r2.CLASSES))
    reason="ADMITTED_PAIRED_ADVANTAGE" if override else "IDENTICAL_SET" if alt==base else "NO_VALIDATED_ADVANTAGE"
    rec=dict(arms=a,leaf=l["path"],proposal=l["action"],gate_key=key,override=override,reason=reason)
    if a["R4_GUARDED"]==sorted(r2.CLASSES):
        reports=[dict(value=c,root=v,verified=False,kind="CALIBRATED_COMPATIBILITY_NOT_TRUTH") for v,k in (("PHONE_ACC","a"),("PHONE_GYRO","g")) for c in r[k]]
        result=resolve(reports);r1.need(result["status"]=="HOLD" and result["reports"]==reports and result["unverified_count"]==len(reports),"RASHOMON")
        rec["rashomon"]=dict(status=result["status"],reports=reports)
    return rec
def predict(policy,gate,inp,out):
    p=read(policy,"policy");g=read(gate,"gate");x=read(inp,"test")
    r1.need(g["policy_sha256"]==p["sha256"] and p["source_sha256"]==x["source_sha256"] and p["tree_sha256"]==digest(p["tree"]) and p["table_sha256"]==digest(p["table"]),"PREDICT_BIND")
    r1.need(all(set(r)=={"i","subject","x"} for r in x["rows"]) and digest(x["rows"])==x["role"]["features_sha256"] and set(r["subject"] for r in x["rows"])==set(partition()["test"]),"TEST_FEATURES")
    rows=[dict(**r,**decide(r,p,g)) for r in r2.candidates(p["ref"],x["rows"],p["thresholds"])]
    write(out,"predictions",source_sha256=x["source_sha256"],policy_sha256=p["sha256"],gate_sha256=g["sha256"],test_sha256=x["sha256"],role=x["role"],rows=rows,test_labels_available=False)
def grade(policy,gate,inp,exam,out):
    p=read(policy,"policy");g=read(gate,"gate");q=read(inp,"predictions");e=read(exam,"exam-labels")
    r1.need(q["source_sha256"]==p["source_sha256"]==e["source"]["archive_sha256"] and q["policy_sha256"]==p["sha256"]==g["policy_sha256"] and q["gate_sha256"]==g["sha256"] and q["test_sha256"]==e["test_sha256"] and q["test_labels_available"] is False,"GRADE_BIND")
    audit=e["roles"]
    r1.need(p["roles"]=={k:audit[k] for k in ROLES[:3]} and g["role"]==audit["gate"] and q["role"]=={k:v for k,v in audit["test"].items() if k not in ("eligible","labels_commitment")},"SOURCE_REPLAY")
    labs=e["labels"];r1.need(digest([(r["i"],r["y"]) for r in labs])==audit["test"]["labels_commitment"] and len(labs)==len(q["rows"]),"LABEL_COMMITMENT")
    truth={r["i"]:str(r["y"]) for r in r3.eligible(labs)}
    for r,a in zip(q["rows"],labs):
        r1.need(r["i"]==a["i"] and r["subject"]==a["subject"] and set(r["inter"])==set(r["a"])&set(r["g"]) and set(r["union"])==set(r["a"])|set(r["g"]),"REPLAY")
        r1.need(all(r[k]==v for k,v in decide(r,p,g).items()),"DECISION_REPLAY")
    rows=[r for r in q["rows"] if r["i"] in truth];r1.need(len(rows)==audit["test"]["eligible"],"EVAL_SCOPE")
    metrics={k:r2.measure(rows,truth,k) for k in ARMS}
    per={str(s):{k:r2.measure([r for r in rows if r["subject"]==s],truth,k) for k in ARMS} for s in partition()["test"]}
    macro={k:sum(v[k]["loss_tenths"] for v in per.values())/len(per) for k in ARMS}
    guard="R4_GUARDED";base="SIMPLE";overrides=sum(r["override"] for r in rows)
    primary=dict(strict_better_frozen_simple=macro[guard]<macro[base],no_worse_R2=macro[guard]<=macro["R2_ADAPTIVE"],no_worse_R3=macro[guard]<=macro["R3_GUARDED"],
        no_additional_truth_exclusions=all(not(truth[r["i"]] in r["arms"][base] and truth[r["i"]] not in r["arms"][guard]) for r in rows),
        no_more_wrong_singletons=metrics[guard]["wrong_singleton"]<=metrics[base]["wrong_singleton"],
        no_subject_macro_regression=all(v[guard]["loss_tenths"]<=v[base]["loss_tenths"] for v in per.values()),nonzero_admitted_override=overrides>0)
    byleaf=defaultdict(list)
    for r in rows:
        if r["arms"]["TREE_UNGUARDED"]!=r["arms"]["SIMPLE"]:
            byleaf[r["gate_key"]].append(paired(r,r["arms"]["SIMPLE"],r["arms"]["TREE_UNGUARDED"],truth[r["i"]]))
    leaf_test=gates(byleaf)
    r1.need(metrics["SAFE_ACC"]==metrics["DUPLICATE_ACC"],"DUPLICATE_CONTROL")
    result=write(out,"result",source=e["source"],roles=audit,policy_sha256=p["sha256"],gate_sha256=g["sha256"],prediction_sha256=q["sha256"],exam_labels_sha256=e["sha256"],
        baseline=p["baseline"],baseline_train_risks=p["baseline_fit_risks"],tree=p["tree"],tree_sha256=p["tree_sha256"],r2_table=p["table"],thresholds=p["thresholds"],
        gate_checks=g["checks"],gate_admissions=g["admissions"],r3_gate_checks=g["r3_checks"],r3_gate_admissions=g["r3_admissions"],heldout_leaf_diagnostics=leaf_test,
        all_test_predictions=len(q["rows"]),eligible_overrides=overrides,evaluated=len(rows),explanation_counts=dict(Counter(r["reason"] for r in rows)),metrics=metrics,per_subject=per,subject_macro_loss_tenths=macro,
        primary_checks=primary,diagnostic_success=all(primary.values()),status="RESEARCH_ONLY_INDEPENDENT_REVIEW_HOLD",
        limitations="Paths are observed conditional associations and paired measured consequences, not causal explanations. Only one new public corpus and finite disjoint subjects. No Native learning, no MAAT access, no production admission. Exam label artifact sealed before prediction, grade job alone downloads it; no independent external custodian.")
    raw=json.dumps(result,sort_keys=True,separators=(",",":"),ensure_ascii=True)
    chunks=[raw[i:i+3500] for i in range(0,len(raw),3500)]
    for i,c in enumerate(chunks):print(f"PRISM_R4_CHUNK {i+1}/{len(chunks)} "+c,flush=True)
    print("PRISM_R4_SUMMARY "+json.dumps(dict(seal=result["sha256"],primary=primary,baseline=p["baseline"],admissions=g["admissions"],overrides=overrides,macro=macro),sort_keys=True),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("acquire","learn","validate","predict","grade"))
    for flag in ("input","policy","gate","exam","out"):p.add_argument("--"+flag,type=Path)
    a=p.parse_args()
    if a.stage=="acquire":acquire(a.out)
    elif a.stage=="learn":learn(a.input,a.out)
    elif a.stage=="validate":validate(a.policy,a.input,a.out)
    elif a.stage=="predict":predict(a.policy,a.gate,a.input,a.out)
    else:grade(a.policy,a.gate,a.input,a.exam,a.out)
if __name__=="__main__":main()
