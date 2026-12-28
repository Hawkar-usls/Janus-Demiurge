"""PRISM R2: learned selective compatibility-set router on UCI HAR.
Research-only child of R1. No Native weights, simulated data, or MAAT access.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from tools import janus_prism_r1 as r1
from janus_model.algorithmic.rashomon import resolve
from janus_model.extensions.temporal_address import digest

SCHEMA = "janus.prism.har.r2"
PRIMARY_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
FALLBACK_URL = "https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip"
PARENT_RESULT = "ecd41c5f3c1d49b2f4f6db18c0f99c0b6494e7d9bb0bc8991b284556d33e88a9"
PARENT_CODE = "192854b97bde319c076f00d16327f6c3054f39669abca91ee7f11bf897a2ea8f"
N = {"train":7352,"test":2947}
CLASSES = set("123456")
ACTIONS = ("HOLD","UNION","INTERSECT")  # conservative tie priority
VIEWS = {"ACC": [f"{base}-{stat}()-{axis}" for base in ("tBodyAcc","tGravityAcc") for stat in ("mean","std") for axis in "XYZ"],
         "GYRO": [f"{base}-{stat}()-{axis}" for base in ("tBodyGyro","tBodyGyroJerk") for stat in ("mean","std") for axis in "XYZ"]}
COLS = {"ACC":list(range(12)), "GYRO":list(range(12,24)), "XY":list(range(24))}
ARMS = ("ACC","GYRO","DUPLICATE_ACC","HARD_INTERSECTION","HARD_UNION",
        "FIXED_INTERSECT","FIXED_UNION","FIXED_HOLD","ADAPTIVE","JOINT","JOINT_NEAREST")
AUTH = dict(r1.AUTH, policy_learning=True, native_model_training=False, policy_gradient_updates=0)
MIN_ROWS = 40
MIN_SUBJECTS = 3

def context():
    r1.need(r1.sha(Path(r1.__file__).read_bytes())==PARENT_CODE,"PARENT_CODE_CHANGED")
    return dict(code_sha256=r1.sha(Path(__file__).read_bytes()), parent_result_seal=PARENT_RESULT,
                parent_code_sha256=PARENT_CODE, checkout_sha=os.environ["JANUS_EXPERIMENT_SHA"],
                run_id=os.environ["GITHUB_RUN_ID"], run_attempt=os.environ["GITHUB_RUN_ATTEMPT"], **AUTH)

def read(path, suffix):
    p=r1.read(path)
    r1.need(p["schema"]==SCHEMA+"."+suffix and all(p[k]==v for k,v in context().items()),"IDENTITY_"+suffix)
    return p

def fetch():
    last=None
    for url in (PRIMARY_URL,FALLBACK_URL):
        try:
            with urlopen(Request(url,headers={"User-Agent":"JANUS-PRISM-R2-public-research"}),timeout=120) as response:
                r1.need(response.geturl().startswith("https://archive.ics.uci.edu/"),"SOURCE_ORIGIN")
                raw=response.read(80_000_001)
            r1.need(0<len(raw)<=80_000_000,"SOURCE_SIZE")
            return raw,url
        except OSError as e:
            last=e
    raise OSError("OFFICIAL_SOURCE_TRANSPORT_HOLD") from last

def parse_archive():
    raw,url=fetch()
    archive_sha=r1.sha(raw)
    z=ZipFile(io.BytesIO(raw))
    nested=[n for n in z.namelist() if n.endswith("UCI HAR Dataset.zip")]
    if nested:
        r1.need(len(nested)==1 and z.getinfo(nested[0]).file_size<=80_000_000,"NESTED_ZIP")
        sub=z.read(nested[0]);z.close();z=ZipFile(io.BytesIO(sub))
    def member(suffix,limit):
        match=[n for n in z.namelist() if n==suffix or n.endswith("/"+suffix)]
        r1.need(len(match)==1,"ARCHIVE_MEMBER_"+suffix)
        info=z.getinfo(match[0]);r1.need(0<info.file_size<=limit,"ARCHIVE_MEMBER_BOUND_"+suffix)
        return z.read(match[0])
    fraw=member("features.txt",100_000)
    features=[line.split(maxsplit=1) for line in fraw.decode("ascii").splitlines() if line.strip()]
    r1.need(len(features)==561 and [int(x[0]) for x in features]==list(range(1,562)),"FEATURE_LIST")
    names=[x[1] for x in features]
    selected=VIEWS["ACC"]+VIEWS["GYRO"]
    r1.need(all(names.count(x)==1 for x in selected),"FEATURE_IDENTITY")
    cols=[names.index(x) for x in selected]
    meta=dict(url=url,archive_sha256=archive_sha,archive_bytes=len(raw),feature_list_sha256=r1.sha(fraw),
              selected_features=selected,selected_columns_1based=[x+1 for x in cols],
              citation="Anguita et al. (2013) Human Activity Recognition Using Smartphones, UCI, doi:10.24432/C54S4K")
    rows={};sources={}
    for split in ("train","test"):
        xraw=member(split+"/X_"+split+".txt",80_000_000)
        yraw=member(split+"/y_"+split+".txt",100_000)
        sraw=member(split+"/subject_"+split+".txt",100_000)
        X=[]
        for line in xraw.decode("ascii").splitlines():
            if not line.strip():continue
            fields=line.split()
            r1.need(len(fields)==561,"FEATURE_ROW_WIDTH")
            v=[float(fields[i]) for i in cols]
            r1.need(all(math.isfinite(x) and -1.00001<=x<=1.00001 for x in v),"FEATURE_RANGE")
            X.append(v)
        y=[int(x) for x in yraw.split()];s=[int(x) for x in sraw.split()]
        r1.need(len(X)==len(y)==len(s)==N[split] and set(y)==set(range(1,7)) and all(1<=i<=30 for i in s),"SOURCE_POPULATION")
        rows[split]=[dict(i=i,subject=s[i],x=X[i],y=y[i]) for i in range(len(X))]
        stripped=[dict(i=i,subject=s[i],x=X[i]) for i in range(len(X))]
        sources[split]=dict(rows=len(X),subjects=sorted(set(s)),x_member_sha256=r1.sha(xraw),
            labels_member_sha256=r1.sha(yraw),subjects_member_sha256=r1.sha(sraw),features_sha256=digest(stripped))
    z.close()
    a=set(sources["train"]["subjects"]);b=set(sources["test"]["subjects"])
    r1.need(len(a)==21 and len(b)==9 and not a&b and a|b==set(range(1,31)),"SUBJECT_SPLIT")
    return rows,meta,sources

def acquire(out):
    rows,meta,sources=parse_archive()
    r1.write(out/"training-input.json",dict(schema=SCHEMA+".training-input",**context(),source=meta,
        train_source=sources["train"], rows=rows["train"], test_records_available=False))
    test=[{k:v for k,v in r.items() if k!="y"} for r in rows["test"]]
    r1.write(out/"test-input.json",dict(schema=SCHEMA+".test-input",**context(),source=meta,
        test_source=sources["test"],rows=test,test_labels_exported=False))

def distances(ref,data,cols):
    import numpy as np
    a=np.asarray([r["x"] for r in ref],dtype=np.float64)[:,cols]
    b=np.asarray([r["x"] for r in data],dtype=np.float64)[:,cols]
    y=np.asarray([r["y"] for r in ref])
    out=np.empty((len(b),6),dtype=np.float64)
    for c in range(1,7):
        ac=a[y==c];r1.need(len(ac)>=100,"REFERENCE_CLASS_SUPPORT")
        a2=(ac*ac).sum(1)
        for i in range(0,len(b),256):
            bc=b[i:i+256]
            d=(bc*bc).sum(1)[:,None]+a2[None,:]-2*(bc@ac.T)
            r1.need(bool((d>=-1e-10).all()),"DISTANCE_NUMERIC")
            out[i:i+len(bc),c-1]=np.maximum(d,0).min(axis=1)
    return out

def quantile(ref,cal):
    thresholds={}
    for v,cols in COLS.items():
        d=distances(ref,cal,cols);t=[]
        for k in range(1,7):
            e=sorted(float(d[i,k-1]) for i,r in enumerate(cal) if r["y"]==k)
            r1.need(len(e)>=50,"CALIBRATION_CLASS_SUPPORT")
            t.append(e[math.ceil(.975*len(e))-1])
        thresholds[v]=t
    return thresholds

def candidates(ref,rows,threshold):
    import numpy as np
    dd={v:distances(ref,rows,cols) for v,cols in COLS.items()}
    for i,row in enumerate(rows):
        sets={v:{str(k+1) for k in range(6) if dd[v][i,k]<=threshold[v][k]} for v in COLS}
        a,g=sets["ACC"],sets["GYRO"]
        inter,graph_sha=r1.evidence_graph(a,g)
        top={v:str(int(np.argmin(dd[v][i]))+1) for v in COLS}
        yield dict(i=row["i"],subject=row["subject"],a=sorted(a),g=sorted(g),inter=sorted(inter),
                   union=sorted(a|g),joint=sorted(sets["XY"]),top=top,graph_sha256=graph_sha)

def strata(row):
    a,g,i,u=[row[k] for k in ("a","g","inter","union")]
    ic=min(2,len(i));uc=min(3,len(u));agreement=int(row["top"]["ACC"]==row["top"]["GYRO"])
    # No class label, participant identity or future observation in router features.
    return [f"L3:{min(3,len(a))}:{min(3,len(g))}:{ic}:{uc}:{agreement}",
            f"L2:{ic}:{uc}:{agreement}",f"L1:{ic}:{uc}","GLOBAL"]

def action_set(row,action):
    if action=="INTERSECT" and row["inter"]: return row["inter"],"INTERSECT"
    if action=="UNION" and row["union"]: return row["union"],"UNION"
    r1.need(action in ACTIONS,"ACTION")
    return sorted(CLASSES),"HOLD"

def loss(candidates,truth):
    # Integer tenths: 10x cost of truth exclusion vs unresolved decision,
    # plus size cost, to avoid universal HOLD hiding missed discrimination.
    return 100*int(truth not in candidates)+10*int(len(candidates)!=1)+max(0,len(candidates)-1)

def fit_policy(rows,truth):
    bins=defaultdict(list)
    for row in rows:
        for key in strata(row):bins[key].append(row)
    table={}
    for key,items in sorted(bins.items()):
        subjects=sorted({r["subject"] for r in items})
        if len(items)<MIN_ROWS or len(subjects)<MIN_SUBJECTS:continue
        per_action={}
        for action in ACTIONS:
            by=defaultdict(list)
            for row in items:
                cs,_=action_set(row,action)
                by[row["subject"]].append(loss(cs,truth[row["i"]]))
            # Macro subject mean, not treating overlapping windows as IID.
            per_action[action]=sum(sum(v)/len(v) for v in by.values())/len(by)
        winner=min(ACTIONS,key=lambda a:(per_action[a],ACTIONS.index(a)))
        table[key]=dict(action=winner,macro_loss_tenths=per_action,rows=len(items),subjects=len(subjects))
    r1.need("GLOBAL" in table,"POLICY_SUPPORT")
    return table

def route(row,table):
    for key in strata(row):
        if key in table:
            selected=table[key]["action"]
            cand,actual=action_set(row,selected)
            return cand,actual,key,selected
    return sorted(CLASSES),"HOLD","UNSUPPORTED","HOLD"

def preserve_conflict(row):
    # A compatibility candidate is not a verified class claim. RASHOMON carries
    # each alternative and its sensor root without conferring truth authority.
    reports=[{"value":c,"root":v,"verified":False,"kind":"CALIBRATED_COMPATIBILITY_NOT_TRUTH"}
             for v,k in (("ACC","a"),("GYRO","g")) for c in row[k]]
    result=resolve(reports)
    r1.need(result["status"]=="HOLD" and result["reports"]==reports and result["unverified_count"]==len(reports),"RASHOMON_AUTHORITY")
    return dict(status=result["status"],unverified_count=result["unverified_count"],reports=reports)

def learn(inp,out):
    p=read(inp,"training-input")
    r1.need(p["test_records_available"] is False and len(p["rows"])==N["train"],"TRAIN_INPUT")
    rows=p["rows"]; ids=sorted({r["subject"] for r in rows},key=lambda s:hashlib.sha256(f"PRISM-R2-20261228:{s}".encode()).hexdigest())
    r1.need(len(ids)==21,"SUBJECT_SUPPORT")
    splits={"reference":ids[:11],"calibration":ids[11:16],"router":ids[16:]}
    ref,cal,router=[[r for r in rows if r["subject"] in splits[k]] for k in ("reference","calibration","router")]
    # Exact coordinate duplicates between roles removed before fitting/evaluation.
    seen={tuple(r["x"]) for r in ref};cal=[r for r in cal if tuple(r["x"]) not in seen]
    seen.update(tuple(r["x"]) for r in cal);router=[r for r in router if tuple(r["x"]) not in seen]
    r1.need(len(cal)>=900 and len(router)>=900,"ROLE_SUPPORT")
    t=quantile(ref,cal)
    rr=list(candidates(ref,router,t))
    truth={r["i"]:str(r["y"]) for r in router}
    table=fit_policy(rr,truth)
    state=dict(schema=SCHEMA+".policy-state",**context(),source=p["source"], train_source=p["train_source"],
               input_sha256=p["sha256"],subject_roles=splits,role_rows={"reference":len(ref),"calibration":len(cal),"router":len(router)},
               thresholds_squared=t,policy_table=table,policy_table_sha256=digest(table),
               router_training_actions=dict(Counter(route(r,table)[1] for r in rr)),
               true_test_labels_available=False,learning_method="Empirical subject-macro loss minimization over predeclared strata and three actions. No Native weights.")
    learned=r1.write(out/"policy-state.json",state)
    r1.write(out/"policy-reference.json",dict(schema=SCHEMA+".policy-reference",**context(),
        policy_sha256=learned["sha256"],reference=ref,all_training_feature_hashes=sorted({digest(r["x"]) for r in rows})))

def predict(policy,refs,inp,out):
    p=read(policy,"policy-state");q=read(refs,"policy-reference");x=read(inp,"test-input")
    r1.need(p["sha256"]==q["policy_sha256"] and p["source"]["archive_sha256"]==x["source"]["archive_sha256"] and
        p["policy_table_sha256"]==digest(p["policy_table"]) and x["test_labels_exported"] is False,"PREDICT_BINDING")
    r1.need(not set(x["test_source"]["subjects"])&set(p["train_source"]["subjects"]),"SUBJECT_LEAKAGE")
    r1.need(digest(x["rows"])==x["test_source"]["features_sha256"] and all(set(r)=={"i","subject","x"} for r in x["rows"]),"TEST_PROJECTION")
    train_hashes=set(q["all_training_feature_hashes"])
    test=[r for r in x["rows"] if digest(r["x"]) not in train_hashes]
    excluded=sorted(set(range(N["test"]))-{r["i"] for r in test});r1.need(len(test)>=2800,"TEST_SUPPORT")
    rows=[]
    for row in candidates(q["reference"],test,p["thresholds_squared"]):
        cand,action,key,requested=route(row,p["policy_table"])
        arms=dict(ACC=row["a"],GYRO=row["g"],DUPLICATE_ACC=sorted(set(row["a"])&set(row["a"])),
          HARD_INTERSECTION=row["inter"],HARD_UNION=row["union"],FIXED_INTERSECT=action_set(row,"INTERSECT")[0],
          FIXED_UNION=action_set(row,"UNION")[0],FIXED_HOLD=sorted(CLASSES),ADAPTIVE=cand,
          JOINT=row["joint"],JOINT_NEAREST=[row["top"]["XY"]])
        rec=dict(**row,arms=arms,route_action=action,route_requested=requested,route_key=key)
        if action=="HOLD":rec["rashomon"]=preserve_conflict(row)
        rows.append(rec)
    r1.write(out/"predictions.json",dict(schema=SCHEMA+".predictions",**context(),source=x["source"],
        test_source=x["test_source"],policy_sha256=p["sha256"],test_input_sha256=x["sha256"],
        test_labels_available=False,excluded_exact_train_overlap=excluded,rows=rows))

def measure(rows,truth,arm):
    n=len(rows);sets=[r["arms"][arm] for r in rows];ys=[truth[r["i"]] for r in rows]
    r1.need(n>0 and all(set(a)<=CLASSES and len(a)==len(set(a)) for a in sets),"METRIC_SCOPE")
    retained=sum(y in a for y,a in zip(ys,sets))
    singleton=sum(len(a)==1 for a in sets);correct=sum(len(a)==1 and y in a for y,a in zip(ys,sets))
    return dict(n=n,truth_retained=retained,truth_retention=retained/n,mean_candidates=sum(map(len,sets))/n,
        empty=sum(not a for a in sets),ambiguous=sum(len(a)>1 for a in sets),singleton=singleton,
        correct_singleton=correct,wrong_singleton=singleton-correct,singleton_accuracy=correct/singleton if singleton else None,
        singleton_coverage=singleton/n,loss_tenths=sum(loss(a,y) for a,y in zip(sets,ys))/n)

def grade(policy,pred,out):
    p=read(policy,"policy-state");q=read(pred,"predictions")
    actual,meta,sources=parse_archive()
    r1.need(q["source"]["archive_sha256"]==meta["archive_sha256"] and q["test_source"]==sources["test"] and
        p["train_source"]==sources["train"] and q["policy_sha256"]==p["sha256"] and q["test_labels_available"] is False,"EVAL_REPLAY")
    rows=q["rows"];truth={r["i"]:str(r["y"]) for r in actual["test"]};subjects={r["i"]:r["subject"] for r in actual["test"]}
    r1.need(sorted([r["i"] for r in rows]+q["excluded_exact_train_overlap"])==list(range(N["test"])),"GRADE_DENOMINATOR")
    for row in rows:
        a=set(row["a"]);g=set(row["g"])
        r1.need(row["subject"]==subjects[row["i"]] and set(row["inter"])==a&g and set(row["union"])==a|g,"SET_IDENTITY")
        cand,action,key,requested=route(row,p["policy_table"])
        r1.need((row["arms"]["ADAPTIVE"],row["route_action"],row["route_key"],row["route_requested"])==(cand,action,key,requested),"FROZEN_POLICY_REPLAY")
        expected=dict(ACC=row["a"],GYRO=row["g"],DUPLICATE_ACC=sorted(a&a),HARD_INTERSECTION=row["inter"],HARD_UNION=row["union"],
            FIXED_INTERSECT=action_set(row,"INTERSECT")[0],FIXED_UNION=action_set(row,"UNION")[0],FIXED_HOLD=sorted(CLASSES),ADAPTIVE=cand,
            JOINT=row["joint"],JOINT_NEAREST=[row["top"]["XY"]])
        r1.need(row["arms"]==expected,"CONTROL_REPLAY")
        if action=="HOLD":r1.need(row["rashomon"]==preserve_conflict(row),"RASHOMON_REPLAY")
    metrics={k:measure(rows,truth,k) for k in ARMS}
    groups={str(s):[r for r in rows if r["subject"]==s] for s in sources["test"]["subjects"]}
    per_subject={s:{k:measure(rr,truth,k) for k in ARMS} for s,rr in groups.items()}
    macro={k:sum(z[k]["loss_tenths"] for z in per_subject.values())/len(per_subject) for k in ARMS}
    acts=dict(Counter(r["route_action"] for r in rows))
    ad=metrics["ADAPTIVE"];u=metrics["FIXED_UNION"];i=metrics["HARD_INTERSECTION"]
    fixed=("FIXED_INTERSECT","FIXED_UNION","FIXED_HOLD")
    primary=dict(learned_route_beats_best_fixed_subject_macro_loss=macro["ADAPTIVE"]<min(macro[k] for k in fixed),
        preserves_truth_within_2pp_of_safe_union=ad["truth_retention"]>=u["truth_retention"]-.02,
        improves_truth_over_R1_hard_intersection=ad["truth_retention"]>i["truth_retention"],
        at_least_as_many_correct_singletons_as_safe_union=ad["correct_singleton"]>=u["correct_singleton"],
        nontrivial_adaptation=sum(n>0 for n in acts.values())>=2)
    r1.need(metrics["ACC"]==metrics["DUPLICATE_ACC"],"DUPLICATE_CONTROL")
    result=r1.write(out/"result.json",dict(schema=SCHEMA+".result",**context(),status="REAL_SUBJECT_HELDOUT_ROUTER_REVIEW_HOLD",
        source=meta,sources=sources,policy_sha256=p["sha256"],policy_table_sha256=p["policy_table_sha256"],
        prediction_sha256=q["sha256"],prediction_file_sha256=r1.sha(pred.read_bytes()),
        subject_roles=p["subject_roles"],role_rows=p["role_rows"],thresholds_squared=p["thresholds_squared"],policy_table=p["policy_table"],
        router_training_actions=p["router_training_actions"],test_route_actions=acts,
        test_route_requested=dict(Counter(r["route_requested"] for r in rows)),test_route_keys=dict(Counter(r["route_key"] for r in rows)),
        actual_conflict_holds=sum(r["route_action"]=="HOLD" and not r["inter"] for r in rows),
        evaluated=len(rows),excluded_exact_train_overlap=len(q["excluded_exact_train_overlap"]),heldout_subjects=len(groups),
        metrics=metrics,subject_macro_loss_tenths=macro,per_subject=per_subject,primary_checks=primary,
        preregistered_diagnostic_success=all(primary.values()),eye_r4_independence="HOLD_SHARED_PHONE_AND_PREPROCESSING",
        independence="Different physical sensors (accelerometer and gyroscope); video-labelled real observations; 21 vs 9 disjoint participants. Shared phone, activity, processing and overlapping windows; not independent failure-mode or MAAT.",
        limitation="Public prior Native exposure unknown; policy learned on reference-only participant groups, not Native weights. No IID significance; independent human review required. Joint baseline retained.",test_labels_exported=False))
    # Print exact sealed result for durable archival; no labels or raw feature rows.
    raw=json.dumps(result,sort_keys=True,separators=(",",":"))
    chunks=[raw[i:i+3500] for i in range(0,len(raw),3500)]
    for i,chunk in enumerate(chunks):
        print(f"PRISM_R2_CHUNK {i+1}/{len(chunks)} "+chunk,flush=True)
    small=dict(result_seal=result["sha256"],primary_checks=primary,route_actions=acts,metrics=metrics,subject_macro_loss_tenths=macro)
    print("PRISM_R2_SUMMARY "+json.dumps(small,sort_keys=True,separators=(",",":")),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("acquire","learn","predict","grade"))
    p.add_argument("--input",type=Path);p.add_argument("--policy",type=Path);p.add_argument("--refs",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.stage=="acquire":acquire(a.out)
    elif a.stage=="learn":learn(a.input,a.out)
    elif a.stage=="predict":predict(a.policy,a.refs,a.input,a.out)
    else:grade(a.policy,a.input,a.out)
if __name__=="__main__":main()
