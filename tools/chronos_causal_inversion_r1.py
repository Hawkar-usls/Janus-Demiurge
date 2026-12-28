"""CHRONOS causal inversion R1 (#1458): real archived IGS orbit solutions.
Three isolated stages; only projected later position samples go to the model.
Retrospective public benchmark, NOT independent MAAT or physical time reversal.
"""
import argparse
import base64
import time
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from urllib.request import Request, urlopen

from janus_model.extensions.temporal_address import seal, verified

ROOT = "https://raw.githubusercontent.com/GanAHE/GNSSAMS/d9dc4b584a676ed3f4f0c32d627e737d72b6962f/workspace/GNSS/"
SOURCES = (
    ("igs20772.sp3", "42fff58acce8616953b62bc519e2c2261b89c961", "2019-10-29", "IGS14"),
    ("igs20775.sp3", "8a0bb511f6e17df56ffe12f8a301f15ff4151f1d", "2019-11-01", "IGS14"),
    ("igs21126.sp3", "693603b2cbc7fdbdaf703e144034ac64e3587250", "2020-07-04", "IGb14"),
)
# SI throughout the solver. Fixed before seeing reconstruction errors.
MU = 3.986004418e14
OMEGA = 7.292115e-5
STEP = 900
ANCHORS = (20, 44, 68)
HORIZONS = (1, 2, 4, 8)
BUDGETS = (2, 3, 5)
COEFF = {2: (-1, 1), 3: (-1.5, 2, -.5), 5: (-25/12, 4, -3, 4/3, -.25)}
CHECKPOINT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
DEPTH_THRESHOLD_M = 1000 # descriptive benchmark threshold, not a confidence bound

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(seal(obj), sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    print(path.name, sha(raw), flush=True)
    return json.loads(raw)

def read(path):
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(verified(obj), "RECEIPT_DIGEST")
    return obj

def norm(v):
    return math.sqrt(sum(x*x for x in v))

def rz(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    x,y,z = v
    return (c*x-s*y, s*x+c*y, z)

def plus(a,b,k=1):
    return tuple(x+k*y for x,y in zip(a,b))

def derivative(y):
    r,v=y[:3],y[3:]
    d=norm(r)
    require(1e7 < d < 5e7, "ORBIT_RADIUS_RANGE")
    return (*v, *(-MU*x/d**3 for x in r))

def rk4(y, interval, max_step=30):
    n=max(1, math.ceil(abs(interval)/max_step))
    h=interval/n
    for _ in range(n):
        a=derivative(y)
        b=derivative(plus(y,a,h/2))
        c=derivative(plus(y,b,h/2))
        d=derivative(plus(y,c,h))
        y=tuple(x+h*(u+2*v+2*w+z)/6 for x,u,v,w,z in zip(y,a,b,c,d))
    return y

def predict(visible, lag, method, max_step=30):
    # Reference epoch is t0. SP3 coordinates are Earth-fixed (metres).
    # Approximate inertial frame: rotate each subsequent measurement by +omega*t.
    require(len(visible) in COEFF and lag in HORIZONS, "INPUT_CONTRACT")
    points=[rz(p, OMEGA*i*STEP) for i,p in enumerate(visible)]
    v=tuple(sum(a*p[j] for a,p in zip(COEFF[len(points)],points))/STEP for j in range(3))
    tau=-lag*STEP
    if method=="persistence":
        return tuple(visible[0])
    if method=="linear":
        return rz(plus(points[0],v,tau),-OMEGA*tau)
    require(method=="two_body", "METHOD")
    state=rk4((*points[0],*v),tau,max_step)
    return rz(state[:3],-OMEGA*tau)

def download(item):
    name, blob, date, frame=item
    # Same immutable Git blob through two transports; bounded transient retry.
    raw=None
    failures=[]
    for endpoint in (ROOT+name, "https://api.github.com/repos/GanAHE/GNSSAMS/git/blobs/"+blob):
        for attempt in range(2):
            try:
                req=Request(endpoint,headers={"User-Agent":"JANUS-CHRONOS-1458","Accept":"application/vnd.github+json" if "api.github.com" in endpoint else "*/*"})
                with urlopen(req,timeout=25) as response:
                    body=response.read(900001)
                require(len(body)<900001,"SOURCE_RESPONSE_LIMIT")
                if "api.github.com" in endpoint:
                    doc=json.loads(body)
                    require(doc["sha"]==blob and doc["encoding"]=="base64","BLOB_API_IDENTITY")
                    raw=base64.b64decode("".join(doc["content"].split()),validate=True)
                else:
                    raw=body
                require(len(raw)<500001 and hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()==blob,"SOURCE_BLOB_MISMATCH")
                break
            except OSError as exc:
                raw=None
                failures.append(str(exc)[:160])
                if attempt==0:time.sleep(2)
        if raw is not None:break
    require(raw is not None,"SOURCE_TRANSPORT_HOLD: "+"; ".join(failures))
    lines=raw.decode("ascii").splitlines()
    require(lines[0].startswith("#cP") and "ORBIT "+frame in lines[0] and lines[0].endswith("IGS"),"SP3_HEADER")
    require(float(lines[1].split()[3])==STEP,"SP3_INTERVAL")
    require(any("FINAL ORBIT COMBINATION" in line for line in lines[:25]),"NOT_FINAL_PRODUCT")
    require(lines[-1].strip()=="EOF","SP3_EOF")
    start=dt.datetime.fromisoformat(date)
    frames={}
    epoch=None
    for line in lines:
        if line.startswith("*"):
            y,mo,d,h,m,sec=line[1:].split()
            current=dt.datetime(int(y),int(mo),int(d),int(h),int(m))+dt.timedelta(seconds=float(sec))
            delta=(current-start).total_seconds()
            require(delta>=0 and delta%STEP==0,"SP3_EPOCH")
            epoch=int(delta//STEP)
            require(epoch not in frames,"SP3_DUPLICATE_EPOCH")
            frames[epoch]={}
        elif line.startswith("PG"):
            require(epoch is not None,"POSITION_WITHOUT_EPOCH")
            sat=line[1:4]
            xyz=tuple(float(line[a:b])*1000 for a,b in ((4,18),(18,32),(32,46)))
            require(sat not in frames[epoch],"SP3_DUPLICATE_SAT")
            # Zero/missing position is explicitly excluded, never imputed.
            if all(math.isfinite(x) for x in xyz) and 2e7<norm(xyz)<3e7:
                frames[epoch][sat]=xyz
    require(set(frames)==set(range(96)),"SP3_EPOCH_COUNT")
    return frames, dict(name=name, date=date, frame=frame, url=ROOT+name,
                        git_blob_sha1=blob, sha256=sha(raw), bytes=len(raw),
                        epochs=len(frames), cadence_s=STEP,
                        type="IGS_FINAL_COMBINED_ORBIT_ESTIMATE_NOT_RAW_RADIO_MEASUREMENT")

def campaign():
    sources=[]; cases=[]; targets={}; excluded=[]
    for item in SOURCES:
        frames, meta=download(item); sources.append(meta)
        sats=sorted(set().union(*(set(f) for f in frames.values())))
        for anchor in ANCHORS:
            for sat in sats:
                key=f"{meta['date']}:{anchor}:{sat}"
                # Same complete-case population for every budget and horizon.
                indices=[anchor+i for i in range(5)]+[anchor-h for h in HORIZONS]
                if any(sat not in frames[i] for i in indices):
                    excluded.append(key);continue
                cases.append({"id":key,"later_m":[frames[anchor+i][sat] for i in range(5)]})
                targets[key]={h:frames[anchor-h][sat] for h in HORIZONS}
    require(len(cases)>=200 and len({c["id"] for c in cases})==len(cases),"INSUFFICIENT_CASES")
    return sources, cases, targets, excluded

def stats(values):
    require(values,"NO_SCORED_CASES")
    a=sorted(values); n=len(a)
    return dict(n=n,mean_distance_m=mean(a),rmse_distance_m=math.sqrt(mean(x*x for x in a)),
                median_m=median(a),p95_m=a[math.ceil(.95*n)-1],max_m=a[-1])

def error(pred, target):
    return norm(plus(pred,target,-1))

def baseline(cases, targets):
    methods=("persistence","linear","two_body")
    rows=[]
    # No target is passed to the solver; all predictions fixed before evaluation.
    preds={}
    for c in cases:
        for budget in BUDGETS:
            for lag in HORIZONS:
                a=c["later_m"][:budget]
                p={m:predict(a,lag,m) for m in methods}
                fine=predict(a,lag,"two_body",15)
                rounded=[[round(x/1000)*1000 for x in v] for v in a]
                preds[c["id"],budget,lag]=(p,fine,predict(rounded,lag,"two_body"))
    for budget in BUDGETS:
        for lag in HORIZONS:
            group=[(preds[c["id"],budget,lag], targets[c["id"]][lag]) for c in cases]
            scores={m:stats([error(p[0][m],t) for p,t in group]) for m in methods}
            rows.append(dict(budget_positions=budget, horizon_s=lag*STEP, scores=scores,
                two_body_rounded_km=stats([error(p[2],t) for p,t in group]),
                integration_step_refinement=stats([error(p[0]["two_body"],p[1]) for p,t in group]),
                by_date={date:stats([error(preds[c["id"],budget,lag][0]["two_body"],targets[c["id"]][lag])
                    for c in cases if c["id"].startswith(date)]) for _,_,date,_ in SOURCES}))
    depths={}
    for budget in BUDGETS:
        depth=0
        for r in rows:
            if r["budget_positions"]!=budget: continue
            if r["scores"]["two_body"]["mean_distance_m"]>DEPTH_THRESHOLD_M:break
            depth=r["horizon_s"]
        depths[str(budget)]=depth
    prediction_sha256=seal({"predictions":[[key,budget,lag,p,fine,rounded] for (key,budget,lag),(p,fine,rounded) in preds.items()]})["sha256"]
    return rows,depths,prediction_sha256

def projection(cases):
    # Precommitted six probes: two satellites per source, same anchor and horizon.
    keys=[f"{date}:20:{sat}" for _,_,date,_ in SOURCES for sat in ("G01","G02")]
    by_id={c["id"]:c for c in cases}
    require(all(k in by_id for k in keys),"NATIVE_FIXED_CASE_MISSING")
    return [{"id":k,"later_km":[[round(x/1000) for x in v] for v in by_id[k]["later_m"][:2]]} for k in keys]

def context():
    return dict(github_sha=os.environ.get("GITHUB_SHA"),checkout_sha=os.environ.get("JANUS_EXPERIMENT_SHA"),run_id=os.environ.get("GITHUB_RUN_ID"),
                code_sha256=sha(Path(__file__).read_bytes()),learning=False,maat="HOLD",survive="NOT_RUN",
                promotion_authority=False,independent_review="HOLD")

def prepare(out):
    sources,cases,targets,excluded=campaign()
    inputs=projection(cases)
    write(out/"native-input.json",dict(schema="janus.chronos.causal_inversion.native_input.r1",
        cases=inputs,position_unit="integer_km",frame="ECEF",sample_times_s=[0,900],target_time_s=-900))
    rows,depths,prediction_sha256=baseline(cases,targets)
    write(out/"baseline.json",dict(schema="janus.chronos.causal_inversion.baseline.r1",**context(),
         status="RETROSPECTIVE_REAL_ORBIT_BASELINE_MEASURED",sources=sources,n_cases=len(cases),
         excluded=excluded,models="constant ECEF position, inertial linear, central gravity RK4",
         constants=dict(mu_m3_s2=MU, earth_rotation_rad_s=OMEGA, max_integration_step_s=30),
         scores=rows, predictions_sha256=prediction_sha256, descriptive_mean_error_threshold_m=DEPTH_THRESHOLD_M, sampled_depth_s=depths,
         limitations="Approximate inertial frame; no polar motion, precession, oblateness, third bodies, radiation pressure or maneuvers. Public prior exposure possible. No measurement uncertainty model; step refinement and rounding are sensitivity checks, not confidence intervals. Not independent MAAT."))
    print("BASELINE_SUMMARY",json.dumps({"n":len(cases),"depths":depths,
        "rows":[[r["budget_positions"],r["horizon_s"],r["scores"]["two_body"]["mean_distance_m"]] for r in rows]}))

def native(inp,out):
    receipt=dict(schema="janus.chronos.causal_inversion.native.r1",**context(),
                 status="HOLD_NATIVE_NOT_EXECUTED",checkpoint_sha256=None,model_invocations=0,rows=[])
    try:
        import torch
        from janus_model.checkpoint_admission import PROMOTED,preflight
        from janus_model.train_registry import load_checkpoint
        from janus_model.model import ByteTokenizer
        p=read(inp)
        require(p["schema"]=="janus.chronos.causal_inversion.native_input.r1" and set(p)==
            {"schema","cases","position_unit","frame","sample_times_s","target_time_s","sha256"},"PROJECTION_SCHEMA")
        require(len(p["cases"])==6 and p["sample_times_s"]==[0,900] and p["target_time_s"]==-900,"PROJECTION_CONTRACT")
        ck=preflight(PROMOTED,expected_sha256=CHECKPOINT)
        model,_=load_checkpoint(PROMOTED,expected_sha256=CHECKPOINT)
        torch.set_num_threads(1);model.eval()
        receipt.update(checkpoint_sha256=ck,context_length=model.config.context_length,
                       input_sha256=p["sha256"],torch_version=str(torch.__version__))
        for i,c in enumerate(p["cases"]):
            require(set(c)=={"id","later_km"} and len(c["later_km"])==2 and
                all(len(v)==3 and all(type(x)==int and abs(x)<30000 for x in v) for v in c["later_km"]),"NATIVE_INPUT")
            prompt="ECEF km t=0,900:"+json.dumps(c["later_km"],separators=(",",":"))+"; t=-900 XYZ JSON:"
            ids=ByteTokenizer.encode(prompt,bos=True)
            # Reserve output context as well: never silently truncate evidence.
            require(len(ids)+32<=model.config.context_length,"PROMPT_RESERVE_HOLD")
            torch.manual_seed(145800+i)
            with torch.no_grad():
                generated=model.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=32,temperature=.65,top_k=20)
            answer=ByteTokenizer.decode(generated[0].tolist()[len(ids):])
            receipt["model_invocations"]+=1
            try:
                obj=json.loads(answer)
                require(isinstance(obj,list) and len(obj)==3 and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<50000 for x in obj),"NATIVE_JSON_FORMAT")
                prediction=obj
            except (ValueError,TypeError,OverflowError):
                prediction=None
            receipt["rows"].append(dict(id=c["id"],prompt_sha256=sha(prompt.encode()),
                prompt_tokens_with_bos=len(ids),output_sha256=sha(answer.encode()),output_chars=len(answer),
                prediction_km=prediction,format_valid=prediction is not None))
        require(preflight(PROMOTED,expected_sha256=CHECKPOINT)==ck,"CHECKPOINT_MUTATED")
        receipt["status"]="NATIVE_EXECUTED_READ_ONLY_SEMANTIC_REVIEW_HOLD"
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,TypeError) as e:
        receipt["reason"]=str(e)[:300]
    write(out/"native.json",receipt)
    print("NATIVE_SUMMARY",json.dumps({"status":receipt["status"],"invocations":receipt["model_invocations"],
                      "valid":sum(r["format_valid"] for r in receipt["rows"])}))

def grade(prepared,native_path,out):
    p=read(prepared/"native-input.json"); b=read(prepared/"baseline.json"); n=read(native_path)
    sources,cases,targets,excluded=campaign()
    require(sources==b["sources"] and projection(cases)==p["cases"],"EVALUATOR_SOURCE_OR_PROJECTION_CHANGED")
    require(n["schema"]=="janus.chronos.causal_inversion.native.r1" and
            n["model_invocations"]==len(n["rows"])<=len(p["cases"]),"NATIVE_RECEIPT_CONTRACT")
    if n["model_invocations"]:
        require(n["checkpoint_sha256"]==CHECKPOINT and n["input_sha256"]==p["sha256"],"NATIVE_IDENTITY")
    by_id={r["id"]:r for r in n["rows"]}
    require(len(by_id)==len(n["rows"]) and set(by_id)<=set(c["id"] for c in p["cases"]),"NATIVE_CASE_ID")
    all_base={m:[] for m in ("persistence","linear","two_body")}; paired={m:[] for m in all_base}; native_errors=[]
    for c in p["cases"]:
        key=c["id"]; a=[[x*1000 for x in v] for v in c["later_km"]]; target=targets[key][1]
        errors={m:error(predict(a,1,m),target) for m in all_base}
        for m,e in errors.items():all_base[m].append(e)
        row=by_id.get(key)
        if row and row["format_valid"]:
            native_errors.append(error([x*1000 for x in row["prediction_km"]],target))
            for m,e in errors.items():paired[m].append(e)
    score=dict(schema="janus.chronos.causal_inversion.evaluation.r1",**context(),
        status="PUBLIC_RETROSPECTIVE_REVIEW_HOLD",source_sha256=[s["sha256"] for s in sources],
        baseline_receipt_sha256=b["sha256"],native_receipt_sha256=n["sha256"],input_receipt_sha256=p["sha256"],
        native_status=n["status"],native_model_invocations=n["model_invocations"],checkpoint_sha256=n["checkpoint_sha256"],
        eligible_cases=len(p["cases"]),valid_native_predictions=len(native_errors),
        invalid_or_unrun=len(p["cases"])-len(native_errors),
        native=stats(native_errors) if native_errors else None,
        matched_input_baselines_all={m:stats(v) for m,v in all_base.items()},
        matched_input_baselines_on_valid_native_cases={m:stats(v) for m,v in paired.items()} if native_errors else None,
        native_gain_m=(mean(paired["two_body"])-mean(native_errors)) if len(native_errors)==len(p["cases"]) else None,
        source_public=True,independent_evaluator=False,targets_exported=False)
    write(out/"evaluation.json",score)
    print("EVALUATION_SUMMARY",json.dumps(score,sort_keys=True))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","native","grade"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--native",type=Path)
    a=parser.parse_args()
    if a.stage=="prepare":prepare(a.out)
    elif a.stage=="native":native(a.input,a.out)
    else:grade(a.input,a.native,a.out)

if __name__=="__main__":
    main()
