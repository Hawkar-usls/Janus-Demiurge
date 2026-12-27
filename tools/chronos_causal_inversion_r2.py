"""CHRONOS x Strong Arms R2: actual frozen Native selection over real GNSS data.
Reuse R1 inverse solver/source transport; no training, no MAAT, no new writer.
Calibration day and test day were selected before execution. Public, adjacent days
from one provider: different from R1, NOT independent or unseen by pretraining.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from tools import chronos_causal_inversion_r1 as r1

CAL = ("igs20770.sp3","d0ca11182de62b2d99e9212cdb5c559c2300f7a9","2019-10-27","IGS14")
TEST = ("igs20771.sp3","49dd5d30fd8309dbda9d02d6a87c837fed8ac525","2019-10-28","IGS14")
METHODS = ("persistence","linear","two_body")
SHORT = {"persistence":"hold","linear":"line","two_body":"grav","abstain":"stop"}
BUDGETS = (2,5)
HORIZONS = r1.HORIZONS
ANCHORS = r1.ANCHORS
TEST_SATS = tuple("G%02d"%i for i in range(1,13))
TOL = 1000.0
CONF = .90
SCHEMA = "janus.chronos.causal_inversion"
R1_SEAL = "80462cef718bf65bd2ed07c1aa4fa4b57fde2fd38d7428cb2d7a21765081a88b"

def identity():
    return dict(r1.context(),r2_code_sha256=r1.sha(Path(__file__).read_bytes()),r1_evaluation_sha256=R1_SEAL)

def get_cases(frames, date, sats):
    cases=[]; missed=[]
    for a in ANCHORS:
        for sat in sats:
            key=f"{date}:{a}:{sat}"
            if any(sat not in frames[a+i] for i in range(6)):
                missed.append(key); continue
            cases.append((key,a,sat,[frames[a+i][sat] for i in range(6)]))
    return cases,missed

def target(frames,a,sat,lag):
    return frames[a-lag].get(sat)

def calibration(frames,cases):
    out={}
    for b in BUDGETS:
      for h in HORIZONS:
        key=f"{b}:{h}"
        present=[(a,sat,v) for _,a,sat,v in cases if target(frames,a,sat,h) is not None]
        r1.require(len(present)>=50,"CALIBRATION_SUPPORT")
        result={}
        for m in METHODS:
            e=sorted(r1.error(r1.predict(v[:b],h,m),target(frames,a,sat,h)) for a,sat,v in present)
            # Empirical nearest-rank P90, not a formal prediction interval.
            result[m]={"n":len(e),"p90_m":e[math.ceil(.90*len(e))-1],"hit_rate":mean(x<=TOL for x in e)}
        out[key]=result
    return out

def project(cases,cal):
    rows=[]
    for key,a,sat,v in cases:
      for b in BUDGETS:
        # Later-only holdback: use samples 1..b to reconstruct already observed
        # sample 0, never the earlier target. Every policy sees same diagnostics.
        checks={m:r1.error(r1.predict(v[1:1+b],1,m),v[0]) for m in METHODS}
        for h in HORIZONS:
            metrics=cal[f"{b}:{h}"]
            rows.append(dict(id=f"{key}:{b}:{h}",case_id=key,budget=b,lag=h,
                features={m:dict(p90_m=metrics[m]["p90_m"],hit_rate=metrics[m]["hit_rate"],check_m=checks[m]) for m in METHODS}))
    return rows

def inputs():
    fc,mc=r1.download(CAL); ft,mt=r1.download(TEST)
    all_sats=sorted(set().union(*(set(x) for x in fc.values())))
    cc,cm=get_cases(fc,CAL[2],all_sats); tc,tm=get_cases(ft,TEST[2],TEST_SATS)
    r1.require(len(tc)>=24,"TEST_SUPPORT")
    cal=calibration(fc,cc)
    p=dict(schema=SCHEMA+".policy_input.r2",**identity(),sources=[mc,mt],calibration_cases=len(cc),
        calibration_missing_visible=cm,test_cases=len(tc),test_missing_visible=tm,
        tolerable_error_m=TOL,confidence_threshold=CONF,calibration=cal,
        rows=project(tc,cal),earlier_test_targets_exported=False,
        protocol="Two days from same public mirror; calibration targets 27 Oct, evaluation targets 28 Oct. Six later observations per case for matched policies, first 2 or 5 for each inverse. P90 empirical, not a guarantee.")
    return p,ft,tc

def shape_input(obj):
    r1.require(obj["schema"]==SCHEMA+".policy_input.r2" and obj["tolerable_error_m"]==TOL
        and obj["confidence_threshold"]==CONF and obj["earlier_test_targets_exported"] is False
        and 24<=obj["test_cases"]<=36 and len(obj["rows"])==obj["test_cases"]*len(BUDGETS)*len(HORIZONS),"INPUT_CONTRACT")
    r1.require(len({x["id"] for x in obj["rows"]})==len(obj["rows"]),"ROW_ID")
    r1.require(set(obj)==set(identity())|{"schema","sources","calibration_cases","calibration_missing_visible","test_cases","test_missing_visible","tolerable_error_m","confidence_threshold","calibration","rows","earlier_test_targets_exported","protocol"}|({"sha256"} if "sha256" in obj else set()),"PROJECTION_TOP_LEVEL")
    for x in obj["rows"]:
        r1.require(set(x)=={"id","case_id","budget","lag","features"} and x["budget"] in BUDGETS and x["lag"] in HORIZONS
            and set(x["features"])==set(METHODS),"FEATURE_CONTRACT")
        for f in x["features"].values():
            r1.require(set(f)=={"p90_m","hit_rate","check_m"} and all(math.isfinite(v) for v in f.values())
                and 0<=f["hit_rate"]<=1 and f["p90_m"]>=0 and f["check_m"]>=0,"FEATURE_RANGE")

def km(m):
    return f"{m/1000:.2g}"

def menus(i):
    # Labels deliberately counterbalanced. Alternate prompt keeps same semantics
    # but rotates codes, so a fixed byte preference cannot masquerade as choice.
    a=METHODS+("abstain",)
    def rotate(k):
        return dict(zip("ABCD",a[k:]+a[:k]))
    return rotate(i%4),rotate((i+1)%4)

def selection_prompt(x,mapping):
    items=[]
    for label,method in mapping.items():
        if method=="abstain":items.append(label+" stop")
        else:
            f=x["features"][method]
            items.append(f"{label} {SHORT[method]}={km(f['p90_m'])}/{km(f['check_m'])}")
    return f"Past {x['lag']*15}m tol 1km P90/check km: "+",".join(items)+"; best/stop:"

def confidence_prompt(x,method,yes):
    f=x["features"][method]
    no="B" if yes=="A" else "A"
    return f"Past {x['lag']*15}m {SHORT[method]}, tol 1km. P90 {km(f['p90_m'])}km check {km(f['check_m'])}km cal {round(100*f['hit_rate'])}%. Safe? {yes} yes {no} no:"

def infer(model,tokenizer,torch,prompt,labels):
    ids=tokenizer.encode(prompt,bos=True)
    r1.require(len(ids)+1<=model.config.context_length,"PROMPT_RESERVE_HOLD")
    with torch.no_grad():
        logits,_=model(torch.tensor([ids],dtype=torch.long))
        allp=torch.softmax(logits[0,-1,:].double(),dim=0)
        selected=torch.tensor([ord(c) for c in labels],dtype=torch.long)
        probs=torch.softmax(logits[0,-1,selected].double(),dim=0)
    p={c:float(v) for c,v in zip(labels,probs.tolist())}
    r1.require(all(math.isfinite(v) for v in p.values()),"NONFINITE_LOGITS")
    return dict(prompt_sha256=r1.sha(prompt.encode()),prompt_tokens=len(ids),
        probabilities=p,choice=max(labels,key=lambda c:p[c]),
        full_vocab_allowed_mass=float(allp[selected].sum().item()))

def native(path,out):
    receipt=dict(schema=SCHEMA+".native_policy.r2",**identity(),status="HOLD_NATIVE_NOT_EXECUTED",
        checkpoint_sha256=None,input_sha256=None,rows=[],model_forward_calls=0)
    try:
        import torch
        from janus_model.checkpoint_admission import PROMOTED,preflight
        from janus_model.train_registry import load_checkpoint
        from janus_model.model import ByteTokenizer
        p=r1.read(path); shape_input(p)
        r1.require(all(p[k]==v for k,v in identity().items()),"PROJECTION_IDENTITY")
        ck=preflight(PROMOTED,expected_sha256=r1.CHECKPOINT)
        model,_=load_checkpoint(PROMOTED,expected_sha256=r1.CHECKPOINT)
        model.eval();torch.set_num_threads(1)
        receipt.update(checkpoint_sha256=ck,input_sha256=p["sha256"],context_length=model.config.context_length,
            interface="Actual next-byte logits over fixed labels; external JSON serialization, not free-form generation or calibrated posterior.")
        for i,x in enumerate(p["rows"]):
            maps=menus(i); selection=[]
            for mapping in maps:
                s=infer(model,ByteTokenizer,torch,selection_prompt(x,mapping),"ABCD")
                receipt["model_forward_calls"]+=1
                s.update(mapping=mapping,method=mapping[s["choice"]]); selection.append(s)
            method=selection[0]["method"]
            confidences=[]
            if method!="abstain":
                for yes in ("A","B"):
                    q=infer(model,ByteTokenizer,torch,confidence_prompt(x,method,yes),"AB")
                    receipt["model_forward_calls"]+=1
                    q.update(yes_label=yes,p_safe=q["probabilities"][yes]);confidences.append(q)
            receipt["rows"].append(dict(id=x["id"],selection=selection,confidence=confidences))
        r1.require(preflight(PROMOTED,expected_sha256=r1.CHECKPOINT)==ck,"CHECKPOINT_MUTATED")
        receipt["status"]="NATIVE_ACTUAL_LOGITS_EXECUTED_REVIEW_HOLD"
    except (ValueError,RuntimeError,ImportError,OSError,KeyError,TypeError) as ex:
        receipt["reason"]=str(ex)[:300]
        if receipt["model_forward_calls"]:receipt["status"]="HOLD_NATIVE_PARTIAL_EXECUTION"
    r1.write(out/"native-policy.json",receipt)
    print("NATIVE_POLICY",receipt["status"],receipt["model_forward_calls"],len(receipt["rows"]))

def validate_choice(row,i,x):
    r1.require(row["id"]==x["id"] and len(row["selection"])==2,"NATIVE_ROW")
    def check(s, labels, prompt):
        p=s["probabilities"]
        r1.require(set(p)==set(labels) and all(0<=v<=1 and math.isfinite(v) for v in p.values())
            and abs(sum(p.values())-1)<1e-8 and s["choice"]==max(labels,key=lambda c:p[c])
            and s["prompt_sha256"]==r1.sha(prompt.encode()) and s["prompt_tokens"]==len(prompt.encode())+1
            and 0<=s["full_vocab_allowed_mass"]<=1,"NATIVE_LOGITS_RECEIPT")
    for s,mapping in zip(row["selection"],menus(i)):
        check(s,"ABCD",selection_prompt(x,mapping))
        r1.require(s["mapping"]==mapping and s["method"]==mapping[s["choice"]],"LABEL_MAPPING")
    method=row["selection"][0]["method"]
    r1.require(len(row["confidence"])==(0 if method=="abstain" else 2),"CONFIDENCE_COUNT")
    for q,yes in zip(row["confidence"],("A","B")):
        check(q,"AB",confidence_prompt(x,method,yes))
        r1.require(q["yes_label"]==yes and q["p_safe"]==q["probabilities"][yes],"CONFIDENCE_MAPPING")

def group_report(rows):
    n=len(rows)
    picked=[r for r in rows if r["native_method"] not in (None,"abstain")]
    stable=[r for r in picked if r["consistent"]]
    accepted=[r for r in stable if r["accepted"]]
    cal=[r for r in rows if r["calibration_method"]!="abstain"]
    conf=[r for r in picked]
    def errset(rs,method):
        return r1.stats([r["errors"][method(r)] for r in rs]) if rs else None
    return dict(n=n,native_choice_counts=dict(Counter(r["native_method"] or "unrun" for r in rows)),
        label_agreement_n=sum(r["consistent"] is True for r in rows),native_accepted_n=len(accepted),
        native_accepted_coverage=len(accepted)/n if n else None,
        native_accepted_hits=sum(r["errors"][r["native_method"]]<=TOL for r in accepted),
        native_accepted_false_safe=sum(r["errors"][r["native_method"]]>TOL for r in accepted),
        native_selected=errset(picked,lambda r:r["native_method"]),
        fixed_two_body_matched=errset(picked,lambda r:"two_body"),
        native_accepted=errset(accepted,lambda r:r["native_method"]),
        fixed_two_body_accepted_matched=errset(accepted,lambda r:"two_body"),
        fixed={m:errset(rows,lambda r,m=m:m) for m in METHODS},
        self_check=errset(rows,lambda r:r["self_check_method"]),
        calibration_accepted_n=len(cal),calibration_accepted_hits=sum(r["errors"][r["calibration_method"]]<=TOL for r in cal),
        calibration_accepted=errset(cal,lambda r:r["calibration_method"]),
        confidence_n=len(conf),native_brier=mean((r["p_safe"]-float(r["errors"][r["native_method"]]<=TOL))**2 for r in conf) if conf else None,
        calibration_brier_matched=mean((r["calibration_p"]-float(r["errors"][r["native_method"]]<=TOL))**2 for r in conf) if conf else None,
        false_confident_n=sum(r["p_safe"]>=CONF and r["errors"][r["native_method"]]>TOL for r in conf))

def depth(rows):
    # Ordered contiguous grid. Missing earlier horizons or failed criteria stop.
    by={(r["case_id"],r["budget"],r["lag"]):r for r in rows}
    counts={}
    for b in BUDGETS:
      per=[]
      for c in sorted({r["case_id"] for r in rows}):
        limits={}
        for k in ("oracle","native_claimed","native_verified","calibration_verified","two_body_verified"):
            seconds=0
            for h in HORIZONS:
                r=by.get((c,b,h))
                if not r:break
                e=r["errors"];m=r["native_method"]
                ok={"oracle":min(e.values())<=TOL,"native_claimed":r["accepted"],
                    "native_verified":r["accepted"] and m in METHODS and e[m]<=TOL,
                    "calibration_verified":r["calibration_method"] in METHODS and e.get(r["calibration_method"],math.inf)<=TOL,
                    "two_body_verified":e["two_body"]<=TOL}[k]
                if not ok:break
                seconds=h*r1.STEP
            limits[k]=seconds
        per.append(limits)
      counts[str(b)]={k:dict(Counter(str(d[k]) for d in per)) for k in per[0]} if per else {}
    return counts

def grade(path,npath,out):
    p=r1.read(path);shape_input(p)
    n=r1.read(npath);fresh,frames,cases=inputs()
    r1.require(r1.seal(fresh)==p,"EVALUATOR_PROJECTION_CHANGED")
    r1.require(n["schema"]==SCHEMA+".native_policy.r2" and n["checkout_sha"]==p["checkout_sha"]==identity()["checkout_sha"]
        and n["code_sha256"]==p["code_sha256"]==identity()["code_sha256"] and n["r2_code_sha256"]==p["r2_code_sha256"]==identity()["r2_code_sha256"] and n["run_id"]==p["run_id"]==identity()["run_id"],"NATIVE_RECEIPT_IDENTITY")
    complete=n["status"]=="NATIVE_ACTUAL_LOGITS_EXECUTED_REVIEW_HOLD"
    if complete:
        r1.require(n["checkpoint_sha256"]==r1.CHECKPOINT and n["input_sha256"]==p["sha256"]
            and len(n["rows"])==len(p["rows"]),"NATIVE_CHECKPOINT_OR_ROWS")
        for i,(row,x) in enumerate(zip(n["rows"],p["rows"])):validate_choice(row,i,x)
        r1.require(n["model_forward_calls"]==sum(len(r["selection"])+len(r["confidence"]) for r in n["rows"]),"FORWARD_COUNT")
    lookup={c[0]:c for c in cases}
    measured=[];missing=[]
    for i,x in enumerate(p["rows"]):
        _,a,sat,v=lookup[x["case_id"]];h=x["lag"];b=x["budget"]
        t=target(frames,a,sat,h)
        if t is None:missing.append(x["id"]);continue
        errors={m:r1.error(r1.predict(v[:b],h,m),t) for m in METHODS}
        f=x["features"]
        self_m=min(METHODS,key=lambda m:f[m]["check_m"])
        best_cal=min(METHODS,key=lambda m:f[m]["p90_m"])
        cal_m=best_cal if f[best_cal]["p90_m"]<=TOL else "abstain"
        row=dict(case_id=x["case_id"],budget=b,lag=h,errors=errors,self_check_method=self_m,
            calibration_method=cal_m,native_method=None,consistent=None,accepted=False,p_safe=None,calibration_p=None)
        if complete:
            z=n["rows"][i]; m=z["selection"][0]["method"]
            consistent=m==z["selection"][1]["method"]
            prob=min(q["p_safe"] for q in z["confidence"]) if m!="abstain" else None
            row.update(native_method=m,consistent=consistent,p_safe=prob,
                calibration_p=f[m]["hit_rate"] if m!="abstain" else None,
                accepted=consistent and m!="abstain" and prob>=CONF)
        measured.append(row)
    groups={f"{b}:{h}":group_report([r for r in measured if r["budget"]==b and r["lag"]==h]) for b in BUDGETS for h in HORIZONS}
    receipt=dict(schema=SCHEMA+".policy_evaluation.r2",**identity(),status="PUBLIC_RETROSPECTIVE_REVIEW_HOLD",
         sources=p["sources"],input_sha256=p["sha256"],native_receipt_sha256=n["sha256"],checkpoint_sha256=n["checkpoint_sha256"],
         model_forward_calls=n["model_forward_calls"],native_status=n["status"],eligible_decisions=len(p["rows"]),
         measured_decisions=len(measured),missing_target_decisions=missing,calibration_cases=p["calibration_cases"],
         test_cases=p["test_cases"],tol_m=TOL,confidence_threshold=CONF,all=group_report(measured),groups=groups,
         depth_seconds_counts=depth(measured),max_grid_horizon_s=max(HORIZONS)*r1.STEP,
         depth_limit="Contiguous sampled error-tolerance depth; reaching grid max is right-censored, not a universal limit.",
         native_full_vocab_selection_mass_mean=mean(s["full_vocab_allowed_mass"] for row in n["rows"] for s in row["selection"]) if complete else None,
         reliability="Conditional label probabilities are not inherently calibrated. Conservative probability=min(two label assignments). Empirical P90 from one adjacent day, no IID or independent MAAT claim.",
         target_values_exported=False,independent_evaluator=False,weight_training=False)
    r1.write(out/"policy-evaluation.json",receipt)
    print("POLICY_SUMMARY",json.dumps({k:receipt[k] for k in ("status","native_status","eligible_decisions","measured_decisions","model_forward_calls","all","depth_seconds_counts")},sort_keys=True))

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("prepare","native","grade"));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--input",type=Path);p.add_argument("--native",type=Path);a=p.parse_args()
    if a.stage=="prepare":
        source,_,_=inputs();shape_input(source)
        # ASCII byte-token budget preflight across all counterbalanced prompts.
        for i,x in enumerate(source["rows"]):
            prompts=[selection_prompt(x,m) for m in menus(i)]+[confidence_prompt(x,m,y) for m in METHODS for y in ("A","B")]
            r1.require(all(len(q.encode())+2<=128 for q in prompts),"PROJECTION_PROMPT_RESERVE_HOLD")
        r1.write(a.out/"policy-input.json",source)
        print("PROJECTION",source["calibration_cases"],source["test_cases"],len(source["rows"]))
    elif a.stage=="native":native(a.input,a.out)
    else:grade(a.input,a.native,a.out)

if __name__=="__main__":main()
