"""CHRONOS/Strong Arms R3: real source-bound retrodiction learning candidates.
Only candidate generation and a separate exact-source replay; no gradient update,
no MAAT access, no admission or writer. Reuse the existing R1/R2 inverse methods.
"""
import argparse
import datetime as dt
import gzip
import io
import json
import math
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
from tools import chronos_causal_inversion_r1 as r1
from tools import chronos_causal_inversion_r2 as r2

SOURCES = [
  {
    "date": "2024-01-07",
    "week": 2296,
    "name": "IGS0OPSFIN_20240070000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2296/IGS0OPSFIN_20240070000_01D_15M_ORB.SP3.gz"
  },
  {
    "date": "2024-02-04",
    "week": 2300,
    "name": "IGS0OPSFIN_20240350000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2300/IGS0OPSFIN_20240350000_01D_15M_ORB.SP3.gz"
  },
  {
    "date": "2024-03-03",
    "week": 2304,
    "name": "IGS0OPSFIN_20240630000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2304/IGS0OPSFIN_20240630000_01D_15M_ORB.SP3.gz"
  },
  {
    "date": "2024-04-07",
    "week": 2309,
    "name": "IGS0OPSFIN_20240980000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2309/IGS0OPSFIN_20240980000_01D_15M_ORB.SP3.gz"
  },
  {
    "date": "2024-05-05",
    "week": 2313,
    "name": "IGS0OPSFIN_20241260000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2313/IGS0OPSFIN_20241260000_01D_15M_ORB.SP3.gz"
  },
  {
    "date": "2024-06-02",
    "week": 2317,
    "name": "IGS0OPSFIN_20241540000_01D_15M_ORB.SP3.gz",
    "url": "https://igs.bkg.bund.de/root_ftp/IGS/products/2317/IGS0OPSFIN_20241540000_01D_15M_ORB.SP3.gz"
  }
]
CAL = SOURCES[0]
TRAIN = SOURCES[1:4]
RESERVED = SOURCES[4:]  # Only URLs/date commitments. Never download in this workflow.
TOLERANCES_M=(1000,10000,1000000,5000000)
METHODS=r2.METHODS # Ordered persistence, linear, central gravity; cheapest feasible.
SATS=r2.TEST_SATS
LIMIT_COMPRESSED=2_000_000
LIMIT_RAW=8_000_000
R2_EVALUATION="3b6f8d9325115811df0887313f59011702a2d85ba35c9bdc2940cd05de476267"
SCHEMA="janus.chronos.causal_inversion.learning_candidate.r3"
R3_AUTHORITY=dict(training_admitted=False,learning=False,authority=False,
    gradient_updates=0,promotion_authority=False,independent_review="HOLD",
    maat="HOLD",survive="NOT_RUN",reserved_evaluation_fetched=False,
    sealed_exam_access=False,synthetic_measurements=False)

def identity():
    return dict({k:v for k,v in r2.identity().items() if k not in R3_AUTHORITY},r3_code_sha256=r1.sha(Path(__file__).read_bytes()),
                prior_r2_evaluation_sha256=R2_EVALUATION)

def fetch(source):
    r1.require(source in [CAL,*TRAIN],"RESERVED_SOURCE_ACCESS_DENIED")
    url=source["url"]
    r1.require(url.startswith("https://igs.bkg.bund.de/root_ftp/IGS/products/"),"SOURCE_ORIGIN")
    compressed=None
    reasons=[]
    for attempt in range(2):
        try:
            with urlopen(Request(url,headers={"User-Agent":"JANUS-CHRONOS-R3-research"}),timeout=35) as response:
                r1.require(response.geturl()==url,"SOURCE_REDIRECT")
                compressed=response.read(LIMIT_COMPRESSED+1)
            break
        except OSError as err:
            reasons.append(str(err)[:140])
            if attempt==0:time.sleep(2)
    r1.require(compressed is not None,"SOURCE_TRANSPORT_HOLD "+source["date"]+" | ".join(reasons))
    r1.require(0<len(compressed)<=LIMIT_COMPRESSED and compressed[:2]==b"\x1f\x8b","GZIP_SOURCE")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as f:
        raw=f.read(LIMIT_RAW+1)
    r1.require(0<len(raw)<=LIMIT_RAW,"RAW_SOURCE_BOUND")
    lines=raw.decode("ascii").splitlines()
    head=lines[0]
    r1.require(head.startswith(("#cP","#dP")) and ("IGS20" in head or "IGb20" in head)
      and head.rstrip().endswith("IGS") and float(lines[1].split()[3])==r1.STEP,"SP3_HEADER")
    r1.require(any("FINAL ORBIT COMBINATION" in line for line in lines[:100])
      and any("IGST" in line for line in lines[:100]) and lines[-1].strip()=="EOF","FINAL_PRODUCT")
    start=dt.datetime.fromisoformat(source["date"]);frames={};epoch=None;skipped=0
    for line in lines:
        if line.startswith("* "):
            y,mo,d,h,m,sec=line[1:].split()
            now=dt.datetime(int(y),int(mo),int(d),int(h),int(m))+dt.timedelta(seconds=float(sec))
            delta=(now-start).total_seconds()
            r1.require(delta>=0 and delta%r1.STEP==0,"SP3_EPOCH")
            epoch=int(delta//r1.STEP)
            r1.require(epoch not in frames,"SP3_DUPLICATE_EPOCH")
            frames[epoch]={}
        elif line.startswith("PG"):
            r1.require(epoch is not None,"POSITION_WITHOUT_EPOCH")
            sat=line[1:4]
            xyz=tuple(float(line[k:k+14])*1000 for k in (4,18,32))
            r1.require(sat not in frames[epoch],"SP3_DUPLICATE_SAT")
            if all(math.isfinite(x) for x in xyz) and 2e7<r1.norm(xyz)<3e7:
                frames[epoch][sat]=xyz
            else:skipped+=1
    r1.require(set(frames)==set(range(96)) and min(map(len,frames.values()))>=20,"SP3_COMPLETE_POPULATION")
    meta=dict(source,sha256=r1.sha(raw),compressed_sha256=r1.sha(compressed),
        compressed_bytes=len(compressed),bytes=len(raw),epochs=len(frames),frame="IGb20" if "IGb20" in head else "IGS20",
        skipped_invalid=skipped,product="IGS final combined orbit solution derived from observations, not raw sensor data")
    return frames,meta

def physical_rows(frames,date,all_sats=False):
    sats=sorted(set().union(*(set(x) for x in frames.values()))) if all_sats else SATS
    cases,missed=r2.get_cases(frames,date,sats)
    result=[];missing=[]
    for key,a,sat,v in cases:
        for b in r2.BUDGETS:
            # All selector diagnostics come exclusively from the six later points.
            checks={m:math.dist(r1.predict(v[1:1+b],1,m),v[0]) for m in METHODS}
            for lag in r2.HORIZONS:
                t=r2.target(frames,a,sat,lag)
                if t is None:
                    missing.append(f"{key}:{b}:{lag}");continue
                errors={m:math.dist(r1.predict(v[:b],lag,m),t) for m in METHODS}
                # Anchor is an epoch in archived GPS time; no physical time travel.
                result.append(dict(case_id=key,budget=b,lag=lag,anchor_epoch=a,
                    earliest_visible_epoch=a,latest_visible_epoch=a+5,target_epoch=a-lag,
                    later_only_check_m=checks,measured_error_m=errors))
    r1.require(len(cases)>=(50 if all_sats else 24),"SOURCE_CASE_SUPPORT")
    return result,dict(cases=len(cases),missing_visible=missed,missing_targets=missing)

def empirical_calibration(rows):
    data={}
    for b in r2.BUDGETS:
        for lag in r2.HORIZONS:
            selected=[r for r in rows if r["budget"]==b and r["lag"]==lag]
            r1.require(len(selected)>=50,"CALIBRATION_SUPPORT")
            data[f"{b}:{lag}"]={}
            for m in METHODS:
                errors=sorted(r["measured_error_m"][m] for r in selected)
                data[f"{b}:{lag}"][m]=dict(n=len(errors),p90_m=errors[math.ceil(.9*len(errors))-1],
                    hit_rate={str(t):sum(e<=t for e in errors)/len(errors) for t in TOLERANCES_M})
    return data

def choice(errors,tol):
    safe={m:errors[m]<=tol for m in METHODS}
    return next((m for m in METHODS if safe[m]),"abstain"),safe

def method_prompt(row,cal,tol,mapping):
    # Training objective: lowest compute-cost method meeting requested precision.
    f=cal[f"{row['budget']}:{row['lag']}"]
    items=[]
    for label,method in mapping.items():
        if method=="abstain":items.append(label+" stop")
        else:items.append(f"{label} {r2.SHORT[method]}={r2.km(f[method]['p90_m'])}/{r2.km(row['later_only_check_m'][method])}")
    return f"Past {row['lag']*15}m tol {tol/1000:g}km P90/check km: "+",".join(items)+"; cheap safe/stop:"

def confidence_prompt(row,cal,tol,method,yes):
    f=cal[f"{row['budget']}:{row['lag']}"][method]
    no="B" if yes=="A" else "A"
    return f"Past {row['lag']*15}m {r2.SHORT[method]} tol {tol/1000:g}km P90 {r2.km(f['p90_m'])} check {r2.km(row['later_only_check_m'][method])}km cal {round(f['hit_rate'][str(tol)]*100)}%. Safe? {yes} yes {no} no:"

def label_packet(row,cal):
    # Same measured state may have several requested tolerances and label permutations;
    # these are task variants, NOT new observations or synthetic physical samples.
    y={}; max_tokens=0
    for tol in TOLERANCES_M:
        m,safe=choice(row["measured_error_m"],tol)
        y[str(tol)]={"method":m,"safe":safe}
        for i in range(4):
            mapping=r2.menus(i)[0]
            prompt=method_prompt(row,cal,tol,mapping)
            max_tokens=max(max_tokens,len(prompt.encode())+2)
        for method in METHODS:
            for yes in ("A","B"):
                max_tokens=max(max_tokens,len(confidence_prompt(row,cal,tol,method,yes).encode())+2)
    return y,max_tokens

def build():
    cframes,cs=fetch(CAL)
    crows,cinfo=physical_rows(cframes,CAL["date"],all_sats=True)
    cal=empirical_calibration(crows)
    source=[dict(cs,role="CALIBRATION",coverage=cinfo)]
    rows=[];max_tokens=0;counts=Counter();per_day={};strict=Counter()
    for item in TRAIN:
        frames,meta=fetch(item)
        rr,info=physical_rows(frames,item["date"])
        source.append(dict(meta,role="LEARNING_CANDIDATE",coverage=info))
        per_day[item["date"]]=len(rr)
        for row in rr:
            labels,n=label_packet(row,cal)
            max_tokens=max(max_tokens,n)
            row["labels"]=labels
            for tol,k in labels.items():
                counts[k["method"]]+=1
                if tol=="1000":strict[k["method"]]+=1
            rows.append(row)
    r1.require(len({(r["case_id"],r["budget"],r["lag"]) for r in rows})==len(rows),"DUPLICATE_PHYSICAL_ROW")
    r1.require(len({s["sha256"] for s in source})==len(source),"DUPLICATE_SOURCE")
    reasons=[]
    if max_tokens>128:reasons.append("NATIVE_CONTEXT_BUDGET_HOLD")
    if any(counts[m]<24 for m in (*METHODS,"abstain")):reasons.append("INSUFFICIENT_METHOD_CLASS_SUPPORT")
    # Preserve strict 1km task instead of inflating accuracy with looser exercises.
    if strict["abstain"]<24 or sum(strict[m] for m in METHODS)<24:reasons.append("STRICT_TASK_SUPPORT_HOLD")
    # No raw target coordinate or native checkpoint is read/exported.
    return dict(schema=SCHEMA,**identity(),**R3_AUTHORITY,
        status="CORPUS_CANDIDATE_READY_REVIEW_HOLD" if not reasons else "CORPUS_CANDIDATE_SUPPORT_HOLD",
        blockers=reasons+["INDEPENDENT_ADMISSION_REQUIRED","PHYSICAL_TASK_NATIVE_CONSUMER_NOT_VERIFIED"],
        sources=source,reserved_public_evaluation=RESERVED,calibration=cal,
        physical_rows=len(rows),rows_by_day=per_day,derived_method_tasks=len(rows)*len(TOLERANCES_M),
        method_class_counts=dict(counts),strict_1km_class_counts=dict(strict),max_prompt_tokens_with_bos_and_one_answer=max_tokens,
        tolerances_m=list(TOLERANCES_M),method_objective="simplest method within measured requested error; strict benchmark remains 1 km",
        model_interface="label mappings rotated across same observation groups; never count variants as independent measurements; confidence labels by actual error",
        provenance="Public official IGS combined final orbit products; new days selected before fetching; reserved dates not fetched. Grouped by whole source day. Public, not blind MAAT, pretraining exposure unknown.",
        rows=rows,earlier_target_coordinates_exported=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","verify"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--input",type=Path)
    a=p.parse_args()
    if a.stage=="prepare":
        try:
            d=build()
        except (OSError,ValueError,RuntimeError,KeyError,IndexError,EOFError) as e:
            d=dict(schema=SCHEMA+".acquisition_hold",**identity(),**R3_AUTHORITY,
                status="SOURCE_ACQUISITION_HOLD",reason=str(e)[:800],planned_sources=[CAL,*TRAIN],reserved_public_evaluation=RESERVED)
        r1.write(a.out/"corpus-candidate.json",d)
        print("R3_CORPUS_SUMMARY",json.dumps({k:v for k,v in d.items() if k not in ("rows","calibration","sources")},sort_keys=True))
    else:
        prior=r1.read(a.input)
        r1.require(all(prior.get(k)==v for k,v in R3_AUTHORITY.items()),"AUTHORITY_MISMATCH")
        r1.require(all(prior.get(k)==v for k,v in identity().items()),"EXECUTION_IDENTITY_MISMATCH")
        if prior["schema"]==SCHEMA+".acquisition_hold":
            report=dict(schema=SCHEMA+".verification",**identity(),**R3_AUTHORITY,status="HOLD_NO_ACQUIRED_CORPUS",
                source_candidate_sha256=prior["sha256"],reason=prior["reason"],independent_admission=False)
        else:
            r1.require(prior["schema"]==SCHEMA,"CANDIDATE_SCHEMA")
            try:
                fresh=build()
                r1.require(r1.seal(fresh)==prior,"REACQUISITION_OR_CORPUS_DRIFT")
                report=dict(schema=SCHEMA+".verification",**identity(),**R3_AUTHORITY,
                    status="EXACT_SOURCE_AND_LABEL_REPLAY_PASS_INDEPENDENT_ADMISSION_HOLD",
                    source_candidate_sha256=prior["sha256"],sources=[{k:s[k] for k in ("date","role","sha256","compressed_sha256")} for s in fresh["sources"]],
                    physical_rows=fresh["physical_rows"],derived_method_tasks=fresh["derived_method_tasks"],
                    method_class_counts=fresh["method_class_counts"],strict_1km_class_counts=fresh["strict_1km_class_counts"],
                    max_prompt_tokens_with_bos_and_one_answer=fresh["max_prompt_tokens_with_bos_and_one_answer"],blockers=fresh["blockers"],
                    independent_admission=False,independent_evaluator=False,technical_replay=True)
            except (OSError,ValueError,RuntimeError,KeyError,IndexError,EOFError) as e:
                report=dict(schema=SCHEMA+".verification",**identity(),**R3_AUTHORITY,status="REPLAY_HOLD",
                    source_candidate_sha256=prior["sha256"],reason=str(e)[:800],independent_admission=False)
        r1.write(a.out/"corpus-verification.json",report)
        print("R3_VERIFICATION_SUMMARY",json.dumps(report,sort_keys=True))

if __name__=="__main__":main()
