"""R5 source audit: independent implementation over real IGS products, never train.
Read only the four committed acquisition sources. Do not fetch reserved dates,
sealed exam material, checkpoints or training history. Report numerical agreement
and observed group isolation separately from scientific admission and MAAT.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen
from janus_model.extensions.temporal_address import seal, verified

CANDIDATE_RAW="1273b72e052718e5ba6fcb724225f5d511328841652b91fcbb0feaeef7f39f7c"
CANDIDATE_SEAL="2fe286908ebad8915106e52dbdf73e165578606c1a5e945eaf0633a7a7aedf15"
REPLAY_RAW="a1c50dc9afdca4ce2934a165877b0663b85b40319c8b80e29383872498e4b9ac"
REPLAY_SEAL="3089f2008fc823213979ead2f67ce5e5616285683b1a85a96fa7050d5bcf0915"
DATES=(("2024-01-07",2296,"007"),("2024-02-04",2300,"035"),
       ("2024-03-03",2304,"063"),("2024-04-07",2309,"098"))
RESERVED={"2024-05-05","2024-06-02"}
METHODS=("persistence","linear","two_body")
BUDGETS=(2,5)
LAGS=(1,2,4,8)
ANCHORS=(20,44,68)
TOLS=(1000,10000,1000000,5000000)
# Predeclared cross-implementation numerical agreement bounds in metres.
LIMITS={"persistence":1e-5,"linear":1e-5,"two_body":0.5}
MU=3.986004418e14
OMEGA=7.292115e-5
DT=900

def need(ok,reason):
    if not ok: raise ValueError(reason)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def read_exact(path,digest,canonical):
    raw=path.read_bytes()
    need(sha(raw)==digest,"ORIGINAL_BYTE_IDENTITY")
    obj=json.loads(raw)
    need(verified(obj) and obj["sha256"]==canonical,"ORIGINAL_CANONICAL_IDENTITY")
    return obj

def fetch(date,week,doy,meta):
    # Fixed allowlist, not arbitrary producer-controlled URL. Only official
    # archival products already used by R3, not fresh examination dates.
    url=f"https://igs.bkg.bund.de/root_ftp/IGS/products/{week}/IGS0OPSFIN_2024{doy}0000_01D_15M_ORB.SP3.gz"
    need(date not in RESERVED and meta["url"]==url and meta["date"]==date,"SOURCE_ALLOWLIST")
    with urlopen(Request(url,headers={"User-Agent":"JANUS-CHRONOS-R5-source-audit"}),timeout=45) as resp:
        need(resp.geturl()==url,"SOURCE_REDIRECT")
        zipped=resp.read(2_000_001)
    need(0<len(zipped)<=2_000_000 and sha(zipped)==meta["compressed_sha256"],"COMPRESSED_SOURCE_DRIFT")
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(zipped)) as f:raw=f.read(8_000_001)
    need(0<len(raw)<=8_000_000 and sha(raw)==meta["sha256"],"RAW_SOURCE_DRIFT")
    lines=raw.decode("ascii").splitlines()
    need(lines[0].startswith(("#cP","#dP")) and lines[-1].strip()=="EOF"
         and ("IGS20" in lines[0] or "IGb20" in lines[0])
         and float(lines[1].split()[3])==DT
         and any("FINAL ORBIT COMBINATION" in x for x in lines[:100]),"SP3_PRODUCT")
    frames={}; epoch=None
    for line in lines:
        if line.startswith("*"):
            tokens=line[1:].split()
            need(len(tokens)==6 and "-".join((tokens[0],tokens[1].zfill(2),tokens[2].zfill(2)))==date,"SP3_DATE")
            sec=int(tokens[3])*3600+int(tokens[4])*60+float(tokens[5])
            need(sec%DT==0 and 0<=sec<86400,"SP3_TIME")
            epoch=int(sec//DT)
            need(epoch not in frames,"DUPLICATE_EPOCH")
            frames[epoch]={}
        elif line.startswith("PG"):
            need(epoch is not None,"POSITION_WITHOUT_TIME")
            sat=line[1:4]
            p=tuple(float(x)*1000 for x in (line[4:18],line[18:32],line[32:46]))
            if all(math.isfinite(x) for x in p) and 2e7<math.hypot(*p)<3e7:
                need(sat not in frames[epoch],"DUPLICATE_POSITION")
                frames[epoch][sat]=p
    need(set(frames)==set(range(96)),"SP3_EPOCHS")
    return frames

def rot(v,theta):
    x,y,z=v
    return (math.cos(theta)*x-math.sin(theta)*y,math.sin(theta)*x+math.cos(theta)*y,z)

def shift(x,y,h):
    return tuple(a+h*b for a,b in zip(x,y))

def slope(x):
    r=math.hypot(*x[:3])
    need(1e7<r<5e7,"ORBIT_RADIUS")
    return (*x[3:],*(v*(-MU/r**3) for v in x[:3]))

def measured(visible,target,lag):
    # Same declared physical question, independent implementation; 15 s
    # refinement vs original 30 s. All states start from actual SP3 samples.
    points=[rot(p,i*DT*OMEGA) for i,p in enumerate(visible)]
    # Forward derivative via Lagrange interpolation at zero; evaluate
    # explicitly over all other sample indices, not producer coefficients.
    n=len(points); coeff=[]
    for j in range(n):
        c=0.
        for k in range(n):
            if k==j:continue
            numerator=math.prod(-m for m in range(n) if m not in (j,k))
            denominator=math.prod(j-m for m in range(n) if m!=j)
            c+=numerator/denominator
        coeff.append(c/DT)
    v=tuple(math.fsum(c*p[i] for c,p in zip(coeff,points)) for i in range(3))
    tau=-lag*DT
    linear=rot(shift(points[0],v,tau),-OMEGA*tau)
    y=(*points[0],*v); h=-15.0
    for _ in range(int(abs(tau)//15)):
        a=slope(y); b=slope(shift(y,a,h/2)); c=slope(shift(y,b,h/2)); d=slope(shift(y,c,h))
        y=tuple(y[i]+h*(a[i]+2*b[i]+2*c[i]+d[i])/6 for i in range(6))
    body=rot(y[:3],-OMEGA*tau)
    return dict(zip(METHODS,(math.dist(visible[0],target),math.dist(linear,target),math.dist(body,target))))

def rows(frames,date,calibration):
    sats=sorted(set().union(*(set(f) for f in frames.values()))) if calibration else ["G%02d"%i for i in range(1,13)]
    for anchor in ANCHORS:
        for sat in sats:
            if any(sat not in frames[anchor+i] for i in range(6)):continue
            p=[frames[anchor+i][sat] for i in range(6)]
            for b in BUDGETS:
                check=measured(p[1:1+b],p[0],1)
                for h in LAGS:
                    if sat not in frames[anchor-h]:continue
                    yield (f"{date}:{anchor}:{sat}",b,h),check,measured(p[:b],frames[anchor-h][sat],h)

def audit(candidate,replay):
    need(candidate["training_admitted"] is False and replay["independent_admission"] is False
         and replay["source_candidate_sha256"]==candidate["sha256"] and replay["technical_replay"] is True
         and candidate["reserved_evaluation_fetched"] is False and candidate["sealed_exam_access"] is False
         and {s["date"] for s in candidate["reserved_public_evaluation"]}==RESERVED,"AUTHORITY_OR_RESERVED")
    sources=candidate["sources"]
    need([x["date"] for x in sources]==[x[0] for x in DATES]
         and [x["role"] for x in sources]==["CALIBRATION"]+["LEARNING_CANDIDATE"]*3
         and len({x["sha256"] for x in sources})==4,"SOURCE_PARTITIONS")
    lookup={(x["case_id"],x["budget"],x["lag"]):x for x in candidate["rows"]}
    need(len(lookup)==len(candidate["rows"])==864,"CANDIDATE_ROWS")
    max_delta={m:0. for m in METHODS}
    failures=Counter(); groups=set(); counts=Counter(); days=Counter(); seen=set()
    cal=defaultdict(list)
    for index,(date,week,doy) in enumerate(DATES):
        frames=fetch(date,week,doy,sources[index])
        for key,check,errors in rows(frames,date,index==0):
            if index==0:
                for m,e in errors.items():cal[(key[1],key[2],m)].append(e)
                continue
            need(key in lookup and key not in seen,"ROW_COVERAGE")
            seen.add(key); groups.add(key[0]); days[date]+=1
            original=lookup[key]
            for values,field in ((check,"later_only_check_m"),(errors,"measured_error_m")):
                for m,e in values.items():
                    delta=abs(e-original[field][m])
                    max_delta[m]=max(max_delta[m],delta)
                    if delta>LIMITS[m]:failures["NUMERICAL_BOUND_"+m]+=1
            for tol in TOLS:
                safe={m:errors[m]<=tol for m in METHODS}
                label=next((m for m in METHODS if safe[m]),"abstain")
                old=original["labels"][str(tol)]
                if old["method"]!=label or old["safe"]!=safe:failures["TOLERANCE_LABEL_DISAGREEMENT"]+=1
                counts[label]+=1
    need(seen==set(lookup),"ROW_COVERAGE_INCOMPLETE")
    cal_checked=0
    for (b,h,m),errs in cal.items():
        original=candidate["calibration"][f"{b}:{h}"][m]
        errs.sort()
        need(len(errs)==original["n"],"CALIBRATION_COUNT")
        d=abs(errs[math.ceil(.9*len(errs))-1]-original["p90_m"])
        max_delta[m]=max(max_delta[m],d)
        if d>LIMITS[m]:failures["CALIBRATION_P90_"+m]+=1
        for tol in TOLS:
            if abs(sum(e<=tol for e in errs)/len(errs)-original["hit_rate"][str(tol)])>1e-12:
                failures["CALIBRATION_HIT_RATE"]+=1
        cal_checked+=1
    need(cal_checked==len(BUDGETS)*len(LAGS)*len(METHODS),"CALIBRATION_CELLS")
    return dict(status="INDEPENDENT_IMPLEMENTATION_SOURCE_REPLAY_PASS_ADMISSION_HOLD" if not failures else "INDEPENDENT_IMPLEMENTATION_NUMERICAL_DISAGREEMENT_HOLD",
        source_count=len(sources),source_sha256=[x["sha256"] for x in sources],
        physical_rows=len(seen),distinct_case_clusters=len(groups),rows_by_source_day=dict(days),
        tolerance_labels_checked=len(seen)*len(TOLS),label_class_counts=dict(counts),
        calibration_cells_checked=cal_checked,max_difference_m=max_delta,predeclared_limits_m=LIMITS,
        disagreement_counts=dict(failures),training_days=3,calibration_days=1,reserved_days_fetched=0,
        actual_source_reacquired=True,technical_independent_implementation_pass=not failures)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","ACTIONS_ONLY")
    c=read_exact(a.candidate,CANDIDATE_RAW,CANDIDATE_SEAL)
    v=read_exact(a.replay,REPLAY_RAW,REPLAY_SEAL)
    result=audit(c,v)
    obj=seal(dict(schema="janus.chronos.r5.independent_source_numeric_audit.v1",
        source_candidate_sha256=CANDIDATE_SEAL,source_replay_sha256=REPLAY_SEAL,
        check_code_sha256=sha(Path(__file__).read_bytes()),checkout_sha=os.getenv("JANUS_EXPERIMENT_SHA"),
        source_run="52188772079",run_id=os.getenv("GITHUB_RUN_ID"),**result,
        scope="Independent code implementation, same official IGS product and fixed source identities; not a second measurement provider or independent scientific examiner.",
        source_admitted=False,independent_exam=False,independent_scientific_admission=False,
        source_lifetime_exclusion_proven=False,training_authorized=False,gradient_updates=0,promotion_authority=False,
        survive="NOT_RUN",maat="HOLD",synthetic_measurements=0,raw_targets_exported=False,
        blockers=["INDEPENDENT_SCIENTIFIC_SOURCE_ADMISSION","TRAIN_VALIDATION_SPENT_EXCLUSION",
                  "FROZEN_INDEPENDENT_EXAM","REVIEWED_HEREDITARY_NATIVE_OBJECTIVE"]))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:json.dump(obj,f,sort_keys=True,indent=2);f.write("\n")
    print("R5_SOURCE_AUDIT",obj["status"],obj["physical_rows"],obj["tolerance_labels_checked"],obj["disagreement_counts"],flush=True)

if __name__=="__main__":main()
