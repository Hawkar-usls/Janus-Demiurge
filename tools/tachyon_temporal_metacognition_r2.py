"""Frozen R1 research heads, new native runs only. No training or promotion."""
import io, json, math, os, statistics as st, sys, urllib.parse, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tachyon_clock_blind_r1 as r

ROOT=Path("runtime/temporal-metacognition-r2")
r.ROOT=ROOT
CUTOFF="2026-12-12T07:45:00Z"
N=8
PRIOR=48947935813
EXAM=(16604858275,"ceb162a7038f48ce5e41ab09bd9593d693882acbc053e06d12d100c579e552b1")
TRAIN=(16605906300,"1d0954d717094bad47dbf1eedfb02b002ab3246274b8d9bd58a1b8e2c67276d7")
BASE="/repos/"+r.REPO
HEADS=("pro","retro")
def archive(pair):
    ident,digest=pair
    raw=r.api(BASE+"/actions/artifacts/"+str(ident)+"/zip",60_000_000)
    r.require(r.sha(raw)==digest,"PINNED_ARCHIVE_DIGEST")
    return zipfile.ZipFile(io.BytesIO(raw))
def cohort_runs(census, upper_utc=None):
    """Yield the oldest complete UTC windows first, independent of API ordering.

    GitHub's created range is inclusive at both ends and has second precision.
    Split dense ranges before using any of their rows. Never use a truncated
    page or skip a failed window to fill the cohort from newer runs.
    """
    def stamp(t):
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    start = datetime.strptime(CUTOFF, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    stop = (datetime.strptime(upper_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if upper_utc else datetime.now(timezone.utc).replace(microsecond=0))
    second = timedelta(seconds=1)
    census.update(upper_utc=stamp(stop), windows=[], requests=0)
    seen = set()

    def read(lo, hi):
        window = stamp(lo) + ".." + stamp(hi)
        query = urllib.parse.urlencode(dict(branch="main", status="completed",
                                            created=window, per_page=100))
        census["requests"] += 1
        page = r.obj(BASE + "/actions/workflows/janus-native-model.yml/runs?" + query)
        total = page["total_count"]
        r.require(type(total) is int and total >= 0, "COHORT_COUNT")
        if total > 100:
            r.require(lo < hi, "COHORT_SECOND_OVERFLOW")
            mid = lo + ((hi - lo) // second // 2) * second
            yield from read(lo, mid)
            yield from read(mid + second, hi)
            return

        rows = page["workflow_runs"]
        r.require(len(rows) == total, "COHORT_INCOMPLETE")
        rows = sorted(rows, key=lambda x: (x["created_at"], x["id"]))
        ids = []
        for row in rows:
            r.require(stamp(lo) <= row["created_at"] <= stamp(hi)
                      and row["head_branch"] == "main" and row["status"] == "completed"
                      and row["path"] == ".github/workflows/janus-native-model.yml",
                      "COHORT_SCOPE")
            rid = row["id"]
            r.require(type(rid) is int and rid > 0 and rid not in seen, "COHORT_DUPLICATE")
            seen.add(rid)
            ids.append([rid, row["run_attempt"], row["created_at"], row["conclusion"]])
        census["windows"].append(dict(created=window, count=total,
                                      ordered_runs_sha256=r.sha(r.canon(ids))))
        yield from rows

    # Fetch only as far as the fixed cohort needs. Later runs cannot displace it.
    lo = start + second
    while lo <= stop:
        hi = min(stop, lo + timedelta(hours=6) - second)
        yield from read(lo, hi)
        lo = hi + second

def prepare():
    with archive(EXAM) as z:
        old=r.zip_json(z,"provenance.json",100_000)
        weights=r.zip_json(z,"weights.json",100_000)
        result=r.zip_json(z,"result.json",100_000)
        r.require(old["source_runs"]==16 and weights["training_rows"]==154 and result["holdout_blocks"]==70,"R1_SCOPE")
        r.require(weights["status"]=="RESEARCH_ONLY" and set(weights["models"])==set(HEADS),"R1_WEIGHTS")
    with archive(TRAIN) as z:
        train=r.zip_json(z,"train.json",500_000)
    r.require(train["status"]=="READY" and len(train["rows"])==154 and train["groups"]==11,"R1_TRAIN")
    previous={a["run_id"] for a in old["admitted"]}
    excluded={a["corpus"] for a in old["admitted"]}
    old_traces={a["trace_sha256"] for a in old["admitted"]}
    census={}
    runs=cohort_runs(census)
    selected=[]; rejected=[]; f=[]; labels=[]
    for run in runs:
        rid=run["id"]
        if run["created_at"]<=CUTOFF or rid in previous or run["head_branch"]!="main" or run["run_attempt"]!=1 or run["conclusion"]!="success": continue
        try:
            listing=r.obj(BASE+"/actions/runs/"+str(rid)+"/artifacts?per_page=100")
            r.require(listing["total_count"]<=100,"ARTIFACT_PAGE")
            a=[a for a in listing["artifacts"] if a["name"]=="janus-native-model-"+str(rid) and not a["expired"] and 0<a["size_in_bytes"]<=60_000_000]
            r.require(len(a)==1,"ORIGINAL_ARCHIVE_UNAVAILABLE")
            a=a[0]; digest=a.get("digest")
            r.require(isinstance(digest,str) and digest.startswith("sha256:"),"ARTIFACT_DIGEST_REQUIRED")
            with archive((a["id"],digest[7:])) as z:
                rows,receipt=r.trace_rows(z,rid)
                guard=r.zip_json(z,"training-persist-guard.json",65536)
                r.require(guard.get("training_lineage_persisted") is True and guard.get("status")=="TRAINING_LINEAGE_PERSISTED","NATIVE_LINEAGE_NOT_PERSISTED")
            r.require(receipt["corpus"] not in excluded and receipt["trace_sha256"] not in old_traces,"REPLAY_OR_CORPUS_DUPLICATE")
            r.require(len(rows)>=4,"BLOCK_COUNT")
            excluded.add(receipt["corpus"]);old_traces.add(receipt["trace_sha256"])
            group=len(selected)
            selected.append(dict(receipt,group=group,run_id=rid,artifact=a["id"],artifact_sha256=digest[7:],created_at=run["created_at"],persisted_head=guard.get("persisted_head")))
            for i,row in enumerate(rows):
                key=str(group)+":"+str(i)
                f.append({"key":key,"pro":row["pro"],"retro":row["retro"]})
                labels.append({"key":key,"label":row["label"],"loss_change":row["loss_change"]})
            if len(selected)>=N: break
        except (ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:
            rejected.append({"run_id":rid,"reason":str(e)[:160]})
    # Re-read the same prefix after artifact downloads. A run may have
    # completed or been re-run while the original pages were being read.
    if census["windows"]:
        check={}
        for row in cohort_runs(check, census["upper_utc"]):
            if len(selected)==N and row["id"]==selected[-1]["run_id"]:
                break
        r.require(check["windows"]==census["windows"],"COHORT_CHANGED_DURING_COLLECTION")
        census["requests"]+=check["requests"]
    census["selected_run_ids"]=[a["run_id"] for a in selected]
    census["selected_sha256"]=r.sha(r.canon(census["selected_run_ids"]))
    print("R2_COHORT",json.dumps(census,sort_keys=True),flush=True)
    r.save("frozen.json",{"weights":weights,"train":train,"prior_run":PRIOR,"exam_sha256":EXAM[1],"train_sha256":TRAIN[1]})
    r.save("features.json",{"rows":f})
    r.save("witness.json",{"cutoff":CUTOFF,"cohort":census,"selected":selected,"rejected":rejected,"labels":labels,"target_groups":N,"prior_run":PRIOR})
    print("R2_WITNESS",json.dumps({"fresh_groups":len(selected),"blocks":len(labels),"rejected":rejected,"target":N}),flush=True)
def infer():
    r.require(not (ROOT/"witness.json").exists(),"CLOCK_LABEL_LEAK")
    frozen=r.read("frozen.json");features=r.read("features.json");models=frozen["weights"]["models"];train=frozen["train"]["rows"]
    r.require(frozen["exam_sha256"]==EXAM[1] and frozen["train_sha256"]==TRAIN[1],"FROZEN_IDENTITY")
    base=st.median(x["label"] for x in train)
    def knn(k,x):
        m=models[k];dist=lambda row:sum(((a-b)/s)**2 for a,b,s in zip(row[k],x,m["sd"]))
        return st.median(a["label"] for a in sorted(train,key=dist)[:max(3,int(math.sqrt(len(train))))])
    out=[]
    for row in features["rows"]:
        r.require(set(row)=={"key","pro","retro"} and all(len(row[k])==5 and all(math.isfinite(x) for x in row[k]) for k in HEADS),"FEATURE_SCHEMA")
        out.append({"key":row["key"],"count_baseline":base,**{k:r.predict(models[k],row[k]) for k in HEADS},**{k+"_knn":knn(k,row[k]) for k in HEADS}})
    r.save("predictions.json",{"rows":out,"features_sha256":r.sha(r.canon(features)),"frozen_sha256":r.sha(r.canon(frozen)),"training_performed":False})
def examine():
    p=r.read("predictions.json");w=r.read("witness.json")
    by={x["key"]:x for x in w["labels"]}
    r.require(len(by)==len(w["labels"])==len(p["rows"]) and set(by)=={x["key"] for x in p["rows"]},"PAIRING")
    keys=("count_baseline","pro","retro","pro_knn","retro_knn")
    groups={str(a["group"]):[] for a in w["selected"]}
    for row in p["rows"]:
        y=by[row["key"]]["label"]
        groups[row["key"].split(":")[0]].append((row,y,by[row["key"]]["loss_change"]))
    answers=[]; losses={}
    for a in w["selected"]:
        g=str(a["group"]); rows=groups[g];r.require(len(rows)==a["blocks"],"GROUP_SIZE")
        losses[g]={k:st.mean(abs(math.log(x[k]/y)) for x,y,_ in rows) for k in keys}
        t=sum(y for _,y,_ in rows)
        answers.append({"run_id":a["run_id"],"measured_operation_seconds":t,"internal_reconstructed_seconds":sum(x["retro"] for x,_,_ in rows),"internal_prefix_predicted_seconds":sum(x["pro"] for x,_,_ in rows),"loss_change_observations":[v for _,_,v in rows],"candidate_anchor_delta":a["anchor_delta"],"candidate_adaptive_delta":a["adaptive_delta"],"candidate_status":a["status"],"benefit":"NO_ADMITTED_CANDIDATE_GAIN" if a["status"]=="REJECTED" else "REQUIRES_INDEPENDENT_CAPABILITY_AND_LINEAGE_EXAM","confirmed_gain":None,"seconds_per_gain":None,"parent":a["parent"],"trace_sha256":a["trace_sha256"],"scope":"post-prefix blocks only, not whole wall interval"})
    metrics={k:st.mean(x[k] for x in losses.values()) for k in keys} if losses else {}
    comparisons={}
    for k in HEADS:
        comparisons[k]={}
        for b in ("count_baseline",k+"_knn"):
            d=[x[b]-x[k] for x in losses.values()]
            wins=sum(x>0 for x in d);nonzero=sum(x!=0 for x in d)
            pval=sum(math.comb(nonzero,i) for i in range(wins,nonzero+1))/2**nonzero if nonzero else 1.
            rel=(metrics[b]-metrics[k])/metrics[b] if metrics and metrics[b]>0 else None
            comparisons[k][b]={"wins":wins,"groups":len(d),"relative_error_reduction":rel,"one_sided_sign_p":pval,"pass":len(d)==N and rel is not None and rel>=.05 and pval<=.0125}
    passed=len(groups)==N and all(c["pass"] for head in comparisons.values() for c in head.values())
    status="HOLD_FRESH_COHORT_INCOMPLETE" if len(groups)<N else ("FRESH_FIXED_MODEL_ADVANTAGE" if passed else "FRESH_FIXED_MODEL_GATE_NOT_MET")
    result={"schema":"janus.tachyon.temporal_metacognition.r2","status":status,"cutoff":CUTOFF,"prior_run":PRIOR,"fresh_groups":len(groups),"cohort":w["cohort"],"fresh_blocks":len(by),"target_groups":N,"metrics_mean_group_absolute_log_error":metrics,"comparisons":comparisons,"answers":answers,"source_receipts":w["selected"],"rejected":w["rejected"],"predictions_sha256":r.sha(r.canon(p)),"witness_sha256":r.sha(r.canon(w)),"synthetic_rows":0,"external_ai_calls":0,"production_authority":False,"gs_delta":0,"claim_ceiling":"fixed models on future native runs; retrospective prefix replay after completion, not online anticipation; sign test descriptive under possible common-run dependence; no admitted growth or consciousness claim"}
    r.save("result.json",result)
    print("R2_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("answers","source_receipts")},sort_keys=True),flush=True)
if __name__=="__main__":
    {"prepare":prepare,"infer":infer,"examine":examine}[sys.argv[1]]()
