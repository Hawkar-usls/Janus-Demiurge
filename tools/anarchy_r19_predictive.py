"""R1.9 scoped predictive homeostasis. Append-only artifact checkpoints.
Target: next observed eligible completed CI run after forecast publication.
Not a semantic crisis forecast; no action authority. No silent loss of history.
"""
import argparse, datetime as dt, json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from anarchy_r11_journal import digest
from anarchy_r17_distributed import verify_report
from anarchy_coverage import SEED, seed_ids

NEG={"failure","timed_out","startup_failure","action_required"}
def stamp(x):
    t=dt.datetime.fromisoformat(x.replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("timezone required")
    return t
def observed(report):
    verify_report(report)
    return stamp(report["observed_at"])
def label(ci):
    if ci["status"]!="completed":return None
    return 1 if ci["conclusion"] in NEG else 0 if ci["conclusion"]=="success" else None
def history(reports):
    """One completed run id per repo; ambiguous outcomes excluded, retained in archive."""
    h=defaultdict(lambda:defaultdict(set))
    for r in reports:
        for row in r["rows"]:
            organ="repo:"+row["repository"].lower()
            for ci in row["ci"]:
                y=label(ci)
                if y is not None:h[organ][ci["run_id"]].add(y)
    return h
def forecasts(reports):
    h=history(reports)
    pooled=[next(iter(v)) for org in h.values() for v in org.values() if len(v)==1]
    base=Fraction(sum(pooled)+1,len(pooled)+2)
    fs=[]
    for row in sorted(reports[-1]["rows"],key=lambda r:r["repository"].lower()):
        organ="repo:"+row["repository"].lower()
        vals=[next(iter(v)) for v in h[organ].values() if len(v)==1]
        p=Fraction(sum(vals)+1,len(vals)+2)
        fs.append(dict(organ=organ,p=str(p),baseline=str(base),n=len(vals),
                       known_completed=sorted(h[organ]),source=reports[-1]["digest"],
                       target="FIRST_VISIBLE_ELIGIBLE_CI_COMPLETION_AFTER_PUBLICATION"))
    return fs
def score(fs,report,published_at):
    cutoff=stamp(published_at);now=observed(report)
    if now<=cutoff:raise ValueError("observation precedes publication")
    rows={"repo:"+r["repository"].lower():r for r in report["rows"]}
    out=[]
    for f in fs:
        candidates=[]
        for ci in rows.get(f["organ"],{}).get("ci",[]):
            y=label(ci)
            if y is None or ci["run_id"] in f["known_completed"]:continue
            try:t=stamp(ci["updated_at"])
            except (ValueError,TypeError,AttributeError,KeyError):continue
            if cutoff<t<=now:candidates.append((t,ci["run_id"],y))
        # Resolve only when the chosen run has no conflicting labels.
        candidate=min(candidates) if candidates else None
        if candidate and len({x[2] for x in candidates if x[1]==candidate[1]})>1:candidate=None
        y=candidate[2] if candidate else None
        p=Fraction(f["p"]);b=Fraction(f["baseline"])
        out.append(dict(organ=f["organ"],outcome=y,run_id=candidate[1] if candidate else None,
            brier=str((p-y)**2) if y is not None else None,
            baseline_brier=str((b-y)**2) if y is not None else None,
            status="SCORED" if y is not None else "UNKNOWN",
            forecast_root=f["source"],outcome_root=report["digest"],publication=published_at))
    return out
def validate_checkpoint(c):
    body=dict(c);root=body.pop("digest",None)
    if body.get("schema")!="janus.anarchy.predictive.checkpoint.v1.9" or root!=digest(body):
        raise ValueError("checkpoint integrity")
    if body["native_admission"] is not False or body["gs_delta"]!=0:raise ValueError("authority")
    reports=body["reports"]
    times=[observed(r) for r in reports]
    if not times or times!=sorted(set(times)):raise ValueError("history order")
    if body["pending"]!=forecasts(reports):raise ValueError("forecast integrity")
    if body["collector_run"]!=reports[-1]["collector_run"]:raise ValueError("run binding")
    return root
def advance(current,*,prior=None,published_at=None,bootstrap=()):
    now=observed(current)
    if prior is not None:
        root=validate_checkpoint(prior)
        if not published_at or not observed(prior["reports"][-1])<=stamp(published_at)<now:
            raise ValueError("publication chronology")
        reports=list(prior["reports"]);evaluations=list(prior["evaluations"])
        evaluations.append(dict(prior=root,results=score(prior["pending"],current,published_at)))
    else:
        root="GENESIS";reports=list(bootstrap);evaluations=[]
        if not reports:raise ValueError("explicit bootstrap required")
    if reports and observed(reports[-1])>=now:raise ValueError("nonmonotonic report")
    if len(reports)>=512:raise ValueError("checkpoint capacity reached; migrate without dropping history")
    reports.append(current)
    if [observed(r) for r in reports]!=sorted(set(observed(r) for r in reports)):
        raise ValueError("history order")
    h=history(reports);fs=forecasts(reports)
    ids=seed_ids(json.loads(SEED.read_text()))|{"repo:"+row["repository"].lower() for r in reports for row in r["rows"]}
    profiles=[]
    for organ in sorted(ids):
        vals=h.get(organ,{})
        negatives=sum(v=={1} for v in vals.values())
        positives=sum(v=={0} for v in vals.values())
        conflicts=sum(len(v)>1 for v in vals.values())
        profiles.append(dict(id=organ,health="UNKNOWN",success=positives,negative=negatives,conflicts=conflicts,
            interval_seconds=300 if negatives or conflicts else 900,
            advice="INDEPENDENT_REVIEW" if organ=="module:ANARCHY" else "REVIEW_CI_HISTORY" if negatives or conflicts else "OBSERVE",
            authority=False))
    body=dict(schema="janus.anarchy.predictive.checkpoint.v1.9",parent=root,
        collector_run=current["collector_run"],reports=reports,pending=fs,evaluations=evaluations,
        profiles=profiles,native_admission=False,gs_delta=0,paid_model_calls=0,
        external_effects=0,budget_authority="NONE",target_scope="CI_METADATA_ONLY")
    return dict(body,digest=digest(body))
def summary(c):
    rows=[r for batch in c["evaluations"] for r in batch["results"]]
    scored=[r for r in rows if r["brier"] is not None]
    mean=lambda k:str(sum((Fraction(r[k]) for r in scored),Fraction())/len(scored)) if scored else None
    return dict(history_reports=len(c["reports"]),profiles=len(c["profiles"]),pending=len(c["pending"]),
        scored=len(scored),unknown=len(rows)-len(scored),brier=mean("brier"),baseline_brier=mean("baseline_brier"),
        native_health="UNKNOWN",gs_delta=0)
def self_test():
    def report(n,ts,ci):
        r=dict(schema="janus.anarchy.public-witness.v1.6",observed_at=ts,collector_run=str(n),
            rows=[dict(repository="Hawkar-usls/TEST",organ_health="UNKNOWN",ci=ci)],declared_count=1,
            organ_health_confirmed=0,native_admission=False)
        return dict(r,digest=digest(r))
    def ci(n,y,t):
        return dict(run_id=n,status="completed",conclusion=y,updated_at=t)
    a=report(1,"2026-01-01T00:01:00Z",[ci(1,"failure","2026-01-01T00:00:00Z")])
    b=report(2,"2026-01-01T00:02:00Z",a["rows"][0]["ci"])
    c=advance(b,bootstrap=[a]);assert summary(c)["scored"]==0
    d=report(3,"2026-01-01T00:04:00Z",[ci(2,"success","2026-01-01T00:03:30Z")])
    e=advance(d,prior=c,published_at="2026-01-01T00:03:00Z")
    assert summary(e)["scored"]==1 and summary(e)["brier"]=="4/9"
    assert e["parent"]==c["digest"] and len(e["reports"])==3
    f=report(4,"2026-01-01T00:06:00Z",d["rows"][0]["ci"])
    g=advance(f,prior=e,published_at="2026-01-01T00:05:00Z")
    assert summary(g)["unknown"]==1 and summary(g)["scored"]==1
    assert validate_checkpoint(g)==g["digest"]
    assert all(p["health"]=="UNKNOWN" and not p["authority"] for p in g["profiles"])
    print("ANARCHY R1.9 predictive continuity exam PASS (synthetic)")
def main():
    p=argparse.ArgumentParser();p.add_argument("--current");p.add_argument("--prior")
    p.add_argument("--published-at");p.add_argument("--bootstrap",nargs="*");p.add_argument("--out")
    a=p.parse_args()
    if not a.current:self_test();return
    read=lambda path:json.loads(Path(path).read_text())
    c=advance(read(a.current),prior=read(a.prior) if a.prior else None,published_at=a.published_at,
              bootstrap=[read(x) for x in (a.bootstrap or [])])
    validate_checkpoint(c)
    Path(a.out).write_text(json.dumps(c,indent=2)+"\n")
    print(json.dumps(summary(c),sort_keys=True))
if __name__=="__main__":main()
