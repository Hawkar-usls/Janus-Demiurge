"""ANARCHY R1.8: organ-local experience + scoped cross-run continuity.
The semantic consensus path accepts only explicit synthetic fixtures in this
reference. GitHub CI observations never vote on semantic health.
No authority to execute repairs or spend resources.
"""
import argparse, json, sqlite3, tempfile, hmac
from pathlib import Path
from collections import defaultdict
from anarchy_r11_journal import canonical,digest
from anarchy_r17_distributed import verify_report
from anarchy_coverage import SEED,seed_ids

class OrganLedger:
    def __init__(self,path):
        self.db=sqlite3.connect(path,isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS experience (id TEXT PRIMARY KEY, organ TEXT NOT NULL, body TEXT NOT NULL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS organ_index ON experience(organ)")
        for op in ("UPDATE","DELETE"):
            self.db.execute(f"CREATE TRIGGER IF NOT EXISTS experience_{op} BEFORE {op} ON experience BEGIN SELECT RAISE(ABORT,'append only'); END")
    def import_ci(self,report):
        root=verify_report(report)
        self.db.execute("BEGIN IMMEDIATE")
        added=0
        try:
            for row in report["rows"]:
                organ="repo:"+row["repository"].lower()
                for ci in row["ci"]:
                    # Same run/status snapshot is one experience, even if reread.
                    body=dict(organ=organ,scope="CI_METADATA_ONLY",ci=ci)
                    h=digest(body)
                    added+=self.db.execute("INSERT OR IGNORE INTO experience VALUES (?,?,?)",(h,organ,canonical(body))).rowcount
                    provenance=dict(organ=organ,scope="REPORT_PROVENANCE",record=h,source_root=root)
                    self.db.execute("INSERT OR IGNORE INTO experience VALUES (?,?,?)",(digest(provenance),organ,canonical(provenance)))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK");raise
        return added
    def records(self):
        out=defaultdict(list)
        for h,organ,raw in self.db.execute("SELECT id,organ,body FROM experience ORDER BY id"):
            b=json.loads(raw)
            if digest(b)!=h or b["organ"]!=organ:raise ValueError("ledger integrity")
            out[organ].append(b)
        return out

def consensus(envelopes,trust,verify,organ,epoch,now,max_age=300):
    """Synthetic-only scoped consensus: trust maps source to independent group.
    Caller must authenticate keys, scopes and groups externally in production.
    Different sources in one group count once; disagreement forces UNKNOWN.
    """
    if type(now) is not int or type(max_age) is not int or max_age<=0:
        raise ValueError("clock")
    groups=defaultdict(set); accepted=set(); rejected=0
    for e in envelopes:
        try:
            p=e["payload"]
            source=p["source"];group=trust[source]
            if (p["class"]!="SYNTHETIC_ONLY" or p["organ"]!=organ or p["epoch"]!=epoch
                or not isinstance(group,str) or not group
                or p["state"] not in {"HEALTHY","FLOW","IMPAIRED","CRITICAL","UNKNOWN"}
                or type(p["observed_at"]) is not int or not 0<=now-p["observed_at"]<=max_age
                or verify(source,canonical(p).encode(),e["proof"]) is not True):
                raise ValueError("invalid witness")
            h=digest(p)
            if h in accepted:continue
            accepted.add(h);groups[group].add(p["state"])
        except (KeyError,TypeError,ValueError,AttributeError):
            rejected+=1
    states=set().union(*groups.values()) if groups else set()
    conflict=len(states)>1
    state=next(iter(states)) if len(groups)>=2 and len(states)==1 else "UNKNOWN"
    return dict(state=state,independent_groups=len(groups),conflict=conflict,
                accepted=sorted(accepted),rejected=rejected,authority=False,
                evidence_class="SYNTHETIC_ONLY",native_admission=False)

def conditional_cascade(inventory,edges,states):
    ids=set(inventory)
    if set(states)!=ids or any(o not in ids or any(p not in ids for p in ps) for o,ps in edges.items()):
        raise ValueError("graph inventory mismatch")
    active={o for o,s in states.items() if s in {"CRITICAL","IMPAIRED"}}
    exposure={}
    for o in sorted(ids):
        seen=set();stack=list(edges.get(o,()))
        while stack:
            p=stack.pop()
            if p not in seen:seen.add(p);stack.extend(edges.get(p,()))
        exposure[o]=sorted((seen-{o})&active)
    return dict(exposure=exposure,causal_status="HYPOTHESIS_ONLY",forecast_calibrated=False)

def adapt(ledger,seed):
    records=ledger.records()
    ids=seed_ids(seed)|set(records)
    profiles=[]
    for o in sorted(ids):
        rs=records.get(o,[])
        ci=[r["ci"] for r in rs if r["scope"]=="CI_METADATA_ONLY"]
        completed=[r for r in ci if r["status"]=="completed"]
        failed={r["run_id"] for r in completed if r["conclusion"] in {"failure","timed_out","startup_failure","action_required"}}
        successful={r["run_id"] for r in completed if r["conclusion"]=="success"}
        # Preserve contradictory snapshots; no failure rate when outcomes conflict.
        conflict=failed&successful
        # Historical failure is reason to review, not proof of current incident.
        action="INDEPENDENT_REVIEW" if o=="module:ANARCHY" else "REVIEW_CI_HISTORY" if failed else "REQUEST_OBSERVATION"
        profiles.append(dict(id=o,health="UNKNOWN",ci_unique_snapshots=len(ci),
            successful_run_ids=len(successful),negative_run_ids=len(failed),
            conflicting_run_ids=len(conflict),observation_priority="ELEVATED" if failed else "NORMAL",
            suggested_interval_seconds=300 if failed else 900,
            advice=action,authority=False,genome=digest(rs)))
    return dict(schema="janus.anarchy.adaptive.profiles.v1.8",profiles=profiles,
        profile_count=len(ids),ci_memory_count=sum(p["ci_unique_snapshots"] for p in profiles),
        profiles_with_ci=sum(p["ci_unique_snapshots"]>0 for p in profiles),
        profiles_with_negative_ci=sum(p["negative_run_ids"]>0 for p in profiles),
        semantic_health_confirmed=0,dependency_graph="HOLD",budget_authority="NONE",
        paid_model_calls=0,external_effects=0,gs_delta=0,native_admission=False,admission="HOLD")

def self_test():
    keys={s:s.encode() for s in ("a","b","mirror")}
    trust={"a":"root1","mirror":"root1","b":"root2"}
    def verify(source,raw,proof):
        return isinstance(proof,str) and hmac.compare_digest(hmac.new(keys[source],raw,"sha256").hexdigest(),proof)
    def env(source,state,t=100):
        p=dict(source=source,organ="X",epoch="e",state=state,observed_at=t,**{"class":"SYNTHETIC_ONLY"})
        return dict(payload=p,proof=hmac.new(keys[source],canonical(p).encode(),"sha256").hexdigest())
    def check(es):return consensus(es,trust,verify,"X","e",100)
    a=env("a","CRITICAL");b=env("b","CRITICAL");m=env("mirror","CRITICAL")
    assert check([a,a,m])["state"]=="UNKNOWN"
    assert check([a,b,m])["state"]=="CRITICAL" and check([a,b,m])["independent_groups"]==2
    assert check([a,env("b","FLOW")])["conflict"] and check([a,env("b","FLOW")])["state"]=="UNKNOWN"
    assert check([a,env("b","CRITICAL",101)])["state"]=="UNKNOWN"
    assert check([a,{**b,"proof":"invalid"}])["rejected"]==1
    assert conditional_cascade(["a","b","c"],{"c":["b"],"b":["a"]},{"a":"CRITICAL","b":"UNKNOWN","c":"FLOW"})["exposure"]["c"]==["a"]
    def report(conclusion,root):
        r=dict(schema="janus.anarchy.public-witness.v1.6",declared_count=1,organ_health_confirmed=0,native_admission=False,
            collector_run=root,rows=[dict(repository="Hawkar-usls/TEST",organ_health="UNKNOWN",
            ci=[dict(run_id=1,head_sha="a"*40,status="completed",conclusion=conclusion)])])
        r["digest"]=digest(r);return r
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"genome.db";l=OrganLedger(path)
        assert l.import_ci(report("failure","r1"))==1
        assert l.import_ci(report("failure","r2"))==0
        assert l.import_ci(report("success","r3"))==1
        l.db.close();l=OrganLedger(path)
        out=adapt(l,json.loads(SEED.read_text()))
        p=next(p for p in out["profiles"] if p["id"]=="repo:hawkar-usls/test")
        assert p["negative_run_ids"]==p["successful_run_ids"]==p["conflicting_run_ids"]==1
        assert p["health"]=="UNKNOWN" and p["advice"]=="REVIEW_CI_HISTORY"
        assert out["semantic_health_confirmed"]==out["gs_delta"]==out["external_effects"]==0
        assert out["profile_count"]==len(seed_ids(json.loads(SEED.read_text())))+1
        l.db.close()
    print("ANARCHY R1.8 consensus and organ memory exam PASS; synthetic consensus only")

def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",nargs="+");p.add_argument("--db");p.add_argument("--out")
    a=p.parse_args()
    if not a.reports:self_test();return
    if not a.db or not a.out:p.error("--db and --out required")
    l=OrganLedger(a.db)
    counts=[l.import_ci(json.loads(Path(x).read_text())) for x in a.reports]
    result=adapt(l,json.loads(SEED.read_text()));result["new_ci_snapshots_per_report"]=counts
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
    l.db.execute("PRAGMA wal_checkpoint(TRUNCATE)");l.db.close()
    print(f"Profiles={result['profile_count']}; CI-memory={result['ci_memory_count']}; CI-covered={result['profiles_with_ci']}; negative-CI-profiles={result['profiles_with_negative_ci']}; new-per-report={counts}; native health UNKNOWN")

if __name__=="__main__":main()
