"""RUBICON live outcome candidate intake. No training, mutation, or exam admission."""
import base64,hashlib,json,os,re,subprocess
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
from tools.beacon_external_receiver import seal,check,sha
from tools.conductor_organism_observation import gh_read

SOURCE=Path("demiurge/conductor/state/RUBICON_ORGANIC_FAILURE_R13C.json")
ROOT=Path("demiurge/conductor/state/LIVE_EXPERIENCE_INTAKE_R1")
REPO=re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]{1,100}",re.I)
HEAD=re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
HEX=re.compile(r"[0-9a-f]{64}")
# Bounded capacity extension; historical receipts stay immutable. API budgets unchanged.
# Bounded active admission window, not a lifetime archive capacity.
# Discovery is bounded by its existing read budgets, never by archive size.
LIMIT=768
READ_LIMIT=8
SUCCESS_READ_LIMIT=12
HISTORY_LIMIT=8
ARCHIVE=Path('protocol/LIVE_EXPERIENCE_ARCHIVE_DISCOVERY_R1.json')
ARCHIVE_READ_LIMIT=8
G1_RESULT=ROOT.parent/'HEREDITARY_CIVILIZATION_R1'/'result.json'

def need(ok,why):
    if not ok:raise ValueError(why)

def read(path):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=2_000_000,"FILE_BOUND")
    obj=json.loads(path.read_bytes());check(obj);return obj

def short(v):
    need(isinstance(v,str) and 0<len(v)<=240 and not any(ord(c)<32 for c in v),"TEXT_BOUND")
    return v

def identity(row):
    repo=row["repository"];run=row["run_id"];attempt=row["run_attempt"];head=row["head"];workflow=row["workflow"]
    need(isinstance(repo,str) and REPO.fullmatch(repo) and type(run) is int and run>0 and type(attempt) is int and 0<attempt<=100 and isinstance(head,str) and HEAD.fullmatch(head),"IDENTITY")
    need(isinstance(workflow,str) and re.fullmatch(r"\.github/workflows/[A-Za-z0-9_.-]{1,120}\.ya?ml",workflow),"WORKFLOW")
    return {"repository":repo,"run":run,"attempt":attempt,"head":head,"workflow":workflow}

def preexecution_context(metadata):
    """Small causal context known at run creation; not an outcome or a run ID.
    Retrospective API capture does not attest that a prediction was precommitted.
    Unknown event values are not fabricated or passed through as free text.
    """
    event=metadata.get("event")
    allowed=("push","schedule","workflow_dispatch","workflow_run",
             "repository_dispatch","pull_request","pull_request_target")
    if event not in allowed:
        return None
    created=event_time(metadata["created_at"])
    return {"schema":"janus.live_experience.preexecution_context.r1",
            "trigger":event,"utc_weekday":created.weekday(),
            "utc_six_hour_bucket":created.hour//6,
            "scope":"KNOWN_AT_CREATION__RETROSPECTIVELY_OBSERVED",
            "prospective_prediction_attested":False}

def capture(row,ledger,read_api=gh_read,archive_provenance=None):
    ident=identity(row);repo,run,attempt=ident["repository"],ident["run"],ident["attempt"]
    expected=row.get("source_conclusion","failure")
    need(expected in ("success","failure"),"SOURCE_CONCLUSION")
    m=read_api(f"repos/{repo}/actions/runs/{run}")
    need(isinstance(m,dict) and m.get("id")==run and m.get("run_attempt")==attempt and (m.get("head_repository") or {}).get("full_name")==repo and (m.get("repository") or {}).get("full_name")==repo and m.get("head_sha")==ident["head"] and m.get("path")==ident["workflow"] and m.get("head_branch")=="main" and m.get("status")=="completed" and m.get("conclusion")==expected and m.get("created_at")==row["created_at"],"RUN_BIND")
    j=read_api(f"repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=50")
    need(isinstance(j,dict) and isinstance(j.get("jobs"),list) and type(j.get("total_count")) is int and j["total_count"]==len(j["jobs"]) and 0<len(j["jobs"])<=50,"JOB_BOUND")
    observed=row.get("job_observation")
    if expected=="failure":
        need(observed["state"]=="OBSERVED" and observed["run_attempt"]==attempt and 0<len(observed["steps"])<=12,"LEDGER_STEPS")
    failures=[];tasks=[];jobs=[]
    for job in j["jobs"]:
        if job.get("conclusion")!=expected:continue
        jid=job["id"];name=short(job["name"])
        need(type(jid) is int and jid>0 and job.get("run_id")==run and job.get("status")=="completed","JOB_BIND")
        steps=job["steps"];need(isinstance(steps,list) and 0<len(steps)<=100,"STEP_BOUND")
        numbers=set();labels=[]
        for step in steps:
            if step.get("conclusion") not in ("success","failure"):continue
            num=step["number"];sname=short(step["name"])
            need(type(num) is int and num>0 and num not in numbers and step.get("status")=="completed","STEP_BIND")
            numbers.add(num);outcome=step["conclusion"]
            if outcome=="failure":failures.append({"job_id":jid,"job":name,"step":sname})
            labels.append({"number":num,"name":sname,"outcome":outcome})
        jobs.append({"id":jid,"name":name,"steps":labels})
    if expected=="failure":
        need(failures and failures[:12]==observed["steps"],"FAILED_STEPS_MISMATCH")
    else:
        need(not failures,"SUCCESS_STEP_CONTRADICTION")
    root=sha(ident)
    for job in jobs:
        for step in job["steps"]:
            # Answer is an independently reread API observation, not an invented
            # causal diagnosis; the entire run attempt is a single source group.
            query={"repository":repo,"workflow":ident["workflow"],"run":run,"attempt":attempt,"job":job["name"],"step":step["name"],"step_number":step["number"]}
            tasks.append({"task_id":sha([root,job["id"],step["number"]]),"input":query,"observed_target":step["outcome"],"target_kind":"EXACT_RECORDED_STEP_OUTCOME"})
    need(0<len(tasks)<=256 and {x["observed_target"] for x in tasks}==({"success","failure"} if expected=="failure" else {"success"}),"LABEL_COVERAGE")
    candidate={"schema":"janus.live_experience.candidate.r1","root":root,"identity":ident,"rubicon_receipt":ledger["sha256"],"rubicon_failure_id":row.get("id"),"run_metadata":{"created_at":m["created_at"],"updated_at":m["updated_at"],"conclusion":m["conclusion"]},"observed_jobs":jobs,"tasks":tasks,"status":"SOURCE_REVERIFIED__TASK_CANDIDATES_PENDING_ADMISSION","source_scope":"GitHub run and exact attempt job metadata, not cause or external scientific truth","novelty_verified":False,"independent_exam":False,"training_admitted":False,"authority":False,"gs_delta":0}
    context=preexecution_context(m)
    if context is not None:
        candidate["preexecution_context"]=context
    if archive_provenance is not None:
        candidate["archive_discovery"]=archive_provenance
        candidate["rubicon_failure_id"]=None
        candidate["source_scope"]="Archive discovery; independently reread GitHub run and exact attempt jobs, not a RUBICON-selected failure or causal diagnosis"
    return seal(candidate)

def validate_candidate(obj,root):
    check(obj)
    need(obj["schema"]=="janus.live_experience.candidate.r1" and obj["root"]==root==sha(obj["identity"]) and obj["authority"] is False and obj["training_admitted"] is False and obj["independent_exam"] is False,"CANDIDATE_BIND")
    context=obj.get("preexecution_context")
    if context is not None:
        need(isinstance(context,dict) and context==preexecution_context(
            {"event":context.get("trigger"),"created_at":obj["run_metadata"]["created_at"]}),
            "PREEXECUTION_CONTEXT_BIND")

def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:json.dump(obj,f,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write("\n")

def success_rows(row,read_api=gh_read):
    """Discover comparable main-branch successes, never infer a success label."""
    ident=identity(row);repo=ident["repository"];workflow=ident["workflow"]
    # Query the actual workflow, not the latest 30 runs of unrelated organs.
    filename=workflow.rsplit("/",1)[-1]
    result=read_api(f"repos/{repo}/actions/workflows/{filename}/runs?branch=main&status=success&per_page=30")

    need(isinstance(result,dict) and isinstance(result.get("workflow_runs"),list)
         and len(result["workflow_runs"])<=30,"SUCCESS_LIST")
    for m in result["workflow_runs"]:
        if (m.get("path")!=workflow or m.get("head_branch")!="main"
            or m.get("status")!="completed" or m.get("conclusion")!="success"
            or (m.get("repository") or {}).get("full_name")!=repo
            or (m.get("head_repository") or {}).get("full_name")!=repo):continue
        candidate={"repository":repo,"run_id":m["id"],"run_attempt":m["run_attempt"],
                   "head":m["head_sha"],"workflow":workflow,"created_at":m["created_at"],
                   "source_conclusion":"success"}
        identity(candidate)
        yield candidate

def ledger_rows(ledger):
    check(ledger)
    need(ledger["schema"]=="janus.rubicon.organic_failure.r13c.v1"
         and ledger["production_authority"] is False
         and ledger["training_eligible_count"]==0,"LEDGER")
    rows=ledger["selected"]
    need(isinstance(rows,list) and len(rows)<=16,"SELECTED_BOUND")
    return rows

def source_pool(current):
    """Recover rotating RUBICON observations from bounded committed history.

    A historical receipt is only a discovery source. capture() still re-reads
    the exact main-branch run and attempt jobs before creating any candidate.
    """
    pool=[];seen=set()
    def add(ledger):
        for row in ledger_rows(ledger):
            root=sha(identity(row))
            if root not in seen:
                seen.add(root);pool.append((row,ledger))
    add(current)
    commits=subprocess.check_output(
        ["git","log","--first-parent","-n",str(HISTORY_LIMIT),"--format=%H",
         "HEAD","--",SOURCE.as_posix()],timeout=15,text=True).splitlines()
    for commit in commits:
        need(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",commit),"LEDGER_COMMIT")
        raw=subprocess.check_output(["git","show",commit+":"+SOURCE.as_posix()],timeout=15)
        need(0<len(raw)<=2_000_000,"HISTORICAL_LEDGER_BOUND")
        add(json.loads(raw))
    return pool

def archive_rows(seen,ledger,read_api=gh_read,max_reads=ARCHIVE_READ_LIMIT):
    """Bounded archival discovery; references are hints, not labels or admission."""
    if not ARCHIVE.is_file():return [],[],0
    need(not ARCHIVE.is_symlink() and ARCHIVE.stat().st_size<=32768,"ARCHIVE_BOUND")
    raw=json.loads(ARCHIVE.read_bytes())
    need(raw["schema"]=="janus.live_experience.archive_discovery.r1" and raw["authority"] is False
         and isinstance(raw["sources"],list) and len(raw["sources"])<=2,"ARCHIVE_SCHEMA")
    pairs={}
    for obj in seen.values():
        i=obj["identity"];pairs.setdefault((i["repository"],i["workflow"]),set()).add(obj["run_metadata"]["conclusion"])
    out=[];holds=[];reads=0
    for source in raw["sources"]:
        try:
            ident=identity(source);root=sha(ident)
            if root in seen:continue
            if reads+3>max_reads:break
            need(pairs.get((ident["repository"],ident["workflow"]))=={"success","failure"},"ARCHIVE_MATCHED_CONTROL_REQUIRED")
            need(source.get("source_conclusion")=="failure","ARCHIVE_FAILURE_HINT")
            repo,run,attempt=ident["repository"],ident["run"],ident["attempt"]
            # First read independently discovers the actual failed steps.
            reads+=1
            jobs=read_api(f"repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=50")
            need(isinstance(jobs,dict) and isinstance(jobs.get("jobs"),list)
                 and jobs.get("total_count")==len(jobs["jobs"]) and 0<len(jobs["jobs"])<=50,"ARCHIVE_JOBS")
            failures=[]
            for job in jobs["jobs"]:
                if job.get("conclusion")!="failure":continue
                need(job.get("run_id")==run and job.get("status")=="completed","ARCHIVE_JOB_BIND")
                for step in job.get("steps") or []:
                    if step.get("conclusion")=="failure":
                        need(step.get("status")=="completed","ARCHIVE_STEP_BIND")
                        failures.append({"job_id":job["id"],"job":short(job["name"]),"step":short(step["name"])})
            need(bool(failures),"ARCHIVE_NO_FAILED_STEPS")
            row={**source,"job_observation":{"state":"OBSERVED","run_attempt":attempt,"steps":failures[:12]}}
            provenance={"manifest_sha256":sha(raw),"discovery_reference":raw["audit_reference"],
                        "first_jobs_observation_sha256":sha(jobs),"rubicon_selected":False}
            # capture re-reads metadata AND the exact jobs; mismatches fail closed.
            reads+=2
            obj=capture(row,ledger,read_api=read_api,archive_provenance=provenance)
            validate_candidate(obj,root)
            out.append(obj)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError) as exc:
            holds.append({"source_run":source.get("run_id"),"reason":"ARCHIVE:"+type(exc).__name__+":"+str(exc)[:100]})
    return out,holds,reads

PAGUME_REPO="Hawkar-usls/janus-meta-registry"
PAGUME_PATH="data/autonomy_loop/PAGUME_LEARNING_LATEST.json"

def pagume_pair(source, cutoff):
    """A hint is not a label. Require an explicit distinct-head control."""
    f=identity(source); control=source.get("control")
    need(isinstance(control,dict),"PAGUME_CONTROL_MISSING")
    c=identity(control)
    need(source.get("source_conclusion")=="failure" and control.get("source_conclusion")=="success"
         and f["attempt"]==c["attempt"]==1
         and f["repository"]==c["repository"] and f["workflow"]==c["workflow"]
         and f["run"]!=c["run"] and f["head"]!=c["head"]
         and cutoff is not None and event_time(source["created_at"])>cutoff
         and event_time(control["created_at"])>cutoff,"PAGUME_PAIR_BIND")
    return f,c,control

def pagume_rows(seen,ledger,cutoff,prior_probes=(),read_api=gh_read,max_reads=ARCHIVE_READ_LIMIT):
    """Read the pinned PAGUME window using the existing archival API budget.
    Re-read both real runs and the exact jobs; neither hint nor paired
    discovery confers training admission. One pair max per pass.
    """
    out=[];holds=[];probes=[];reads=0;snapshot=None
    def get(endpoint):
        nonlocal reads
        need(reads<max_reads,"PAGUME_READ_BUDGET")
        reads+=1
        return read_api(endpoint)
    if cutoff is None or max_reads<2:return out,holds,reads,probes,snapshot
    try:
        head=get(f"repos/{PAGUME_REPO}/commits/main")
        need(isinstance(head,dict) and re.fullmatch(r"[0-9a-f]{40}",head.get("sha","")),"PAGUME_HEAD")
        pin=head["sha"]
        blob=get(f"repos/{PAGUME_REPO}/contents/{PAGUME_PATH}?ref={pin}")
        need(isinstance(blob,dict) and blob.get("encoding")=="base64" and blob.get("type")=="file"
             and blob.get("path")==PAGUME_PATH,"PAGUME_FILE")
        raw=base64.b64decode("".join(blob["content"].split()),validate=True)
        need(0<len(raw)<=524288 and hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob.get("sha"),"PAGUME_BLOB")
        packet=json.loads(raw);check(packet)
        need(packet.get("schema")=="janus.arcus.pagume.learning_debt.r1"
             and packet.get("authority") is False and packet.get("training_admitted") is False
             and packet.get("production_promotion") is False and packet.get("gradient_updates_new")==0
             and isinstance(packet.get("pending"),list) and len(packet["pending"])<=128,"PAGUME_SCHEMA")
        snapshot={"commit":pin,"blob":blob["sha"],"sha256":packet["sha256"],
                  "members":pagume_members(packet,ledger)}
        families={}
        for obj in seen.values():
            i=obj["identity"]
            if event_time(obj["run_metadata"]["created_at"])>cutoff:
                families.setdefault((i["repository"],i["workflow"]),set()).add(obj["run_metadata"]["conclusion"])
        choices=[]
        for source in packet["pending"]:
            try:
                if event_time(source["created_at"])<=cutoff:continue
                f,c,control=pagume_pair(source,cutoff)
                root=sha(f);cr=sha(c)
                if root in seen and cr in seen:continue
                cost=3*int(root not in seen)+2*int(cr not in seen)
                if reads+cost>max_reads:continue
                key=(f["repository"],f["workflow"])
                choices.append((root in prior_probes,families.get(key)=={"success","failure"},
                                source["created_at"],f["run"],root,cr,source,control))
            except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
                holds.append({"source_run":source.get("run_id") if isinstance(source,dict) else None,"reason":"PAGUME_HINT:"+str(exc)[:80]})
        if not choices:return out,holds,reads,probes,snapshot
        _,_,_,_,root,cr,source,control=min(choices,key=lambda x:x[:4])
        probes.append(root)
        pair=[]
        # Verify the control first, but publish neither new candidate until
        # the failure and success are both fully bound.
        if cr not in seen:
            cobj=capture(control,ledger,read_api=get)
            validate_candidate(cobj,cr);pair.append(cobj)
        if root not in seen:
            f=identity(source);run=f["run"];attempt=f["attempt"];repo=f["repository"]
            jobs=get(f"repos/{repo}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=50")
            need(isinstance(jobs,dict) and isinstance(jobs.get("jobs"),list)
                 and jobs.get("total_count")==len(jobs["jobs"]) and 0<len(jobs["jobs"])<=50,"PAGUME_JOBS")
            failures=[]
            for job in jobs["jobs"]:
                if job.get("conclusion")!="failure":continue
                need(job.get("run_id")==run and job.get("status")=="completed","PAGUME_JOB_BIND")
                for step in job.get("steps") or []:
                    if step.get("conclusion")=="failure":
                        need(step.get("status")=="completed","PAGUME_STEP_BIND")
                        failures.append({"job_id":job["id"],"job":short(job["name"]),"step":short(step["name"])})
            need(bool(failures),"PAGUME_FAILED_STEPS")
            row={**source,"job_observation":{"state":"OBSERVED","run_attempt":attempt,"steps":failures[:12]}}
            provenance={"manifest_sha256":packet["sha256"],
                        "discovery_reference":f"https://github.com/{PAGUME_REPO}/blob/{pin}/{PAGUME_PATH}",
                        "first_jobs_observation_sha256":sha(jobs),"rubicon_selected":False,
                        "control_root":cr}
            fobj=capture(row,ledger,read_api=get,archive_provenance=provenance)
            validate_candidate(fobj,root);pair.append(fobj)
        out=pair
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError) as exc:
        holds.append({"reason":"PAGUME:"+type(exc).__name__+":"+str(exc)[:100]})
    return out,holds,reads,probes,snapshot

DIRECT_REPO="Hawkar-usls/Janus-Demiurge"
DIRECT_LIMIT=30

def recent_hints(packet,repo,label,cutoff,*,allowed=()):
    """Real completed main attempt-one listing rows, not yet candidate evidence."""
    need((repo==DIRECT_REPO or (repo in allowed and label=="failure")) and label in ("success","failure")
         and isinstance(packet,dict) and isinstance(packet.get("workflow_runs"),list)
         and len(packet["workflow_runs"])<=DIRECT_LIMIT,"DIRECT_LIST_SCOPE")
    found=[]
    for m in packet["workflow_runs"]:
        if (m.get("head_branch")!="main" or m.get("status")!="completed"
                or m.get("conclusion")!=label or m.get("run_attempt")!=1
                or (m.get("repository") or {}).get("full_name")!=repo
                or (m.get("head_repository") or {}).get("full_name")!=repo
                or not isinstance(m.get("path"),str) or not m["path"].startswith(".github/workflows/")
                or event_time(m["created_at"])<=cutoff):
            continue
        row={"repository":repo,"run_id":m["id"],"run_attempt":1,"head":m["head_sha"],
             "workflow":m["path"],"created_at":m["created_at"],"source_conclusion":label}
        identity(row)
        found.append(row)
    return found

def pagume_members(packet, ledger):
    """Use the verified PAGUME roster only for the same RUBICON manifest."""
    manifest = packet.get("manifest") or {}
    names = packet.get("admitted_repositories")
    if (not isinstance(manifest, dict) or not isinstance(names, list)
            or not 0 < len(names) <= 128 or not isinstance(manifest.get("commit"), str)
            or not HEAD.fullmatch(manifest["commit"])
            or manifest["commit"] != ledger.get("manifest_sha")):
        return []
    members = []
    for name in names:
        if not isinstance(name, str) or name in (".", ".."):
            return []
        repo = "Hawkar-usls/" + name
        if not REPO.fullmatch(repo) or repo.lower() in {v.lower() for v in members}:
            return []
        members.append(repo)
    return sorted(v for v in members if v.lower() != DIRECT_REPO.lower())


def fleet_failures(seen, ledger, cutoff, snapshot, previous, *, max_reads, read_api=gh_read):
    """Spend only unused RUBICON reads. Persist rotation even after an empty probe.

    PAGUME nominates repositories, never labels. Re-read each exact run and
    attempt via capture. The ordinary control collector and R6C planner retain
    exclusive responsibility for matching and admission.
    """
    members = (snapshot or {}).get("members", [])
    audit = {"reads": 0, "probes": [], "new_roots": [], "holds": [],
             "last": previous.get("last"), "last_hint": dict(previous.get("last_hint", {}))}
    if previous.get("order"):
        audit["order"] = previous["order"]
    if not members or cutoff is None or max_reads < 4:
        return [], audit
    need(0 < max_reads <= READ_LIMIT and len(members) <= 128, "FLEET_BUDGET")
    audit["last_hint"] = {k: v for k,v in audit["last_hint"].items() if k in members}
    counts = {}
    heads = set()
    covered = set()
    for obj in seen.values():
        i = obj["identity"]
        repo = i["repository"]
        counts[repo] = counts.get(repo, 0) + 1
        if event_time(obj["run_metadata"]["created_at"]) > cutoff:
            heads.add((repo, i["head"]))
            if obj["run_metadata"]["conclusion"] == "failure":
                covered.add((repo, i["workflow"]))
    # Stable roster order within a manifest. Start with historically active
    # sources, then visit every other member before returning to the first.
    order = previous.get("order", [])
    if sorted(order) != sorted(members):
        order = sorted(members, key=lambda k: (-counts.get(k, 0), k))
    audit["order"] = order
    start = order.index(audit["last"]) + 1 if audit["last"] in order else 0

    def get(endpoint):
        need(audit["reads"] < max_reads, "FLEET_READ_BUDGET")
        audit["reads"] += 1
        return read_api(endpoint)

    out = []
    for repo in order[start:] + order[:start]:
        if audit["reads"] + 4 > max_reads:
            break
        audit["last"] = repo
        audit["probes"].append(repo)
        try:
            need(REPO.fullmatch(repo) and repo in members, "FLEET_REPOSITORY")
            listing = get(f"repos/{repo}/actions/runs?branch=main&status=failure&per_page={DIRECT_LIMIT}")
            rows = recent_hints(listing, repo, "failure", cutoff, allowed=members)
            rows = [r for r in rows if sha(identity(r)) not in seen and (repo,r["head"]) not in heads]
            if not rows:
                continue
            rows.sort(key=lambda r: ((repo,r["workflow"]) in covered, r["created_at"], r["run_id"]))
            ids = [r["run_id"] for r in rows]
            last = audit["last_hint"].get(repo)
            row = rows[(ids.index(last)+1) % len(rows)] if last in ids else rows[0]
            run = row["run_id"]
            audit["last_hint"][repo] = run
            jobs = get(f"repos/{repo}/actions/runs/{run}/attempts/1/jobs?per_page=50")
            need(isinstance(jobs,dict) and isinstance(jobs.get("jobs"),list)
                 and jobs.get("total_count")==len(jobs["jobs"]) and 0<len(jobs["jobs"])<=50,
                 "FLEET_JOBS")
            failed = []
            for job in jobs["jobs"]:
                if job.get("conclusion") != "failure":
                    continue
                need(job.get("run_id")==run and job.get("status")=="completed","FLEET_JOB")
                for step in job.get("steps") or []:
                    if step.get("conclusion") == "failure":
                        need(step.get("status")=="completed","FLEET_STEP")
                        failed.append({"job_id":job["id"],"job":short(job["name"]),"step":short(step["name"])})
            need(bool(failed), "FLEET_NO_FAILED_STEP")
            row["job_observation"] = {"state":"OBSERVED","run_attempt":1,"steps":failed[:12]}
            proof = {"manifest_sha256":sha(listing), "pagume_receipt":snapshot["sha256"],
                     "pagume_commit":snapshot["commit"], "organism_manifest":ledger["manifest_sha"],
                     "discovery_reference":f"https://github.com/{repo}/actions/runs/{run}",
                     "first_jobs_observation_sha256":sha(jobs), "rubicon_selected":False,
                     "policy":"PAGUME_FLEET_FRESH_FAILURE_R1"}
            obj = capture(row, ledger, read_api=get, archive_provenance=proof)
            validate_candidate(obj, sha(identity(row)))
            # Spend reads on useful evidence. Never modify a prior receipt.
            viable = r6c_fresh_failure_feasibility({obj["root"]:obj}, cutoff)
            if viable is None or not viable["families"]:
                audit["holds"].append({"run":run,"reason":"NO_FRESH_R6C_FEATURE"})
                continue
            out.append(obj)
            audit["new_roots"].append(obj["root"])
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError,
                subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            audit["holds"].append({"repository":repo,"reason":"FLEET:"+type(exc).__name__+":"+str(exc)[:90]})
    return out, audit


def direct_pair_options(failures,successes,seen,cutoff,max_reads):
    """Metadata-only prioritization of novel heads and uncovered real families."""
    fresh=[o for o in seen.values() if event_time(o["run_metadata"]["created_at"])>cutoff]
    known_heads={(o["identity"]["repository"],o["identity"]["head"]) for o in fresh}
    families={}
    for o in fresh:
        i=o["identity"];families.setdefault((i["repository"],i["workflow"]),set()).add(o["run_metadata"]["conclusion"])
    choices=[]
    for failure in failures:
        f=identity(failure);fr=sha(f)
        if fr in seen or (f["repository"],f["head"]) in known_heads:continue
        for control in successes:
            try:
                _,c,_=pagume_pair({**failure,"control":control},cutoff)
                cr=sha(c)
                # A known control verifies family comparability but is not
                # counted as a new group. Avoid another duplicate source head.
                if cr not in seen and (c["repository"],c["head"]) in known_heads:continue
                cost=3+2*int(cr not in seen)
                if cost>max_reads:continue
                family=(f["repository"],f["workflow"])
                priority=(families.get(family)=={"success","failure"},cr in seen,
                          failure["created_at"],failure["run_id"],control["created_at"],control["run_id"])
                choices.append((priority,failure,control,fr,cr))
            except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
                continue
    return sorted(choices,key=lambda x:x[0])

def direct_fresh_pairs(seen,ledger,cutoff,*,max_reads,prior_workflows=(),read_api=gh_read):
    """Fallback for local fresh outcomes while the external PAGUME source rotates.
    
    Use the existing archival read allowance. Capture neither new side of a
    matched pair until both have been independently re-read and source-bound.
    No dispatch, retry, induced failures, model updates or training admission.
    """
    out=[];holds=[];reads=0;snapshot=None
    if cutoff is None or max_reads<5:return out,holds,reads,snapshot
    def get(endpoint):
        nonlocal reads
        need(reads<max_reads,"DIRECT_READ_BUDGET")
        reads+=1
        return read_api(endpoint)
    try:
        root=f"repos/{DIRECT_REPO}/actions/runs?branch=main&status="
        failed=get(root+"failure&per_page="+str(DIRECT_LIMIT))
        failures=recent_hints(failed,DIRECT_REPO,"failure",cutoff)
        recent=[o for o in seen.values() if event_time(o["run_metadata"]["created_at"])>cutoff]
        heads={(o["identity"]["repository"],o["identity"]["head"]) for o in recent}
        families={}
        for obj in recent:
            i=obj["identity"]
            families.setdefault((i["repository"],i["workflow"]),set()).add(obj["run_metadata"]["conclusion"])
        failures=[f for f in failures if sha(identity(f)) not in seen
                  and (f["repository"],f["head"]) not in heads]
        failures.sort(key=lambda f:(f["workflow"] in prior_workflows,
                                    families.get((f["repository"],f["workflow"]))=={"success","failure"},
                                    f["created_at"],f["run_id"]))
        snapshot={"failure_list_sha256":sha(failed),"novel_failure_hints":len(failures),
                  "control_lists":[],"unseen_pairs":0,"cutoff":cutoff.isoformat()}
        choice=None
        # Probe exact workflow controls, not a repository-wide success page
        # crowded by unrelated workflows. Reserve five reads for pair custody.
        probed=set()
        for failure in failures:
            if reads+1+3>max_reads or len(snapshot["control_lists"])>=2:break
            if failure["workflow"] in probed:continue
            probed.add(failure["workflow"])
            filename=failure["workflow"].rsplit("/",1)[-1]
            passed=get(f"repos/{DIRECT_REPO}/actions/workflows/{filename}/runs?branch=main&status=success&per_page={DIRECT_LIMIT}")
            successes=recent_hints(passed,DIRECT_REPO,"success",cutoff)
            options=direct_pair_options([f for f in failures if f["workflow"]==failure["workflow"]],
                                        successes,seen,cutoff,max_reads-reads)
            snapshot["control_lists"].append({"workflow":failure["workflow"],"sha256":sha(passed),
                                              "fresh_success_hints":len(successes)})
            snapshot["unseen_pairs"]+=len(options)
            if options:
                choice=options[0];break
        if choice is None:return out,holds,reads,snapshot
        _,failure,control,fr,cr=choice
        snapshot["selected"]={"failure":failure["run_id"],"control":control["run_id"]}
        pair=[]
        if cr not in seen:
            cobj=capture(control,ledger,read_api=get)
            validate_candidate(cobj,cr);pair.append(cobj)
        run=failure["run_id"]
        jobs=get(f"repos/{DIRECT_REPO}/actions/runs/{run}/attempts/1/jobs?per_page=50")
        need(isinstance(jobs,dict) and isinstance(jobs.get("jobs"),list)
             and jobs.get("total_count")==len(jobs["jobs"]) and 0<len(jobs["jobs"])<=50,"DIRECT_JOBS")
        failed_steps=[]
        for job in jobs["jobs"]:
            if job.get("conclusion")!="failure":continue
            need(job.get("run_id")==run and job.get("status")=="completed","DIRECT_JOB_BIND")
            for step in job.get("steps") or []:
                if step.get("conclusion")=="failure":
                    need(step.get("status")=="completed","DIRECT_STEP_BIND")
                    failed_steps.append({"job_id":job["id"],"job":short(job["name"]),"step":short(step["name"])})
        need(bool(failed_steps),"DIRECT_NO_FAILED_STEP")
        row={**failure,"job_observation":{"state":"OBSERVED","run_attempt":1,"steps":failed_steps[:12]}}
        provenance={"manifest_sha256":sha(snapshot),
                    "discovery_reference":f"https://github.com/{DIRECT_REPO}/actions/runs/{run}",
                    "first_jobs_observation_sha256":sha(jobs),"rubicon_selected":False,
                    "control_root":cr,"policy":"PAGUME_DIRECT_LOCAL_FRESH_FALLBACK_R1"}
        fobj=capture(row,ledger,read_api=get,archive_provenance=provenance)
        validate_candidate(fobj,fr);pair.append(fobj)
        out=pair
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError,
            subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
        holds.append({"reason":"DIRECT_FRESH:"+type(exc).__name__+":"+str(exc)[:100]})
    return out,holds,reads,snapshot

def event_time(value):
    dt=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(dt.tzinfo is not None,"EVENT_TIME_ZONE")
    return dt.astimezone(timezone.utc)

def successor_cutoff():
    """Use the immutable first publication, never the working-tree timestamp."""
    if not G1_RESULT.is_file():return None
    read(G1_RESULT)
    commits=subprocess.check_output(
        ["git","log","--diff-filter=A","--format=%cI","HEAD","--",G1_RESULT.as_posix()],
        timeout=15,text=True).splitlines()
    need(len(commits)==1,"G1_PUBLICATION_TIME")
    return event_time(commits[0])

def current_intake_cutoff():
    """Prioritize the latest completed, published matched SURVIVE control.
    
    G1 remains the fallback for pre-R6B history. This changes discovery
    priority only; the R6C planner independently enforces publication time.
    """
    cutoff=successor_cutoff()
    g2_path=ROOT.parent/"HEREDITARY_CIVILIZATION_G2_R1"/"result.json"
    if not g2_path.is_file():
        return cutoff
    g2=read(g2_path)
    need(HEX.fullmatch(g2["sha256"]) and g2["authority"] is False
         and g2["production_promotion"] is False,"G2_INTAKE_BIND")
    control=ROOT.parent/"SURVIVE_FIXED_META_CONTROL_R6B"/g2["sha256"]/"result.json"
    if not control.is_file():
        return cutoff
    fixed=read(control)
    need(fixed["schema"]=="janus.survive.adaptive.plasticity.r6b_control.result"
         and fixed["source_g2"]==g2["sha256"] and fixed["matched_control"] is True
         and fixed["authority"] is False and fixed["production_promotion"] is False,
         "R6B_INTAKE_BIND")
    commits=subprocess.check_output(
        ["git","log","--diff-filter=A","--format=%H","HEAD","--",control.as_posix()],
        timeout=15,text=True).splitlines()
    need(len(commits)==1,"R6B_PUBLICATION_TIME")
    def git(*args):
        return subprocess.check_output(["git",*args],timeout=15,text=True).strip()
    need(git("rev-parse",commits[0]+":"+control.as_posix())==
         git("rev-parse","HEAD:"+control.as_posix()),"R6B_FROZEN_INTAKE_SOURCE")
    newest=event_time(git("show","-s","--format=%cI",commits[0]))
    need(cutoff is None or newest>=cutoff,"R6B_PUBLICATION_ORDER")
    # Once R6C is actually published, prefer later real data for the exchange.
    r6c_root=ROOT.parent/"SURVIVE_PARETO_R6C"/g2["sha256"]/fixed["sha256"]
    comparison=r6c_root/"comparison/result.json"
    if not comparison.is_file():return newest
    result=read(comparison);plan=read(r6c_root/"plan.json")
    need(result["schema"]=="janus.survive.r6c.fresh.result.v1"
         and result["source_g2"]==g2["sha256"] and result["plan"]==plan["sha256"]
         and result["authority"] is False and result["production_promotion"] is False,
         "R6C_INTAKE_BIND")
    ids=git("log","--diff-filter=A","--format=%H","HEAD","--",comparison.as_posix()).splitlines()
    need(len(ids)==1 and git("rev-parse",ids[0]+":"+comparison.as_posix())==
         git("rev-parse","HEAD:"+comparison.as_posix()),"R6C_INTAKE_FROZEN")
    later=event_time(git("show","-s","--format=%cI",ids[0]))
    need(later>=newest,"R6C_PUBLICATION_ORDER")
    r7_result=ROOT.parent/"SURVIVE_FRESH_PAIRED_R7"/g2["sha256"]/plan["sha256"]/"comparison"/"result.json"
    if r7_result.is_file():
        basis=r8_discovery_basis()
        need(basis is not None and basis["cutoff"]>=later,"R8_INTAKE_PUBLICATION_ORDER")
        return basis["cutoff"]
    return later

def success_probe_priority(item,old_roots,cutoff,last_probed):
    """Fair rotation among fresh unmatched failure families, before history.

    A permanently missing successful control must not occupy the read budget
    on every pass. Probe every comparable family in a priority tier before
    re-probing the same family. This is evidence discovery only.
    """
    key,fam=item
    failures=[v for v in fam["failure"] if v["root"] not in old_roots]
    successes=[v for v in fam["success"] if v["root"] not in old_roots]
    def fresh(v):
        return cutoff is not None and event_time(v["run_metadata"]["created_at"])>cutoff
    rf=[v for v in failures if fresh(v)]
    rs=[v for v in successes if fresh(v)]
    def compatible(a,b):
        return any(x["identity"]["head"]!=y["identity"]["head"] for x in a for y in b)
    return (not bool(rf),compatible(rf,rs),last_probed.get(key,0),
            not bool(failures),compatible(failures,successes),len(rs),len(successes),key)


def fresh_failure_controls(seen, ledger, cutoff, *, max_reads, history, read_api=gh_read, skip_probes=(), repository_scope=None, preferred_workflows=(), canonical_wide=False):
    """Reverse control discovery: fresh known success -> actual failure.
    
    One listing per probe, sharing the existing success-control read allowance.
    The P0 canonical pass can inspect the entire repository rather than a single
    workflow; every captured failure still requires its exact fresh control,
    distinct head, first attempt and independent run/job re-reads.
    Never induce failures, alter labels or admit training.
    """
    out, holds, reads, probe = [], [], 0, None
    if cutoff is None or max_reads < 4:
        return out, holds, reads, probe
    families = {}
    heads = set()
    for obj in seen.values():
        i = obj["identity"]
        if repository_scope is not None and i["repository"] != repository_scope:
            continue
        if event_time(obj["run_metadata"]["created_at"]) <= cutoff:
            continue
        heads.add((i["repository"], i["head"]))
        if i["attempt"] != 1:
            continue
        families.setdefault((i["repository"], i["workflow"]),
                            {"success": [], "failure": []})[obj["run_metadata"]["conclusion"]].append(obj)
    skipped = set(skip_probes)
    choices = [(key, fam) for key, fam in families.items() if fam["success"] and key not in skipped]
    if not choices:
        return out, holds, reads, probe
    # Keep the ordinary fair rotation; the P0 wide pass can choose a
    # productive family from the same single listing request.
    preferred = set(preferred_workflows)
    def priority(entry):
        key, fam = entry
        return (history.get(key, 0), key[1] not in preferred, bool(fam["failure"]),
                -len({o["identity"]["head"] for o in fam["success"]}), key)
    need(not canonical_wide or repository_scope == DIRECT_REPO, "G66_WIDE_CANONICAL_SCOPE")
    key, fam = min(choices, key=priority)
    repo, workflow = key
    probe = list(key)
    candidates = dict(choices) if canonical_wide else {key: fam}
    def get(endpoint):
        nonlocal reads
        need(reads < max_reads, "FRESH_FAILURE_READ_BUDGET")
        reads += 1
        return read_api(endpoint)
    try:
        filename = workflow.rsplit("/", 1)[-1]
        limit = 100 if canonical_wide else 30
        endpoint = (f"repos/{repo}/actions/runs" if canonical_wide else
                    f"repos/{repo}/actions/workflows/{filename}/runs")
        listing = get(f"{endpoint}?branch=main&status=failure&per_page={limit}")
        need(isinstance(listing, dict) and isinstance(listing.get("workflow_runs"), list)
             and len(listing["workflow_runs"]) <= limit, "FRESH_FAILURE_LIST")
        options = []
        for m in listing["workflow_runs"]:
            family_key = (repo, m.get("path"))
            if (family_key not in candidates or m.get("head_branch") != "main"
                or m.get("status") != "completed" or m.get("conclusion") != "failure"
                or m.get("run_attempt") != 1 or (m.get("repository") or {}).get("full_name") != repo
                or (m.get("head_repository") or {}).get("full_name") != repo
                or event_time(m["created_at"]) <= cutoff):
                continue
            row = {"repository": repo, "run_id": m["id"], "run_attempt": 1,
                   "head": m["head_sha"], "workflow": family_key[1],
                   "created_at": m["created_at"], "source_conclusion": "failure"}
            ident = identity(row)
            root = sha(ident)
            if root in seen or (repo, ident["head"]) in heads:
                continue
            family = candidates[family_key]
            controls = [o for o in family["success"] if o["identity"]["head"] != ident["head"]]
            if controls:
                control = min(controls, key=lambda o: (o["run_metadata"]["created_at"], o["root"]))
                options.append((priority((family_key, family)),
                                event_time(row["created_at"]), row["run_id"], root, row, control))
        if not options:
            return out, holds, reads, probe
        _, _, run, root, row, control = min(options, key=lambda v: v[:4])
        workflow = row["workflow"]
        probe = [repo, workflow]
        jobs = get(f"repos/{repo}/actions/runs/{run}/attempts/1/jobs?per_page=50")
        need(isinstance(jobs, dict) and isinstance(jobs.get("jobs"), list)
             and jobs.get("total_count") == len(jobs["jobs"]) and 0 < len(jobs["jobs"]) <= 50,
             "FRESH_FAILURE_JOBS")
        failed = []
        for job in jobs["jobs"]:
            if job.get("conclusion") != "failure":
                continue
            need(job.get("run_id") == run and job.get("status") == "completed", "FRESH_FAILURE_JOB")
            for step in job.get("steps") or []:
                if step.get("conclusion") == "failure":
                    need(step.get("status") == "completed", "FRESH_FAILURE_STEP")
                    failed.append({"job_id": job["id"], "job": short(job["name"]), "step": short(step["name"])})
        need(bool(failed), "FRESH_FAILURE_NO_STEP")
        row["job_observation"] = {"state": "OBSERVED", "run_attempt": 1, "steps": failed[:12]}
        provenance = {"manifest_sha256": sha(listing),
                      "discovery_reference": f"https://github.com/{repo}/actions/runs/{run}",
                      "first_jobs_observation_sha256": sha(jobs), "rubicon_selected": False,
                      "control_root": control["root"], "control_receipt": control["sha256"],
                      "policy": "FRESH_REVERSE_CONTROL_R1",
                      "listing_scope": "CANONICAL_REPOSITORY" if canonical_wide else "EXACT_WORKFLOW"}
        obj = capture(row, ledger, read_api=get, archive_provenance=provenance)
        validate_candidate(obj, root)
        out.append(obj)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError,
            subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        holds.append({"workflow": probe, "reason": "FRESH_REVERSE:" + type(exc).__name__ + ":" + str(exc)[:100]})
    return out, holds, reads, probe


def fresh_control_candidate(options, failures, *, cutoff, old_roots, seen_heads):
    """Select only source-bound fresh controls for a live successor.
    
    A November success cannot satisfy a December prospective split.
    Neither outcomes nor scores are invented; no change to the learning gate.
    """
    if cutoff is None:
        return None
    eligible=[v for v in failures if v["root"] not in old_roots
              and event_time(v["run_metadata"]["created_at"])>cutoff]
    if not eligible:
        return None
    heads={v["identity"]["head"] for v in eligible}
    earliest=min(event_time(v["run_metadata"]["created_at"]) for v in eligible)
    fresh=[]
    for v in options:
        ident=identity(v)
        need(v.get("source_conclusion")=="success","FRESH_CONTROL_LABEL")
        stamp=event_time(v["created_at"])
        if (stamp>cutoff and (ident["repository"],ident["head"]) not in seen_heads
            and any(h!=ident["head"] for h in heads)):
            fresh.append((stamp>=earliest,stamp,ident["run"],v))
    return min(fresh,key=lambda a:a[:3])[3] if fresh else None


def r6c_balance_bound(groups):
    """Necessary conditions only. Distinct counts cannot prove a temporal split."""
    paired = [v for v in groups.values()
              if any(a != b for a in v["success"]["heads"] for b in v["failure"]["heads"])]
    bound = {"matched_workflows":len(paired), "scope":"UPPER_BOUND_ONLY__NO_ADMISSION"}
    for label in ("failure", "success"):
        totals = {key:len(set().union(*(v[label][key] for v in paired)))
                  for key in ("roots","features","heads")}
        totals["at_least_missing"] = max(0, 6-min(totals.values()))
        bound[label] = totals
    return bound


@lru_cache(maxsize=1)
def r8_discovery_basis():
    """Read the same immutable R7 ancestry/cutoff/aliases as the actual R8 gate.

    This process only reads committed inputs. The cache is per invocation of
    intake and cannot turn a working-tree candidate into an admitted example.
    """
    need(subprocess.check_output(["git","rev-parse","--is-shallow-repository"],
                                 timeout=15,text=True).strip()=="false","R8_FULL_HISTORY_REQUIRED")
    from tools import conductor_survive_r8_admit as r8
    from tools import conductor_hereditary_civilization_r1 as g1
    from tools import conductor_hereditary_successor_r1 as g2
    from tools import conductor_closed_learning as lane
    parent=lane.published(g1.ROOT/"result.json")
    frozen=lane.published(g2.ROOT/"result.json")
    src=r8.source_context(parent,frozen)
    if src is None:
        return None
    history, _, _, historical, cutoff, _, dest, t=src
    _, q, *_=history
    old=lane.published(t.ROOT/"plan.json")
    t.check(old)
    aliases=r8.historical_compact_aliases(historical,t)
    return {"cutoff":cutoff,"context":q["inherited_context"],
            "old_roots":{r["root"] for r in historical}|{r["root"] for r in old["groups"]},
            "old_heads":{(r["identity"]["repository"],r["identity"]["head"]) for r in historical},
            "old_features":{r["feature_sha256"] for r in historical}|aliases,
            "plan_exists":(dest/"plan.json").is_file(),"intake":t}


def r8_routing_inventory(seen, basis, *, encode, inventory, digest=sha):
    """Necessary-condition routing witness; never builds a fit/held cohort.

    Match the R8 active window, compact representation, canonical first-attempt
    scope, historical aliases and conflict quarantine. New in-memory receipts
    contribute conservatively to routing ONLY; R8 still reads committed data.
    """
    context=basis["context"];cutoff=basis["cutoff"]
    canonical,conflicts=inventory(list(seen.values()),context)
    active=sorted(seen,key=lambda k:(event_time(seen[k]["run_metadata"]["created_at"]),k),
                  reverse=True)[:LIMIT]
    groups={};excluded={"old_source":0,"leak_or_scrub":0,"over_context":0,"old_feature":0,
                        "conflicting_feature":0,"noncanonical_or_retry":0,"before_cutoff":0}
    for root in active:
        obj=canonical.get(root)
        if obj is None:
            excluded["noncanonical_or_retry"]+=1;continue
        i=obj["identity"];label=obj["run_metadata"]["conclusion"]
        if i["repository"]!=DIRECT_REPO or type(i["attempt"]) is not int or i["attempt"]!=1:
            excluded["noncanonical_or_retry"]+=1;continue
        if event_time(obj["run_metadata"]["created_at"])<=cutoff:
            excluded["before_cutoff"]+=1;continue
        if root in basis["old_roots"] or (i["repository"],i["head"]) in basis["old_heads"]:
            excluded["old_source"]+=1;continue
        need(label in ("failure","success"),"R8_ROUTING_LABEL")
        key=(i["repository"],i["workflow"])
        for task in obj["tasks"]:
            if task["observed_target"]!=label:continue
            raw=task["input"]
            ids=encode(i["workflow"],raw["job"],raw["step"])
            if ids is None:
                excluded["leak_or_scrub"]+=1;continue
            if len(ids)>context:
                excluded["over_context"]+=1;continue
            feature=digest(ids)
            if feature in basis["old_features"]:
                excluded["old_feature"]+=1;continue
            if feature in conflicts:
                excluded["conflicting_feature"]+=1;continue
            entry=groups.setdefault(key,{k:{"roots":set(),"heads":set(),"features":set()}
                                         for k in ("success","failure")})[label]
            entry["roots"].add(root);entry["heads"].add((i["repository"],i["head"]))
            entry["features"].add(feature)
    families={k:{f:len(s) for f,s in v["failure"].items()} for k,v in groups.items()
              if v["failure"]["roots"]}
    success_only=sorted(k[1] for k,v in groups.items()
                        if v["success"]["roots"] and not v["failure"]["roots"])
    return {"families":families,"balance_bound":r6c_balance_bound(groups),"excluded":excluded,
            "encoding":"WORKFLOW_JOB_STEP_LOSSLESS_COMPACT_R2","context":context,
            "cutoff":cutoff.isoformat(),"target_phase":"R8","canonical_only":True,
            "preferred_failure_workflows":success_only,
            "scope":"EXACT_SOURCE_ENCODER_ONLY__NOT_COHORT_ADMISSION"}


def r8_fresh_failure_feasibility(seen, cutoff):
    from tools import conductor_hereditary_civilization_r1 as g1
    basis=r8_discovery_basis()
    need(basis is not None and cutoff==basis["cutoff"],"R8_ROUTING_CUTOFF")
    if basis["plan_exists"]:return None
    t=basis["intake"]
    return r8_routing_inventory(seen,basis,
        encode=lambda w,j,s:g1.encode_feature(w,j,s,t,g1.COMPACT_ENCODING)[0],
        inventory=lambda objects,context:g1.canonical_feature_inventory(objects,context,t,g1.COMPACT_ENCODING),
        digest=g1.lane.digest)


def r6c_fresh_failure_feasibility(seen, cutoff):
    """Use *the trainer's original encoder* to target missing real controls.

    No representation change, extra gradient, or selection by model loss.
    Do not let already excluded feature/parent roots occupy live control reads.
    Continue exact source feasibility after R6C into the unresolved R7 plan.
    None means there is no unresolved fresh-cohort target.
    """
    if cutoff is None:
        return None
    g2_path=ROOT.parent/"HEREDITARY_CIVILIZATION_G2_R1"/"result.json"
    if not g2_path.is_file():
        return None
    g2=read(g2_path)
    fixed_path=ROOT.parent/"SURVIVE_FIXED_META_CONTROL_R6B"/g2["sha256"]/"result.json"
    if not fixed_path.is_file():
        return None
    fixed=read(fixed_path)
    root=ROOT.parent/"SURVIVE_PARETO_R6C"/g2["sha256"]/fixed["sha256"]
    phase="R6C"; spent=[]
    if (root/"plan.json").is_file():
        comparison_path=root/"comparison/result.json"
        if not comparison_path.is_file():return None
        previous=read(root/"plan.json");comparison=read(comparison_path)
        need(comparison["schema"]=="janus.survive.r6c.fresh.result.v1"
             and comparison["plan"]==previous["sha256"] and comparison["source_g2"]==g2["sha256"]
             and comparison["authority"] is False and comparison["production_promotion"] is False,
             "FRESH_R7_PREDECESSOR")
        r7=ROOT.parent/"SURVIVE_FRESH_PAIRED_R7"/g2["sha256"]/previous["sha256"]
        if (r7/"plan.json").is_file():
            if (r7/"comparison"/"result.json").is_file():
                return r8_fresh_failure_feasibility(seen,cutoff)
            return None
        spent=[*previous["fit"],*previous["validation"],*previous["held"]]
        phase="R7"
    from tools import conductor_hereditary_civilization_r1 as g1
    from tools import conductor_live_experience_train_r1 as t
    p=read(g1.ROOT/"plan.json")
    q=read(g2_path.parent/"plan.json")
    old=read(t.ROOT/"plan.json")
    need(q["sha256"]==g2["plan"] and p["sha256"]==q["parent_plan"]
         and fixed["source_g2"]==g2["sha256"] and fixed["matched_control"] is True,
         "FRESH_FEASIBILITY_LINEAGE")
    past=[*p["train"],*p["held"],*q["train"],*q["held"],*spent]
    roots={r["root"] for r in past}|{r["root"] for r in old["groups"]}
    features={r["feature_sha256"] for r in past}
    heads={(r["identity"]["repository"],r["identity"]["head"]) for r in past}
    encoding=p.get("feature_encoding",g1.VERBOSE_ENCODING)
    context=q["inherited_context"]
    result={}
    groups={}
    excluded={"old_source":0,"leak_or_scrub":0,"over_context":0,"old_feature":0}
    for obj in seen.values():
        label=obj["run_metadata"]["conclusion"]
        if label not in ("failure","success") or event_time(obj["run_metadata"]["created_at"])<=cutoff:
            continue
        i=obj["identity"];family=(i["repository"],i["workflow"])
        if obj["root"] in roots or (i["repository"],i["head"]) in heads:
            if label=="failure":excluded["old_source"]+=1
            continue
        for task in obj["tasks"]:
            if task["observed_target"]!=label:continue
            z=task["input"]
            ids,_=g1.encode_feature(i["workflow"],z["job"],z["step"],t,encoding)
            if ids is None:
                if label=="failure":excluded["leak_or_scrub"]+=1
                continue
            if len(ids)>context:
                if label=="failure":excluded["over_context"]+=1
                continue
            digest=g1.lane.digest(ids)
            if digest in features:
                if label=="failure":excluded["old_feature"]+=1
                continue
            if family not in groups:
                groups[family]={key:{"heads":set(),"features":set(),"roots":set()}
                                for key in ("success","failure")}
            row=groups[family][label]
            row["heads"].add((i["repository"],i["head"]))
            row["features"].add(digest)
            row["roots"].add(obj["root"])
            if label!="failure":continue
            entry=result.setdefault(family,{"heads":set(),"features":set(),"roots":set()})
            entry["heads"].add(i["head"]);entry["features"].add(digest);entry["roots"].add(obj["root"])
    return {"families":{k:{field:len(values) for field,values in v.items()} for k,v in result.items()},
            "balance_bound":r6c_balance_bound(groups),
            "excluded":excluded,"encoding":encoding,"context":context,"target_phase":phase,
            "scope":"EXACT_SOURCE_ENCODER_ONLY__NOT_COHORT_ADMISSION"}


def g66_canonical_failure_inventory(seen, cutoff, *, encode, context):
    """Routing inventory, not a training cohort or an independent MAAT panel.

    Use exactly the existing native task encoding at G66's fixed context.
    Conflicting feature labels are quarantined in the inventory (both labels);
    repeated roots, heads and features are not counted as new abilities.
    The immutable archive is never rewritten or relabeled.
    """
    if cutoff is None:
        return None
    by_feature={}
    excluded={"external":0,"retry":0,"encoding":0,"historical_feature":0,"conflicting_feature":0}
    for root,obj in seen.items():
        ident=obj["identity"]
        if ident["repository"]!=DIRECT_REPO:
            excluded["external"]+=1
            continue
        if ident["attempt"]!=1:
            excluded["retry"]+=1
            continue
        fresh=event_time(obj["run_metadata"]["created_at"])>cutoff
        for task in obj["tasks"]:
            label=task["observed_target"]
            need(label in ("success","failure"),"G66_INVENTORY_LABEL")
            q=task["input"]
            ids=encode(ident["workflow"],q["job"],q["step"],context)
            if ids is None:
                excluded["encoding"]+=1
                continue
            key=sha(ids)
            entry=by_feature.setdefault(key,{"labels":set(),"old":False,"fresh":[]})
            entry["labels"].add(label)
            if not fresh:
                entry["old"]=True
            else:
                entry["fresh"].append((root,ident["head"],ident["workflow"]))
    clean={c:{"features":set(),"roots":set(),"heads":set(),"workflows":set()} for c in ("success","failure")}
    for key,entry in by_feature.items():
        if len(entry["labels"])!=1:
            excluded["conflicting_feature"]+=1
            continue
        if entry["old"]:
            excluded["historical_feature"]+=1
            continue
        label=next(iter(entry["labels"]))
        if not entry["fresh"]:continue
        v=clean[label];v["features"].add(key)
        for root,head,workflow in entry["fresh"]:
            v["roots"].add(root);v["heads"].add(head);v["workflows"].add(workflow)
    counts={label:{field:len(values) for field,values in group.items()}
            for label,group in clean.items()}
    failure=counts["failure"]
    # Discovery-only target, not a relaxation or addition to the G67 exam.
    need_more=(failure["features"]<6 or failure["heads"]<3 or failure["workflows"]<2)
    return {"scope":"G66_CANONICAL_ROUTING_ONLY__NOT_TRAINING_ADMISSION",
            "cutoff_utc":cutoff.isoformat(),"context":context,"counts":counts,
            "excluded":excluded,"distinct_encoded_features":len(by_feature),
            "prioritize_failure_discovery":need_more,
            "failure_workflows":sorted(clean["failure"]["workflows"]),
            "success_workflows":sorted(clean["success"]["workflows"]),
            "authority":False,"training_admitted":False,"independent_exam":False}


def g66_encoding_exclusion_audit(seen, cutoff, *, encode, compact_encode, explain_rejection, context):
    """Exact original-encoder exclusion accounting, compact representation shadow.
    Rows are not independent novel features. Never persist rejected text/secrets.
    """
    def bucket():
        return {"rows":0,"canonical_fit":0,"over_context":0,
                "invalid_parts":0,"leak_pattern":0,"secret_scrub":0,
                "compact_rescue":0,"compact_over_context":0,"compact_unavailable":0}
    by_age={age:{label:bucket() for label in ("success","failure")}
            for age in ("fresh","historical")}
    fresh_workflows={}
    for obj in seen.values():
        ident=obj["identity"]
        if ident["repository"]!=DIRECT_REPO or ident["attempt"]!=1:
            continue
        age="fresh" if event_time(obj["run_metadata"]["created_at"])>cutoff else "historical"
        for task in obj["tasks"]:
            label=task["observed_target"]
            need(label in ("success","failure"),"G66_AUDIT_LABEL")
            q=task["input"]
            args=(ident["workflow"],q["job"],q["step"])
            targets=[by_age[age][label]]
            if age=="fresh":
                family=fresh_workflows.setdefault(ident["workflow"],
                         {c:bucket() for c in ("success","failure")})
                targets.append(family[label])
            def count(key):
                for row in targets:
                    row[key]+=1
            count("rows")
            original=encode(*args,None)
            fixed=encode(*args,context)
            if original is None:
                need(fixed is None,"G66_AUDIT_ENCODER_MISMATCH")
                reason=explain_rejection(*args)
                need(reason in ("invalid_parts","leak_pattern","secret_scrub"),
                     "G66_AUDIT_UNKNOWN_ENCODING_REJECTION")
                count(reason)
                continue
            if len(original)<=context:
                need(fixed==original,"G66_AUDIT_ENCODER_MISMATCH")
                count("canonical_fit")
                continue
            need(fixed is None,"G66_AUDIT_ENCODER_MISMATCH")
            count("over_context")
            compact=compact_encode(*args,context)
            if compact is None:
                count("compact_unavailable")
            elif len(compact)<=context:
                count("compact_rescue")
            else:
                count("compact_over_context")
    rejected=0
    for group in by_age.values():
        for row in group.values():
            excluded=sum(row[k] for k in ("over_context","invalid_parts","leak_pattern","secret_scrub"))
            need(row["rows"]==row["canonical_fit"]+excluded,"G66_AUDIT_ROW_ACCOUNTING")
            need(row["over_context"]==sum(row[k] for k in
                 ("compact_rescue","compact_over_context","compact_unavailable")),
                 "G66_AUDIT_COMPACT_ACCOUNTING")
            rejected+=excluded
    return {"scope":"EXACT_CANONICAL_EXCLUSION_ACCOUNTING__COMPACT_RESEARCH_ONLY",
            "context":context,"excluded_encoding_total":rejected,
            "by_age":by_age,"fresh_workflows":fresh_workflows,
            "authority":False,"training_admitted":False,"independent_exam":False}


def g66_control_preference(report):
    """Uncovered canonical control families, without changing admission."""
    return sorted(set(report.get("success_workflows",()))-set(report.get("failure_workflows",())))


def g66_active_failure_inventory(seen, cutoff):
    """Bind the routing target without suppressing the other intake lanes."""
    if cutoff is None:return None
    try:
        from janus_model.extensions import generation67_proof as g67
        from tools import conductor_live_experience_train_r1 as t
        plan=g67.load_protocol()
        baseline=plan["baseline"]
        state=json.loads(Path(baseline["model_state_path"]).read_bytes())
        if (state.get("promotion_count")!=baseline["generation"]
            or state.get("checkpoint_sha256")!=baseline["checkpoint_sha256"]
            or state.get("config")!=baseline["configuration"]):
            return None
        checkpoint=Path(baseline["checkpoint_path"])
        need(t.filehash(checkpoint)==baseline["checkpoint_sha256"],"G66_INVENTORY_PARENT_SHA")
        report=g66_canonical_failure_inventory(seen,cutoff,encode=t.feature,
                                               context=baseline["configuration"]["context_length"])
        report["parent_checkpoint_sha256"]=baseline["checkpoint_sha256"]
        report["protocol_git_blob"]=g67.PROTOCOL_BLOB
        # Additive diagnostics: neither the canonical encoder nor MAAT changes.
        try:
            from tools import conductor_hereditary_civilization_r1 as g1
            def explain(workflow,job,step):
                parts=[workflow.rsplit("/",1)[-1],job,step]
                if any(not isinstance(x,str) or not x for x in parts):
                    return "invalid_parts"
                if any(t.corpus.scrub(x)!=x for x in parts):
                    return "secret_scrub"
                if any(t.LEAK.search(x) for x in parts):
                    return "leak_pattern"
                return None
            def compact(workflow,job,step,context):
                ids,_=g1.encode_feature(workflow,job,step,t,g1.COMPACT_ENCODING)
                return ids
            audit=g66_encoding_exclusion_audit(seen,cutoff,encode=t.feature,
                compact_encode=compact,explain_rejection=explain,context=report["context"])
            need(audit["excluded_encoding_total"]==report["excluded"]["encoding"],
                 "G66_AUDIT_CANONICAL_ACCOUNTING")
            def compact_bounded(workflow,job,step,context):
                ids=compact(workflow,job,step,context)
                return ids if ids is not None and len(ids)<=context else None
            audit["compact_shadow_inventory"]=g66_canonical_failure_inventory(
                seen,cutoff,encode=compact_bounded,context=report["context"])
            audit["compact_shadow_inventory"]["scope"]="LOSSLESS_COMPACT_SHADOW__NOT_CANONICAL_ADMISSION"
            audit["compact_encoding"]=g1.COMPACT_ENCODING
            report["encoding_exclusion_audit"]=audit
        except (ValueError,KeyError,TypeError,AttributeError,OSError,ImportError) as exc:
            # Optional diagnostics fail closed without blocking canonical intake.
            report["encoding_exclusion_audit"]={"scope":"G66_ENCODING_AUDIT_HOLD",
                "reason":type(exc).__name__,"training_admitted":False,
                "authority":False,"independent_exam":False}
        return report
    except (ValueError,KeyError,TypeError,AttributeError,OSError,ImportError) as exc:
        return {"scope":"G66_ROUTING_HOLD_UNVERIFIED_INPUT",
                "reason":type(exc).__name__+":"+str(exc)[:100],
                "prioritize_failure_discovery":False,"authority":False,
                "training_admitted":False,"independent_exam":False}


def reverse_probe_allowance(feasibility, budget):
    """Redistribute, never enlarge, the shared success/control read budget.

    A failure capture needs one list, one first-attempt jobs read and two
    custody reads. Use as many complete capture opportunities as the
    verified *necessary-condition* deficit warrants; keep forward room
    when successful controls are themselves deficient. A bound is not a
    pass or a guarantee of temporal feasibility.
    """
    need(type(budget) is int and 0 <= budget <= SUCCESS_READ_LIMIT, "REVERSE_SHARED_BUDGET")
    baseline = min(4, budget)
    if feasibility is None:
        return baseline
    bound = feasibility["balance_bound"]
    failure = bound["failure"]["at_least_missing"]
    success = bound["success"]["at_least_missing"]
    need(type(failure) is int and type(success) is int and
         0 <= failure <= 6 and 0 <= success <= 6, "REVERSE_DEFICIT")
    if failure <= success:
        return baseline
    # A forward success capture costs three reads. Retain that opportunity
    # if successes are scarce or fewer than two workflows are matched.
    reserve = 3 if success or bound["matched_workflows"] < 2 else 0
    return max(baseline, min(budget - reserve, 4 * failure))


def adaptive_reverse_controls(seen, ledger, cutoff, *, history, feasibility,
                              budget=SUCCESS_READ_LIMIT, read_api=gh_read,
                              assess=None, initial_skip_probes=()):
    """Rotate across distinct real workflow families using actual read cost.

    The working view only deduplicates candidates within this intake.
    Original receipt persistence and all training gates stay in main().
    No failed run is manufactured, and no model loss guides discovery.
    """
    if assess is None:
        assess = r6c_fresh_failure_feasibility
    allowance = reverse_probe_allowance(feasibility, budget)
    working = dict(seen)
    outputs, holds, probes = [], [], []
    reads = 0
    current = feasibility
    canonical_r8=bool(feasibility and feasibility.get("target_phase")=="R8")
    while allowance - reads >= 4:
        out, blocked, used, probe = fresh_failure_controls(
            working, ledger, cutoff, max_reads=min(4, allowance - reads),
            history=history, read_api=read_api,
            skip_probes={tuple(x) for x in probes}|{tuple(x) for x in initial_skip_probes},
            repository_scope=DIRECT_REPO if canonical_r8 else None,
            canonical_wide=canonical_r8,
            preferred_workflows=current.get("preferred_failure_workflows",()) if canonical_r8 and current else ())
        need(type(used) is int and 0 <= used <= 4 and reads + used <= allowance,
             "REVERSE_SWEEP_READ_BUDGET")
        reads += used
        holds.extend(blocked)
        if probe is None:
            need(not out and used == 0, "REVERSE_SWEEP_NO_PROBE")
            break
        need(tuple(probe) not in {tuple(x) for x in probes}|{tuple(x) for x in initial_skip_probes},
             "REVERSE_SWEEP_DUPLICATE_PROBE")
        probes.append(probe)
        for obj in out:
            root = obj["root"]
            need(root not in working, "REVERSE_SWEEP_DUPLICATE")
            working[root] = obj
            outputs.append(obj)
        # Reassess only when intake actually changed. As soon as the
        # imbalance closes, spend the remaining shared budget forward.
        if out and current is not None:
            current = assess(working, cutoff)
            if current is None or (current["balance_bound"]["failure"]["at_least_missing"]
                                   <= current["balance_bound"]["success"]["at_least_missing"]):
                break
    return outputs, holds, reads, probes, allowance


def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    ledger=read(SOURCE)
    rows=source_pool(ledger)
    cutoff=current_intake_cutoff()
    if cutoff is not None:
        rows=sorted(rows,key=lambda item:(event_time(item[0]['created_at'])<=cutoff,
                                         event_time(item[0]['created_at'])))
    existing=list((ROOT/"candidates").glob("*.json"))  # Immutable archive: no lifetime candidate cap.
    seen={}
    for p in sorted(existing):
        need(HEX.fullmatch(p.stem),"FILENAME")
        obj=read(p);validate_candidate(obj,p.stem);seen[p.stem]=obj
    new=[];holds=[];reads=0
    for row,source_ledger in rows:
        try:
            root=sha(identity(row))
            if root in seen:continue
            if reads+2>READ_LIMIT:break
            reads+=2
            obj=capture(row,source_ledger);validate_candidate(obj,root)
            put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError) as exc:
            holds.append({"source_id":row.get("id") if isinstance(row,dict) else None,"reason":type(exc).__name__+":"+str(exc)[:100]})
    # Fair composition of existing PAGUME and direct local fallback. Both
    # share the original eight archival reads, never an extra provider budget.
    prior_path=ROOT/"latest.json"
    prior=read(prior_path) if prior_path.is_file() else {}
    turn=prior.get("fresh_source_next","DIRECT")
    need(turn in ("DIRECT","PAGUME"),"FRESH_SOURCE_TURN")
    direct_reads=pagume_reads=0
    direct_snapshot=pagume_snapshot=None
    direct_new=[];pagume_new=[];pagume_probes=[]
    for method in (turn,"PAGUME" if turn=="DIRECT" else "DIRECT"):
        remaining=ARCHIVE_READ_LIMIT-direct_reads-pagume_reads
        if method=="DIRECT":
            candidates,blocked,direct_reads,direct_snapshot=direct_fresh_pairs(
                seen,ledger,cutoff,max_reads=remaining,prior_workflows={v["workflow"] for v in
                    (prior.get("direct_fresh_last_probe") or prior.get("direct_fresh_snapshot") or {}).get("control_lists",[])})
            bucket=direct_new
        else:
            candidates,blocked,pagume_reads,pagume_probes,pagume_snapshot=pagume_rows(
                seen,ledger,cutoff,prior.get("pagume_probes",[]),max_reads=remaining)
            bucket=pagume_new
        holds.extend(blocked)
        for obj in candidates:
            root=obj["root"]
            if root in seen:continue
            put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root);bucket.append(root)
    next_turn="PAGUME" if turn=="DIRECT" else "DIRECT"
    prior_fleet=prior.get("fleet_discovery",{}) if prior.get("control_probe_cutoff")==(
        cutoff.isoformat() if cutoff is not None else None) else {}
    active = pagume_snapshot if pagume_snapshot and r6c_fresh_failure_feasibility({},cutoff) is not None else None
    fleet,fleet_audit=fleet_failures(seen,ledger,cutoff,active,prior_fleet,
                                    max_reads=READ_LIMIT-reads)
    reads+=fleet_audit["reads"]
    holds.extend(fleet_audit["holds"])
    for obj in fleet:
        root=obj["root"]
        need(root not in seen,"FLEET_DUPLICATE")
        put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root)
    # Discover controls for all verified failure families, not just the
    # rotating current RUBICON selection. Prioritize unmatched families and
    # rotate equal-priority probes using the previous durable intake receipt.
    success_reads=0;success_new=[];control_probes=[]
    families={}
    for obj in seen.values():
        i=obj["identity"];key=(i["repository"],i["workflow"])
        fam=families.setdefault(key,{"success":[],"failure":[]})
        fam[obj["run_metadata"]["conclusion"]].append(obj)
    prior_path=ROOT/"latest.json"
    previous_probes=set()
    probe_epoch=1
    last_probed={}
    cutoff_text=cutoff.isoformat() if cutoff is not None else None
    if prior_path.is_file():
        previous=read(prior_path)
        need(previous["schema"]=="janus.live_experience.intake.r1","PRIOR_INTAKE")
        previous_probes={tuple(v) for v in previous.get("control_probes",[])}
        if previous.get("control_probe_cutoff")==cutoff_text:
            prior_epoch=previous.get("control_probe_epoch",0)
            history=previous.get("control_probe_history",[])
            need(type(prior_epoch) is int and prior_epoch>=0 and isinstance(history,list)
                 and len(history)<=LIMIT,"CONTROL_PROBE_HISTORY")
            for rec in history:
                k=tuple(rec["key"]);v=rec["epoch"]
                need(len(k)==2 and k not in last_probed and type(v) is int
                     and 1<=v<=prior_epoch,"CONTROL_PROBE_HISTORY_ROW")
                if k in families:last_probed[k]=v
            probe_epoch=prior_epoch+1
        else:
            # Last report predates the durable rotation or starts a new epoch.
            last_probed={k:1 for k in previous_probes if k in families}
            probe_epoch=2
    # Only exclude historical trainer roots for priority; never delete them.
    old_roots=set()
    prior_plan=ROOT.parent/"LIVE_EXPERIENCE_TRAIN_R1"/"plan.json"
    if prior_plan.is_file():
        previous_training=read(prior_plan)
        old_roots={g["root"] for g in previous_training["groups"]}
    def fresh(value):
        return cutoff is not None and event_time(value)>cutoff
    # Recover the other direction as well: a fresh success-only workflow may
    # have an observed failure missing from RUBICON's rotating failure ledger.
    # Its actual reads are charged to the unchanged SUCCESS_READ_LIMIT.
    reverse_history={}
    if prior.get("control_probe_cutoff")==cutoff_text:
        for rec in prior.get("reverse_control_history",[]):
            key=tuple(rec["key"]);epoch=rec["epoch"]
            need(len(key)==2 and key not in reverse_history and type(epoch) is int
                 and 1<=epoch<probe_epoch,"REVERSE_CONTROL_HISTORY")
            if key in families:reverse_history[key]=epoch
    # Reuse the precise existing encoder and source gates before assigning
    # the shared control budget. Failed control deficit, not queue size,
    # determines the reverse search aperture.
    # P0: reserve at most one complete canonical reverse capture inside the
    # old shared 12-read allowance. Remaining actual budget still serves R6C/R7.
    # No new workflow, synthetic failure, task admission, or budget expansion.
    g66_before=g66_active_failure_inventory(seen,cutoff)
    p0_reverse=[];p0_holds=[];p0_reads=0;p0_probe=None
    if g66_before is not None and g66_before["prioritize_failure_discovery"]:
        p0_reverse,p0_holds,p0_reads,p0_probe=fresh_failure_controls(
            seen,ledger,cutoff,max_reads=4,history=reverse_history,
            repository_scope=DIRECT_REPO,preferred_workflows=g66_control_preference(g66_before),
            canonical_wide=True)
    need(0<=p0_reads<=4,"G66_REVERSE_READ_BUDGET")
    p0_probes=[p0_probe] if p0_probe is not None else []
    working=dict(seen)
    for obj in p0_reverse:
        need(obj["root"] not in working and obj["identity"]["repository"]==DIRECT_REPO,
             "G66_REVERSE_CANONICAL_ROOT")
        working[obj["root"]]=obj
    reverse_before=r6c_fresh_failure_feasibility(working,cutoff)
    reverse,reverse_holds,reverse_reads,reverse_probes,reverse_allowance=adaptive_reverse_controls(
        working,ledger,cutoff,history=reverse_history,feasibility=reverse_before,
        budget=SUCCESS_READ_LIMIT-p0_reads,initial_skip_probes=p0_probes)
    reverse=p0_reverse+reverse
    reverse_holds=p0_holds+reverse_holds
    reverse_reads+=p0_reads
    reverse_probes=p0_probes+reverse_probes
    reverse_allowance+=p0_reads
    need(reverse_reads<=SUCCESS_READ_LIMIT and reverse_allowance<=SUCCESS_READ_LIMIT,
         "G66_SHARED_REVERSE_READ_BUDGET")
    success_reads+=reverse_reads
    holds.extend(reverse_holds)
    reverse_new=[]
    reverse_probe=reverse_probes[-1] if reverse_probes else None
    for probe in reverse_probes:
        reverse_history[tuple(probe)]=probe_epoch
    for obj in reverse:
        root=obj["root"]
        need(root not in seen,"REVERSE_DUPLICATE")
        put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root);reverse_new.append(root)
        i=obj["identity"];key=(i["repository"],i["workflow"])
        families[key]["failure"].append(obj)
    feasibility=r6c_fresh_failure_feasibility(seen,cutoff)
    fresh_only=feasibility is not None
    viable_families=feasibility["families"] if fresh_only else {}
    fresh_control_misses=[];deferred_families=[]
    def control_priority(item):
        key,_=item
        return (fresh_only and key not in viable_families,
                *success_probe_priority(item,old_roots,cutoff,last_probed))
    for key,fam in sorted(families.items(),key=control_priority):
        if not fam["failure"]:continue
        if fresh_only and key not in viable_families:
            deferred_families.append(list(key));continue
        if success_reads+3>SUCCESS_READ_LIMIT:break
        try:
            control_probes.append(list(key))
            last_probed[key]=probe_epoch
            # This hint has already been verified and stored; capture still
            # independently re-reads exact run and attempt jobs.
            f=max(fam["failure"],key=lambda v:v["run_metadata"]["created_at"])
            i=f["identity"]
            row={"repository":i["repository"],"workflow":i["workflow"],
                 "run_id":i["run"],"run_attempt":i["attempt"],"head":i["head"]}
            success_reads+=1
            failure_heads={v["identity"]["head"] for v in fam["failure"]
                           if v["root"] not in old_roots}
            if not failure_heads:
                failure_heads={v["identity"]["head"] for v in fam["failure"]}
            used_heads={v["identity"]["head"] for v in fam["success"]}
            options=[v for v in success_rows(row) if sha(identity(v)) not in seen
                     and (not (feasibility and feasibility.get("target_phase")=="R8")
                          or (v["repository"]==DIRECT_REPO and v["run_attempt"]==1))
                     and v["head"] not in used_heads
                     and any(h!=v["head"] for h in failure_heads)]
            if fresh_only:
                seen_heads={(o["identity"]["repository"],o["identity"]["head"]) for o in seen.values()
                            if fresh(o["run_metadata"]["created_at"])}
                candidate=fresh_control_candidate(options,fam["failure"],cutoff=cutoff,
                                                   old_roots=old_roots,seen_heads=seen_heads)
                if candidate is None:
                    fresh_control_misses.append(list(key))
                    continue
                root=sha(identity(candidate));success_reads+=2
                obj=capture(candidate,ledger);validate_candidate(obj,root)
                put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root);success_new.append(root)
                continue
            if not options:continue
            # Prefer a genuine success before the earliest unused failure:
            # recent success-only queues cannot repair temporal imbalance.
            earliest=min(v["run_metadata"]["created_at"] for v in fam["failure"]
                         if v["root"] not in old_roots) if any(
                         v["root"] not in old_roots for v in fam["failure"]) else f["run_metadata"]["created_at"]
            # Prefer post-publication controls only for genuine fresh failure
            # families. Historical controls remain available for other lanes.
            recent_failure_heads={v['identity']['head'] for v in fam['failure']
                                  if v['root'] not in old_roots and fresh(v['run_metadata']['created_at'])}
            recent=[v for v in options if fresh(v['created_at'])
                    and any(v['head']!=h for h in recent_failure_heads)]
            pool=recent or options
            candidate=sorted(pool,key=lambda v:(v["created_at"]>=earliest,v["created_at"],v["run_id"]))[0]
            root=sha(identity(candidate))
            success_reads+=2
            obj=capture(candidate,ledger);validate_candidate(obj,root)
            put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj
            new.append(root);success_new.append(root)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError) as exc:
            holds.append({"workflow":list(key),"reason":"SUCCESS_CONTROL:"+type(exc).__name__+":"+str(exc)[:100]})
    archive,archive_holds,archive_reads=archive_rows(seen,ledger,max_reads=ARCHIVE_READ_LIMIT-pagume_reads-direct_reads)
    archive_new=[]
    holds.extend(archive_holds)
    for obj in archive:
        root=obj["root"]
        if root in seen:continue
        put(ROOT/"candidates"/(root+".json"),obj);seen[root]=obj;new.append(root);archive_new.append(root)
    # Retain every verified receipt on disk. Rotate the admission view to the
    # newest real runs, so old receipts cannot starve fresh R8 cohorts.
    active_roots=sorted(seen,key=lambda k:(event_time(seen[k]["run_metadata"]["created_at"]),k),reverse=True)[:LIMIT]
    refs=[{"root":k,"receipt_sha256":seen[k]["sha256"],"tasks":len(seen[k]["tasks"]),"repository":seen[k]["identity"]["repository"],"run":seen[k]["identity"]["run"]} for k in sorted(active_roots)]
    freshness={"cutoff":cutoff.isoformat() if cutoff is not None else None,
               "groups":sum(fresh(v["run_metadata"]["created_at"]) for v in seen.values()),
               "new_groups":sum(fresh(seen[k]["run_metadata"]["created_at"]) for k in new),
               "success":sum(fresh(v["run_metadata"]["created_at"]) and v["run_metadata"]["conclusion"]=="success" for v in seen.values()),
               "failure":sum(fresh(v["run_metadata"]["created_at"]) and v["run_metadata"]["conclusion"]=="failure" for v in seen.values()),
               "scope":"CANDIDATES_ONLY_NOT_ADMITTED"}
    contextual=[v for v in seen.values() if v.get("preexecution_context") is not None]
    context_coverage={"groups":len(contextual),
                      "fresh_groups":sum(fresh(v["run_metadata"]["created_at"]) for v in contextual),
                      "new_groups":sum(seen[k].get("preexecution_context") is not None for k in new),
                      "scope":"PROVENANCE_ONLY__NO_TRAINER_INPUT_OR_ADMISSION_CHANGE"}
    # ARCUS calendar coordinates of a real reverified source; never trainer labels.
    from janus_model.extensions.arcus_aethiopicus import project as aethiopicus
    calendar_projection=None
    if seen:
        latest_source=max(seen.values(),key=lambda v:(event_time(v["run_metadata"]["created_at"]),v["root"]))
        calendar_projection={"root":latest_source["root"],"receipt_sha256":latest_source["sha256"],
                             "projection":aethiopicus(latest_source["run_metadata"]["created_at"])}
    feasibility_report=None
    if feasibility is not None:
        # Include controls captured in THIS intake. Admission still uses the
        # committed snapshot via g1.source_rows on the following cycle.
        feasibility=r6c_fresh_failure_feasibility(seen,cutoff)
        feasibility_report={**feasibility,"families":[{"key":list(k),**v}
                            for k,v in sorted(feasibility["families"].items())]}
    g66_after=g66_active_failure_inventory(seen,cutoff)
    report=seal({"g66_canonical_failure_inventory":{"before":g66_before,"after":g66_after,
                 "canonical_reverse_reads":p0_reads,"canonical_reverse_probe":p0_probe,
                 "canonical_new_roots":[obj["root"] for obj in p0_reverse]},
                 "fleet_discovery":fleet_audit,"failure_read_budget_used":reads,
                 "fresh_control_only":fresh_only,"fresh_control_misses":fresh_control_misses,
                 "historical_control_deferred_families":deferred_families,
                 "fresh_failure_feasibility":feasibility_report,"calendar_projection":calendar_projection,"context_coverage":context_coverage,"freshness":freshness,"schema":"janus.live_experience.intake.r1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"rubicon_receipt":ledger["sha256"],"source_pool_groups":len(rows),"roots":refs,"new_roots":new,"holds":holds,"network_read_budget_used":reads+success_reads+archive_reads+pagume_reads+direct_reads,"archive_read_budget_used":archive_reads+pagume_reads+direct_reads,"direct_fresh_read_budget_used":direct_reads,"direct_fresh_new_roots":direct_new,"direct_fresh_snapshot":direct_snapshot,"direct_fresh_last_probe":direct_snapshot or prior.get("direct_fresh_last_probe"),"fresh_source_turn":turn,"fresh_source_next":next_turn,"pagume_read_budget_used":pagume_reads,"pagume_new_roots":pagume_new,"pagume_probes":pagume_probes,"pagume_snapshot":pagume_snapshot,"archive_new_roots":archive_new,"success_read_budget_used":success_reads,"reverse_control_read_budget_used":reverse_reads,"reverse_control_new_roots":reverse_new,"reverse_control_probe":reverse_probe,"reverse_control_probes":reverse_probes,"reverse_control_budget_allocated":reverse_allowance,"reverse_control_balance_before":reverse_before["balance_bound"] if reverse_before is not None else None,"reverse_control_history":[{"key":list(k),"epoch":v} for k,v in sorted(reverse_history.items())],"success_new_roots":success_new,"control_probes":control_probes,"control_probe_cutoff":cutoff_text,"control_probe_epoch":probe_epoch,"control_probe_history":[{"key":list(k),"epoch":v} for k,v in sorted(last_probed.items())],"control_policy":"EXACT_WORKFLOW_DISTINCT_HEAD_TEMPORAL_CONTROL_R8_ADAPTIVE_REVERSE_APERTURE","success_groups":sum(v["run_metadata"]["conclusion"]=="success" for v in seen.values()),"failure_groups":sum(v["run_metadata"]["conclusion"]=="failure" for v in seen.values()),"candidate_groups":len(refs),"candidate_capacity":LIMIT,"capacity_remaining":max(0,LIMIT-len(refs)),"archived_candidate_groups":len(seen),"admission_window":"NEWEST_VERIFIED_RUNS__ARCHIVE_IMMUTABLE","candidate_tasks":sum(x["tasks"] for x in refs),"status":"TASK_CANDIDATES_READY__INDEPENDENT_ADMISSION_HOLD" if refs else "HOLD_NO_VERIFIED_CANDIDATES","training_admitted":False,"independent_exam":False,"gradient_updates_new":0,"complete_cycles_credited":0,"authority":False,"gs_delta":0})
    put(ROOT/(report["run"]+"-"+report["attempt"]+".json"),report)
    latest=ROOT/"latest.json"
    tmp=latest.with_suffix(".tmp");tmp.write_text(json.dumps(report,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n");tmp.replace(latest)
    print("LIVE_EXPERIENCE_R1",json.dumps({k:report[k] for k in ("status","candidate_groups","candidate_tasks","new_roots","holds","sha256")},sort_keys=True),flush=True)

if __name__=="__main__":main()
