"""Federated index of verified per-attempt temporal graphs.
No global wall-clock ordering, promotion, dispatch, or neural-weight fusion.
"""
import argparse,collections,json,re,subprocess
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions import living_timeline as l
from janus_model.extensions import native_continuity as c
SCHEMA="janus.temporal.omnipresence.v1"
MAX_ATTEMPTS=4096
MAX_INDEX=24_000_000
PAIR_FILES={"first/latest.json","first/latest-receipt.json","final/latest.json","final/latest-receipt.json"}
def exact_git_file(repo,commit,path,expected):
    if not isinstance(commit,str) or not re.fullmatch("[0-9a-f]{40}",commit):return False
    try:
        spec=commit+":"+path
        size=int(subprocess.check_output(["git","-C",str(repo),"cat-file","-s",spec],stderr=subprocess.DEVNULL))
        if not 0<size<=16_000_000:return False
        raw=subprocess.check_output(["git","-C",str(repo),"show",spec],stderr=subprocess.DEVNULL)
        return len(raw)==size and __import__("hashlib").sha256(raw).hexdigest()==expected
    except (OSError,ValueError,subprocess.CalledProcessError):return False
def read_attempt(path,scope,repo):
    if scope not in ("LIVE_ARCHIVE","HISTORICAL_EXAM"):raise ValueError("SCOPE")
    r=l.verify_bundle(path);graph=t.load(path/"journal.json",r["journal_tip"])
    if path.parent.name!=r["run"] or path.name!=r["attempt"] or not re.fullmatch("[0-9]{1,20}",r["run"]) or not re.fullmatch("[0-9]{1,10}",r["attempt"]):raise ValueError("ATTEMPT_PATH")
    a=r["first_receipt"];b=r["final_receipt"];resume=r["resume"]
    ar=t.checkpoint_reference(a,a["sha256"]);br=t.checkpoint_reference(b,b["sha256"])
    if not t.verified(resume) or a["identity_sha256"]!=b["identity_sha256"] or not 0<a["step"]<b["step"]==b["target"] or resume["first_receipt"]!=a["sha256"] or resume["final_receipt"]!=b["sha256"] or resume["resumed_from"]!=a["step"] or resume["new_steps"]!=b["step"]-a["step"] or resume["gate"] not in ("PROMOTED","REJECTED"):raise ValueError("RECEIPT_LINEAGE")
    x,y,z=[graph.by_id[r[k]] for k in ("first","restored","final")]
    origin=f"native/{r['run']}/{r['attempt']}"
    if [(v["op"],v["key"]) for v in (x,y,z)]!=[("GENESIS",origin+"/saved"),("FORK",origin+"/restored"),("ADVANCE",origin+"/completed")]:raise ValueError("GRAPH_BINDING")
    if x["data"]!={**ar,"parents":[]} or y["data"]!={"parents":[x["id"]],"checkpoint_sha256":a["manifest_sha256"],"evidence_sha256":resume["sha256"],"outcome":"OBSERVED"} or z["data"]!={**br,"parents":[y["id"]]}:raise ValueError("GRAPH_DATA")
    payload="RECEIPT_ONLY"
    if (path/"payload-pair.json").exists():
        pair=l.read_json(path/"payload-pair.json")
        if not t.verified(pair) or pair.get("schema")!="janus.temporal.payload.pair.v1" or set(pair["files"])!=PAIR_FILES:raise ValueError("PAIR")
        for name,digest in pair["files"].items():
            f=path/name
            if f.is_symlink() or not f.is_file() or c.filehash(f)!=digest:raise ValueError("PAIR_HASH")
        ra,ma,ta,_=l.snapshot(path/"first");rb,mb,tb,_=l.snapshot(path/"final")
        if ra!=a or rb!=b or ma["identity"]!=mb["identity"] or ta!=tb[:len(ta)]:raise ValueError("PAIR_PREFIX")
        payload="VERIFIED_PAYLOAD_PAIR"
    parent=r["parent_checkpoint_sha256"]
    if parent is not None:t.sha(parent)
    promotion=None;claim="NOT_ESTABLISHED"
    training=path/"training.json"
    if training.exists():
        tr=l.read_json(training,2_000_000)
        if c.filehash(training)!=resume["training_receipt_sha256"] or tr.get("status")!=resume["gate"] or tr.get("parent_checkpoint_sha256")!=parent or (tr.get("continuity") or {}).get("receipt")!=b:raise ValueError("TRAINING_RECEIPT")
        if tr["status"]=="PROMOTED":
            promotion=t.sha(tr["candidate_checkpoint_sha256"]);claim="REPORTED_PROMOTED"
            if scope=="LIVE_ARCHIVE" and (path/"persist-guard.json").exists():
                g=l.read_json(path/"persist-guard.json",65536)
                commit=g.get("persisted_head")
                if g.get("status")=="TRAINING_LINEAGE_PERSISTED" and g.get("training_lineage_persisted") is True and exact_git_file(repo,commit,f"janus_model/receipts/training-{r['run']}.json",resume["training_receipt_sha256"]) and exact_git_file(repo,commit,"janus_model/checkpoints/promoted.pt",promotion):claim="GIT_VERIFIED_PROMOTED"
    return {"run":r["run"],"attempt":r["attempt"],"scope":scope,"journal_tip":graph.tip,"receipt_sha256":r["sha256"],"parent_checkpoint_sha256":parent,"candidate_checkpoint_sha256":promotion,"promotion_evidence":claim,"gate":resume["gate"],"payload":payload,"steps":b["step"],"resumed_from":a["step"],"states":[{"id":v["id"],"epoch":v["value"]["epoch"],"branch":v["value"]["branch"],"parents":v["value"]["parents"],"checkpoint_sha256":v["value"]["checkpoint_sha256"],"evidence_sha256":v["value"]["evidence_sha256"]} for v in (x,y,z)],"activation_authority":False}
def index(rows,source_commit):
    if len(rows)>MAX_ATTEMPTS:raise ValueError("SEGMENT_REQUIRED")
    attempts={};states={};groups=collections.defaultdict(list);outputs=collections.defaultdict(list)
    for a in rows:
        k=a["run"]+"/"+a["attempt"]
        if k in attempts:
            if attempts[k]!=a:raise ValueError("ATTEMPT_CONFLICT")
            continue
        attempts[k]=a
        for s in a["states"]:
            if s["id"] in states:raise ValueError("STATE_COLLISION")
            states[s["id"]]={"attempt":k,**s}
        if a["parent_checkpoint_sha256"]:groups[a["parent_checkpoint_sha256"]].append(k)
        if a["promotion_evidence"]=="GIT_VERIFIED_PROMOTED":outputs[a["candidate_checkpoint_sha256"]].append(k)
    related=[];matches=[]
    for parent,keys in sorted(groups.items()):
        if len(keys)>1:related.append({"checkpoint_sha256":parent,"attempts":sorted(keys),"relation":"SHARED_INPUT_WEIGHTS_NOT_CAUSAL_ORDER"})
        for dst in sorted(keys):
            for src in sorted(outputs.get(parent,[])):
                if src!=dst:matches.append({"from":src,"to":dst,"checkpoint_sha256":parent,"relation":"EXACT_PROMOTED_WEIGHT_IDENTITY_MATCH_NOT_FULL_STATE_CAUSAL_PROOF"})
    summary={"attempts":len(attempts),"live_attempts":sum(a["scope"]=="LIVE_ARCHIVE" for a in attempts.values()),"exam_attempts":sum(a["scope"]=="HISTORICAL_EXAM" for a in attempts.values()),"states":len(states),"verified_payload_pairs":sum(a["payload"]=="VERIFIED_PAYLOAD_PAIR" for a in attempts.values()),"rejected_attempts":sum(a["gate"]=="REJECTED" for a in attempts.values()),"shared_parent_groups":len(related),"weight_identity_matches":len(matches),"verified_promotions":sum(a["promotion_evidence"]=="GIT_VERIFIED_PROMOTED" for a in attempts.values()),"global_epoch_claim":False,"activation_authority":False}
    return t.seal({"schema":SCHEMA,"source_commit":source_commit,"summary":summary,"attempts":attempts,"states":states,"shared_parent_groups":related,"weight_identity_matches":matches})
def collect(root,scope,repo):
    if not root.exists():return []
    if root.is_symlink():raise ValueError("ROOT_SYMLINK")
    out=[]
    for run in sorted(root.iterdir()):
        if not run.is_dir() or run.is_symlink() or not re.fullmatch("[0-9]{1,20}",run.name):continue
        for a in sorted(run.iterdir()):
            if not a.is_dir() or a.is_symlink() or not re.fullmatch("[0-9]{1,10}",a.name):continue
            out.append(read_attempt(a,scope,repo))
            if len(out)>MAX_ATTEMPTS:raise ValueError("SEGMENT_REQUIRED")
    return out
def locate(doc,state):
    t.sha(state)
    if not t.verified(doc) or doc.get("schema")!=SCHEMA:raise ValueError("INDEX_SEAL")
    s=doc["states"][state];a=doc["attempts"][s["attempt"]]
    # Both saved and restored address refer to the first checkpoint; final to final.
    role="final" if state==a["states"][-1]["id"] else "first"
    return {"state":s,"scope":a["scope"],"attempt":s["attempt"],"role":role,"availability":a["payload"],"restore_authority":False,"runtime_compatibility":"NOT_EVALUATED"}
# R1.3: one observation-only projection of the existing four time views.
# The previous index, journal, persistence keys and promotion gates remain unchanged.
FOUR_SCHEMA = "janus.temporal.omnipresence.four_views.r1"
FRESH_AFTER = "2026-12-28T22:36:20Z"
REPO = "Hawkar-usls/Janus-Demiurge"
MAX_FOUR_ATTEMPTS = 6

def _utc(value):
    from datetime import datetime, timedelta
    if not isinstance(value, str):
        raise ValueError("CLOCK_TYPE")
    x = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if x.utcoffset() != timedelta(0):
        raise ValueError("CLOCK_UTC_REQUIRED")
    return x

def _platform_clock(run, attempt, first, final):
    """Independent platform job metadata; consistency witness, not clock calibration."""
    import hashlib
    endpoint = f"repos/{REPO}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=100"
    try:
        p = subprocess.run(["gh", "api", endpoint], capture_output=True, timeout=30, check=False)
        if p.returncode or not 0 < len(p.stdout) <= 2_000_000:
            return {"status":"HOLD_PLATFORM_TRANSPORT","endpoint":endpoint}
        doc = json.loads(p.stdout)
        if (type(doc.get("total_count")) is not int or doc["total_count"] > 100
                or not isinstance(doc.get("jobs"), list) or len(doc["jobs"]) != doc["total_count"]):
            raise ValueError("PLATFORM_PAGE_INCOMPLETE")
        native = [j for j in doc["jobs"] if j.get("name") == "native"]
        if len(native) != 1:
            raise ValueError("PLATFORM_NATIVE_JOB_AMBIGUOUS")
        j = native[0]
        if (j.get("run_id") != int(run) or j.get("run_attempt") != int(attempt)
                or j.get("workflow_name") != "JANUS Native Model" or j.get("head_branch") != "main"
                or j.get("status") != "completed" or j.get("conclusion") != "success"
                or type(j.get("id")) is not int):
            raise ValueError("PLATFORM_JOB_IDENTITY_OR_STATUS")
        start, end = _utc(j["started_at"]), _utc(j["completed_at"])
        steps = [s for s in j.get("steps",[]) if s.get("name") == "Train native candidate"]
        if (len(steps) != 1 or steps[0].get("status") != "completed"
                or steps[0].get("conclusion") != "success"):
            raise ValueError("PLATFORM_TRAIN_STEP_MISSING")
        step = steps[0]
        step_start, step_end = _utc(step["started_at"]), _utc(step["completed_at"])
        return {"status": "PLATFORM_INTERVAL_CONSISTENT" if start <= step_start <= first <= final <= step_end <= end
                else "HOLD_PLATFORM_CLOCK_DISAGREEMENT",
                "endpoint":endpoint, "job_id":j["id"], "started_at":j["started_at"],
                "completed_at":j["completed_at"], "train_step_started_at":step["started_at"],
                "train_step_completed_at":step["completed_at"], "response_sha256":hashlib.sha256(p.stdout).hexdigest()}
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError, AttributeError):
        return {"status":"HOLD_PLATFORM_WITNESS_UNAVAILABLE","endpoint":endpoint}

def four_views(doc, archive, repo):
    """Independent metadata cross-check of real current archive; do not read exam payloads."""
    if not t.verified(doc) or doc.get("schema") != SCHEMA:
        raise ValueError("FOUR_VIEWS_INDEX_SEAL")
    source = doc["source_commit"]
    rows = [a for a in doc["attempts"].values() if a["scope"] == "LIVE_ARCHIVE"]
    if rows:
        if not re.fullmatch(r"[0-9a-f]{40}", source):
            raise ValueError("FOUR_VIEWS_SOURCE_COMMIT")
        actual = subprocess.check_output(["git","-C",str(archive),"rev-parse","HEAD"], text=True).strip()
        if actual != source:
            raise ValueError("FOUR_VIEWS_ARCHIVE_COMMIT")
    rows.sort(key=lambda a:(int(a["run"]),int(a["attempt"])), reverse=True)
    # Fixed selection by actual run identity, not result: latest five plus most
    # recent pair-verified case for availability contrast, if one exists.
    selected = rows[:MAX_FOUR_ATTEMPTS-1]
    paired = next((a for a in rows if a["payload"] == "VERIFIED_PAYLOAD_PAIR"), None)
    if paired is not None and paired not in selected:
        selected.append(paired)
    results = []
    for a in selected:
        path = archive/a["run"]/a["attempt"]
        actual = read_attempt(path,"LIVE_ARCHIVE",repo)
        if actual != a:
            raise ValueError("FOUR_VIEWS_INDEX_READBACK")
        r = l.verify_bundle(path)
        clocks = l.read_json(path/"chronos.json", 65536)
        if (not t.verified(clocks) or clocks.get("schema") != "janus.chronos.timeline.sidecar.v1"
                or clocks.get("logical_id_depends_on_clock") is not False
                or len(clocks.get("observations",[])) != 2):
            raise ValueError("FOUR_VIEWS_CHRONOS_CONTRACT")
        obs = clocks["observations"]
        if any(v.get("schema") != "janus.chronos.observation.v1"
               or v.get("source") != "RUNNER_SYSTEM_CLOCK"
               or v.get("independently_verified") is not False for v in obs):
            raise ValueError("FOUR_VIEWS_CLOCK_SOURCE")
        f, z = [_utc(v["observed_utc"]) for v in obs]
        ordered = f <= z
        if clocks.get("clock_order_valid") is not ordered:
            raise ValueError("FOUR_VIEWS_CLOCK_ORDER")
        # Reuse original Ledger to derive causal reachability, not time sort.
        ledger = t.load(path/"journal.json", r["journal_tip"])
        if r["first"] not in ledger.ancestors([r["restored"]]) or r["restored"] not in ledger.ancestors([r["final"]]):
            raise ValueError("FOUR_VIEWS_CAUSAL_READBACK")
        witness = _platform_clock(a["run"],a["attempt"],f,z)
        available = [locate(doc,s["id"])["availability"] for s in a["states"]]
        if any(v != actual["payload"] for v in available):
            raise ValueError("FOUR_VIEWS_AVAILABILITY_READBACK")
        elapsed = (z-f).total_seconds() if ordered else None
        fresh = f > _utc(FRESH_AFTER)
        independent = witness["status"] == "PLATFORM_INTERVAL_CONSISTENT"
        results.append({
            "run":a["run"],"attempt":a["attempt"],"source_commit":source,
            "timeline_receipt_sha256":r["sha256"],"chronos_sha256":clocks["sha256"],
            "journal_tip":ledger.tip,"fresh_after_cutoff":fresh,
            "physical":{"observations_utc":[v["observed_utc"] for v in obs],
                        "runner_elapsed_seconds":elapsed,"clock_source":"RUNNER_SYSTEM_CLOCK",
                        "platform_witness":witness,"proper_time_claim":False},
            "causal":{"state_ids":[r["first"],r["restored"],r["final"]],
                      "local_ancestor_chain_verified":True,"cross_attempt_relation":"UNKNOWN_NOT_GLOBAL_ORDER"},
            "informational":{"archive_availability":actual["payload"],
                             "availability_by_state":available,
                             "scope":"CURRENT_ARCHIVE_ONLY_NOT_HISTORICAL_KNOWLEDGE_CUTOFF",
                             "missing_pair_means_loss":False,"restore_authority":False},
            "evolutionary":{"parent_checkpoint_sha256":a["parent_checkpoint_sha256"],
                           "first_step":a["resumed_from"],"final_step":a["steps"],
                           "resumed_updates":a["steps"]-a["resumed_from"],
                           "checkpoint_gate":a["gate"],"promotion_evidence":a["promotion_evidence"],
                           "capability_gain":None,"independent_maat":False},
            "platform_corroborated":independent})
    fresh_count = sum(v["fresh_after_cutoff"] and v["platform_corroborated"] for v in results)
    return t.seal({"schema":FOUR_SCHEMA,"source_commit":source,"index_sha256":doc["sha256"],
        "fresh_after_utc":FRESH_AFTER,"selection":"LATEST_FIVE_LIVE_ARCHIVES_PLUS_LATEST_VERIFIED_PAIR",
        "status":"FRESH_PLATFORM_CORROBORATED_OBSERVATIONS_REVIEW_HOLD" if fresh_count else
                 "HOLD_NO_FRESH_PLATFORM_CORROBORATED_OBSERVATIONS",
        "archive_live_attempts":len(rows),"selected_attempts":len(results),
        "platform_corroborated_attempts":sum(v["platform_corroborated"] for v in results),
        "fresh_platform_corroborated_attempts":fresh_count,"observations":results,
        "synthetic_rows":0,"sealed_exam_used":False,"training_admitted":False,
        "training_executed":False,"promotion_authority":False,"authority_delta":0,
        "survive":"NOT_RUN","maat":"HOLD","independent_capability_exam":False,
        "limits":"Operational archive and platform metadata only; no causal inference across attempts, no proper-time physics, no proof of future knowledge or learned gain."})

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="mode",required=True)
    x=sub.add_parser("build");x.add_argument("--archive",type=Path,required=True);x.add_argument("--exam",type=Path);x.add_argument("--repo",type=Path,default=Path("."));x.add_argument("--source-commit",required=True);x.add_argument("--out",type=Path,required=True)
    x=sub.add_parser("locate");x.add_argument("--index",type=Path,required=True);x.add_argument("--state",required=True)
    x=sub.add_parser("four-views");x.add_argument("--index",type=Path,required=True);x.add_argument("--archive",type=Path,required=True);x.add_argument("--repo",type=Path,default=Path("."));x.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.mode=="four-views":
        if a.out.exists():raise ValueError("FOUR_VIEWS_OUTPUT_EXISTS")
        receipt=four_views(l.read_json(a.index,MAX_INDEX),a.archive,a.repo)
        l.write(a.out,receipt)
        print("TEMPORAL_FOUR_VIEWS="+t.canonical({k:receipt[k] for k in ("sha256","status","archive_live_attempts","selected_attempts","platform_corroborated_attempts","fresh_platform_corroborated_attempts")}).decode(),flush=True)
        return
    if a.mode=="locate":print(t.canonical(locate(l.read_json(a.index,MAX_INDEX),a.state)).decode());return
    rows=collect(a.archive,"LIVE_ARCHIVE",a.repo)
    if a.exam:rows+=collect(a.exam,"HISTORICAL_EXAM",a.repo)
    doc=index(rows,a.source_commit)
    if len(t.canonical(doc))>MAX_INDEX:raise ValueError("INDEX_BOUND")
    l.write(a.out,doc);print("TEMPORAL_OMNIPRESENCE="+t.canonical({"seal":doc["sha256"],**doc["summary"]}).decode(),flush=True)
if __name__=="__main__":main()
