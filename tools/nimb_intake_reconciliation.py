"""NIMB: independently recover raw observations, never reviewed state authority.

Original staged trees, queue reports, and candidate variants remain immutable.
A fresh source-only projection is computed from canonical committed archive
plus exact, independently re-observed, unambiguous first-attempt candidates.
No source PR is rebased, merged, approved or treated as a training decision.
"""
import argparse
import json
import os
import re
from pathlib import Path

from tools import nimb_review_admission as admission
from tools import nimb_review_staging as n
from tools import nimb_evidence_attestation as att
from tools import conductor_live_experience_intake_r1 as intake
from tools.beacon_external_receiver import seal, check

ROOT = att.ROOT
CANDIDATE = ROOT + "candidates/"
ARCHIVE = "demiurge/conductor/state/NIMB_INTAKE_RECONCILIATION_R1/"
WORKFLOW = ".github/workflows/nimb-intake-reconciliation.yml"
REF = "refs/heads/janus/nimb-intake-recovery/"
MAX_SOURCES = 4
MAX_ARCHIVE_BYTES = 24_000_000
DEFAULT = ("51050149508", "51066812121", "51120384757")


def need(ok, reason):
    if not ok:
        raise RuntimeError("NIMB_INTAKE_RECOVERY_HOLD:" + reason)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def raw(head, path):
    e = n.git("ls-tree", head, "--", path).stdout
    need(e.startswith(b"100644 blob "), "BLOB_MODE")
    data = n.git("show", head+":"+path).stdout
    need(0 < len(data) <= att.MAX_BLOB, "BLOB_SIZE")
    return data


def choose(existing, variants):
    """Do not choose among disagreeing receipts for the same root.
    Even if observed tasks match, different source custody is not identical.
    Preserve the variants in the separate archive; leave existing roots alone.
    """
    additions, holds = {}, []
    for root, rows in sorted(variants.items()):
        need(att.HEX.fullmatch(root) and rows, "ROOT")
        blobs = {b for _, b in rows}
        if root in existing:
            if blobs != {existing[root]}:
                holds.append({"root":root,"reason":"EXISTING_CUSTODY_CONFLICT"})
        elif len(blobs) != 1:
            holds.append({"root":root,"reason":"SOURCE_VARIANTS_CONFLICT"})
        else:
            additions[root] = next(iter(blobs))
    return additions, holds


def projection(objects, prior, sources, new, holds, producer):
    # Exact original intake selection: newest real observed UTC times, bounded
    # active window. No feature, outcome or model-score selection here.
    active = sorted(objects, key=lambda k:(intake.event_time(objects[k]["run_metadata"]["created_at"]),k),
                    reverse=True)[:intake.LIMIT]
    refs = [{"root":k,"receipt_sha256":objects[k]["sha256"],"tasks":len(objects[k]["tasks"]),
             "repository":objects[k]["identity"]["repository"],"run":objects[k]["identity"]["run"]}
            for k in sorted(active)]
    report = {k: prior[k] for k in (
        "fresh_source_next","control_probe_cutoff","control_probe_epoch","control_probe_history",
        "reverse_control_history","pagume_probes","fleet_discovery","direct_fresh_last_probe")
        if k in prior}
    report.update({"schema":"janus.live_experience.intake.r1","run":producer,"attempt":"1",
        "reconciliation_scope":"INDEPENDENT_EXACT_SOURCE_REOBSERVATION__NO_TRAINING_DECISION",
        "previous_queue":prior["sha256"],"source_proofs":sources,"roots":refs,
        "new_roots":sorted(new),"holds":holds,"candidate_groups":len(refs),
        "candidate_tasks":sum(r["tasks"] for r in refs),"candidate_capacity":intake.LIMIT,
        "capacity_remaining":intake.LIMIT-len(refs),"archived_candidate_groups":len(objects),
        "success_groups":sum(v["run_metadata"]["conclusion"]=="success" for v in objects.values()),
        "failure_groups":sum(v["run_metadata"]["conclusion"]=="failure" for v in objects.values()),
        "admission_window":"NEWEST_VERIFIED_RUNS__ARCHIVE_IMMUTABLE",
        "status":"TASK_CANDIDATES_READY__INDEPENDENT_ADMISSION_HOLD",
        "authority":False,"training_admitted":False,"independent_exam":False,
        "gradient_updates_new":0,"complete_cycles_credited":0,"gs_delta":0})
    return seal(report)


def build(base, runs, producer):
    need(n.SHA.fullmatch(base) and n.ID.fullmatch(producer) and
         1 <= len(runs) <= MAX_SOURCES and len(set(runs))==len(runs) and
         all(n.ID.fullmatch(x) and int(x)<int(producer) for x in runs),"RUN_SCOPE")
    runs = sorted(runs, key=int)
    prior = att.blob(base, ROOT+"latest.json")
    check(prior)
    need(prior["schema"]=="janus.live_experience.intake.r1" and
         all(prior.get(k) is False for k in ("authority","training_admitted","independent_exam")),
         "PRIOR_SCOPE")
    existing, objects = {}, {}
    for item in n.git("ls-tree","-r","--name-only","-z",base,"--",CANDIDATE).stdout.split(b"\0"):
        if not item:
            continue
        path=item.decode()
        match=re.fullmatch(re.escape(CANDIDATE)+r"([0-9a-f]{64})\.json",path)
        need(match is not None,"CANDIDATE_PATH")
        root=match[1]
        b=raw(base,path)
        obj=json.loads(b,object_pairs_hook=att.pairs)
        intake.validate_candidate(obj,root)
        existing[root]=b;objects[root]=obj
    for row in prior["roots"]:
        obj=objects.get(row["root"])
        need(obj is not None and obj["sha256"]==row["receipt_sha256"] and
             row["tasks"]==len(obj["tasks"]),"PRIOR_ARCHIVE")
    variants, files, proofs = {}, {}, []
    for run in runs:
        ref=admission.PREFIX+"conductor/"+run+"-1"
        rows=admission.receipts(run,"1",base,staged_only=True)
        row=rows.get(ref)
        need(row is not None,"MISSING_SOURCE_RECEIPT")
        head=row["proposal_sha"]
        n.git("fetch","--no-tags","origin","refs/heads/"+ref)
        need(n.out("rev-parse","FETCH_HEAD")==head and
             n.remote_head("refs/heads/"+ref)==head,"SOURCE_REF")
        changed=admission.validate(row,base)
        proof=att.attest(row,changed,base,0,lambda path:json.loads(admission.gh(path)),
                         canonical_recovery_only=True)
        need(proof is not None and proof["training_authority"] is False and
             proof["scope"]=="EXACT_CANONICAL_FIRST_ATTEMPT_INTAKE_OBSERVATIONS_ONLY",
             "SOURCE_ATTESTATION")
        attested={e["root"]:e["receipt"] for e in proof["evidence"]}
        need(len(attested)==len(proof["evidence"]) and all(e["canonical_first_attempt"] is True
             for e in proof["evidence"]),"CANONICAL_ATTESTATION_SCOPE")
        proofs.append({"source_run":run,"head":head,"tree":row["tree_sha"],
                       "source":row["source_sha"],"proof":proof["sha256"],
                       "original_paths":sorted(changed),"attested_canonical":sorted(attested),
                       "archive_only":proof["archive_only"]})
        # Preserve the exact original intake snapshot and every variant,
        # even external and conflicting receipts. Other original JSONs stay
        # on the pinned original immutable proposal tree.
        folder=ARCHIVE+"sources/"+run+"-1/"
        for path in sorted(p for p in changed if p.startswith(ROOT)):
            data=raw(head,path)
            suffix=path.removeprefix(ROOT)
            dst=folder+suffix
            old=n.git("ls-tree",base,"--",dst).stdout
            if old:
                need(raw(base,dst)==data,"HISTORICAL_ARCHIVE_CONFLICT")
            else:
                files[dst]=data
            match=re.fullmatch(re.escape(CANDIDATE)+r"([0-9a-f]{64})\.json",path)
            if not match:
                continue
            root=match[1]
            obj=json.loads(data,object_pairs_hook=att.pairs)
            intake.validate_candidate(obj,root)
            ident=obj["identity"]
            if ident["repository"]==n.REPO and type(ident["attempt"]) is int and ident["attempt"]==1:
                need(attested.get(root)==obj["sha256"],"CANONICAL_CANDIDATE_NOT_ATTESTED")
                variants.setdefault(root,[]).append((run,data))
        need(n.remote_head("refs/heads/"+ref)==head,"SOURCE_REF_MOVED")
    additions,holds=choose(existing,variants)
    # Existing canonical archive is append-only. Never overwrite root custody.
    for root,data in additions.items():
        files[CANDIDATE+root+".json"]=data
        objects[root]=json.loads(data,object_pairs_hook=att.pairs)
    need(bool(additions),"NO_NEW_CANONICAL_CANDIDATES")
    report=projection(objects,prior,proofs,additions,holds,producer)
    files[ROOT+"latest.json"]=encoded(report)
    files[ROOT+producer+"-1.json"]=encoded(report)
    manifest=seal({"schema":"janus.nimb.intake_reconciliation.r1",
        "producer":producer,"base":base,"runs":runs,"sources":proofs,
        "queue":report["sha256"],"new_canonical_roots":sorted(additions),
        "quarantined":holds,"authority":False,"training_admitted":False,
        "independent_exam":False,"promotion_authority":False})
    files[ARCHIVE+producer+"-1.json"]=encoded(manifest)
    need(sum(map(len,files.values())) <= MAX_ARCHIVE_BYTES and len(files)<=150,"RECOVERY_BUDGET")
    return files,manifest



def discover_fresh_staged_sources(base, limit=MAX_SOURCES, read_api=admission.api,
                                  staged=admission.staged_refs):
    """Bounded live discovery of *existing* immutable CONDUCTOR proposals.

    Never turn an arbitrary GitHub run into a training/exam receipt. build()
    independently reattests the exact source logs and proposal bytes.
    """
    need(1 <= limit <= MAX_SOURCES and n.SHA.fullmatch(base), "AUTO_SCOPE")
    page=read_api("actions/workflows/janus-demiurge-conductor.yml/runs?branch=main&per_page=100")
    need(isinstance(page,dict) and isinstance(page.get("workflow_runs"),list)
         and len(page["workflow_runs"])<=100, "AUTO_API_BOUND")
    eligible=[]
    for run in page["workflow_runs"]:
        if (run.get("path")!=".github/workflows/janus-demiurge-conductor.yml"
            or run.get("head_branch")!="main" or run.get("run_attempt")!=1
            or run.get("status")!="completed" or run.get("conclusion") not in ("success","failure")
            or (run.get("repository") or {}).get("full_name")!=n.REPO
            or (run.get("head_repository") or {}).get("full_name")!=n.REPO
            or not n.SHA.fullmatch(run.get("head_sha",""))
            or not admission.ancestor(run["head_sha"],base)):
            continue
        run_id=str(run.get("id",""))
        if not n.ID.fullmatch(run_id):continue
        refs=staged(run_id,"1",run["path"])
        if "janus/nimb-review/conductor/"+run_id+"-1" not in refs:
            continue
        eligible.append(run_id)
    selected=sorted(set(eligible),key=int,reverse=True)[:limit]
    need(bool(selected),"NO_FRESH_STAGED_CONDUCTOR_SOURCE")
    print("NIMB_AUTO_STAGED_SOURCE_SELECTION",json.dumps(
        {"source_runs":selected,"scope":"STAGED_CONDUCTOR_ONLY__REVERIFY_IN_BUILD",
         "training_authority":False,"exam_authority":False},sort_keys=True),flush=True)
    return selected


def stage(runs):
    producer=os.environ["GITHUB_RUN_ID"];base=n.out("rev-parse","HEAD")
    need(admission.current_main()==base,"STALE_BASE")
    files,manifest=build(base,runs,producer)
    need(admission.current_main()==base,"MAIN_MOVED")
    for path,data in files.items():
        p=Path(path)
        need(not p.is_symlink() and all(not parent.is_symlink() for parent in p.parents)
             and p.resolve().is_relative_to(Path.cwd().resolve())
             and (not p.exists() or path==ROOT+"latest.json"),"WORKTREE_PATH")
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
    n.git("add","-f","--",*sorted(files))
    n.git("-c","user.name=janus-nimb-recovery","-c","user.email=actions@users.noreply.github.com",
          "commit","-m","NIMB: recover exact source observation archive "+producer)
    head=n.out("rev-parse","HEAD")
    need(admission.paths(base,head)==set(files),"STAGED_SCOPE")
    ref=REF+producer+"-1"
    need(admission.current_main()==base and n.remote_head(ref) is None,"PUBLISH_RACE")
    n.git("push","--force-with-lease="+ref+":","origin",head+":"+ref)
    need(n.remote_head(ref)==head,"REF_READBACK")
    print("NIMB_INTAKE_RECOVERY_STAGED",json.dumps({"head":head,"ref":ref,
          "roots":len(manifest["new_canonical_roots"]),"queue":manifest["queue"],
          "manifest":manifest["sha256"],"training_authority":False}),flush=True)


def consumer_compatibility(head, files, manifest):
    """Read-only exercise of the existing native intake consumer on exact proposal bytes.

    No checkout of proposal code, no writes, no training or promotion.
    """
    from unittest.mock import patch
    from tools import conductor_closed_learning as lane
    prefix = ROOT
    queue_path = prefix + "latest.json"
    queue = json.loads(files[queue_path], object_pairs_hook=att.pairs)
    check(queue)
    need(queue["sha256"] == manifest["queue"] and
         queue["candidate_groups"] == len(queue["roots"]) <= intake.LIMIT and
         len(queue["new_roots"]) == len(manifest["new_canonical_roots"]) and
         sorted(queue["new_roots"]) == manifest["new_canonical_roots"] and
         queue["holds"] == manifest["quarantined"] and
         all(queue.get(k) is False for k in
             ("authority", "training_admitted", "independent_exam")) and
         not (set(queue["new_roots"]) & {r["root"] for r in queue["holds"]}),
         "CONSUMER_QUEUE_SCOPE")

    def staged_published(path):
        key = str(path)
        need(key.startswith(prefix), "CONSUMER_READ_SCOPE")
        data = files.get(key)
        if data is None:
            data = raw(head, key)
        return json.loads(data, object_pairs_hook=att.pairs)

    with patch.object(lane, "published", side_effect=staged_published):
        feedback = lane.live_training_feedback()
    need(feedback is not None and feedback["sha256"] == queue["sha256"] and
         feedback["candidate_groups"] == len(queue["roots"]) and
         feedback["candidate_tasks"] == queue["candidate_tasks"] and
         feedback["training_admitted"] is False and
         feedback["independent_exam"] is False and
         feedback["gradient_updates_new"] == 0 and
         feedback["complete_cycles_credited"] == 0,
         "CONSUMER_FEEDBACK_SCOPE")
    print("NIMB_INTAKE_CONSUMER_COMPATIBILITY_PASS", queue["sha256"],
          "roots="+str(len(queue["roots"])), "training_authority=false", flush=True)


def verify(head, producer):
    need(n.SHA.fullmatch(head) and n.ID.fullmatch(producer),"VERIFY_ID")
    data=admission.api("actions/runs/"+producer)
    need(str(data.get("id"))==producer and data.get("run_attempt")==1
         and data.get("status")=="completed" and data.get("conclusion")=="success"
         and data.get("path")==WORKFLOW and data.get("head_branch")=="main"
         and data.get("event") in ("push","workflow_dispatch")
         and (data.get("repository") or {}).get("full_name")==n.REPO
         and (data.get("head_repository") or {}).get("full_name")==n.REPO,"PRODUCER")
    base=data["head_sha"]
    main=admission.current_main()
    need(admission.ancestor(base,main),"BASE_ANCESTRY")
    ref=REF+producer+"-1"
    n.git("fetch","--no-tags","origin",ref)
    need(n.out("rev-parse","FETCH_HEAD")==head and n.remote_head(ref)==head,"EXACT_HEAD")
    need(n.out("rev-list","--parents","-n","1",head).split()==[head,base],"PARENT")
    manifest=att.blob(head,ARCHIVE+producer+"-1.json")
    check(manifest)
    need(manifest["producer"]==producer and manifest["base"]==base,"MANIFEST")
    files,expected=build(base,manifest["runs"],producer)
    need(expected==manifest and admission.paths(base,head)==set(files),"EXACT_SCOPE")
    for path,content in files.items():
        need(raw(head,path)==content,"EXACT_PAYLOAD")
        need(admission.entry(base,path)==admission.entry(main,path),"STALE_PATH")
    consumer_compatibility(head, files, manifest)
    need(admission.current_main()==main and n.remote_head(ref)==head,"VERIFY_RACE")
    print("NIMB_INTAKE_INDEPENDENT_REOBSERVATION_PASS",head,manifest["sha256"],
          "training_authority=false",flush=True)


def cli():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("stage");p.add_argument("runs",nargs="*",default=list(DEFAULT))
    p=sub.add_parser("verify");p.add_argument("head");p.add_argument("producer")
    a=parser.parse_args()
    need(os.environ.get("GITHUB_ACTIONS")=="true" and
         os.environ.get("GITHUB_REPOSITORY")==n.REPO and
         os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    if a.cmd=="stage":
        need(os.environ.get("GITHUB_REF")=="refs/heads/main" and
             os.environ.get("GITHUB_EVENT_NAME") in ("push","workflow_dispatch"),"STAGE_SCOPE")
        selected=discover_fresh_staged_sources(admission.current_main()) if a.runs==["auto"] else (a.runs or list(DEFAULT))
        stage(selected)
    else:
        need(os.environ.get("GITHUB_EVENT_NAME")=="workflow_dispatch" and
             os.environ.get("GITHUB_REF")=="refs/heads/main" and
             os.environ.get("GITHUB_SHA")==admission.current_main(), "VERIFY_SCOPE")
        verify(a.head,a.producer)


if __name__=="__main__":
    cli()
