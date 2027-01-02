"""Read-only recovery of historical LIVE training group membership, not an exam freeze."""
import json,os,subprocess
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_live_experience_intake_r1 as intake
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

ROOT=Path("runtime/g67-maat-membership-r4")
def git(*args):
    return subprocess.check_output(["git",*args],timeout=30).decode()
def audit():
    contract=proof.load_protocol()
    observations=panels.verified_observations(contract)
    by_root={}
    for row in observations:by_root.setdefault(row["root"],[]).append(row)
    paths=git("ls-tree","-r","--name-only","HEAD","--","demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1").splitlines()
    plans=[p for p in paths if p.endswith("/plan.json") or p=="demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1/plan.json"]
    history=[];missing=[];claimed=set()
    for path in sorted(plans):
        try:
            obj=lane.published(Path(path))
            if not isinstance(obj.get("groups"),list):raise ValueError("NO_GROUPS")
            entries=[]
            for g in obj["groups"]:
                root=g["root"]
                source=lane.published(intake.ROOT/"candidates"/(root+".json"))
                intake.validate_candidate(source,root)
                if source["sha256"]!=g["receipt"] or source["identity"]!=g["identity"]:
                    raise ValueError("SOURCE_BIND")
                entries.append({"root":root,"source_receipt_sha256":g["receipt"],
                                "inventory_rows":len(by_root.get(root,[])),
                                "inventory_present":root in by_root})
                claimed.add(root)
            history.append({"path":path,"plan_sha256":obj["sha256"],
                            "groups":entries,"status":"VERIFIED_PLAN_GROUP_MEMBERSHIP_ONLY"})
        except (ValueError,KeyError,TypeError,FileNotFoundError) as e:
            missing.append({"path":path,"reason":type(e).__name__+":"+str(e)[:120]})
    overlap=sorted(claimed&set(by_root))
    report={"schema":"janus.maat.g67.historical_membership_audit.r4",
            "source":"committed LIVE_EXPERIENCE_TRAIN_R1 plans and sealed intake candidate receipts",
            "historical_plans":history,"unverified_plans":missing,
            "historical_training_group_roots":len(claimed),
            "inventory_group_roots":len(by_root),
            "overlapping_inventory_group_roots":len(overlap),
            "overlapping_roots":overlap,
            "membership_scope":"TRAINING_PLAN_GROUPS_NOT_PROOF_OF_EXECUTED_GRADIENT_INPUTS",
            "exact_training_task_membership_proven":False,
            "validation_membership_proven":False,"spent_exam_membership_proven":False,
            "future_exam_membership_proven":False,"freeze_proven":False,
            "candidate_scored":False,"exam_admitted":False,"maat_status":"HOLD",
            "next":"VERIFY_RESULT_TRACES_AND_EXACT_TRAINING_TASKS_THEN_PROSPECTIVE_POST_CANDIDATE_PANELS"}
    report["sha256"]=proof.sha(report)
    return report

def one_elder_lesson_isolation():
    """Independent MAAT read-only role comparison of exactly one OCEAN lesson.

    Compare public committed operational train and spent-exam source commitments.
    Never export exam rows, labels, predictions, weights or validation texts.
    Absence in this inventory is not a complete lifetime source isolation proof.
    """
    import hashlib, io, tempfile, zipfile
    from collections import Counter
    from tools import conductor_live_experience_train_r1 as native
    from tools.beacon_external_receiver import check, sha, seal

    def need(x, why):
        if not x:
            raise ValueError(why)

    repo = "Hawkar-usls/Janus-Demiurge"
    request_path = Path("protocol/OCEAN_YOUNG_FACE_ONE_ELDER_LESSON_R1.json")
    spec_path = Path("protocol/OCEAN_YOUNG_FACE_ONE_ELDER_LESSON_ISOLATION_R1.json")
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")==repo
         and os.getenv("GITHUB_REF")=="refs/heads/main" and os.getenv("GITHUB_EVENT_NAME")=="push"
         and os.getenv("GITHUB_RUN_ATTEMPT")=="1"
         and os.getenv("JANUS_STOP","").lower() in ("","false","0"),"MAIN_ONE_ATTEMPT_ONLY")
    need(git("rev-parse","HEAD").strip()==os.environ["GITHUB_SHA"],"HEAD_BIND")
    need(subprocess.run(["git","cat-file","-e","HEAD^:"+str(spec_path)],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20).returncode!=0,
         "ISOLATION_ALREADY_REQUESTED")
    spec=json.loads(spec_path.read_bytes())
    req=json.loads(request_path.read_bytes())
    need(spec["schema"]=="janus.maat.elder_lesson_isolation_request.r1"
         and type(spec["lesson_count"]) is int and spec["lesson_count"]==1
         and spec["requested_role"]=="training_only" and spec["training_authorized"] is False
         and spec["promotion_authority"] is False and req["lesson_count"]==1
         and req["training_authorized"] is False and req["promotion_authority"] is False,"REQUEST_SCOPE")
    need(git("rev-parse","HEAD^").strip()==spec["ocean_head"],"OCEAN_MAIN_PARENT_CHANGED")
    def api(endpoint):
        data=subprocess.check_output(["gh","api","--method","GET",endpoint],timeout=45)
        need(len(data)<=2_000_000,"API_RESPONSE_BOUND")
        return data
    prefix=f"repos/{repo}/actions"
    run=json.loads(api(f"{prefix}/runs/{spec['ocean_run_id']}"))
    artifact=json.loads(api(f"{prefix}/artifacts/{spec['ocean_artifact_id']}"))
    need(run["id"]==spec["ocean_run_id"] and run["run_attempt"]==1 and run["event"]=="push"
         and run["head_sha"]==spec["ocean_head"] and run["head_branch"]=="main"
         and run["path"]==".github/workflows/janus-ocean-hereditary-join-ci.yml"
         and run["status"]=="completed" and run["conclusion"]=="success"
         and artifact["id"]==spec["ocean_artifact_id"] and artifact["expired"] is False
         and artifact["workflow_run"]["id"]==run["id"]
         and artifact["workflow_run"]["head_sha"]==run["head_sha"]
         and artifact["digest"]=="sha256:"+spec["ocean_artifact_zip_sha256"],"OCEAN_RUN_ARTIFACT_BIND")
    raw=api(f"{prefix}/artifacts/{artifact['id']}/zip")
    need(hashlib.sha256(raw).hexdigest()==spec["ocean_artifact_zip_sha256"],"OCEAN_ZIP_BIND")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        need(z.namelist()==["elder-lesson-review.json"] and
             z.getinfo("elder-lesson-review.json").file_size<=32768,"OCEAN_MEMBER_BOUND")
        doc_raw=z.read("elder-lesson-review.json")
    oc=json.loads(doc_raw);check(oc)
    need(oc["schema"]=="janus.ocean.elder_lesson_source_review.r1"
         and oc["sha256"]==spec["ocean_receipt_sha256"] and oc["source_root"]==spec["source_root"]
         and oc["source_task_sha256"]==spec["source_task_sha256"]
         and oc["source_outcome_verified"] is True and oc["requested_lesson_count"]==1
         and oc["training_authorized"] is False and oc["promotion_authority"] is False
         and oc["execution_commit"]==run["head_sha"] and str(oc["run_id"])==str(run["id"])
         and hashlib.sha256(request_path.read_bytes()).hexdigest()==oc["request_sha256"],"OCEAN_SOURCE_BIND")
    ident=oc["source_identity"]
    need(sha(ident)==oc["source_root"] and ident["repository"]==repo
         and ident["run"]==req["run_id"] and ident["head"]==req["source_head"]
         and ident["workflow"]==req["workflow"] and ident["attempt"]==req["run_attempt"]==1,
         "LESSON_ROOT_BIND")
    task={"task_id":sha([oc["source_root"],req["job_id"],req["step_number"]]),
          "input":{"repository":repo,"workflow":req["workflow"],"run":req["run_id"],
                   "attempt":1,"job":req["job"],"step":req["step"],"step_number":req["step_number"]},
          "observed_target":req["observed_target"],"target_kind":"EXACT_RECORDED_STEP_OUTCOME"}
    need(sha(task)==oc["source_task_sha256"] and task["task_id"]==oc["source_task_id"],"LESSON_TASK_BIND")
    ids=native.feature(req["workflow"],req["job"],req["step"],128)
    need(ids is not None and len(ids)+1==oc["tokens_including_bos_and_target"],"ENCODER_BIND")
    fhash=sha(ids); root=oc["source_root"]; field=ident["head"]
    state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_bytes())
    need(state["checkpoint_sha256"]==oc["parent_checkpoint_sha256"]
         and native.filehash(Path("janus_model/checkpoints/promoted.pt"))==oc["parent_checkpoint_sha256"],
         "PARENT_BIND")
    canonical=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
    successors=canonical.parent/"LIVE_EXPERIENCE_SUCCESSORS_R1"
    paths=git("ls-tree","-r","--name-only","HEAD","--",str(canonical),str(successors)).splitlines()
    plans=[Path(p) for p in paths if p.endswith("/plan.json") and
           (Path(p).parent==canonical or Path(p).parent.parent==successors)]
    need(1<=len(plans)<=100,"PLAN_INVENTORY_BOUND")
    plans_report=[];spent_report=[];errors=[];cache={}
    for p in sorted(plans):
        try:
            plan=lane.published(p);result=lane.published(p.parent/"result.json")
            need(result["plan"]==plan["sha256"] and result["parent"]==plan["parent"]
                 and result["producer_run"]==plan["producer_run"],"PLAN_RESULT_BIND")
            g_roots=[];g_feats=set();g_heads=set()
            for group in plan["groups"]:
                cr=group["root"]
                obj=lane.published(intake.ROOT/"candidates"/(cr+".json"))
                intake.validate_candidate(obj,cr)
                need(obj["sha256"]==group["receipt"] and obj["identity"]==group["identity"],"PLAN_SOURCE_BIND")
                g_roots.append(cr);g_heads.add((obj["identity"]["repository"],obj["identity"]["head"]))
                for t in obj["tasks"]:
                    q=t["input"]
                    encoded=native.feature(obj["identity"]["workflow"],q["job"],q["step"])
                    if encoded is not None:g_feats.add(sha(encoded))
            declared=plan["train_feature_frequencies"]
            need(isinstance(declared,dict) and set(declared)<=g_feats,"PLAN_FEATURE_SOURCE_BIND")
            # The source candidate task lists are a superset of selected live training rows.
            # Use explicit, sealed OWN split records. Reconstruct exact source documents by
            # ref and SHA from the original trainer's committed source, not from HEAD.
            own=plan["own_documents"]; source_head=plan["source_head"]
            own_key=sha([source_head,own])
            if own_key not in cache:
                hits=Counter()
                with tempfile.TemporaryDirectory() as folder:
                    _streams,recreated=native.own_streams(Path(folder),ref=source_head)
                    need(recreated==own,"OWN_SPLIT_REPLAY")
                for row in own:
                    raw_doc=native.git("show",source_head+":"+row["path"])
                    clean=native.corpus.scrub(raw_doc.decode("utf-8",errors="replace")).encode()
                    need(hashlib.sha256(clean).hexdigest()==row["sha256"]
                         and 0<row["bytes"]<=len(clean) and row["split"] in (0,1),"OWN_DOC_BIND")
                    selected=clean[:row["bytes"]]
                    # Exact step text and exact structured input only, no claim of semantic absence.
                    if req["step"].encode() in selected or bytes(ids[1:]) in selected:
                        hits[str(row["split"])]+=1
                cache[own_key]={"train_docs":sum(x["split"]==0 for x in own),
                                "validation_docs":sum(x["split"]==1 for x in own),
                                "train_exact_matches":hits["0"],"validation_exact_matches":hits["1"]}
            plans_report.append({"plan_sha256":plan["sha256"],"result_sha256":result["sha256"],
                 "root_count":len(g_roots),"root_match":root in g_roots,
                 "repo_head_match":(repo,field) in g_heads,
                 "group_feature_match":fhash in g_feats,"declared_feature_match":fhash in declared,
                 "own_split":cache[own_key]})
        except (ValueError,KeyError,TypeError,OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            errors.append({"kind":"PLAN","path":str(p),"error":type(e).__name__+":"+str(e)[:100]})
    exams=[Path(p) for p in paths if p.endswith("/exam.json") and
           (Path(p).parent==canonical or Path(p).parent.parent==successors)]
    for p in sorted(exams):
        try:
            exam=lane.published(p);plan=lane.published(p.parent/"plan.json")
            result=lane.published(p.parent/"result.json")
            need(exam["schema"]=="janus.live_experience.prospective_observation.v1"
                 and exam["plan"]==plan["sha256"] and exam["result"]==result["sha256"]
                 and exam["exam_run"]!=result["producer_run"],"SPENT_RESULT_BIND")
            groups=exam["source_runs"]; roots={}
            for g in groups:
                need(g["root"]==sha(g["identity"]) and g["root"] not in roots,"SPENT_ROOT_BIND")
                roots[g["root"]]=g
            rows=exam["rows"];counts=Counter(row["root"] for row in rows)
            need(set(counts)==set(roots) and all(counts[x]==roots[x]["rows"] for x in roots),"SPENT_ROWS_BIND")
            spent_report.append({"exam_sha256":exam["sha256"],"plan_sha256":plan["sha256"],
                 "source_runs":len(roots),"rows":len(rows),"root_match":root in roots,
                 "repo_head_match":any(g["identity"]["repository"]==repo and g["identity"]["head"]==field for g in groups),
                 "feature_match":any(sha(row["feature"])==fhash for row in rows)})
        except (ValueError,KeyError,TypeError,OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            errors.append({"kind":"SPENT","path":str(p),"error":type(e).__name__+":"+str(e)[:100]})
    known_collision=any(p["root_match"] or p["repo_head_match"] or p["group_feature_match"]
         or p["declared_feature_match"] or p["own_split"]["train_exact_matches"]
         or p["own_split"]["validation_exact_matches"] for p in plans_report) or any(
         e["root_match"] or e["repo_head_match"] or e["feature_match"] for e in spent_report)
    complete_public_scope=not errors and len(plans_report)==len(plans) and len(spent_report)==len(exams)
    # Exact current public operational history is narrower than the required lifetime
    # eight-role MAAT partition. Missing old native/validation/exam receipts remain HOLD.
    report=seal({"schema":"janus.maat.elder_lesson_source_isolation.r1",
        "status":"HOLD_SOURCE_COLLISION" if known_collision else "HOLD_LIFETIME_SOURCE_ISOLATION",
        "source_root":root,"source_task_sha256":oc["source_task_sha256"],"native_feature_sha256":fhash,
        "ocean_run_id":run["id"],"ocean_receipt_sha256":oc["sha256"],
        "ocean_zip_sha256":hashlib.sha256(raw).hexdigest(),"ocean_member_raw_sha256":hashlib.sha256(doc_raw).hexdigest(),
        "parent_checkpoint_sha256":oc["parent_checkpoint_sha256"],
        "plan_files_found":len(plans),"plan_files_verified":len(plans_report),
        "spent_files_found":len(exams),"spent_files_verified":len(spent_report),
        "public_operational_scope_complete":complete_public_scope,
        "known_collision":known_collision,"errors":errors,
        "plans":plans_report,"spent":spent_report,
        "lifetime_source_isolation_proven":False,"sealed_future_panel_freeze_proven":False,
        "independent_source_admission":False,"training_authorized":False,"promotion_authority":False,
        "gradient_updates":0,"survive":"NOT_RUN","maat":"NOT_RUN","exam_labels_exported":False,
        "run_id":os.environ["GITHUB_RUN_ID"],"run_attempt":1,"execution_commit":os.environ["GITHUB_SHA"]})
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"elder-lesson-isolation.json").open("x") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    print("MAAT_ELDER_LESSON_ISOLATION="+json.dumps(report,sort_keys=True))
    return report

def main():
    if any(os.getenv(k)!=v for k,v in (("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"),("GITHUB_REF","refs/heads/main"))):
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    r=audit();ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"receipt.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print("G67_MEMBERSHIP_SUMMARY="+json.dumps({k:v for k,v in r.items() if k not in ("historical_plans","overlapping_roots")},sort_keys=True))
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--one-elder-lesson"]:
        one_elder_lesson_isolation()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("UNKNOWN_ARGUMENT")
