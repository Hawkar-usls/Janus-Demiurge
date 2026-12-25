"""Read-only, source-bound META REGISTRY experience intake experiment.

Registry claims are NOT training labels. Preserve independent R7 freshness and MAAT gates.
"""
import base64
import hashlib
import json
import os
import urllib.request

REPO = "Hawkar-usls/janus-meta-registry"
PATHS = (
    "data/AGAPE_R33_SELECTIVE_PREDICTIVE_PLASTICITY_EVIDENCE_20261210.json",
    "data/AGAPE_R35_FUNDAMENTAL_KNOWLEDGE_PLASTICITY_EVIDENCE_20261210.json",
    "data/AGAPE_R37_CAUSAL_ORGANIC_METABOLISM_CONDUCTOR_EVIDENCE_20261210.json",
)
MAX_BYTES = 262144

def get(url):
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "janus-registry-experience-r1",
        **({"Authorization": "Bearer " + os.environ["GH_TOKEN"]} if os.getenv("GH_TOKEN") else {}),
    })
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)

def read_blob(path, commit):
    obj = get("https://api.github.com/repos/" + REPO + "/contents/" + path + "?ref=" + commit)
    assert obj["type"] == "file" and obj["path"] == path and obj["encoding"] == "base64"
    raw = base64.b64decode(obj["content"], validate=False)
    assert 0 < len(raw) <= MAX_BYTES
    git_hash = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
    assert git_hash == obj["sha"], "REGISTRY_BLOB_MISMATCH"
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def verify_primary(doc):
    source = doc.get("source", {})
    if not isinstance(source, dict):
        return {"status": "NO_SOURCE"}
    repo, commit = source.get("repo"), source.get("commit")
    if not (isinstance(repo, str) and repo.startswith("Hawkar-usls/")):
        return {"status": "NO_SOURCE_REPOSITORY"}
    if not (isinstance(commit, str) and len(commit) in (40, 64)
            and all(c in "0123456789abcdef" for c in commit)):
        return {"status": "INVALID_GIT_COMMIT_REFERENCE",
                "source_commit_length": len(commit) if isinstance(commit, str) else None}
    try:
        original = get("https://api.github.com/repos/" + repo + "/commits/" + commit)
        assert original["sha"] == commit, "SOURCE_COMMIT_MISMATCH"
        run_id = source.get("run")
        if run_id is None:
            return {"status": "COMMIT_VERIFIED_NO_RUN", "commit": commit}
        assert str(run_id).isdigit(), "INVALID_RUN_ID"
        run = get("https://api.github.com/repos/" + repo + "/actions/runs/" + str(run_id))
        assert run["id"] == int(run_id) and run["head_sha"] == commit, "SOURCE_RUN_COMMIT_MISMATCH"
        assert run["status"] == "completed", "SOURCE_RUN_INCOMPLETE"
        assert run["conclusion"] == "success", "SOURCE_RUN_NOT_SUCCESS"
        expected_jobs = source.get("jobs", [])
        if expected_jobs:
            jobs = get("https://api.github.com/repos/" + repo + "/actions/runs/" + str(run_id) + "/jobs?per_page=100")
            actual = {j["id"]: j for j in jobs.get("jobs", [])}
            for item in expected_jobs:
                job = actual[item["id"]]
                assert job["name"] == item["name"] and job["conclusion"] == item["conclusion"], "SOURCE_JOB_MISMATCH"
        return {"status": "PRIMARY_RUN_VERIFIED", "commit": commit,
                "run": int(run_id), "conclusion": run["conclusion"],
                "jobs_checked": len(expected_jobs)}
    except Exception as exc:
        return {"status": "SOURCE_UNVERIFIED", "error_type": type(exc).__name__}


def reconstruct_source_receipt(doc, primary):
    """Reconstruct source identity from GitHub; never forge native candidate seals."""
    if primary["status"] != "PRIMARY_RUN_VERIFIED":
        return {"status": "PRIMARY_NOT_VERIFIED", "native_candidate_admitted": False}
    source = doc["source"]
    repo, run_id, commit = source["repo"], primary["run"], primary["commit"]
    run = get("https://api.github.com/repos/" + repo + "/actions/runs/" + str(run_id))
    workflow = run.get("path")
    assert isinstance(workflow, str) and workflow.startswith(".github/workflows/")
    assert workflow.endswith((".yml", ".yaml"))
    assert run["repository"]["full_name"] == repo and run["head_sha"] == commit
    attempt = run.get("run_attempt")
    assert type(attempt) is int and attempt > 0
    original = get("https://api.github.com/repos/" + repo + "/contents/" + workflow + "?ref=" + commit)
    assert original["type"] == "file" and original["path"] == workflow
    return {"status": "SOURCE_IDENTITY_RECONSTRUCTED",
            "identity": {"repository": repo, "run": run_id,
                         "attempt": attempt, "head": commit, "workflow": workflow},
            "workflow_blob_sha": original["sha"],
            "source_conclusion": run["conclusion"],
            "source_created_at": run["created_at"],
            "native_candidate_admitted": False,
            "reason": "NATIVE_TASK_RECEIPTS_AND_CAUSAL_LABELS_NOT_ATTESTED"}


def trainer_compatibility(doc, primary):
    """Check real source job steps against the native leak-screened feature contract.

    This is a compatibility probe, NOT a training cohort or synthetic example.
    """
    if primary["status"] != "PRIMARY_RUN_VERIFIED":
        return {"status": "PRIMARY_NOT_VERIFIED", "candidate_steps": 0}
    source = doc["source"]
    repo, run_id = source["repo"], primary["run"]
    jobs = get("https://api.github.com/repos/" + repo + "/actions/runs/" + str(run_id) + "/jobs?per_page=100")
    import re
    # Conservative precheck only; the native feature encoder runs in the trainer environment.
    leak = re.compile(r"\\b(?:success|failure|failed|passed|cancelled|canceled)\\b|[0-9]{5,}|[a-f0-9]{16,}", re.I)
    accepted, rejected, examined = [], 0, 0
    for job in jobs.get("jobs", []):
        for step in job.get("steps", []):
            examined += 1
            workflow = "historical/" + str(doc["schema"])
            parts = [workflow.rsplit("/", 1)[-1], job["name"], step["name"]]
            valid = all(isinstance(v, str) and v and not leak.search(v)
                        and "\\n" not in v and "\\r" not in v for v in parts)
            if not valid:
                rejected += 1
                continue
            accepted.append({"job_id": job["id"], "step_number": step["number"],
                             "precheck_only": True,
                             "step_conclusion": step.get("conclusion")})
    return {"status": "FEATURE_PRECHECK_ONLY", "steps_examined": examined,
            "candidate_steps": len(accepted), "screen_rejected": rejected,
            "features": accepted[:32], "admitted_rows": 0,
            "native_receipt_contract": {"required": ["identity.repository", "identity.run",
                "identity.attempt", "identity.head", "identity.workflow", "root",
                "run_metadata.conclusion", "tasks[].input.job", "tasks[].input.step",
                "tasks[].observed_target"],
                "present_from_registry": ["identity.repository", "identity.run",
                    "identity.head"],
                "missing": ["identity.attempt", "identity.workflow", "root",
                    "run_metadata.conclusion", "tasks[].observed_target",
                    "independently_validated_candidate_receipt"]},
            "reason": "MISSING_NATIVE_SOURCE_RECEIPTS_AND_MATCHED_TRAINING_COHORT"}


def classify(doc):
    assert isinstance(doc, dict) and isinstance(doc.get("schema"), str)
    source = doc.get("source", {})
    runs = source.get("run") if isinstance(source, dict) else None
    source_repo = source.get("repo") if isinstance(source, dict) else None
    evidence = bool(isinstance(source_repo, str) and source_repo.startswith("Hawkar-usls/")
                    and (isinstance(runs, int) or (isinstance(runs, str) and runs.isdigit())))
    return {
        "schema": doc["schema"],
        "source_run_reference": evidence,
        "independent_source_reverification": False,
        "training_eligible": False,
        "historical_replay_candidate": evidence,
        "reason": "SOURCE_RUN_REQUIRES_INDEPENDENT_REVERIFICATION" if evidence else "NO_VERIFIABLE_RUN_REFERENCE",
    }

CULTURE_HEAD = "7450f1b1069b91c1c33349b3d594c0db8e881fbb"
CULTURE_PATH = "data/JANUS-CULTURAL-EXPERIENCE-SUPREME-2026-12-26-v1.0.json"
CULTURE_SHA256 = "64d275861c0f152a368e2a36d2dc9da69fdb29a224db893b8a97a32114499f36"
CAPSTONE_SHA256 = "df965c14161a34bd82694466a980df171a70d705e889fcf285539f1c637c9d1f"


def cultural_intake():
    """Read pinned annotations separately from Actions outcomes and exam data."""
    doc, digest = read_blob(CULTURE_PATH, CULTURE_HEAD)
    if digest != CULTURE_SHA256 or doc["schema"] != "janus.culture.annotations.v1":
        raise ValueError("CULTURE_INTEGRITY_HOLD")
    if doc["status"] != "HOLD" or any(doc[k] is not False for k in
            ("training_label", "independent_exam", "native_learning_allowed", "authority")):
        raise ValueError("CULTURE_AUTHORITY_HOLD")
    link = doc["relation"]
    cap, cap_digest = read_blob(link["registry_path"], doc["source_commit"])
    context = cap["open_source_context_summary"]["supreme"]
    if ("interpolation" not in context or "I Will Survive" not in context
            or cap_digest != CAPSTONE_SHA256):
        raise ValueError("CULTURE_LINEAGE_HOLD")
    records = doc["records"]
    groups = [r["record_id"] for r in records]
    if len(set(groups)) != 3 or [len(r["mechanics"]) for r in records] != [8, 8, 7]:
        raise ValueError("CULTURE_COVERAGE_HOLD")
    for r in records:
        for m in r["mechanics"]:
            if not m["evidence_lines"] or not all(
                    type(i) is int and 1 <= i <= r["line_count"] for i in m["evidence_lines"]):
                raise ValueError("CULTURE_REFERENCE_HOLD")
    return {"registry_commit": CULTURE_HEAD, "path": CULTURE_PATH, "sha256": digest,
            "capstone_commit": doc["source_commit"], "capstone_sha256": cap_digest,
            "records": records, "relation": link, "excluded_from_exam": groups + [link["work"]],
            "status": "HOLD_ANNOTATIONS_ONLY", "native_trainer_admitted_rows": 0,
            "gradient_updates": 0, "independent_exam": False, "authority": False}


def cultural_probe():
    """Run the existing no-gradient cinema reader on real annotations only."""
    audit = cultural_intake()
    from tools.key_cinema_r14 import native
    from janus_model.checkpoint_admission import PROMOTED, preflight
    before = preflight(PROMOTED)
    records = audit["records"]
    probes = []
    for index in range(8):
        batch = [(r["record_id"], r["mechanics"][index]) for r in records
                 if index < len(r["mechanics"])]
        checkpoint, context, outputs = native([m["interpretation"]["en"] for _, m in batch])
        if checkpoint != before or len(outputs) != len(batch):
            raise ValueError("CULTURE_CHECKPOINT_OR_OUTPUT_HOLD")
        for (record, item), result in zip(batch, outputs):
            probes.append({"record_id": record, "mechanic": item["id"], "context": context,
                           "language": "en", **result})
    if preflight(PROMOTED) != before or len(probes) != 23:
        raise ValueError("CULTURE_PROBE_HOLD")
    audit.update(checkpoint_sha256=before, probes=probes, semantic_transfer="UNTESTED",
                 run_id=os.environ["GITHUB_RUN_ID"], head=os.environ["GITHUB_SHA"])
    os.makedirs("runtime", exist_ok=True)
    with open("runtime/cultural-probe.json", "w", encoding="utf-8") as out:
        json.dump(audit, out, ensure_ascii=False, sort_keys=True)
    print("CULTURAL_PROBE", len(probes), [p["format_gate"] for p in probes])


def main():
    assert os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
    assert os.getenv("GITHUB_REF") == "refs/heads/main"
    head = get("https://api.github.com/repos/" + REPO + "/commits/main")["sha"]
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    entries = []
    for path in PATHS:
        doc, digest = read_blob(path, head)
        primary = verify_primary(doc)
        entries.append({"path": path, "sha256": digest, **classify(doc),
                        "primary": primary,
                        "source_receipt": reconstruct_source_receipt(doc, primary),
                        "trainer_probe": trainer_compatibility(doc, primary)})
    probe_steps = sum(x["trainer_probe"].get("candidate_steps", 0) for x in entries)
    replay = [{"path": x["path"], "sha256": x["sha256"],
               "source_run": x["primary"]["run"], "source_commit": x["primary"]["commit"],
               "role": "historical_replay_only", "arms": ["FIXED", "ADAPTIVE"],
               "held_out": False, "gradient_updates_authorized": False}
              for x in entries if x["primary"]["status"] == "PRIMARY_RUN_VERIFIED"]
    # Paired, no-gradient feasibility exam. Neither arm receives labels or weights.
    paired = []
    for item in entries:
        receipt = item["source_receipt"]
        probe = item["trainer_probe"]
        if receipt["status"] != "SOURCE_IDENTITY_RECONSTRUCTED":
            continue
        for arm in ("FIXED", "ADAPTIVE"):
            paired.append({"arm": arm, "source_path": item["path"],
                           "source_run": receipt["identity"]["run"],
                           "source_head": receipt["identity"]["head"],
                           "workflow_blob_sha": receipt["workflow_blob_sha"],
                           "candidate_steps_precheck": probe.get("candidate_steps", 0),
                           "native_rows": 0, "gradient_updates": 0,
                           "exam": "INPUT_PROVENANCE_ONLY",
                           "efficacy_comparison": "NOT_RUN"})
    # Native intake requires independently observed main-branch runs.
    # Historical AGAPE branch experiments cannot be laundered into R7 tasks.
    native_eligibility = []
    for item in entries:
        receipt = item["source_receipt"]
        if receipt["status"] != "SOURCE_IDENTITY_RECONSTRUCTED":
            continue
        ident = receipt["identity"]
        run = get("https://api.github.com/repos/" + ident["repository"] +
                  "/actions/runs/" + str(ident["run"]))
        native_eligibility.append({
            "source_run": ident["run"], "source_branch": run.get("head_branch"),
            "main_branch_required": True,
            "main_branch_verified": run.get("head_branch") == "main",
            "native_receipt_sealed": False, "native_candidate_admitted": False,
            "status": "HOLD_HISTORICAL_BRANCH_NOT_NATIVE_R7"
                if run.get("head_branch") != "main" else "HOLD_NO_NATIVE_SEALED_CANDIDATE",
        })
    paired_by_path = {}
    for item in paired:
        paired_by_path.setdefault(item["source_path"], []).append(item)
    for pair in paired_by_path.values():
        assert len(pair) == 2 and {x["arm"] for x in pair} == {"FIXED", "ADAPTIVE"}
        assert len({(x["source_head"], x["workflow_blob_sha"],
                    x["candidate_steps_precheck"]) for x in pair}) == 1
    result = {
        "replay_preparation": replay,
        "native_intake_eligibility": native_eligibility,
        "fixed_adaptive_research": {"schema": "janus.fixed_adaptive.provenance_exam.r1",
            "arms": paired, "paired_sources": len(paired_by_path),
            "identical_source_provenance": True, "gradient_updates": 0,
            "model_weights_modified": False, "efficacy_comparison": "NOT_RUN",
            "status": "PROVENANCE_ONLY_NOT_TRAINING"},
        "schema": "janus.meta_registry.experience_intake.audit.r1",
        "registry_commit": head,
        "cultural_intake": cultural_intake(),
        "registry_repository": REPO,
        "records": entries,
        "scanned": len(entries),
        "replay_candidates": sum(x["historical_replay_candidate"] for x in entries),
        "replay_prepared": len(replay),
        "historical_feature_precheck_steps": probe_steps,
        "native_trainer_admitted_rows": 0,
        "source_identities_reconstructed": sum(x["source_receipt"]["status"] ==
            "SOURCE_IDENTITY_RECONSTRUCTED" for x in entries),
        "trainer_input_ready": False,
        "trainer_input_reason": "REGISTRY_RECORDS_ARE_MEASUREMENTS_NOT_VERIFIED_TASK_FEATURES",
        "primary_runs_verified": sum(x["primary"]["status"] == "PRIMARY_RUN_VERIFIED" for x in entries),
        "fresh_r7_admitted": 0,
        "gradient_updates": 0,
        "production_promotion": False,
        "authority": False,
    }
    target = "runtime/meta-registry-experience-audit.json"
    os.makedirs("runtime", exist_ok=True)
    with open(target, "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write(chr(10))
    print("META_REGISTRY_EXPERIENCE", json.dumps(result, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
