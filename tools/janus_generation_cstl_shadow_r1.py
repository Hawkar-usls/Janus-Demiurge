"""CSTL R1 adapter for the already produced G67 -> G68 shadow lineage.

No learning, no promotion, no fabricated independent-exam receipts.
The existing CSTL reference validator is loaded from a verified Git blob.
"""
import argparse
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from tools.janus_generation_controller_r1 import EXAMS, decide, digest, read_champion_state

REPO = "Hawkar-usls/Janus-Demiurge"
ROOT = Path("runtime/generation-controller")
PARENT = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
CHILD = "955f45f84e4ed7c1b98ce8fb1ca8d2d5eeac19fae5d7adf6539f215ea809bd5a"
LAW_BLOB = "eed964f0b4bc152ed2319a3f47d5078129845acf"
LAW_SHA = "ecbbd9b423436e34d1e65d7a5012efc842821c5b7b7155d824866c32ba2c4985"
VALIDATOR_BLOB = "c945981e228a3a429b324f5ddb964b79841a9e5d"
VALIDATOR_SHA = "67b2eb36bd13cc6154ae4c5039bcf4d63d43cd971b6c8594379b47b1c38d9cf0"
SOURCES = {
    "founder": (51458053365, 17715578222, "janus-g67-inherited-training-51458053365",
                "948273a00fa30b73a635af7867765967b873ae658441e738da6bf03adf80b7b1",
                "9f4fec36743412391ea3486176e934d965359c6e"),
    "descendant": (52130957126, 17985380377, "janus-g68-founder-descent-52130957126",
                   "a18a55138a31bbe5738861d30b83c4c38489033cbc063f7349403ade49fed92c",
                   "b5d7722570145330082fcc590d015cd85f73152e"),
    "examiner": (52298603437, 18050429891, "janus-g68-independent-maat-entry-52298603437",
                 "e1ae6b13ea2a1523349d4b84601d67f42695c24bc8f77d076408b0738a238523",
                 "8ce06b776153aa303918fea54f3c8530a9234d36"),
}
PRODUCER_SEAL = "821970a23d1f767e53ecf98e3d49ff338c29f9b9051e1985907ee5c37c645adb"
EXAM_RAW = {
    "cold-restore.json": "dc01908307e85588266c8a563ae3899fe381558e466d861ca3be0eb1b0b4e335",
    "survive-custody.json": "2227a167bc8b001aa8e4d12b42aa48065e49c8c7a297c7cb11e2ed4feb4d9aa0",
    "survive-maat.json": "386859519bd22f62b31b6b0ab1216beda00678c8e7f731a54c7e7b154c8a2640",
    "trainer-protection-binding.json": "1f8cd6b61ad0cc87e5e97ae87536297f306376d0507f9d01e01059daf86d3a4a",
}
def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def seal(obj):
    return {**obj, "sha256": digest(obj)}

def checked_seal(obj):
    need(isinstance(obj, dict) and obj.get("sha256") ==
         digest({k:v for k,v in obj.items() if k != "sha256"}), "RECEIPT_SEAL")
    return obj

def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], timeout=45))

def blob(blob_id, expected):
    data = api("repos/Hawkar-usls/janus-meta-registry/git/blobs/" + blob_id)
    raw = base64.b64decode(data["content"])
    need(data["sha"] == blob_id and sha(raw) == expected, "CSTL_BLOB_MISMATCH")
    return raw

def source_meta(key):
    run, artifact, name, checksum, head = SOURCES[key]
    r = api(f"repos/{REPO}/actions/runs/{run}")
    a = api(f"repos/{REPO}/actions/artifacts/{artifact}")
    need(r["id"] == run and r["head_sha"] == head and r["conclusion"] == "success"
         and r["repository"]["full_name"] == REPO and r["head_repository"]["full_name"] == REPO,
         "SOURCE_RUN_IDENTITY:" + key)
    if key == "examiner":
        need(r["workflow_id"] == 468047552 and r["head_branch"] == "main"
             and r["event"] == "push" and r["run_attempt"] == 1, "INDEPENDENT_EXAMINER_IDENTITY")
    need(a["id"] == artifact and a["name"] == name and a["digest"] == "sha256:" + checksum
         and a["expired"] is False and a["workflow_run"]["id"] == run
         and a["workflow_run"]["head_sha"] == head, "SOURCE_ARTIFACT_IDENTITY:" + key)
    return {"run":run,"artifact_id":artifact,"name":name,"zip_sha256":checksum,"head_sha":head}

def archive(meta, names):
    # Only the explicitly listed members are read; no extraction or checkpoint loading.
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "artifact.zip"
        subprocess.run(["curl","--fail","--silent","--show-error","--location",
                        "--max-time","90","--header","Authorization: Bearer "+os.environ["GH_TOKEN"],
                        "--output",str(p),f"https://api.github.com/repos/{REPO}/actions/artifacts/{meta['artifact_id']}/zip"],
                       check=True, capture_output=True)
        need(p.stat().st_size <= 100_000_000 and sha(p.read_bytes()) == meta["zip_sha256"], "ZIP_DIGEST")
        with zipfile.ZipFile(p) as z:
            out = {}
            for n in names:
                need(z.namelist().count(n) == 1 and z.getinfo(n).file_size <= 10_000_000, "ZIP_MEMBER:" + n)
                out[n] = z.read(n)
            return out

def verify_sources(founder, descendant, examiner):
    need(sha(founder["candidate.pt"]) == PARENT and sha(descendant["candidate.pt"]) == CHILD, "EXACT_CHECKPOINTS")
    f = json.loads(founder["training-receipt.json"])
    p = checked_seal(json.loads(descendant["generation-receipt.json"]))
    need(f["candidate_checkpoint_sha256"] == PARENT and
         p["schema"] == "janus.native.g68.founder_descent.r1" and p["sha256"] == PRODUCER_SEAL
         and p["parent_generation"] == 67 and p["generation"] == 68
         and p["founder_sha256"] == PARENT and p["candidate_sha256"] == CHILD
         and str(p["source_run"]) == str(SOURCES["founder"][0])
         and p["optimizer_step_before"] == 36 and p["optimizer_step_after"] == 48
         and p["new_gradient_updates"] == 12 and p["status"] == "SHADOW_RESEARCH_ONLY"
         and p["production_authority"] is False and p["champion_modified"] is False, "PRODUCER_LINEAGE")
    fm = checked_seal(json.loads(founder["continuity/latest.json"])["manifest"])
    dm = checked_seal(json.loads(descendant["continuity/latest.json"])["manifest"])
    dr = checked_seal(json.loads(descendant["continuity/latest-receipt.json"]))
    need(fm["sha256"] == p["founder_continuity_manifest_sha256"] and
         dm["sha256"] == p["descendant_continuity_manifest_sha256"] and
         dr["sha256"] == p["descendant_continuity_receipt_sha256"] and
         dr["manifest_sha256"] == dm["sha256"], "CONTINUITY_BINDING")
    records = {}
    for name, expected in EXAM_RAW.items():
        need(sha(examiner[name]) == expected, "EXAM_RAW_SHA:" + name)
        rec = checked_seal(json.loads(examiner[name]))
        need(rec["parent_sha256"] == PARENT and rec["candidate_sha256"] == CHILD
             and str(rec["independent_run"]) == str(SOURCES["examiner"][0])
             and rec["promotion_authority"] is False, "EXAM_IDENTITY:" + name)
        records[name] = rec
    cold, custody, exam, binding = (records[k] for k in ("cold-restore.json","survive-custody.json","survive-maat.json","trainer-protection-binding.json"))
    need(cold["producer_receipt_sha256"] == p["sha256"] and
         cold["manifest_sha256"] == dm["sha256"] and cold["continuity_receipt_sha256"] == dr["sha256"]
         and cold["producer_artifact_id"] == SOURCES["descendant"][1]
         and cold["optimizer_step"] == 48 and cold["restored_trace_entries"] == 12
         and all(cold[k] is True for k in ("weights_restored","adamw_restored","python_rng_restored","torch_rng_restored","batch_rng_restored"))
         and cold["survive_maps_restored"] is False and cold["source_exclusion_proven"] is False
         and custody["cold_restore_sha256"] == cold["sha256"]
         and custody["historical_descendant_maps_applied_proven"] is False
         and custody["survive_maps_restored"] is False
         and binding["training_authorized"] is False
         and all(r["survive_status"] == r["maat_status"] == "HOLD" for r in records.values())
         and exam["maat_exams"] == {k:"HOLD" for k in EXAMS}, "EXAM_BOUNDARY")
    return {"founder_training_sha256":sha(founder["training-receipt.json"]),
            "producer_receipt_sha256":p["sha256"],"founder_manifest_sha256":fm["sha256"],
            "descendant_manifest_sha256":dm["sha256"],"descendant_continuity_receipt_sha256":dr["sha256"],
            "exam_receipts":{k:{"raw_sha256":EXAM_RAW[k],"seal":v["sha256"]} for k,v in records.items()},
            "restored":{k:cold[k] for k in ("weights_restored","adamw_restored","python_rng_restored","torch_rng_restored","batch_rng_restored","survive_maps_restored","source_exclusion_proven")},
            "historical_training_updates":p["new_gradient_updates"],"optimizer_step_before":36,
            "optimizer_step_after":48,"survive_status":exam["survive_status"],"maat_exams":exam["maat_exams"],
            "anchor_nonregression":exam["anchor_nonregression"],"relative_regression":exam["relative_regression"]}

def packet(evidence, state):
    bind = digest({"parent_sha256":PARENT,"candidate_sha256":CHILD})
    return {"packet_id":"CSTL-G67-G68-SHADOW-"+bind,"impact_level":"HIGH","stages":{
        "knowledge":{"receipt_id":"knowledge","evidence_ref":evidence["producer_receipt_sha256"],"verified":True},
        "embodiment":{"receipt_id":"embodiment","carrier_ref":CHILD,
                      "encoding_ref":evidence["descendant_manifest_sha256"],"knowledge_ref":"knowledge","verified":True},
        "identity_binding":{"receipt_id":"identity","subject_id":PARENT,"binding_id":bind,
                            "provenance_ref":evidence["exam_receipts"]["cold-restore.json"]["seal"],
                            "embodiment_ref":"embodiment","verified":True},
        "context":{"receipt_id":"context","context_id":state["state_canonical_sha256"],"binding_id":bind,
                   "identity_ref":"identity","verified":True}}}

def build(founder_dir=None):
    state = read_champion_state()
    law = blob(LAW_BLOB, LAW_SHA)
    validator = blob(VALIDATOR_BLOB, VALIDATOR_SHA)
    namespace = {"__name__":"janus_cstl_reference_verified"}
    exec(compile(validator, "verified_cstl_reference.py","exec"), namespace)
    sources = {k:source_meta(k) for k in SOURCES}
    fn = ["candidate.pt","training-receipt.json","continuity/latest.json"]
    if founder_dir:
        founder = {n:(founder_dir/n).read_bytes() for n in fn}
        sources["founder"]["zip_verified_here"] = False
        sources["founder"]["custody"] = "EXISTING_CONTROLLER_DOWNLOAD_EXACT_CHECKPOINT_AND_RECEIPT_BINDING"
    else:
        founder = archive(sources["founder"],fn)
        sources["founder"]["zip_verified_here"] = True
    descendant = archive(sources["descendant"],["candidate.pt","generation-receipt.json","continuity/latest.json","continuity/latest-receipt.json"])
    examiner = archive(sources["examiner"],list(EXAM_RAW))
    for k in ("descendant","examiner"):
        sources[k]["zip_verified_here"] = True
    evidence = verify_sources(founder,descendant,examiner)
    p = packet(evidence,state)
    validate = namespace["validate_packet"]
    result = validate(p)
    need(result["decision"] == "HOLD" and result["first_gap"] == "authorization" and
         result["authoritative_state_committed"] is False, "CSTL_EXPECTED_SHADOW_HOLD")
    # Engineering negative controls, not new science: mutate only a copy of the actual packet.
    shortcut = copy.deepcopy(p)
    shortcut["stages"]["transition"] = {"executed":True}
    rejected = validate(shortcut)
    need(rejected["decision"] == "REJECT" and rejected["reason_code"] == "FORBIDDEN_SHORTCUT", "CSTL_BYPASS_TEST")
    corrupt = dict(examiner)
    corrupt["cold-restore.json"] += b" "
    try:
        verify_sources(founder,descendant,corrupt)
    except ValueError as err:
        need(str(err) == "EXAM_RAW_SHA:cold-restore.json","WRONG_NEGATIVE_TEST")
    else:
        raise ValueError("TAMPER_NOT_REJECTED")
    return {"status":"VERIFIED_SHADOW_HOLD","canonical_state":state,
            "sources":sources,"evidence":evidence,"packet":p,"cstl_decision":result,
            "reference":{"law_blob":LAW_BLOB,"law_sha256":sha(law),"validator_blob":VALIDATOR_BLOB,
                         "validator_sha256":sha(validator)},
            "negative_controls":{"authorization_shortcut":"REJECT","tampered_exam_bytes":"REJECT"}}

def bind(state, report_path):
    """Mandatory read-only lane for this exact shadow pair; never change canonical decide()."""
    raw = report_path.read_bytes()
    obs = checked_seal(json.loads(raw))
    need(obs["schema"] == "janus.generation.cstl.shadow.r1" and obs["run_id"] == os.environ["GITHUB_RUN_ID"]
         and obs["head_sha"] == os.environ["GITHUB_SHA"]
         and obs["parent_sha256"] == PARENT and obs["candidate_sha256"] == CHILD
         and obs["production_authority"] is False and obs["training_authorized"] is False, "CSTL_OBSERVATION_BINDING")
    if obs["status"] == "VERIFIED_SHADOW_HOLD":
        need(obs["canonical_state"] == state and obs["cstl_decision"]["decision"] == "HOLD"
             and obs["cstl_decision"]["first_gap"] == "authorization" and obs["cstl_decision"]["authoritative_state_committed"] is False,
             "CSTL_STATE_OR_DECISION_DRIFT")
    else:
        need(obs["status"] == "SOURCE_UNAVAILABLE_HOLD", "UNKNOWN_CSTL_STATUS")
    # Do not forge receipt kinds from independently sourced diagnostic JSON.
    # Ask the same controller about the true candidate on the true current state.
    normal = decide(state,{"generation":68,"parent_sha256":PARENT,"candidate_sha256":CHILD})
    need(normal["decision"] != "ELIGIBLE_FOR_SEPARATE_ATOMIC_PROMOTION", "UNEXPECTED_SHADOW_ELIGIBILITY")
    return {"schema":"janus.generation.controller.cstl_shadow_admission.r1",
            "parent_generation":67,"generation":68,"parent_sha256":PARENT,"candidate_sha256":CHILD,
            "canonical_parent_match":state["generation"] == 67 and state["champion_sha256"] == PARENT,
            "ordinary_controller_decision":normal,"cstl_observation_status":obs["status"],
            "cstl_decision":obs.get("cstl_decision"),"observation_sha256":obs["sha256"],
            "observation_file_sha256":sha(raw),"admission_decision":"HOLD",
            "training_authorized":False,"promotion_authority":False,"production_authority":False,
            "native_model_skill":"NOT_TESTED","gradient_updates_this_run":0}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--founder-dir",type=Path)
    a.add_argument("--require-verified",action="store_true")
    args = a.parse_args()
    need(os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_REPOSITORY") == REPO,
         "AUTHORIZED_ACTIONS_ONLY")
    try:
        result = build(args.founder_dir)
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError,zipfile.BadZipFile) as exc:
        # Do not print subprocess arguments (may contain authorization headers).
        result = {"status":"SOURCE_UNAVAILABLE_HOLD","error_type":type(exc).__name__,
                  "reason":str(exc) if isinstance(exc,ValueError) and not isinstance(exc,json.JSONDecodeError) else "SOURCE_OR_INTEGRITY_UNAVAILABLE"}
    report = seal({"schema":"janus.generation.cstl.shadow.r1","run_id":os.environ["GITHUB_RUN_ID"],
                   "head_sha":os.environ["GITHUB_SHA"],"parent_sha256":PARENT,"candidate_sha256":CHILD,
                   "training_authorized":False,"production_authority":False,**result})
    ROOT.mkdir(parents=True,exist_ok=True)
    path = ROOT/"cstl-shadow-evidence.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("CSTL_SHADOW="+json.dumps(report,sort_keys=True))
    if args.require_verified:
        need(result["status"] == "VERIFIED_SHADOW_HOLD","CSTL_REAL_EVIDENCE_NOT_VERIFIED")
        shadow = bind(read_champion_state(),path)
        need(shadow["admission_decision"] == "HOLD" and shadow["production_authority"] is False,
             "SHADOW_GATE_NOT_FAIL_CLOSED")

if __name__ == "__main__":
    main()
