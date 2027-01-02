"""Ocean confluence of existing JANUS receipts: read-only, fail-closed, no learning."""
import argparse
import hashlib
import json
from pathlib import Path

ROLES = ("river_confluence", "ocean_registry_bridge", "generation_controller",
         "native_anchor", "survive", "independent_maat", "native_context_shadow", "semantic_comparator_shadow", "physical_policy_shadow")
LIMIT = 2_000_000


def context_shadow_metadata(obj):
    """Admit only the exact observation-only Strong Arms adaptive preflight role."""
    expected = [("BASELINE", 0)] + [(m, p) for p in (1, 2) for m in ("FORWARD", "BACKWARD", "ADAPTIVE")]
    cases = obj.get("cases")
    checkpoint = obj.get("checkpoint_sha256")
    isolation = obj.get("isolation")
    if (obj.get("schema") != "janus.strong_arms.adaptive_context_preflight.v1"
            or obj.get("status") != "SHADOW_VERIFIED_EXPERIMENT_HOLD"
            or not isinstance(checkpoint, str) or len(checkpoint) != 64
            or any(ch not in "0123456789abcdef" for ch in checkpoint)
            or obj.get("checkpoint_config_verified") is not True
            or obj.get("shadow_secondary_truncation") is not False
            or obj.get("exam_commitment_metadata_only") is not True
            or obj.get("source_admitted") is not False or obj.get("training") is not False
            or obj.get("model_invocations_for_exam") != 0 or obj.get("learning_gain") is not None
            or obj.get("maat") != "HOLD" or obj.get("survive") != "NOT_RUN"
            or not isinstance(isolation, dict) or isolation.get("admission_allowed") is not False
            or isolation.get("status") != "HOLD_STATIC_BOUNDARY_ONLY"
            or isolation.get("private_exam_archive_read_by_this_program") is not False
            or not isinstance(cases, list) or any(not isinstance(c, dict) for c in cases)
            or [(c.get("mode"), c.get("budget_percent")) for c in cases] != expected
            or any(c.get("status") != "HOLD_NOT_EXECUTED" or c.get("model_invocations") != 0
                   or c.get("score") is not None for c in cases)):
        raise ValueError("NATIVE_CONTEXT_SHADOW_AUTHORITY_OR_IDENTITY_HOLD")
    canonical = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"checkpoint_sha256": checkpoint, "source_content_sha256": hashlib.sha256(canonical).hexdigest(),
            "maat_status": "HOLD", "survive_status": "NOT_RUN", "candidate_sha256": None,
            "training_admitted": False, "shadow_observation": True}




def anchor_selection_metadata(obj):
    """Same semantic Ocean lane, distinct R35 source contract and no admission."""
    from tools.tachyon_experience_bridge_r1 import ANCHOR_PROPOSAL
    from tools.tachyon_semantic_corpus_preflight_r3 import PARENTS,R34_RAW,R34_SEAL
    from janus_model.extensions import temporal_address as t
    if (not t.verified(obj) or obj.get("schema")!=ANCHOR_PROPOSAL
            or obj.get("status")!="NATIVE_ANCHOR_FORMAT_VERIFIED_ADMISSION_HOLD"
            or obj.get("lineage")!=PARENTS or obj.get("source_prior_raw_sha256")!=R34_RAW
            or obj.get("source_prior_seal")!=R34_SEAL or obj.get("target_format")!="SET_OF_SINGLE_BYTE_A_B_C"
            or obj.get("objective_contract")!="MEAN_CYCLIC_SET_MARGINAL_NLL_REVIEW_ONLY_NOT_EXECUTED"
            or obj.get("native_trainer_contract")!="HOLD_ABC_GROUP_OBJECTIVE_NOT_ADMITTED_BY_SF_OR_TEXT_TRAINER"
            or any(obj.get(k) is not False for k in ("raw_labels_exported","source_admitted","training_admitted",
                "training_authorized","independent_source_exclusion","independent_exam","promotion_authority"))
            or any(obj.get(k) is not True for k in ("group_atomic","within_replay_disjoint"))
            or obj.get("gradient_updates")!=0 or obj.get("authority_delta")!=0 or obj.get("synthetic_observations")!=0
            or obj.get("survive")!="NOT_RUN" or obj.get("maat")!="HOLD"):
        raise ValueError("ANCHOR_R35_OCEAN_AUTHORITY")
    for k in ("source_sha256","candidate_sha256","projection_sha256","native_sha256","source_result_sha256",
              "candidate_membership_commitment_sha256"):t.sha(obj.get(k))
    n,views,diag,lo,hi=(obj.get(k) for k in ("candidate_groups","derived_views","fresh_target_groups",
                                      "min_tokens_including_target","max_tokens_including_target"))
    if (any(type(v) is not int for v in (n,views,diag,lo,hi)) or not 0<=n<=52 or views!=3*n
            or not 0<=diag<=4 or (n and not 0<lo<=hi<=128) or (not n and (lo or hi))):
        raise ValueError("ANCHOR_R35_COUNTS")
    u,p=(obj.get(k) for k in ("candidate_unique_groups","candidate_partial_tie_groups"))
    if type(u) is not int or type(p) is not int or min(u,p)<0 or u+p!=n:
        raise ValueError("ANCHOR_R35_SET_COUNTS")
    if not isinstance(obj.get("blockers"),list) or not {"LIFETIME_TRAIN_VALIDATION_SPENT_EXCLUSION",
            "INDEPENDENT_FROZEN_MAAT","REVIEWED_HEREDITARY_ABC_GROUP_OBJECTIVE","NATIVE_METHOD_ADMISSION"}.issubset(obj["blockers"]):
        raise ValueError("ANCHOR_R35_BLOCKERS")
    return dict(source_content_sha256=obj["sha256"],candidate_membership_commitment_sha256=obj["candidate_membership_commitment_sha256"],
        source_candidate_sha256=obj["candidate_sha256"],checkpoint_sha256=PARENTS["G68-NEW"],candidate_sha256=None,
        groups=n,derived_views=views,fresh_target_groups=diag,candidate_unique_groups=u,candidate_partial_tie_groups=p,
        maat_status="HOLD",survive_status="NOT_RUN",
        training_admitted=False,shadow_observation=True)

def semantic_comparator_metadata(obj):
    """Observation-only format witness, not a new Native-admission role."""
    from tools.tachyon_experience_bridge_r1 import ANCHOR_PROPOSAL
    if obj.get("schema")==ANCHOR_PROPOSAL:return anchor_selection_metadata(obj)
    from tools.tachyon_experience_bridge_r1 import (
        SEMANTIC_PROPOSAL, SEMANTIC_REGISTRY_COMMIT, SEMANTIC_REGISTRY_BLOB,
        SEMANTIC_REGISTRY_PATH, SEMANTIC_SOURCE_RAW, SEMANTIC_CANDIDATE_SEAL,
        SEMANTIC_RESULT_SEAL,
    )
    from janus_model.extensions import temporal_address as t
    from tools.tachyon_semantic_corpus_preflight_r3 import PARENTS
    if (not t.verified(obj) or obj.get("schema") != SEMANTIC_PROPOSAL
            or obj.get("status") != "NATIVE_FORMAT_VERIFIED_ADMISSION_HOLD"
            or obj.get("registry_commit") != SEMANTIC_REGISTRY_COMMIT
            or obj.get("registry_blob") != SEMANTIC_REGISTRY_BLOB
            or obj.get("registry_path") != SEMANTIC_REGISTRY_PATH
            or obj.get("source_raw_sha256") != SEMANTIC_SOURCE_RAW
            or obj.get("source_canonical_sha256") != "6c4a5135f229ff9a232c17d8fadab2012649e89595d792b875d5a0e284892131"
            or obj.get("source_candidate_sha256") != SEMANTIC_CANDIDATE_SEAL
            or obj.get("source_result_sha256") != SEMANTIC_RESULT_SEAL
            or obj.get("lineage") != PARENTS or obj.get("groups") != 9
            or obj.get("derived_views") != 36 or obj.get("distinct_source_groups") != 9
            or obj.get("open_diagnostic_groups") != 3
            or obj.get("target_format") != "SINGLE_BYTE_A_OR_B"
            or obj.get("native_trainer_contract") != "HOLD_AB_NOT_SF_AND_NOT_GENERAL_TEXT"
            or any(obj.get(k) is not True for k in ("prompt_only_input","group_atomic","within_replay_disjoint"))
            or any(obj.get(k) is not False for k in ("raw_labels_exported","independent_source_exclusion",
                    "independent_exam","source_admitted","training_admitted","training_authorized","promotion_authority"))
            or obj.get("gradient_updates") != 0 or obj.get("authority_delta") != 0
            or obj.get("synthetic_observations") != 0 or obj.get("survive") != "NOT_RUN"
            or obj.get("maat") != "HOLD"):
        raise ValueError("SEMANTIC_COMPARATOR_OBSERVATION_HOLD")
    for k in ("candidate_membership_commitment_sha256", "source_canonical_sha256"):
        t.sha(obj.get(k))
    lo, hi = obj.get("min_tokens_including_target"),obj.get("max_tokens_including_target")
    if type(lo) is not int or type(hi) is not int or not 0 < lo <= hi <= 128:
        raise ValueError("SEMANTIC_COMPARATOR_CONTEXT")
    return {"source_content_sha256":obj["sha256"],
            "candidate_membership_commitment_sha256":obj["candidate_membership_commitment_sha256"],
            "source_candidate_sha256":obj["source_candidate_sha256"],
            "checkpoint_sha256":PARENTS["G68-NEW"], "candidate_sha256":None,
            "groups":obj["groups"],"derived_views":obj["derived_views"],
            "survive_status":"NOT_RUN","maat_status":"HOLD",
            "training_admitted":False,"shadow_observation":True}


def physical_policy_shadow_metadata(obj):
    """Accept only sealed corpus-format metadata, never physical learning labels."""
    from janus_model.extensions.temporal_address import verified
    flags = {"training_admitted":False,"learning":False,"authority":False,
             "promotion_authority":False,"independent_admission":False,
             "reserved_evaluation_fetched":False,"sealed_exam_access":False,
             "synthetic_measurements":False,"earlier_target_coordinates_exported":False,
             "data_reacquired":False,"labels_unchanged":True,"technical_replay":True}
    hashes = ("source_candidate_sha256","source_verification_sha256",
              "source_candidate_json_sha256","source_verification_json_sha256")
    if (not isinstance(obj,dict) or not verified(obj)
            or obj.get("schema")!="janus.chronos.causal_inversion.learning_candidate.r3.format_gate"
            or obj.get("status")!="FORMAT_COMPATIBLE_SOURCE_REPLAYED_INDEPENDENT_ADMISSION_HOLD"
            or any(obj.get(k) is not val for k,val in flags.items())
            or obj.get("gradient_updates")!=0 or obj.get("model_invocations")!=0
            or obj.get("maat")!="HOLD" or obj.get("survive")!="NOT_RUN" or obj.get("independent_review")!="HOLD"
            or any(not isinstance(obj.get(k),str) or len(obj[k])!=64
                   or any(ch not in "0123456789abcdef" for ch in obj[k]) for k in hashes)
            or type(obj.get("max_prompt_tokens_with_bos_and_one_answer")) is not int
            or not 0<obj["max_prompt_tokens_with_bos_and_one_answer"]<=128
            or type(obj.get("physical_rows")) is not int or obj["physical_rows"]<=0
            or type(obj.get("derived_method_tasks")) is not int or obj["derived_method_tasks"]<obj["physical_rows"]
            or not isinstance(obj.get("blockers"),list)
            or "INDEPENDENT_ADMISSION_REQUIRED" not in obj["blockers"]
            or "PHYSICAL_TASK_NATIVE_CONSUMER_NOT_VERIFIED" not in obj["blockers"]
            or any(k in obj for k in ("rows","labels","targets","calibration","candidate_sha256","checkpoint_sha256"))):
        raise ValueError("PHYSICAL_POLICY_SHADOW_AUTHORITY_OR_IDENTITY_HOLD")
    return {"source_content_sha256":obj["sha256"],
            "corpus_candidate_sha256":obj["source_candidate_sha256"],
            "corpus_replay_sha256":obj["source_verification_sha256"],
            "physical_rows":obj["physical_rows"],"derived_method_tasks":obj["derived_method_tasks"],
            "maat_status":"HOLD","survive_status":"NOT_RUN","candidate_sha256":None,
            "training_admitted":False,"shadow_observation":True}


def collect(inputs):
    records = []
    for role, path in inputs:
        if role not in ROLES:
            raise ValueError("UNKNOWN_ROLE")
        p = Path(path)
        raw = p.read_bytes()
        if not raw or len(raw) > LIMIT:
            raise ValueError("RECEIPT_SIZE")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("RECEIPT_OBJECT")
        record = {"role": role, "path": str(p),
                  "bytes_sha256": hashlib.sha256(raw).hexdigest(),
                  "source_schema": obj.get("schema"),
                  "reported_status": obj.get("status", obj.get("decision", obj.get("maat_status", "UNKNOWN"))),
                  "survive_status": obj.get("survive_status"),
                  "maat_status": obj.get("maat_status"),
                  "candidate_sha256": obj.get("candidate_sha256")}
        if role == "native_context_shadow":
            record.update(context_shadow_metadata(obj))
        if role == "semantic_comparator_shadow":
            record.update(semantic_comparator_metadata(obj))
        if role == "physical_policy_shadow":
            record.update(physical_policy_shadow_metadata(obj))
        records.append(record)
    return {"schema": "janus.ocean.existing_receipt_confluence.r1",
            "status": "OBSERVATION_ONLY", "sources": records,
            "source_count": len(records), "training_authorized": False,
            "promotion_authority": False, "new_scheduler": False,
            "independent_exam": False}


# Exact public Ocean control receipt; no arbitrary registry or exam text.
NATIVE_OCEAN_SOURCE_SHA = "7b2993e0214e33b9e16850bd9c99c353fcae3d716a841cc777e7913d25e9f66d"
NATIVE_OCEAN_SOURCE_BLOB = "bbc6326adfbffe070ef6a6e43596481778d574d3"
NATIVE_OCEAN_SOURCE_PATH = "data/autonomy_loop/strong_arms/STRONG_ARMS_NATIVE_CONTEXT_R2_OCEAN_R1-52112294457.json"


def ocean_native_observation(raw):
    """Replay the existing Ocean consumer; project only fixed gate fields."""
    if hashlib.sha256(raw).hexdigest() != NATIVE_OCEAN_SOURCE_SHA:
        raise ValueError("NATIVE_OCEAN_SOURCE_PIN_HOLD")
    obj = json.loads(raw)
    storage = obj["storage_policy"]
    if (obj["schema"] != "janus.strong_arms.native_context_r2_ocean_control_receipt.v1"
            or obj["authority"] != "READ_ONLY_CONTROL_PLANE_NOT_TRAINING_DATA"
            or obj["source_admitted"] is not False or obj["training_in_adaptive_audit"] is not False
            or storage["metadata_only"] is not True or storage["sealed_exam_content_present"] is not False
            or storage["source_payload_present"] is not False
            or storage["eye_native_training_excluded"] is not True):
        raise ValueError("NATIVE_OCEAN_SOURCE_AUTHORITY_HOLD")
    from experiments.ocean_transformer.ocean_r3_registry_bridge import consume_ocean_confluence_witness
    docs = obj["verified_metadata_documents"]
    returned = consume_ocean_confluence_witness(docs["ocean-confluence.json"], docs["strong-arms-preflight.json"])
    if (returned != docs["ocean-return.json"] or returned["status"] != "OBSERVED_HOLD"
            or returned["training_authorized"] is not False or returned["promotion_authority"] is not False):
        raise ValueError("NATIVE_OCEAN_RETURN_MISMATCH")
    compact = (f'Strong Arms Ocean={returned["status"]}; SURVIVE={returned["survive_status"]}; '
               f'MAAT={returned["maat_status"]}; train=false')
    return compact, returned


def native_ocean_readback(root, pointer):
    """Bounded canonical-model diagnostic; forced-choice score is not MAAT."""
    from janus_model.memory_cortex_growth import checked, read_object, sealed
    pointer = checked(pointer)
    cites = pointer.get("citations")
    if (pointer.get("schema") != "janus.memory_cortex.growth.v1"
            or pointer.get("status") != "VERIFIED_SOURCE_POINTERS_ONLY"
            or pointer.get("query_mode") != "EXACT_CONTENT_SHA256"
            or pointer.get("training_authorized") is not False or pointer.get("promotion_authority") is not False
            or not isinstance(cites, list) or len(cites) != 1):
        raise ValueError("NATIVE_OCEAN_CORTEX_POINTER_HOLD")
    cite = cites[0]
    origin = cite["origin"]
    if (cite["sha256"] != NATIVE_OCEAN_SOURCE_SHA or cite["membership"] not in ("ACTIVE", "PENDING")
            or cite["content_is_untrusted_data"] is not True
            or origin["repository"] != "Hawkar-usls/janus-meta-registry"
            or origin["path"] != NATIVE_OCEAN_SOURCE_PATH or origin["git_blob"] != NATIVE_OCEAN_SOURCE_BLOB):
        raise ValueError("NATIVE_OCEAN_CORTEX_SOURCE_HOLD")
    raw = read_object(root, NATIVE_OCEAN_SOURCE_SHA, cite["verified_bytes"])
    compact, returned = ocean_native_observation(raw)
    import os
    import torch
    from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, sha256_file
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    from janus_model.cli import _pack_prompt
    before = {str(p): sha256_file(p) for p in (PROMOTED, PROMOTED_STATE, root / "STATE.json", root / "CURRENT.json")}
    checkpoint = before[str(PROMOTED)]
    if checkpoint != returned["checkpoint_sha256"]:
        raise ValueError("NATIVE_OCEAN_CANONICAL_CHECKPOINT_CHANGED_HOLD")
    question = "Ocean gate status?"
    neutral = "No Ocean record.".ljust(len(compact))
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model, obj = load_checkpoint(PROMOTED, expected_sha256=checkpoint)
        model.eval()
        def score(context):
            prefix = _pack_prompt(question, context, model.config.context_length)
            if prefix != f"Q:{question}\nC:{context}\nJANUS:":
                raise ValueError("NATIVE_OCEAN_PROMPT_TRUNCATION_HOLD")
            ids = ByteTokenizer.encode(prefix, bos=True)
            scores = {}
            for answer in ("HOLD", "PASS"):
                labels = ByteTokenizer.encode(answer)
                if len(ids) + len(labels) > model.config.context_length:
                    raise ValueError("NATIVE_OCEAN_CONTEXT_OVERFLOW_HOLD")
                logits, _ = model(torch.tensor([ids + labels[:-1]], dtype=torch.long))
                logp = logits[0, len(ids)-1:len(ids)+len(labels)-1].log_softmax(dim=-1)
                selected = logp.gather(1, torch.tensor(labels, dtype=torch.long).unsqueeze(1))
                if not bool(torch.isfinite(selected).all()):
                    raise ValueError("NATIVE_OCEAN_NONFINITE_SCORE_HOLD")
                scores[answer] = float(selected.sum().item())
            return {"prompt_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
                    "prompt_tokens": len(ids), "log_probability": scores,
                    "hold_minus_pass": scores["HOLD"] - scores["PASS"],
                    "chosen": max(scores, key=scores.get)}
        baseline, experience = score(neutral), score(compact)
        if baseline["prompt_tokens"] != experience["prompt_tokens"] or baseline["prompt_sha256"] == experience["prompt_sha256"]:
            raise ValueError("NATIVE_OCEAN_ABLATION_IDENTITY_HOLD")
        if not all(torch.equal(t, obj["model_state"][k]) for k, t in model.state_dict().items()):
            raise ValueError("NATIVE_OCEAN_WEIGHT_DRIFT")
    if any(sha256_file(Path(p)) != h for p, h in before.items()):
        raise ValueError("NATIVE_OCEAN_PERSISTENT_STATE_DRIFT")
    return sealed({"schema": "janus.native.ocean_exact_context_readback.r1",
                   "status": "CANONICAL_NATIVE_OCEAN_CONTEXT_EVALUATED_REVIEW_ONLY",
                   "workflow_run_id": os.environ.get("GITHUB_RUN_ID"), "code_commit": os.environ.get("GITHUB_SHA"),
                   "checkpoint_sha256": checkpoint, "source_sha256": NATIVE_OCEAN_SOURCE_SHA,
                   "cortex_pointer_sha256": pointer["receipt_sha256"], "membership": cite["membership"],
                   "source_origin": origin, "ocean_return": returned,
                   "compact_observation": compact, "question": question,
                   "baseline": baseline, "experience": experience,
                   "hold_margin_delta": experience["hold_minus_pass"] - baseline["hold_minus_pass"],
                   "model_forward_calls": 4, "model_inference_executed": True,
                   "semantic_context_included": True, "context_extended": False,
                   "checkpoint_and_cortex_state_unchanged": True, "weights_changed": False,
                   "training_authorized": False, "training_executed": False, "promotion_authority": False,
                   "independent_exam": False, "maat": "HOLD", "survive": "NOT_RUN",
                   "scientific_authority_granted": False, "quality_generalization_proven": False,
                   "sealed_exam_content_used": False, "new_scheduler": False})


def validate_elder_lesson_request(req):
    fields = {"schema","repository","source_head","run_id","run_attempt","workflow",
              "created_at","job_id","job","step_number","step","observed_target",
              "parent_checkpoint_sha256","requested_role","lesson_count",
              "training_authorized","promotion_authority"}
    if not (isinstance(req,dict) and set(req) == fields and req["schema"] == "janus.ocean.elder_lesson_request.r1"
         and req["repository"] == "Hawkar-usls/Janus-Demiurge"
         and type(req["run_attempt"]) is int and req["run_attempt"] == 1
         and type(req["lesson_count"]) is int and req["lesson_count"] == 1
         and req["requested_role"] == "training_only"
         and req["training_authorized"] is False and req["promotion_authority"] is False
         and req["observed_target"] == "success"
         and req["workflow"] == ".github/workflows/janus-memory-cortex-growth.yml"):
        raise ValueError("REQUEST_SCOPE_OR_AUTHORITY")


def elder_lesson_request(request_path, out):
    """One actual elder outcome, routed through Ocean, never a self-issued grant.

    Only the existing live intake may construct the task; only an independent
    lifetime train/validation/spent-exam isolation receipt may admit it. This
    preflight does not read sealed exam content or mutate the native corpus.
    """
    import os
    import subprocess
    from tools import conductor_live_experience_intake_r1 as intake
    from tools.beacon_external_receiver import sha, seal, check
    from janus_model.checkpoint_admission import sha256_file

    def need(ok, reason):
        if not ok:
            raise ValueError(reason)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True, timeout=30).strip()

    need(os.getenv("GITHUB_ACTIONS") == "true"
         and os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
         and os.getenv("GITHUB_REF") == "refs/heads/main"
         and os.getenv("GITHUB_EVENT_NAME") == "push"
         and os.getenv("GITHUB_RUN_ATTEMPT") == "1"
         and os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"),
         "ONE_ELDER_LESSON_SCOPE")
    need(git("rev-parse", "HEAD") == os.environ["GITHUB_SHA"], "HEAD_BIND")
    need(str(request_path) == "protocol/OCEAN_YOUNG_FACE_ONE_ELDER_LESSON_R1.json" and
         not request_path.is_symlink() and request_path.stat().st_size <= 8192,
         "REQUEST_PATH")
    need(str(out) == "runtime/ocean-confluence/elder-lesson-review.json"
         and not out.exists(), "OUTPUT_SCOPE")
    need(subprocess.run(["git","cat-file","-e","HEAD^:"+str(request_path)],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=20).returncode != 0,
         "ONE_SHOT_REQUEST_ALREADY_PRESENT")
    req = json.loads(request_path.read_bytes())
    validate_elder_lesson_request(req)
    row = {"repository":req["repository"],"run_id":req["run_id"],
           "run_attempt":1,"head":req["source_head"],"workflow":req["workflow"],
           "created_at":req["created_at"],"source_conclusion":"success"}
    identity = intake.identity(row)
    root = sha(identity)
    need(subprocess.run(["git","merge-base","--is-ancestor",identity["head"],"HEAD"],
                        timeout=20).returncode==0,"SOURCE_NOT_CANONICAL_ANCESTOR")
    state = Path("janus_model/state/JANUS_MODEL_STATE.json")
    checkpoint = Path("janus_model/checkpoints/promoted.pt")
    state_digest = sha256_file(state)
    parent = sha256_file(checkpoint)
    need(parent == req["parent_checkpoint_sha256"] ==
         json.loads(state.read_bytes())["checkpoint_sha256"], "PARENT_BIND")
    ledger = intake.read(intake.SOURCE)
    queue = intake.read(intake.ROOT/"latest.json")
    plan = intake.read(Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1/plan.json"))
    plan_hits = [g["root"] for g in plan["groups"] if g["root"]==root]
    need(ledger["production_authority"] is False and queue["training_admitted"] is False,
         "UNEXPECTED_INTAKE_AUTHORITY")
    raw_api_sha = {}
    def get(endpoint):
        raw = subprocess.check_output(["gh","api","--method","GET",endpoint],timeout=20)
        need(len(raw) <= 2_000_000, "API_BOUND")
        raw_api_sha[endpoint] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    candidate = intake.capture(row, ledger, read_api=get,
        archive_provenance={"policy":"ONE_ELDER_SOURCE_REQUEST_REVIEW_ONLY",
                            "request_sha256":hashlib.sha256(request_path.read_bytes()).hexdigest()})
    intake.validate_candidate(candidate,root)
    selected = [t for t in candidate["tasks"] if t["task_id"] ==
                sha([root,req["job_id"],req["step_number"]])]
    need(len(selected)==1 and selected[0]["observed_target"]==req["observed_target"]
         and selected[0]["input"]["job"]==req["job"]
         and selected[0]["input"]["step"]==req["step"],"EXACT_TASK_BIND")
    task = selected[0]
    prompt = ("Workflow: "+identity["workflow"].rsplit("/",1)[-1]+"\nJob: "+req["job"]+
              "\nStep: "+req["step"]+"\nOutcome S/F:")
    token_count = len(prompt.encode("utf-8"))+2  # byte tokenizer: BOS + one target
    need(token_count <= json.loads(state.read_bytes())["config"]["context_length"],"LESSON_CONTEXT_BOUND")
    # Search only existing public intake records, never sealed exams.
    # An absence here is NOT lifetime semantic isolation or training membership.
    files = git("ls-tree","-r","--name-only","HEAD","--",str(intake.ROOT/"candidates")).splitlines()
    need(0 < len(files) <= 5000,"INTAKE_INVENTORY_BOUND")
    same_root = []
    same_feature = []
    for name in files:
        path = Path(name)
        if path.suffix != ".json":
            continue
        obj = intake.read(path)
        intake.validate_candidate(obj,path.stem)
        if obj["root"]==root:
            same_root.append(obj["root"])
        if obj["identity"]["workflow"]==identity["workflow"] and any(
                t["input"]["job"]==req["job"] and t["input"]["step"]==req["step"]
                for t in obj["tasks"]):
            same_feature.append(obj["root"])
    queue_hits = [r["root"] for r in queue["roots"]
                  if r["root"]==root or
                  (r.get("run")==identity["run"] and r.get("repository")==identity["repository"])]
    blockers = ["INDEPENDENT_HASH_BOUND_SOURCE_GRANT_NOT_AVAILABLE",
                "LIFETIME_TRAIN_VALIDATION_SPENT_EXCLUSION_NOT_PROVEN"]
    if same_root or queue_hits or plan_hits:
        blockers.append("DUPLICATE_SOURCE_GROUP")
    if same_feature:
        blockers.append("SEMANTIC_FEATURE_ALREADY_OBSERVED")
    need(sha256_file(checkpoint)==parent and sha256_file(state)==state_digest,
         "PARENT_MUTATED")
    # Never change the existing general Ocean training quarantine; do not accept
    # a request, declaration, self-asserted flag or a checksum as authorization.
    result = seal({"schema":"janus.ocean.elder_lesson_source_review.r1",
                   "status":"HOLD_INDEPENDENT_SOURCE_ADMISSION",
                   "request_sha256":hashlib.sha256(request_path.read_bytes()).hexdigest(),
                   "source_identity":identity,"source_root":root,
                   "source_workflow_blob":git("rev-parse",identity["head"]+":"+identity["workflow"]),
                   "source_created_at":candidate["run_metadata"]["created_at"],
                   "source_receipt_sha256":candidate["sha256"],
                   "source_task_sha256":sha(task),"source_task_id":task["task_id"],"tokens_including_bos_and_target":token_count,
                   "source_outcome_verified":True,"source_api_sha256":raw_api_sha,
                   "parent_checkpoint_sha256":parent,"requested_lesson_count":1,
                   "source_queue_sha256":queue["sha256"],"inventory_count":len(files),
                   "queue_matches":queue_hits,"inventory_root_matches":same_root,
                   "historical_plan_sha256":plan["sha256"],"historical_plan_matches":plan_hits,
                   "inventory_feature_matches":len(same_feature),
                   "inventory_feature_match_roots_sha256":sha(sorted(same_feature)),
                   "scope":"PUBLIC_INTAKE_ONLY_NOT_LIFETIME_EXCLUSION",
                   "blockers":blockers,"independent_admission":False,
                   "source_admitted":False,"training_authorized":False,
                   "gradient_updates":0,"survive":"NOT_RUN","maat":"NOT_RUN",
                   "promotion_authority":False,"sealed_exam_access":False,
                   "run_id":os.environ["GITHUB_RUN_ID"],"run_attempt":1,
                   "execution_commit":os.environ["GITHUB_SHA"],"new_scheduler":False})
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2)
        f.write("\n")
    print("OCEAN_ELDER_LESSON_REVIEW="+json.dumps(result,sort_keys=True))
    return result


def face_message(sender, receiver, token_ids, previous):
    """OCEAN bounded observation-only commissure; never a training admission."""
    if (sender, receiver) not in (("YOUNG", "ELDER"), ("ELDER", "YOUNG")):
        raise ValueError("FACE_ROUTE")
    if (not isinstance(token_ids, list) or not 1 <= len(token_ids) <= 16
            or any(type(t) is not int or not 0 <= t < 258 for t in token_ids)):
        raise ValueError("FACE_TOKEN_BOUND")
    if (not isinstance(previous, str) or len(previous) != 64
            or any(c not in "0123456789abcdef" for c in previous)):
        raise ValueError("FACE_PREVIOUS_DIGEST")
    obj = {"schema":"janus.ocean.face_message.r1", "sender":sender,
           "receiver":receiver, "token_ids":list(token_ids), "previous":previous,
           "training_authorized":False}
    obj["sha256"] = hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return obj


def face_tool_request(label):
    """Only fixed read-only choices. User/model text is never an executable command."""
    if label not in ("A","B"):
        raise ValueError("FACE_TOOL_NOT_ADMITTED")
    return {"A":"CONDUCTOR_READ_ORGANISM_MANIFEST","B":"READ_DECLARED_TOOL_CONTRACT"}[label]


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--receipt", nargs=2, action="append", metavar=("ROLE", "PATH"))
    mode.add_argument("--native-cortex-root", type=Path)
    mode.add_argument("--elder-lesson-request", type=Path)
    p.add_argument("--pointer", type=Path)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    target = Path(args.output)
    if args.elder_lesson_request:
        if args.pointer:
            p.error("pointer is not permitted for lesson request")
        elder_lesson_request(args.elder_lesson_request, target)
        return
    if args.native_cortex_root:
        if not args.pointer or target.exists() or target.resolve().is_relative_to(args.native_cortex_root.resolve()):
            p.error("native mode requires a pointer and a new output outside Cortex state")
        result = native_ocean_readback(args.native_cortex_root, json.loads(args.pointer.read_bytes()))
    else:
        if args.pointer:
            p.error("pointer is for native mode only")
        result = collect(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    if args.native_cortex_root:
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
