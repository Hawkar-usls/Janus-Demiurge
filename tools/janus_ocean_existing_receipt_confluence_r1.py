"""Ocean confluence of existing JANUS receipts: read-only, fail-closed, no learning."""
import argparse
import hashlib
import json
from pathlib import Path

ROLES = ("river_confluence", "ocean_registry_bridge", "generation_controller",
         "native_anchor", "survive", "independent_maat", "native_context_shadow", "semantic_comparator_shadow", "physical_policy_shadow", "temporal_four_views_shadow")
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


def temporal_four_views_metadata(obj):
    """Only bounded live temporal evidence metadata; no learning labels or MAAT credit."""
    from janus_model.extensions.temporal_address import verified, sha
    from janus_model.extensions.temporal_omnipresence import FOUR_SCHEMA, MAX_FOUR_ATTEMPTS, FRESH_AFTER
    flags = ("sealed_exam_used","training_admitted","training_executed",
             "promotion_authority","independent_capability_exam")
    if (not verified(obj) or obj.get("schema") != FOUR_SCHEMA
            or obj.get("fresh_after_utc") != FRESH_AFTER
            or any(obj.get(k) is not False for k in flags)
            or obj.get("synthetic_rows") != 0 or obj.get("authority_delta") != 0
            or obj.get("survive") != "NOT_RUN" or obj.get("maat") != "HOLD"):
        raise ValueError("TEMPORAL_FOUR_VIEWS_AUTHORITY_HOLD")
    sha(obj.get("index_sha256"))
    cases = obj.get("observations")
    count = obj.get("selected_attempts")
    total = obj.get("archive_live_attempts")
    if (not isinstance(cases,list) or type(count) is not int or type(total) is not int
            or not 0 <= count <= min(MAX_FOUR_ATTEMPTS,total) or len(cases) != count):
        raise ValueError("TEMPORAL_FOUR_VIEWS_COHORT_HOLD")
    source = obj.get("source_commit")
    if source == "NONE":
        if count or total:
            raise ValueError("TEMPORAL_FOUR_VIEWS_SOURCE_HOLD")
    elif not isinstance(source,str) or len(source)!=40 or any(c not in "0123456789abcdef" for c in source):
        raise ValueError("TEMPORAL_FOUR_VIEWS_SOURCE_HOLD")
    seen = set()
    for r in cases:
        if (not isinstance(r,dict) or r.get("source_commit") != source
                or type(r.get("fresh_after_cutoff")) is not bool
                or type(r.get("platform_corroborated")) is not bool
                or r.get("causal",{}).get("local_ancestor_chain_verified") is not True
                or r.get("causal",{}).get("cross_attempt_relation") != "UNKNOWN_NOT_GLOBAL_ORDER"
                or r.get("physical",{}).get("proper_time_claim") is not False
                or r.get("informational",{}).get("restore_authority") is not False
                or r.get("evolutionary",{}).get("independent_maat") is not False
                or r.get("evolutionary",{}).get("capability_gain") is not None):
            raise ValueError("TEMPORAL_FOUR_VIEWS_CASE_HOLD")
        ident = (r.get("run"),r.get("attempt"))
        if ident in seen:
            raise ValueError("TEMPORAL_FOUR_VIEWS_DUPLICATE")
        seen.add(ident)
        for k in ("timeline_receipt_sha256","chronos_sha256","journal_tip"):
            sha(r.get(k))
    corroborated = sum(r["platform_corroborated"] for r in cases)
    fresh = sum(r["platform_corroborated"] and r["fresh_after_cutoff"] for r in cases)
    if (obj.get("platform_corroborated_attempts") != corroborated
            or obj.get("fresh_platform_corroborated_attempts") != fresh
            or obj.get("status") != ("FRESH_PLATFORM_CORROBORATED_OBSERVATIONS_REVIEW_HOLD" if fresh
                                    else "HOLD_NO_FRESH_PLATFORM_CORROBORATED_OBSERVATIONS")):
        raise ValueError("TEMPORAL_FOUR_VIEWS_SUMMARY_HOLD")
    return {"source_content_sha256":obj["sha256"],"source_commit":source,"selected_attempts":count,
            "platform_corroborated_attempts":corroborated,"fresh_platform_corroborated_attempts":fresh,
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
        if role == "temporal_four_views_shadow":
            record.update(temporal_four_views_metadata(obj))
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


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--receipt", nargs=2, action="append", metavar=("ROLE", "PATH"))
    mode.add_argument("--native-cortex-root", type=Path)
    p.add_argument("--pointer", type=Path)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    target = Path(args.output)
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
