"""Read-only TACHYON -> JANUS experience boundary.

A verified R40 intake receipt may be proposed for independent review, never
automatically admitted as a training label. No second core or scheduler.
"""
import json
import re
from pathlib import Path
from janus_model.extensions import temporal_address as t

SCHEMA = "janus.tachyon.terminal_attention.intake.r40.v1"
OUT = "janus.organism.tachyon_experience_bridge.r1"

def propose(receipt):
    if type(receipt) is not dict or not t.verified(receipt):
        raise ValueError("INVALID_SOURCE_RECEIPT")
    if receipt.get("schema") != SCHEMA:
        raise ValueError("WRONG_SOURCE_SCHEMA")
    if receipt.get("training_admission") is not False or receipt.get("authority_delta") != 0:
        raise ValueError("SOURCE_AUTHORITY_ESCALATION")
    for field in ("registry_commit", "writer_head"):
        v = receipt.get(field)
        if type(v) is not str or len(v) != 40 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("SOURCE_IDENTITY_" + field)
    writer_run = receipt.get("writer_run")
    if not isinstance(writer_run, str) or not re.fullmatch(r"[0-9]{1,20}", writer_run):
        raise ValueError("SOURCE_WRITER_RUN")
    if not isinstance(receipt.get("consumer_run"), str) or not re.fullmatch(r"[0-9]{1,20}", receipt["consumer_run"]):
        raise ValueError("SOURCE_CONSUMER_RUN")
    if not isinstance(receipt.get("registry_path"), str) or not re.fullmatch(r"data/terminal-adaptive-attention/r40/" + re.escape(writer_run) + r"-[0-9]{1,5}\.json", receipt["registry_path"]):
        raise ValueError("SOURCE_PATH")
    if type(receipt.get("observation")) is not dict:
        raise ValueError("NO_OBSERVATION")
    return t.seal({
        "schema": OUT,
        "source_schema": SCHEMA,
        "source_receipt_sha256": receipt["sha256"],
        "source_registry_commit": receipt["registry_commit"],
        "source_registry_path": receipt["registry_path"],
        "source_writer_head": receipt["writer_head"],
        "source_writer_run": receipt["writer_run"],
        "source_consumer_run": receipt["consumer_run"],
        "source_packet_sha256": receipt.get("causal_attention_r53", {}).get("packet_sha256"),
        "status": "PROPOSED_INDEPENDENT_REVIEW",
        "independent_outcome_attested": False,
        "temporal_leakage_excluded": False,
        "sealed_exam_derivatives_excluded": False,
        "training_admitted": False,
        "gradient_updates": 0,
        "promotion_authority": False,
    })

def propose_anchor(result):
    """R2 observation-only bridge; never converts retrospective scores to labels."""
    if type(result) is not dict or not t.verified(result):
        raise ValueError("INVALID_ANCHOR_RECEIPT")
    if result.get("schema") != "janus.tachyon.temporal_anchor.choice.r2.result":
        raise ValueError("WRONG_ANCHOR_SCHEMA")
    if (result.get("status") != "REAL_NATIVE_ANCHOR_METHOD_CHOICE_REVIEW_HOLD"
            or any(result.get(k) is not False for k in ("training_admission","promotion_authority",
                "learning_admitted","targets_exported","independent_maat"))
            or result.get("authority_delta") != 0 or result.get("gradient_updates") != 0
            or result.get("synthetic_rows") != 0 or result.get("maat") != "HOLD"):
        raise ValueError("ANCHOR_AUTHORITY_ESCALATION")
    for key in ("source_sha256","projection_sha256","native_sha256","r2_code_sha256"):
        if not isinstance(result.get(key),str) or not re.fullmatch(r"[a-f0-9]{64}",result[key]):
            raise ValueError("ANCHOR_DIGEST_"+key)
    if not isinstance(result.get("run_id"),str) or not re.fullmatch(r"[0-9]{1,20}",result["run_id"]):
        raise ValueError("ANCHOR_RUN")
    paired=result.get("paired_native_cases")
    scored=result.get("unique_scored_targets")
    if type(paired) is not int or type(scored) is not int or not 0<=paired<=scored:
        raise ValueError("ANCHOR_ACCOUNTING")
    ck=result.get("native_checkpoint_sha256")
    if paired and (not isinstance(ck,str) or not re.fullmatch(r"[a-f0-9]{64}",ck)):
        raise ValueError("ANCHOR_NATIVE_IDENTITY")
    dirac=result.get("dirac_r34")
    dirac_fields={}
    if dirac is not None:
        if (not t.verified(dirac) or dirac.get("schema")!="janus.tachyon.dirac_m2r.r34.result"
                or dirac.get("native_sha256")!=result["native_sha256"]
                or dirac.get("source_sha256")!=result["source_sha256"]
                or dirac.get("training_admission") is not False
                or dirac.get("promotion_authority") is not False
                or dirac.get("authority_delta")!=0 or dirac.get("gradient_updates")!=0
                or dirac.get("synthetic_rows")!=0
                or dirac.get("logical_routes")!=result.get("stable_anchor_choices")
                or dirac.get("closed_parity_zero")!=dirac.get("logical_routes")
                or dirac.get("architecture_changes")!=0):
            raise ValueError("DIRAC_ANCHOR_RETURN_BINDING")
        dirac_fields={"dirac_result_sha256":dirac["sha256"],
            "dirac_closed_routes":dirac["logical_routes"],"dirac_history_tip":dirac["history_tip"],
            "dirac_training_admission":False}
    return t.seal({
        **dirac_fields,
        "schema": OUT+".temporal_anchor_r2",
        "source_result_sha256":result["sha256"],
        "source_run":result["run_id"],
        "source_checkout_sha":result["checkout_sha"],
        "source_projection_sha256":result["projection_sha256"],
        "source_native_sha256":result["native_sha256"],
        "native_checkpoint_sha256":ck,
        "identity_scope":"ONE_NATIVE_LINEAGE_TACHYON_INTERNAL_ORGAN",
        "status":"PROPOSED_INDEPENDENT_REVIEW" if paired else "HOLD_NO_SCORED_NATIVE_ROUTES",
        "paired_native_cases":paired,"unique_scored_targets":scored,
        "paired_native_route_brier":result.get("paired_native_route_brier"),
        "paired_baseline_brier":result.get("paired_baseline_brier"),
        "independent_outcome_attested":False,
        "temporal_leakage_excluded":False,
        "sealed_exam_derivatives_excluded":False,
        "ocean_training_intake":"REVIEW_ONLY_NOT_ADMITTED",
        "training_admitted":False,"gradient_updates":0,
        "promotion_authority":False,"authority_delta":0,
    })


# Exact, previously observed candidate; this is not a generic admission API.
SEMANTIC_REGISTRY_PATH = "data/autonomy_loop/strong_arms/TACHYON_SEMANTIC_CORPUS_R3-52246382047.json"
SEMANTIC_REGISTRY_COMMIT = "550ab6520880232bcc9d208edc26b819eaeb32a9"
SEMANTIC_REGISTRY_BLOB = "7e03e8134bf6ca0345e82708557389d40cd7b66b"
SEMANTIC_SOURCE_RAW = "dc71e0852d62d72fc4b4d8c61e4581b7346ef22550804261f10a2d7ba54b5feb"
SEMANTIC_CANDIDATE_SEAL = "32c7fcb08e0d4237b046748e1c3dd56c73acd8618f13a55d66fd572a418fd6b7"
SEMANTIC_RESULT_SEAL = "14983724f50a720de493c7a73f6e05dc73e812aaf738ad9b67c8f9406f58a8c8"
SEMANTIC_PROPOSAL = OUT + ".semantic_comparator_r3"

def semantic_adapter(registry_raw, source_raw):
    """Replay exact real observations and Native byte-token format, without training.

    Only hashes, counts and HOLD reasons leave this function. The source includes
    opened research diagnostics, not a sealed exam. Never write tokens/targets
    to the Native training queue or treat this as a source-isolation PASS.
    """
    import hashlib
    from tools import tachyon_semantic_corpus_preflight_r3 as semantic
    from janus_model.model import ByteTokenizer
    def need(condition, reason):
        if not condition:
            raise ValueError(reason)
    need(isinstance(registry_raw, bytes) and 0 < len(registry_raw) <= 2_000_000,
         "SEMANTIC_REGISTRY_SIZE")
    blob = hashlib.sha1(b"blob " + str(len(registry_raw)).encode() + b"\0" + registry_raw).hexdigest()
    need(blob == SEMANTIC_REGISTRY_BLOB, "SEMANTIC_REGISTRY_BLOB")
    need(isinstance(source_raw, bytes) and 0 < len(source_raw) <= 2_000_000 and
         hashlib.sha256(source_raw).hexdigest() == SEMANTIC_SOURCE_RAW, "SEMANTIC_SOURCE_RAW")
    registry, source = json.loads(registry_raw), json.loads(source_raw)
    candidate, result = registry["candidate_payload"], registry["result"]
    need(all(t.verified(x) for x in (source, candidate, result)), "SEMANTIC_SEAL")
    need(registry["schema"] == "janus.meta_registry.tachyon.semantic_choice.r3.corpus_and_lineage_observation.v1"
         and registry["source_run_id"] == 52246382047
         and registry["source_admitted"] is False and registry["training_authorized"] is False
         and registry["training_executed"] is False and registry["promotion_authority"] is False
         and registry["sealed_exam_content_present"] is False
         and registry["diagnostic_target_labels_archived"] is False
         and registry["synthetic_observations"] == 0, "SEMANTIC_REGISTRY_AUTHORITY")
    need(candidate["schema"] == semantic.SCHEMA+".candidate" and result["schema"] == semantic.SCHEMA+".result"
         and source["schema"] == semantic.SCHEMA+".source"
         and candidate["sha256"] == SEMANTIC_CANDIDATE_SEAL
         and result["sha256"] == SEMANTIC_RESULT_SEAL
         and source["sha256"] == candidate["source_sha256"] == result["source_sha256"]
         and result["candidate_sha256"] == candidate["sha256"]
         and result["model_sha256"] == semantic.PARENTS
         and candidate["training_admitted"] is False and candidate["independent_source_exclusion"] is False
         and result["training_admitted"] is False and result["independent_exam"] is False,
         "SEMANTIC_SOURCE_BINDING")
    train, diagnostic, _, _ = semantic.build(source)
    need(candidate["groups"] == train and candidate["summary"] == semantic.summaries(train)
         and result["candidate"] == candidate["summary"]
         and result["diagnostic"] == semantic.summaries(diagnostic), "SEMANTIC_REPLAY")
    # All four transformed views stay in one group. Never count them as four
    # independent observations or turn the AB task into a workflow S/F label.
    groups, tokens, targets, lengths = [], set(), set(), []
    for group in train:
        event = group["source_target_event"]
        need(group["views"] == semantic.views(group["quantized_errors"])
             and t.verified(event) and t.verified(group["source_anchor"]), "SEMANTIC_VIEW_REPLAY")
        need(event["event_id"] not in targets, "SEMANTIC_DUPLICATE_TARGET")
        targets.add(event["event_id"])
        rows = []
        for v in group["views"]:
            ids = ByteTokenizer.encode(v["prompt"], bos=True)
            label = ByteTokenizer.encode(v["label"])
            need(label in ([65], [66]) and len(ids)+1 <= 128 and
                 ByteTokenizer.decode(ids) == v["prompt"], "SEMANTIC_NATIVE_FORMAT")
            token_hash = t.digest(ids)
            need(token_hash not in tokens, "SEMANTIC_DUPLICATE_PROMPT")
            tokens.add(token_hash)
            lengths.append(len(ids)+1)
            rows.append({"prompt_token_sha256":token_hash,
                         "supervised_pair_sha256":t.digest({"input_ids":ids,"target_token":label[0]}),
                         "tokens_including_target":len(ids)+1})
        groups.append({"group":group["group"], "source_event_sha256":event["sha256"],
                       "source_id":event["source_id"], "source_commit":event["source_commit"],
                       "semantic_key":group["semantic_key"], "view_commitment_sha256":t.digest(rows)})
    need(len(groups) == 9 and len(tokens) == 36 and len(diagnostic) == 3
         and len({g["semantic_key"] for g in groups}) == len(groups)
         and not targets.intersection(x["source_target_event"]["event_id"] for x in diagnostic)
         and not {x["semantic_key"] for x in train}.intersection(x["semantic_key"] for x in diagnostic),
         "SEMANTIC_GROUP_SEPARATION")
    # Explicit boundary: this proves only the byte format and within-replay split,
    # not lifetime membership, independent frozen panels or trainer compatibility.
    return t.seal({
        "schema":SEMANTIC_PROPOSAL, "status":"NATIVE_FORMAT_VERIFIED_ADMISSION_HOLD",
        "registry_commit":SEMANTIC_REGISTRY_COMMIT, "registry_blob":blob,
        "registry_path":SEMANTIC_REGISTRY_PATH,
        "source_raw_sha256":SEMANTIC_SOURCE_RAW, "source_canonical_sha256":source["sha256"],
        "source_candidate_sha256":candidate["sha256"], "source_result_sha256":result["sha256"],
        "lineage":semantic.PARENTS, "groups":len(groups), "derived_views":len(tokens),
        "distinct_source_groups":len(groups), "open_diagnostic_groups":len(diagnostic),
        "candidate_membership_commitment_sha256":t.digest(groups),
        "min_tokens_including_target":min(lengths), "max_tokens_including_target":max(lengths),
        "prompt_only_input":True, "target_format":"SINGLE_BYTE_A_OR_B",
        "group_atomic":True, "raw_labels_exported":False,
        "within_replay_disjoint":True, "independent_source_exclusion":False,
        "independent_exam":False, "native_trainer_contract":"HOLD_AB_NOT_SF_AND_NOT_GENERAL_TEXT",
        "source_admitted":False, "training_admitted":False, "training_authorized":False,
        "promotion_authority":False, "gradient_updates":0, "authority_delta":0,
        "survive":"NOT_RUN", "maat":"HOLD", "synthetic_observations":0,
        "blockers":["INDEPENDENT_SOURCE_ADMISSION", "LIFETIME_TRAIN_VALIDATION_SPENT_EXCLUSION",
                    "INDEPENDENT_FROZEN_MAAT", "REVIEWED_HEREDITARY_GROUP_OBJECTIVE"]
    })

def semantic_ocean_replay(registry, source, out):
    """Existing TACHYON bridge -> existing Ocean confluence -> R3 return."""
    from tools.janus_ocean_existing_receipt_confluence_r1 import collect
    from experiments.ocean_transformer.ocean_r3_registry_bridge import consume_ocean_confluence_witness
    import copy
    registry_raw, source_raw = registry.read_bytes(), source.read_bytes()
    proposal = semantic_adapter(registry_raw, source_raw)
    for raw_pair, reason in (((registry_raw+b' ', source_raw), 'SEMANTIC_REGISTRY_BLOB'),
                             ((registry_raw, source_raw+b' '), 'SEMANTIC_SOURCE_RAW')):
        try:
            semantic_adapter(*raw_pair)
        except ValueError as exc:
            if str(exc) != reason:
                raise
        else:
            raise ValueError('SEMANTIC_RAW_BYTE_BYPASS')
    out.mkdir(parents=True, exist_ok=False)
    def write(name, obj):
        with (out/name).open("x", encoding="utf-8") as f:
            json.dump(obj, f, sort_keys=True, allow_nan=False); f.write("\n")
    write("semantic-adapter.json", proposal)
    witness = collect([("semantic_comparator_shadow", out/"semantic-adapter.json")])
    returned = consume_ocean_confluence_witness(witness, proposal)
    if (returned["status"] != "OBSERVED_HOLD" or returned["training_authorized"] is not False
            or returned["promotion_authority"] is not False):
        raise ValueError("SEMANTIC_OCEAN_RETURN")
    # Negative contract probes on the actual receipt, not data observations.
    mutations = {
        "training_authorized":True, "training_admitted":True, "source_admitted":True,
        "independent_source_exclusion":True, "independent_exam":True,
        "promotion_authority":True, "raw_labels_exported":True, "gradient_updates":1
    }
    refused = ['registry_raw_bytes', 'source_raw_bytes']
    for k,v in mutations.items():
        poison = t.seal({**{x:y for x,y in proposal.items() if x!="sha256"},k:v})
        try:
            consume_ocean_confluence_witness(witness, poison)
        except ValueError:
            refused.append(k)
        else:
            raise ValueError("SEMANTIC_OCEAN_AUTHORITY_BYPASS_"+k)
    tampered = copy.deepcopy(witness)
    tampered["sources"][0]["candidate_membership_commitment_sha256"] = "0"*64
    try:
        consume_ocean_confluence_witness(tampered, proposal)
    except ValueError:
        refused.append("membership_identity")
    else:
        raise ValueError("SEMANTIC_OCEAN_IDENTITY_BYPASS")
    write("ocean-confluence.json", witness)
    write("ocean-return.json", returned)
    write("verification.json", t.seal({"schema":SEMANTIC_PROPOSAL+".verification",
        "proposal_sha256":proposal["sha256"], "witness_sha256":t.digest(witness),
        "return_sha256":t.digest(returned), "rejected_contract_mutations":refused,
        "new_observations":0,"gradient_updates":0,"independent_exam":False,
        "training_authorized":False,"promotion_authority":False}))
    print("SEMANTIC_OCEAN_ADAPTER",json.dumps({"groups":proposal["groups"],
          "views":proposal["derived_views"],"max_tokens":proposal["max_tokens_including_target"],
          "refused":len(refused),"status":returned["status"]}),flush=True)


ANCHOR_PROPOSAL=OUT+".anchor_selection_r35"

def anchor_ocean_replay(result,out):
    """Reuse the existing semantic Ocean observation lane; never authorize training."""
    from tools import tachyon_semantic_corpus_preflight_r3 as semantic
    from tools.janus_ocean_existing_receipt_confluence_r1 import collect
    from experiments.ocean_transformer.ocean_r3_registry_bridge import consume_ocean_confluence_witness
    if (not t.verified(result) or result.get("schema")!=semantic.ANCHOR_SCHEMA+".result"
            or result.get("status")!="ANCHOR_FORMAT_VERIFIED_SOURCE_ADMISSION_HOLD"
            or result.get("model_sha256")!=semantic.PARENTS
            or any(result.get(k) is not False for k in ("training_admitted","training_admission","promotion_authority",
                "independent_exam","independent_source_exclusion","hereditary_training_executed","raw_exam_labels_exported"))
            or result.get("gradient_updates")!=0 or result.get("authority_delta")!=0 or result.get("synthetic_observations")!=0):
        raise ValueError("ANCHOR_R35_RESULT_AUTHORITY")
    keys=("source_sha256","source_prior_raw_sha256","source_prior_seal","candidate_sha256","projection_sha256","native_sha256",
          "candidate_membership_commitment_sha256","candidate_groups","derived_views","fresh_target_groups",
          "candidate_unique_groups","candidate_partial_tie_groups","objective_contract",
          "min_tokens_including_target","max_tokens_including_target","native_trainer_contract","blockers")
    proposal=t.seal(dict(schema=ANCHOR_PROPOSAL,status="NATIVE_ANCHOR_FORMAT_VERIFIED_ADMISSION_HOLD",
        **{k:result[k] for k in keys},source_result_sha256=result["sha256"],lineage=semantic.PARENTS,
        group_atomic=True,within_replay_disjoint=True,target_format="SET_OF_SINGLE_BYTE_A_B_C",
        raw_labels_exported=False,source_admitted=False,training_admitted=False,training_authorized=False,
        independent_source_exclusion=False,independent_exam=False,promotion_authority=False,
        gradient_updates=0,authority_delta=0,synthetic_observations=0,survive="NOT_RUN",maat="HOLD"))
    dest=out/"anchor-ocean-proposal.json"
    def write(path,obj):
        with path.open("x",encoding="utf-8") as f:json.dump(obj,f,sort_keys=True,allow_nan=False);f.write("\n")
    write(dest,proposal)
    witness=collect([("semantic_comparator_shadow",dest)])
    returned=consume_ocean_confluence_witness(witness,proposal)
    if returned["status"]!="OBSERVED_HOLD" or returned["training_authorized"] is not False or returned["promotion_authority"] is not False:
        raise ValueError("ANCHOR_OCEAN_RETURN")
    refused=[]
    for k,v in (("training_authorized",True),("source_admitted",True),("independent_exam",True),
                ("independent_source_exclusion",True),("gradient_updates",1),("raw_labels_exported",True),
                ("promotion_authority",True)):
        poison=t.seal({**{x:y for x,y in proposal.items() if x!="sha256"},k:v})
        try:consume_ocean_confluence_witness(witness,poison)
        except ValueError:refused.append(k)
        else:raise ValueError("ANCHOR_OCEAN_AUTHORITY_BYPASS_"+k)
    write(out/"anchor-ocean-confluence.json",witness)
    write(out/"anchor-ocean-return.json",returned)
    write(out/"anchor-ocean-verification.json",t.seal(dict(schema=ANCHOR_PROPOSAL+".verification",
        source_result_sha256=result["sha256"],proposal_sha256=proposal["sha256"],return_sha256=t.digest(returned),
        rejected_contract_mutations=refused,training_authorized=False,gradient_updates=0,promotion_authority=False)))

def main():
    import argparse
    import sys
    if len(sys.argv) == 5 and sys.argv[1] == "semantic-ocean-replay":
        semantic_ocean_replay(*(Path(x) for x in sys.argv[2:5]))
        return
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not a.source.is_file() or a.source.is_symlink() or a.source.stat().st_size > 2_000_000:
        raise ValueError("SOURCE_FILE_BOUND")
    receipt = json.loads(a.source.read_bytes())
    proposal = propose(receipt)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(proposal, f, sort_keys=True, allow_nan=False)
        f.write("\n")

if __name__ == "__main__":
    main()
