"""R3T: paired, answer-excluded source conditioning on frozen R3S models.

The original exam prompt contains a path and field name, not source contents.
Test identifier swaps separately from same-length real sibling-field snippets.
Neither condition supplies the target value, selects models, or trains.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata
import zipfile

import torch
from tools import janus_r3s_frozen_prefix_exam as s
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import generation67_proof as g67

NEED = s.NEED
ROOT = s.ROOT
R3S_RUN = "52967035694"
R3S_CODE = "8de86909d04504b2c5dd41de104d24a92a3ede97"
R3S_ARTIFACT_ID = 18330093561
R3S_ZIP = "3f0c89032aeb10b4462db0eca2ca9c86053152c68a8aba012030e97de9d9c7a3"
R3S_FILE = "ffeb3607376d5bdaed3a9b81ab31727cc973430d08cae3ec7efb5e0d555c49b9"
R3S_SEAL = "9881d51262d7df0bed34ad66e391253dd47ddb316c9fe67b789a92bc430ccc7e"


def prior_receipt():
    NEED(s.c.filehash(ROOT / "r3s.zip") == R3S_ZIP, "R3T_R3S_ZIP")
    with zipfile.ZipFile(ROOT / "r3s.zip") as z:
        NEED(z.namelist() == ["r3s-receipt.json"], "R3T_R3S_ARCHIVE_SCOPE")
        raw = z.read("r3s-receipt.json")
    NEED(s.sha(raw) == R3S_FILE, "R3T_R3S_FILE")
    d = s.sealed_bytes(raw)
    NEED(d["sha256"] == R3S_SEAL and d["run"] == R3S_RUN and d["code"] == R3S_CODE
         and d["historical_run"] == s.HISTORICAL_RUN
         and d["r3o_receipt_seal"] == s.EXAM_SEAL and d["optimizer_steps"] == 0
         and d["state_sha256_before"] == d["state_sha256_after"]
         and d["closed_answer_bytes_exported"] is False
         and d["r3o_decision"] == "HOLD_NO_UNSEEN_ACQUISITION",
         "R3T_R3S_RECEIPT_BIND")
    return d


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def answer_absent(prompt, target):
    """Fail closed on direct serialized or decoded value occurrence."""
    value = json.loads(target)
    NEED(type(value) in (str, int, float, bool), "R3T_SCALAR_TARGET")
    text = norm(bytes(prompt).decode("utf-8"))
    literal = norm(bytes(target).decode("utf-8").strip())
    actual = norm(value if isinstance(value, str) else str(value))
    return bool(literal and actual) and literal not in text and actual not in text


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def valid_scalar(value):
    return type(value) in (str, int, float, bool) and (type(value) is not float or math.isfinite(value))


def field_snippets(obj, query_key, all_targets):
    """Complete actual sibling scalar fields, no target field or literal answer."""
    result = []
    for key, value in sorted(obj.items()):
        if key == query_key or r1.corpus.SECRETISH.search(key) or not valid_scalar(value):
            continue
        raw = json_bytes({key: value})
        if all(answer_absent(raw, t) for t in all_targets):
            result.append((key, raw))
    return result


def fits(prompt, target):
    return bool(prompt) and bool(target) and len(prompt) + len(target) - 1 <= 128


def freeze_pairs(exam, batches):
    """Select every pair before loading models. All candidate sources are real,
    SHA-verified, and from the same archived 32-source independent inventory."""
    rows, _ = r2.inventory()
    ids = exam["unseen_source_sha256"]
    docs = {}
    for key in ids:
        row = rows[key]
        NEED(s.sha(row["raw"]) == key, "R3T_SOURCE_SHA")
        doc = json.loads(row["raw"])
        NEED(isinstance(doc, dict), "R3T_JSON_OBJECT")
        docs[key] = doc
    pairs = {"identifier": [], "content": []}
    all_targets = [bytes(target) for _, target in batches]
    exclusions = {"identifier_original_contains_target": 0, "identifier_no_eligible_pair": 0,
                  "content_no_eligible_pair": 0}
    for i, (prompt_list, target_list) in enumerate(batches):
        key, prompt, target = ids[i], bytes(prompt_list), bytes(target_list)
        row, obj = rows[key], docs[key]
        path_prefix = ("Source: " + row["path"]).encode()
        NEED(prompt.startswith(path_prefix + b"\nField: ") and prompt.endswith(b"\nValue: "),
             "R3T_ORIGINAL_PROMPT_CONTRACT")
        suffix = prompt[len(path_prefix):]
        query_key = json.loads(suffix[len(b"\nField: "):-len(b"\nValue: ")])
        NEED(query_key in obj and valid_scalar(obj[query_key])
             and json_bytes(obj[query_key]) + b"\n" == target, "R3T_REAL_QUERY_BIND")
        # Identifier perturbation preserves the field question and target. Prefer
        # a real alternative containing the same field with a different value,
        # then exact byte length, then closest length, then stable source SHA.
        alternatives = []
        if not answer_absent(prompt, target):
            exclusions["identifier_original_contains_target"] += 1
        else:
            for other in ids:
                if other == key:
                    continue
                other_doc = docs[other]
                has_query = query_key in other_doc
                if has_query and (not valid_scalar(other_doc[query_key])
                                  or json_bytes(other_doc[query_key]) + b"\n" == target):
                    continue
                wrong = ("Source: " + rows[other]["path"]).encode() + suffix
                if wrong == prompt or not fits(wrong, target) or not answer_absent(wrong, target):
                    continue
                alternatives.append(((not has_query, len(wrong) != len(prompt),
                                      abs(len(wrong) - len(prompt)), other),
                                     other, wrong, has_query))
            if alternatives:
                _, other, wrong, same_query = min(alternatives, key=lambda z: z[0])
                pairs["identifier"].append({"index": i, "source": key, "distractor": other,
                    "matched": prompt, "mismatched": wrong, "target": target,
                    "same_query_field_different_value": same_query,
                    "equal_prompt_bytes": len(wrong) == len(prompt), "same_context_field": False})
            else:
                exclusions["identifier_no_eligible_pair"] += 1
        # Content perturbation: no path and no target field. Use complete real
        # sibling scalar JSON, match exact context length (no padding), prefer
        # distractors with a different actual value for the same query field,
        # then the same sibling field, then longest eligible context, then SHA.
        query = suffix  # identical question, real field name, neither answer supplied
        candidates = []
        actual = field_snippets(obj, query_key, all_targets)
        for other in ids:
            if other == key:
                continue
            other_doc = docs[other]
            has_query = query_key in other_doc
            if has_query and (not valid_scalar(other_doc[query_key])
                              or json_bytes(other_doc[query_key]) + b"\n" == target):
                continue
            wrong_fields = field_snippets(other_doc, query_key, all_targets)
            by_length = {}
            for name, raw in wrong_fields:
                by_length.setdefault(len(raw), []).append((name, raw))
            for name, raw in actual:
                matched = b"Context: " + raw + query
                if not fits(matched, target) or not answer_absent(matched, target):
                    continue
                for wrong_name, wrong_raw in by_length.get(len(raw), []):
                    mismatched = b"Context: " + wrong_raw + query
                    if raw == wrong_raw or not answer_absent(mismatched, target):
                        continue
                    NEED(len(matched) == len(mismatched) and fits(mismatched, target),
                         "R3T_EQUAL_CONTENT_POSITION")
                    score = (not has_query, name != wrong_name, -len(raw), other, name, wrong_name)
                    candidates.append((score, other, matched, mismatched, has_query, name == wrong_name))
        if candidates:
            _, other, matched, wrong, same_query, same_context = min(candidates, key=lambda z: z[0])
            pairs["content"].append({"index": i, "source": key, "distractor": other,
                "matched": matched, "mismatched": wrong, "target": target,
                "same_query_field_different_value": same_query,
                "equal_prompt_bytes": True, "same_context_field": same_context})
        else:
            exclusions["content_no_eligible_pair"] += 1
    # Seal the exact pre-model pair selection without exporting source text,
    # correct values, or per-item predictions. The manifest itself is not exported.
    manifest = {mode: [{"source": x["source"], "distractor": x["distractor"], "index": x["index"],
                 "matched_prompt_sha256": s.sha(x["matched"]),
                 "mismatched_prompt_sha256": s.sha(x["mismatched"]),
                 "same_query_field_different_value": x["same_query_field_different_value"],
                 "equal_prompt_bytes": x["equal_prompt_bytes"],
                 "same_context_field": x["same_context_field"]} for x in group]
                for mode, group in pairs.items()}
    return pairs, s.sha(s.p.canonical(manifest)), exclusions


@torch.inference_mode()
def score(model, prompt, target):
    """True causal teacher forcing, plus full free greedy continuation.
    Every inference uses only the given prompt and already observed prefix."""
    prompt, target = list(prompt), list(target)
    NEED(fits(prompt, target), "R3T_NO_CONTEXT_CROP")
    context = list(prompt)
    nll = 0.0
    top1 = 0
    first = None
    for truth in target:
        NEED(len(context) <= 128 <= model.config.context_length, "R3T_SHARED_CONTEXT")
        logits, _ = model(torch.tensor(context, dtype=torch.long)[None, :])
        scores = logits[0, -1].float()
        logp = torch.log_softmax(scores, dim=-1)
        nll += float(-logp[truth])
        top1 += int(int(scores.argmax()) == truth)
        if first is None:
            first = {"rank": int((scores > scores[truth]).sum()) + 1,
                     "prob": float(logp[truth].exp()),
                     "nll": float(-logp[truth]),
                     "top1": int(scores.argmax()),
                     "distribution": torch.softmax(scores.double(), dim=-1)}
        context.append(truth)
    prediction, _ = s.rollout(model, prompt, target, 0)
    greedy = s.metrics(prediction, target)
    return {"nll": nll, "tokens": len(target), "teacher_correct": top1,
            "first": first, "greedy": greedy}


def js_divergence(a, b):
    midpoint = (a + b) / 2
    tiny = torch.finfo(torch.float64).tiny
    kl = lambda v: torch.sum(v * (v.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log()))
    return max(0.0, float((kl(a) + kl(b)) / 2))


def aggregate(samples):
    if not samples:
        return {"sources": 0, "status": "HOLD_NO_ELIGIBLE_PAIRS"}
    num = len(samples)
    tokens = sum(a["tokens"] for _, a, _ in samples)
    NEED(tokens > 0 and all(a["tokens"] == b["tokens"] for _, a, b in samples), "R3T_PAIRED_DENOMINATOR")
    mean = lambda values: sum(values) / num
    delta = [(b["nll"] - a["nll"]) / a["tokens"] for _, a, b in samples]
    return {"sources": num, "target_tokens": tokens,
            "matched_teacher_nll": sum(a["nll"] for _, a, _ in samples) / tokens,
            "mismatched_teacher_nll": sum(b["nll"] for _, _, b in samples) / tokens,
            "mean_source_nll_gain_matched_vs_mismatched": mean(delta),
            "matched_lower_nll_sources": sum(v > 1e-6 for v in delta),
            "matched_higher_nll_sources": sum(v < -1e-6 for v in delta),
            "nll_tie_sources": sum(abs(v) <= 1e-6 for v in delta),
            "matched_first_truth_probability": mean([a["first"]["prob"] for _, a, _ in samples]),
            "mismatched_first_truth_probability": mean([b["first"]["prob"] for _, _, b in samples]),
            "matched_first_truth_rank": mean([a["first"]["rank"] for _, a, _ in samples]),
            "mismatched_first_truth_rank": mean([b["first"]["rank"] for _, _, b in samples]),
            "mean_first_distribution_js_nats": mean([js_divergence(a["first"]["distribution"], b["first"]["distribution"]) for _, a, b in samples]),
            "first_top1_changed_sources": sum(a["first"]["top1"] != b["first"]["top1"] for _, a, b in samples),
            "matched_teacher_correct_tokens": sum(a["teacher_correct"] for _, a, _ in samples),
            "mismatched_teacher_correct_tokens": sum(b["teacher_correct"] for _, _, b in samples),
            "matched_free_correct_tokens": sum(a["greedy"]["correct_tokens"] for _, a, _ in samples),
            "mismatched_free_correct_tokens": sum(b["greedy"]["correct_tokens"] for _, _, b in samples),
            "matched_free_exact": sum(a["greedy"]["exact"] for _, a, _ in samples),
            "mismatched_free_exact": sum(b["greedy"]["exact"] for _, _, b in samples)}


def arm_eval(model, arm, batches, pairs, prior):
    original = [score(model, prompt, target) for prompt, target in batches]
    old = prior["arms"][arm]["0"]
    count = len(original)
    free_correct = sum(v["greedy"]["correct_tokens"] for v in original)
    exact = sum(v["greedy"]["exact"] for v in original)
    first_nll = sum(v["first"]["nll"] for v in original) / count
    NEED(count == old["sources"] and sum(v["tokens"] for v in original) == old["suffix_tokens"]
         and free_correct == old["forced_correct_tokens"] and exact == old["forced_exact"]
         and sum(v["first"]["rank"] for v in original) / count == old["mean_next_truth_rank"]
         and abs(first_nll - old["mean_next_truth_nll"]) <= 2e-4,
         "R3T_R3S_FREE_BASELINE_REPLAY")
    results = {"r3s_baseline_replayed": True, "original_free_exact": exact,
               "original_free_correct_tokens": free_correct}
    for mode, group in pairs.items():
        samples = []
        for x in group:
            a = original[x["index"]] if mode == "identifier" else score(model, x["matched"], x["target"])
            b = score(model, x["mismatched"], x["target"])
            samples.append((x, a, b))
        results[mode] = {"all_pairs": aggregate(samples),
            "equal_length_pairs": aggregate([z for z in samples if z[0]["equal_prompt_bytes"]]),
            "same_query_field_pairs": aggregate([z for z in samples if z[0]["same_query_field_different_value"]]),
            "strict_same_query_equal_length": aggregate([z for z in samples if z[0]["same_query_field_different_value"] and z[0]["equal_prompt_bytes"]])}
        if mode == "content":
            results[mode]["same_sibling_field_pairs"] = aggregate([z for z in samples if z[0]["same_context_field"]])
            results[mode]["strict_same_query_and_sibling"] = aggregate([z for z in samples if z[0]["same_context_field"] and z[0]["same_query_field_different_value"]])
    return results


def main():
    s.h.scope()
    NEED(not (ROOT / "r3t-receipt.json").exists(), "R3T_IMMUTABLE_RECEIPT")
    torch.optim.AdamW.step = s.forbid_step
    prior = prior_receipt()
    q, exam = s.archived_evidence()
    batches, source_digest, _, _ = s.frozen_sources(q, exam)
    NEED(source_digest == prior["source_manifest_sha256"], "R3T_SAME_EIGHT")
    pairs, pair_digest, exclusions = freeze_pairs(exam, batches)
    # Authentication of pair selection occurs before model loading. This log
    # commits only a digest, not paths, data, prompts, or answers.
    print("R3T_PAIR_MANIFEST_FROZEN", pair_digest, flush=True)
    baseline = g67.load_protocol()["baseline"]
    parent_path = Path(baseline["checkpoint_path"])
    NEED(baseline["checkpoint_sha256"] == s.PARENT and s.c.filehash(parent_path) == s.PARENT,
         "R3T_PARENT_IDENTITY")
    parent, opt, _ = s.h.recover_parent()
    optimizer_before = r1.custody.bind(opt.state_dict())
    models = {"G66": parent}
    for arm, digest in s.CHECKPOINTS.items():
        models[arm], _ = n.load_checkpoint(ROOT / (arm + ".pt"), expected_sha256=digest)
    for arm, model in models.items():
        model.eval()
        model.requires_grad_(False)
        NEED(model.config.context_length == (128 if arm == "G66" else 256)
             and not model.training and all(not v.requires_grad for v in model.parameters()),
             "R3T_FROZEN_MODEL")
    torch.set_num_threads(1)
    before = {arm: s.state_digest(model) for arm, model in models.items()}
    NEED(before == prior["state_sha256_before"], "R3T_EXACT_R3S_MODEL_STATE")
    arms = {arm: arm_eval(model, arm, batches, pairs, prior) for arm, model in models.items()}
    after = {arm: s.state_digest(model) for arm, model in models.items()}
    NEED(before == after and optimizer_before == r1.custody.bind(opt.state_dict())
         and s.c.filehash(parent_path) == s.PARENT, "R3T_STATE_MUTATED")
    for arm, digest in s.CHECKPOINTS.items():
        NEED(s.c.filehash(ROOT / (arm + ".pt")) == digest, "R3T_CHECKPOINT_MUTATED")
    for name, (_, digest) in s.ARCHIVES.items():
        NEED(s.c.filehash(ROOT / (name + ".zip")) == digest, "R3T_ARCHIVE_MUTATED")
    NEED(s.c.filehash(ROOT / "r3s.zip") == R3S_ZIP, "R3T_PRIOR_ARCHIVE_MUTATED")
    for mode in pairs:
        for group in arms["G66"][mode]:
            NEED(len({(v[mode][group]["sources"], v[mode][group].get("target_tokens", 0))
                      for v in arms.values()}) == 1, "R3T_MATCHED_DENOMINATORS")
    coverage = {mode: {"sources": len(group),
                       "same_query_field_different_value": sum(x["same_query_field_different_value"] for x in group),
                       "equal_prompt_bytes": sum(x["equal_prompt_bytes"] for x in group),
                       "strict_same_query_equal_length": sum(x["same_query_field_different_value"] and x["equal_prompt_bytes"] for x in group),
                       "same_context_field": sum(x["same_context_field"] for x in group)}
                for mode, group in pairs.items()}
    receipt = {"schema": "janus.r3t.source.grounding.isolation.v1",
               "status": "DIAGNOSTIC_COMPLETE__R3O_HOLD_UNCHANGED",
               "run": os.environ["GITHUB_RUN_ID"], "code": os.environ["GITHUB_SHA"],
               "r3s_run": R3S_RUN, "r3s_code": R3S_CODE,
               "r3s_artifact_id": R3S_ARTIFACT_ID, "r3s_zip_sha256": R3S_ZIP,
               "r3s_receipt_file_sha256": R3S_FILE, "r3s_receipt_seal": R3S_SEAL,
               "historical_run": s.HISTORICAL_RUN, "historical_code": s.HISTORICAL_CODE,
               "registry_commit": s.REGISTRY, "plan_seal": s.PLAN_SEAL,
               "r3o_receipt_seal": s.EXAM_SEAL,
               "archive_sha256": {name: {"artifact_id": aid, "sha256": digest}
                                  for name, (aid, digest) in s.ARCHIVES.items()},
               "checkpoint_sha256": {"G66": s.PARENT, **s.CHECKPOINTS},
               "source_manifest_sha256": source_digest, "pair_manifest_sha256": pair_digest,
               "pair_plan_frozen_before_model_load": True, "query_sources": 8,
               "distractor_pool_sources": 32, "frozen_unseen_source_overlap": 0,
               "original_prompt_contains_source_contents": False,
               "content_direct_target_value_excluded": True,
               "content_target_field_excluded": True, "content_equal_length_no_padding": True,
               "identifier_length_confound_reported": True,
               "coverage": coverage, "exclusions": exclusions, "arms": arms,
               "state_sha256_before": before, "state_sha256_after": after,
               "optimizer_steps": 0, "parent_optimizer_unchanged": True,
               "training_executed": False, "closed_answer_bytes_exported": False,
               "training_admission": False, "synthetic_training_data": False,
               "diagnostic_counterfactual_pairing_only": True,
               "answer_excluded_context_may_not_determine_target": True,
               "causal_source_sensitivity_not_proof_of_grounding": True,
               "formal_maat_five_axis_pass": False, "production_authority": False,
               "promotion_authorized": False, "r3o_decision": exam["status"]}
    s.h.save(ROOT / "r3t-receipt.json", receipt)
    print("R3T_RECEIPT_SEALED", s.h.sealed(ROOT / "r3t-receipt.json")["sha256"], flush=True)
    print("R3T_DIAGNOSTIC_COMPLETE__R3O_HOLD_UNCHANGED", flush=True)


if __name__ == "__main__":
    main()
