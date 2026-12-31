"""R3S: inference-only replay of immutable R3R evidence on exactly eight real sources.

No new producer, no optimizer steps, no new exam answers in output, no promotion.
Historical bindings are explicit; never override GITHUB_RUN_ID/SHA or pretend the
old plan belongs to the current run.
"""
import hashlib
import json
import os
from pathlib import Path
import zipfile

import torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import generation67_proof as g67
from janus_model.extensions import native_continuity as c, native_portable as p

HISTORICAL_RUN = "52961853706"
HISTORICAL_CODE = "d329ff21b1b4612280d07076b106c66d797d72f1"
REGISTRY = "b81a915d8674ce5eb410a2a45c36679218b4c987"
PARENT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
ARCHIVES = {
    "plan": (18328458561, "37b252b0503dd82384e2f65f6de97b583575b057dbaa27d943a64662d50063f4"),
    "candidates": (18329085970, "773a48decf97a59b5c5a446e29c6d2a9c243562bf7a80f2d95a929993cc8c42d"),
    "exam": (18327754142, "fd9547d8a730843b6ece0324752f777ecf42e9988a139bec6aee6a27cb430119"),
}
CHECKPOINTS = {
    "CONTROL": "d5e356b9e3465339f204d1ce3662d8ee2d60565480def95a1c1c40fd27d44fad",
    "COMPETITIVE": "974fda8af58701abcc87ac1944e9f10545ec43191229f4c0ca56687e7eb6f0e0",
}
PLAN_SEAL = "43a5ce9c0b4ef5be1086a280f0a94a80e5309522e8f6ae729aec554321950c5e"
TRAIN_SEAL = "4cc96fa87c35ad734cd32e762ee73a620611bd3f7c801fbe497d72b90b4ae6f4"
EXAM_SEAL = "9ac78381a3cae74107de99def752dd6888c7e90a4ef63b8f03465805b69a7210"
PREFIXES = (0, 1, 2, 4, 8, 12, 16)
ROOT = Path("runtime/r3s-replay")
NEED = h.NEED


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sealed_bytes(raw):
    obj = json.loads(raw)
    NEED(p.verify(obj), "R3S_INVALID_SEAL")
    return obj


def archived_evidence():
    for name, (_, digest) in ARCHIVES.items():
        NEED(c.filehash(ROOT / (name + ".zip")) == digest, "R3S_ARCHIVE_SHA")
    with zipfile.ZipFile(ROOT / "plan.zip") as zp, zipfile.ZipFile(ROOT / "candidates.zip") as zc, zipfile.ZipFile(ROOT / "exam.zip") as ze:
        raw = zp.read("plan.json")
        NEED(raw == zc.read("plan.json") == ze.read("plan.json"), "R3S_PLAN_BYTES")
        q = sealed_bytes(raw)
        NEED(q["sha256"] == PLAN_SEAL and q["run"] == HISTORICAL_RUN
             and q["code"] == HISTORICAL_CODE and q["parent"] == PARENT == r2.PARENT
             and q["authority"] is False and q["protocol_sha256"] == c.filehash(h.PROTOCOL)
             and p.verify(q["split"]) and q["split"]["source_commit"] == REGISTRY == r2.REGISTRY_COMMIT,
             "R3S_HISTORICAL_PLAN_BIND")
        train_raw = zc.read("r3n7-training.json")
        NEED(train_raw == ze.read("r3n7-training.json"), "R3S_TRAIN_BYTES")
        train = sealed_bytes(train_raw)
        prior = sealed_bytes(ze.read("r3n7-exam.json"))
        exam = sealed_bytes(ze.read("r3o-unseen-source-exam.json"))
        NEED(train["sha256"] == TRAIN_SEAL and exam["sha256"] == EXAM_SEAL
             and train["plan"] == prior["plan"] == exam["plan"] == PLAN_SEAL
             and exam["candidate_receipt"] == prior["training_receipt"] == TRAIN_SEAL
             and exam["r3n7_prior_exam"] == prior["sha256"]
             and train["equal_accepted_steps"] is True and train["closed_exam_loaded"] is False
             and train["heldout_semantic_used_in_training"] is False
             and train["production_authority"] is prior["production_authority"] is exam["production_authority"] is False
             and exam["status"] == "HOLD_NO_UNSEEN_ACQUISITION"
             and exam["formal_maat_five_axis_pass"] is False
             and exam["frozen_split_excluded"] is True and exam["training_modified"] is False,
             "R3S_RECEIPT_CHAIN")
        for arm, digest in CHECKPOINTS.items():
            NEED(train["arms"][arm]["accepted"] == 14 and train["arms"][arm]["sha256"] == digest,
                 "R3S_MATCHED_CANDIDATE")
            raw = zc.read("R3N7_" + arm + "/candidate.pt")
            NEED(sha(raw) == digest, "R3S_CANDIDATE_BYTES")
            path = ROOT / (arm + ".pt")
            NEED(not path.exists(), "R3S_IMMUTABLE_CANDIDATE")
            path.write_bytes(raw)
            path.chmod(0o400)
        return q, exam


def frozen_sources(q, exam):
    rows, _ = r2.inventory()
    frozen = {v["sha256"] for split in q["split"].values() if isinstance(split, list)
              for v in split if isinstance(v, dict) and isinstance(v.get("sha256"), str)}
    ids = exam["unseen_source_sha256"]
    NEED(len(ids) == len(set(ids)) == 32 and not set(ids) & frozen and ids == sorted(ids),
         "R3S_DISJOINT_32")
    valid = []
    for key, row in sorted(rows.items()):
        if key not in frozen and row.get("fact") is not None:
            prompt, target = row["fact"]
            if prompt and target and len(prompt + target) - 1 <= 128:
                valid.append(key)
        if len(valid) == 32:
            break
    NEED(valid == ids, "R3S_REPRODUCE_SOURCE_SELECTION")
    first = ids[:8]
    oldp = exam["r3p_token_gap_diagnostic"]["rows"]
    oldr = exam["r3r_first_token_format_isolation"]["rows"]
    NEED([x["source_sha256"] for x in oldp] == [x["source_sha256"] for x in oldr] == first,
         "R3S_IDENTICAL_EIGHT")
    batches = []
    for key in first:
        row = rows[key]
        NEED(sha(row["raw"]) == key, "R3S_SOURCE_BYTES")
        x, y, _ = r1.fact_pair(row)
        prompt = x[0, :int((y[0] == -100).sum()) + 1].tolist()
        target = y[0][y[0] != -100].tolist()
        NEED(prompt == list(row["fact"][0]) and target == list(row["fact"][1])
             and len(target) > 1 and len(prompt) + len(target) - 1 <= 128,
             "R3S_INTACT_SHARED_CONTEXT")
        batches.append((prompt, target))
    return batches, sha(p.canonical(first)), oldp, oldr


def state_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(p.canonical([key, str(value.dtype), list(value.shape)]))
        digest.update(bytes(value.reshape(-1).view(torch.uint8).tolist()))
    return digest.hexdigest()


def forbid_step(*_args, **_kwargs):
    raise RuntimeError("R3S_OPTIMIZER_STEP_FORBIDDEN")


@torch.inference_mode()
def rollout(model, prompt, target, k):
    NEED(0 <= k < len(target), "R3S_NONEMPTY_SUFFIX")
    context = list(prompt) + target[:k]
    prediction = []
    first = None
    for truth in target[k:]:
        NEED(len(context) <= 128 <= model.config.context_length, "R3S_NO_CONTEXT_CROP")
        logits, _ = model(torch.tensor(context, dtype=torch.long)[None, :])
        scores = logits[0, -1].float()
        selected = int(scores.argmax())
        if first is None:
            first = {"next_token_correct": selected == truth,
                     "next_truth_rank": int((scores > scores[truth]).sum()) + 1,
                     "next_truth_nll": float(-torch.log_softmax(scores, dim=-1)[truth])}
        prediction.append(selected)
        context.append(selected)
    return prediction, first


def metrics(prediction, truth):
    NEED(len(prediction) == len(truth) and bool(truth), "R3S_METRIC_LENGTH")
    correct = [a == b for a, b in zip(prediction, truth)]
    return {"tokens": len(truth), "correct_tokens": sum(correct),
            "exact": all(correct),
            "leading_correct_tokens": next((i for i, v in enumerate(correct) if not v), len(truth))}


def experiment(model, arm, batches, oldp, oldr):
    results = {str(k): [] for k in PREFIXES}
    for i, (prompt, target) in enumerate(batches):
        free, free_first = rollout(model, prompt, target, 0)
        limit = min(len(target), 12)
        pr = oldp[i]["arms"][arm]
        rr = oldr[i]["arms"][arm]
        NEED(len(target) == pr["answer_tokens"]
             and metrics(free[:limit], target[:limit])["correct_tokens"] == pr["free_top1_count"]
             and (free[0] == target[0]) == pr["trace"][0]["free_correct"],
             "R3S_R3P_FREE_REPLAY")
        for k in PREFIXES:
            if k >= len(target):
                continue
            forced, first = (free, free_first) if k == 0 else rollout(model, prompt, target, k)
            actual = metrics(forced, target[k:])
            baseline = metrics(free[k:], target[k:])
            if k == 1:
                a = metrics(forced[:limit-1], target[1:limit])
                b = metrics(free[1:limit], target[1:limit])
                divergence = None if a["exact"] else a["leading_correct_tokens"] + 2
                NEED(a["correct_tokens"] == rr["forced_suffix_correct"]
                     and b["correct_tokens"] == rr["free_suffix_correct"]
                     and a["exact"] == rr["forced_suffix_exact"]
                     and b["exact"] == rr["free_suffix_exact"]
                     and divergence == rr["forced_first_suffix_divergence"],
                     "R3S_R3R_FIRST_12_REPLAY")
            results[str(k)].append({"source_index": i + 1, "suffix_tokens": actual["tokens"],
                                    "forced": actual, "paired_free": baseline, **first})
    summary = {}
    for k, samples in results.items():
        NEED(bool(samples), "R3S_EMPTY_PREFIX_STRATUM")
        summary[k] = {"sources": len(samples),
                      "suffix_tokens": sum(v["suffix_tokens"] for v in samples),
                      "forced_exact": sum(v["forced"]["exact"] for v in samples),
                      "paired_free_exact": sum(v["paired_free"]["exact"] for v in samples),
                      "forced_correct_tokens": sum(v["forced"]["correct_tokens"] for v in samples),
                      "paired_free_correct_tokens": sum(v["paired_free"]["correct_tokens"] for v in samples),
                      "forced_leading_correct_tokens": sum(v["forced"]["leading_correct_tokens"] for v in samples),
                      "paired_free_leading_correct_tokens": sum(v["paired_free"]["leading_correct_tokens"] for v in samples),
                      "next_token_correct": sum(v["next_token_correct"] for v in samples),
                      "mean_next_truth_rank": sum(v["next_truth_rank"] for v in samples) / len(samples),
                      "mean_next_truth_nll": sum(v["next_truth_nll"] for v in samples) / len(samples)}
    # Only numerical performance metrics. No source paths, target IDs, predictions,
    # supplied prefixes, or text are exported.
    return summary


def main():
    h.scope()
    NEED(not (ROOT / "r3s-receipt.json").exists(), "R3S_IMMUTABLE_RECEIPT")
    torch.optim.AdamW.step = forbid_step
    q, exam = archived_evidence()
    batches, source_digest, oldp, oldr = frozen_sources(q, exam)
    baseline = g67.load_protocol()["baseline"]
    NEED(baseline["checkpoint_sha256"] == PARENT, "R3S_PARENT_IDENTITY")
    parent_path = Path(baseline["checkpoint_path"])
    NEED(c.filehash(parent_path) == PARENT, "R3S_PARENT_FILE")
    parent, opt, _ = h.recover_parent()
    optimizer_before = r1.custody.bind(opt.state_dict())
    models = {"G66": parent}
    for arm, digest in CHECKPOINTS.items():
        models[arm], _ = n.load_checkpoint(ROOT / (arm + ".pt"), expected_sha256=digest)
    for arm, model in models.items():
        model.eval()
        model.requires_grad_(False)
        NEED(model.config.context_length == (128 if arm == "G66" else 256)
             and not model.training and all(not v.requires_grad for v in model.parameters()),
             "R3S_FROZEN_MODEL")
    torch.set_num_threads(1)
    before = {arm: state_digest(model) for arm, model in models.items()}
    result = {arm: experiment(model, arm, batches, oldp, oldr) for arm, model in models.items()}
    after = {arm: state_digest(model) for arm, model in models.items()}
    NEED(before == after and optimizer_before == r1.custody.bind(opt.state_dict())
         and c.filehash(parent_path) == PARENT, "R3S_STATE_MUTATED")
    for arm, digest in CHECKPOINTS.items():
        NEED(c.filehash(ROOT / (arm + ".pt")) == digest, "R3S_CANDIDATE_MUTATED")
    for name, (_, digest) in ARCHIVES.items():
        NEED(c.filehash(ROOT / (name + ".zip")) == digest, "R3S_ARCHIVE_MUTATED")
    for k in map(str, PREFIXES):
        NEED(len({(v[k]["sources"], v[k]["suffix_tokens"]) for v in result.values()}) == 1,
             "R3S_MATCHED_DENOMINATORS")
    receipt = {"schema": "janus.r3s.progressive.prefix.isolation.v1",
               "status": "DIAGNOSTIC_COMPLETE__R3O_HOLD_UNCHANGED",
               "run": os.environ["GITHUB_RUN_ID"], "code": os.environ["GITHUB_SHA"],
               "historical_run": HISTORICAL_RUN, "historical_code": HISTORICAL_CODE,
               "registry_commit": REGISTRY, "plan_seal": PLAN_SEAL,
               "training_receipt_seal": TRAIN_SEAL, "r3o_receipt_seal": EXAM_SEAL,
               "archive_sha256": {name: {"artifact_id": aid, "sha256": digest}
                                  for name, (aid, digest) in ARCHIVES.items()},
               "checkpoint_sha256": {"G66": PARENT, **CHECKPOINTS},
               "source_manifest_sha256": source_digest, "sources": 8,
               "frozen_unseen_source_overlap": 0,
               "prefix_lengths": list(PREFIXES), "full_nonempty_suffix": True,
               "length_conditioned": True, "oracle_prefix_diagnostic_only": True,
               "r3p_free_replay_verified": True, "r3r_first_12_replay_verified": True,
               "state_sha256_before": before, "state_sha256_after": after,
               "optimizer_steps": 0, "parent_optimizer_unchanged": True,
               "training_executed": False, "closed_answer_bytes_exported": False,
               "training_admission": False, "synthetic_data": False,
               "production_authority": False, "formal_maat_five_axis_pass": False,
               "promotion_authorized": False, "r3o_decision": exam["status"], "arms": result}
    h.save(ROOT / "r3s-receipt.json", receipt)
    print("R3S_RECEIPT_SEALED", h.sealed(ROOT / "r3s-receipt.json")["sha256"], flush=True)
    print("R3S_DIAGNOSTIC_COMPLETE__R3O_HOLD_UNCHANGED", flush=True)


if __name__ == "__main__":
    main()
