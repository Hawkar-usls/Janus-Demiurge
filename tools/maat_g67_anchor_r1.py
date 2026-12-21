"""G67 MAAT independent frozen-anchor replay; never grants full RETENTION PASS.

Read only, separate Actions run, no training or production authority. A local
eligible candidate is an input to a subexam, not the selected G67 successor.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

from janus_model import eval_contract
from janus_model.extensions import generation67_proof as g67

ROOT = Path(".")
OUT = Path("runtime/g67-maat")
REPO = "Hawkar-usls/Janus-Demiurge"
WORKFLOW = ".github/workflows/janus-native-model.yml"
CODE = Path("tools/maat_g67_anchor_r1.py")
WORKFLOW_CODE = Path(".github/workflows/janus-g67-maat-anchor.yml")


def need(test, why):
    if not test:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return eval_contract.sha256_file(Path(path))


def write(file, body):
    OUT.mkdir(parents=True, exist_ok=True)
    body["sha256"] = g67.sha(body)
    (OUT / file).write_text(json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(body, sort_keys=True, allow_nan=False), flush=True)


def identity():
    plan = g67.load_protocol()
    return plan, {
        "schema": "janus.maat.g67.anchor_replay.r1",
        "protocol_git_blob": g67.PROTOCOL_BLOB,
        "baseline_sha256": plan["baseline"]["checkpoint_sha256"],
        "anchor_sha256": plan["frozen_contracts"]["anchor_sha256"],
        "evaluation_contract_sha256": plan["frozen_contracts"]["evaluation_contract_sha256"],
        "evaluator_sha256": digest(CODE),
        "workflow_sha256": digest(WORKFLOW_CODE),
        "evaluator_git_blob": g67.blob_sha(CODE.read_bytes()),
        "evaluator_workflow_git_blob": g67.blob_sha(WORKFLOW_CODE.read_bytes()),
        "evaluator_commit": os.environ.get("GITHUB_SHA"),
        "consumer_run": os.environ.get("GITHUB_RUN_ID"),
        "consumer_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "scope": "FROZEN_ANCHOR_ONLY__NOT_FULL_RETENTION_OR_SUCCESSOR_SELECTION",
        "full_retention_status": "HOLD",
        "development_proven": False, "production_authority": False, "gs_delta": 0,
    }


def verify_precommitted_evaluator(source_evaluator, source_workflow, evaluator_blob, workflow_blob):
    # The producer head must already contain the exact evaluator and workflow
    # used by the independent consumer; a changed evaluator is not prospective.
    need(source_evaluator == evaluator_blob and source_workflow == workflow_blob
         and all(re.fullmatch(r"[0-9a-f]{40}", v) for v in
                 (source_evaluator, source_workflow)), "EVALUATOR_NOT_PRECOMMITTED_AT_PRODUCER_HEAD")


def validate_source(plan, run, jobs, artifacts, event, consumer_id):
    trigger = event["workflow_run"]
    rid = run["id"]
    need((OUT / "source-protocol-blob.txt").read_text().strip() == g67.PROTOCOL_BLOB,
         "PRODUCER_HEAD_WITHOUT_PREREGISTERED_PROTOCOL")
    source_evaluator = (OUT / "source-evaluator-blob.txt").read_text().strip()
    source_workflow = (OUT / "source-evaluator-workflow-blob.txt").read_text().strip()
    verify_precommitted_evaluator(source_evaluator, source_workflow,
                                 g67.blob_sha(CODE.read_bytes()),
                                 g67.blob_sha(WORKFLOW_CODE.read_bytes()))
    need(jobs.get("total_count") == len(jobs["jobs"])
         and artifacts.get("total_count") == len(artifacts["artifacts"]),
         "INCOMPLETE_PRODUCER_JOB_OR_ARTIFACT_LIST")
    need(type(rid) is int and rid > 0 and str(rid) != str(consumer_id)
         and rid == trigger["id"] and run["head_sha"] == trigger["head_sha"],
         "NOT_DISTINCT_SOURCE_RUN")
    need(run["repository"]["full_name"] == REPO and run["head_repository"]["full_name"] == REPO
         and run["head_branch"] == "main" and run["path"].split("@")[0] == WORKFLOW
         and run["status"] == "completed" and run["conclusion"] == "success"
         and run["run_attempt"] == trigger["run_attempt"] == 1, "SOURCE_NOT_ELIGIBLE")
    required = {"Train native candidate", "Promote or reject candidate and persist lineage state",
                "Upload native run evidence"}
    successful = [j for j in jobs["jobs"] if j["name"] == "native" and j["conclusion"] == "success"
                  and required <= {s["name"] for s in j["steps"] if s["conclusion"] == "success"}]
    need(len(successful) == 1, "NO_SUCCESSFUL_TRAINING_AND_PERSISTENCE")
    path = Path(f"janus_model/receipts/training-{rid}.json")
    need(path.is_file(), "ORIGINAL_COMMITTED_RECEIPT_MISSING")
    receipt = read(path)
    need(receipt["status"] == "PROMOTED", "NO_LOCALLY_ELIGIBLE_CANDIDATE")
    baseline = plan["baseline"]
    frozen = plan["frozen_contracts"]
    candidate = receipt.get("candidate_checkpoint_sha256")
    need(isinstance(candidate, str) and re.fullmatch(r"[0-9a-f]{64}", candidate)
         and candidate != baseline["checkpoint_sha256"]
         and receipt["parent_checkpoint_sha256"] == baseline["checkpoint_sha256"]
         and receipt["config"] == baseline["configuration"]
         and receipt["evaluation_contract_sha256"] == frozen["evaluation_contract_sha256"]
         and receipt["anchor_sha256"] == frozen["anchor_sha256"], "CANDIDATE_CONTRACT_DRIFT")
    admission = Path(f"janus_model/state/organic-continuity/{rid}-1.json")
    a = read(admission)
    need(a["production_admission"] is False and a["gs_delta"] == 0
         and a["observations"]["parent"] == baseline["checkpoint_sha256"]
         and a["observations"]["candidate"] == candidate
         and a["observations"]["training_receipt_sha256"] == digest(path),
         "COMMITTED_ADMISSION_BINDING")
    selected = [a for a in artifacts["artifacts"] if a["name"] == f"janus-native-model-{rid}"
                and a["expired"] is False]
    need(len(selected) == 1, "SOURCE_ARTIFACT_MISSING_OR_AMBIGUOUS")
    need(selected[0]["workflow_run"]["id"] == rid
         and selected[0]["workflow_run"]["head_sha"] == run["head_sha"], "ARTIFACT_RUN_BINDING")
    need(digest(baseline["checkpoint_path"]) == baseline["checkpoint_sha256"], "BASELINE_MOVED")
    return {
        "producer_run": rid, "producer_attempt": 1, "producer_head": run["head_sha"],
        "producer_event": run["event"], "producer_completed_update_utc": run["updated_at"],
        "producer_job": successful[0]["id"], "artifact_id": selected[0]["id"],
        "producer_evaluator_git_blob": source_evaluator,
        "producer_evaluator_workflow_git_blob": source_workflow,
        "artifact_digest": selected[0].get("digest"), "candidate_sha256": candidate,
        "training_receipt_sha256": digest(path), "admission_sha256": digest(admission),
        "source_digest": receipt["source_digest"], "source_commit": receipt["source_commit"],
    }


def gate():
    plan, report = identity()
    try:
        bindings = validate_source(plan, read(OUT / "source-run.json"), read(OUT / "source-jobs.json"),
                                   read(OUT / "source-artifacts.json"), read(os.environ["GITHUB_EVENT_PATH"]),
                                   os.environ["GITHUB_RUN_ID"])
    except (ValueError, KeyError, FileNotFoundError) as exc:
        report.update({"status": "HOLD", "reason": str(exc), "measurements": None})
        write("gate.json", report)
        should_run = False
    else:
        report.update(bindings)
        report.update({"status": "BOUND_FOR_SUBEXAM", "reason": "ELIGIBLE_LOCAL_INPUT_NOT_SELECTED_SUCCESSOR"})
        write("gate.json", report)
        should_run = True
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write("evaluate=" + str(should_run).lower() + "\n")


def anchor_verdict(parent, candidate, limit):
    need(type(parent) in (float, int) and type(candidate) in (float, int)
         and math.isfinite(parent) and math.isfinite(candidate) and parent > 0 and candidate >= 0,
         "INVALID_NLL")
    regression = (candidate - parent) / parent
    return {"parent_nll": parent, "candidate_nll": candidate, "relative_regression": regression,
            "limit": limit, "anchor_subexam": "FAIL" if regression > limit else "PASS"}


def paired_anchor(parent, candidate, anchor, contract):
    import torch
    from janus_model.model import ByteTokenizer

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ctx = parent.config.context_length
    need(candidate.config.to_dict() == parent.config.to_dict(), "MODEL_CONFIG_MISMATCH")
    stream = torch.tensor(ByteTokenizer.encode(anchor.read_text(encoding="utf-8", errors="replace"),
                                              bos=True, eos=True), dtype=torch.long)
    need(stream.numel() > ctx + 2, "ANCHOR_STREAM_TOO_SHORT")
    gen = torch.Generator().manual_seed(contract["seed"])
    parent.eval()
    candidate.eval()
    rows = []
    with torch.inference_mode():
        for ordinal in range(contract["batches"]):
            starts = torch.randint(0, stream.numel() - ctx - 1, (contract["batch_size"],), generator=gen)
            x = torch.stack([stream[int(s):int(s)+ctx] for s in starts])
            y = torch.stack([stream[int(s)+1:int(s)+ctx+1] for s in starts])
            values = []
            for model in (parent, candidate):
                logits, _ = model(x)
                nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                values.append(float(nll.item()))
            need(all(math.isfinite(v) and v >= 0 for v in values), "NONFINITE_BATCH")
            rows.append({"ordinal": ordinal, "starts": starts.tolist(),
                         "parent_nll": values[0], "candidate_nll": values[1]})
    return rows


def evaluate():
    import torch
    from janus_model.train_registry import load_checkpoint

    plan, report = identity()
    gate_receipt = read(OUT / "gate.json")
    need(gate_receipt["status"] == "BOUND_FOR_SUBEXAM"
         and gate_receipt["sha256"] == g67.sha({k:v for k,v in gate_receipt.items() if k != "sha256"})
         and all(gate_receipt[k] == v for k,v in report.items()), "GATE_BINDING")
    rid = gate_receipt["producer_run"]
    source = OUT / "producer" / "runtime"
    original = Path(f"janus_model/receipts/training-{rid}.json")
    receipt_path = source / "training-receipt.json"
    candidate_path = source / "candidate.pt"
    manifest_path = source / "corpus" / "corpus_manifest.json"
    admission_path = source / "organic-continuity" / "native-admission.json"
    brain = read(source / "brain-base.json")
    need(digest(receipt_path) == digest(original) == gate_receipt["training_receipt_sha256"]
         and digest(admission_path) == gate_receipt["admission_sha256"]
         and digest(candidate_path) == gate_receipt["candidate_sha256"]
         and brain["checkpoint_sha256"] == report["baseline_sha256"], "SOURCE_BYTES_MISMATCH")
    receipt, corpus = read(receipt_path), read(manifest_path)
    need(corpus["source_digest"] == receipt["source_digest"] == gate_receipt["source_digest"]
         and corpus["source_commit"] == receipt["source_commit"] == gate_receipt["source_commit"],
         "CORPUS_BINDING")
    baseline_path = Path(plan["baseline"]["checkpoint_path"])
    anchor = eval_contract.DEFAULT_ANCHOR
    contract = eval_contract.contract_identity(anchor)
    need(contract["contract_sha256"] == report["evaluation_contract_sha256"]
         and contract["anchor"]["sha256"] == report["anchor_sha256"], "ANCHOR_DRIFT")
    parent, _ = load_checkpoint(baseline_path, expected_sha256=report["baseline_sha256"])
    candidate, obj = load_checkpoint(candidate_path, expected_sha256=gate_receipt["candidate_sha256"])
    need(obj["meta"]["parent_checkpoint_sha256"] == report["baseline_sha256"]
         and obj["meta"]["source_digest"] == receipt["source_digest"]
         and parent.config.to_dict() == candidate.config.to_dict() == plan["baseline"]["configuration"],
         "CHECKPOINT_LINEAGE")
    rows = paired_anchor(parent, candidate, anchor, contract["anchor"])
    metrics = anchor_verdict(sum(r["parent_nll"] for r in rows) / len(rows),
                             sum(r["candidate_nll"] for r in rows) / len(rows),
                             plan["frozen_contracts"]["protected_relative_regression_max"])
    report.update({k:v for k,v in gate_receipt.items() if k not in report and k not in ("status","reason","sha256")})
    report.update({"gate_sha256": gate_receipt["sha256"], "corpus_manifest_sha256": digest(manifest_path),
                   "producer_brain_base_sha256": digest(source / "brain-base.json"),
                   "torch_version": str(torch.__version__), "threads": torch.get_num_threads(),
                   "anchor_protocol": contract["anchor"], "paired_batches": rows, "metrics": metrics,
                   "status": metrics["anchor_subexam"],
                   "full_retention_status": "FAIL" if metrics["anchor_subexam"] == "FAIL" else "HOLD",
                   "reason": "ANCHOR_REGRESSION" if metrics["anchor_subexam"] == "FAIL"
                   else "PROTECTED_SKILL_PANEL_STILL_UNVERIFIED",
                   "independent_anchor_replay": True, "full_exam_pass": False})
    write("anchor-replay.json", report)


def self_test():
    plan = g67.load_protocol()
    limit = plan["frozen_contracts"]["protected_relative_regression_max"]
    need(anchor_verdict(1.0, 1.0, limit)["anchor_subexam"] == "PASS", "IDENTICAL_BOUNDARY")
    need(anchor_verdict(1.0, 1.0004, limit)["anchor_subexam"] == "PASS", "WITHIN_LIMIT")
    need(anchor_verdict(1.0, 1.0006, limit)["anchor_subexam"] == "FAIL", "OVER_LIMIT")
    for value in (float("nan"), float("inf"), -1):
        try:
            anchor_verdict(1.0, value, limit)
        except ValueError:
            continue
        raise AssertionError("NONFINITE_OR_NEGATIVE_ACCEPTED")
    need(digest(plan["baseline"]["checkpoint_path"]) == plan["baseline"]["checkpoint_sha256"],
         "CURRENT_BASELINE_NOT_FROZEN")
    evaluator_blob = g67.blob_sha(CODE.read_bytes())
    workflow_blob = g67.blob_sha(WORKFLOW_CODE.read_bytes())
    verify_precommitted_evaluator(evaluator_blob, workflow_blob, evaluator_blob, workflow_blob)
    for bad_evaluator, bad_workflow in (("", workflow_blob), (evaluator_blob, ""), (workflow_blob, evaluator_blob)):
        try:
            verify_precommitted_evaluator(bad_evaluator, bad_workflow, evaluator_blob, workflow_blob)
        except ValueError:
            continue
        raise AssertionError("UNCOMMITTED_EVALUATOR_ACCEPTED")
    print("G67_MAAT_ANCHOR_CONTRACT_AND_CLASSIFIER_SELFTEST=PASS; NO_CANDIDATE_EXAM")


if __name__ == "__main__":
    {"gate": gate, "evaluate": evaluate, "self-test": self_test}[sys.argv[1]]()
