"""Prospective source intake only. Never train, promote, or open exam labels."""
import ast
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

from janus_model.extensions.temporal_address import seal, verified
from janus_model.train_registry import promotion_gate

# R2's original cohort and cutoff are historical, never rewritten or mixed.
LEGACY_CUTOFF = "e960161ec6c88c49344b425dcd91b2a15c564588"
LEGACY_RULE_BLOB = "a74185391e508c88d7212c69721a52134cc8c388"
CUTOFF = "75784d6e6b72ad1771c82db8a0d4b55fded7fb0b"
RULE_BLOB = "d9c5cf6a4588f2bdd23a46656c826f940c9c52b5"
EVAL_BLOB = "8aa9c7403f8464dd44a3cf99b4e74218cf4f4250"
RULE_PATH = "janus_model/train_registry.py"
EVAL_PATH = "janus_model/eval_contract.py"
CONTROL = "janus_model/receipts/training-49085229122.json"
PARENT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
PROTOCOL = "https://github.com/Hawkar-usls/janus-meta-registry/blob/f10fe37ad841e3f0495c9bd1736fc4bc1bb0c672/data/autonomy_loop/JANUS_EPISTEMIC_R2_1_PROSPECTIVE_PROTOCOL-2026-12-29.json"
DIR = Path("demiurge/conductor/state/EPISTEMIC_ASSIMILATION_R2/R2_1")
PATHS = "janus_model/receipts"
PAT = re.compile(r"janus_model/receipts/training-([0-9]+)\.json")
HEX = re.compile(r"[0-9a-f]{64}")

def git(*args):
    return subprocess.check_output(["git", *args], timeout=20)

def need(ok, message):
    if not ok:
        raise ValueError(message)

def text(*args):
    return git(*args).decode("utf-8").strip()

def gate_source(raw):
    source = raw.decode("utf-8")
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "promotion_gate"]
    need(len(functions) == 1, "GATE_DEFINITION")
    return ast.get_source_segment(source, functions[0])


def rule_pin(commit, expected, reason):
    need(text("rev-parse", f"{commit}:{RULE_PATH}") == expected, reason)
    need(text("rev-parse", f"{commit}:{EVAL_PATH}") == EVAL_BLOB, "EVAL_CONTRACT_CHANGED")


def verify_rule_revision(head):
    # Whole-file custody remains strict at every boundary. Equivalence is an
    # additional assertion, never a general permission for an unknown blob.
    rule_pin(LEGACY_CUTOFF, LEGACY_RULE_BLOB, "LEGACY_RULE")
    rule_pin(CUTOFF, RULE_BLOB, "CUTOFF_RULE")
    rule_pin(head, RULE_BLOB, "RULE_CHANGED")
    git("merge-base", "--is-ancestor", LEGACY_CUTOFF, CUTOFF)
    git("merge-base", "--is-ancestor", CUTOFF, head)
    old = git("show", f"{LEGACY_CUTOFF}:{RULE_PATH}")
    active = git("show", f"{head}:{RULE_PATH}")
    need(gate_source(old) == gate_source(active), "GATE_SOURCE_CHANGED")
    for path in (RULE_PATH, EVAL_PATH):
        need(Path(path).read_bytes() == git("show", f"{head}:{path}"), "DIRTY_RULE_SOURCE")


def receipt(commit, path):
    raw = git("show", f"{commit}:{path}")
    need(0 < len(raw) <= 1_000_000, "RECEIPT_SIZE")
    obj = json.loads(raw)
    need(obj.get("schema") == "janus.model.training_receipt.v2", "SCHEMA")
    need(type(obj.get("steps")) is int and obj["steps"] > 0, "STEPS")
    for key in ("source_digest", "registry_source_digest", "parent_checkpoint_sha256",
                "evaluation_contract_sha256"):
        need(isinstance(obj.get(key), str) and HEX.fullmatch(obj[key]), "IDENTITY")
    keys = ("candidate_eval_loss", "incumbent_eval_loss",
            "candidate_anchor_eval_loss", "incumbent_anchor_eval_loss")
    vals = [obj[k] for k in keys]
    need(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in vals), "LOSS")
    gate = promotion_gate(candidate_loss=vals[0], incumbent_loss=vals[1],
                          candidate_anchor_loss=vals[2], incumbent_anchor_loss=vals[3])
    need(gate == obj["promotion_gate"], "GATE_REPLAY")
    # Native rejected trials deliberately have no published candidate checkpoint.
    # Preserve negative experience; never turn absence of candidate weights into a missing label.
    status = obj.get("status")
    candidate = obj.get("candidate_checkpoint_sha256")
    need(status in ("PROMOTED", "REJECTED") and gate["promote"] is (status == "PROMOTED"), "STATUS_GATE_BIND")
    need("candidate_checkpoint_sha256" in obj and ((status == "REJECTED" and candidate is None) or
         (status == "PROMOTED" and isinstance(candidate, str) and HEX.fullmatch(candidate))), "CANDIDATE_IDENTITY")
    for family in ("adaptive", "anchor"):
        need(type(gate[family+"_nonregression"]) is bool, "LABEL_TYPE")
    return obj, gate, hashlib.sha256(raw).hexdigest()

def main():
    need(os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF") == "refs/heads/main", "SCOPE")
    ready = DIR / "train-ready.json"
    head = text("rev-parse", "HEAD")
    out = {"schema":"janus.epistemic.assimilation.r2.intake.v1", "protocol":PROTOCOL,
           "cutoff":CUTOFF, "snapshot":head, "learner_parent":PARENT, "groups":[],
           "protocol_revision":"R2.1", "rule_blob":RULE_BLOB, "eval_blob":EVAL_BLOB,
           "legacy_cutoff":LEGACY_CUTOFF, "legacy_rule_blob":LEGACY_RULE_BLOB,
           "excluded":[], "authority":False, "gradient_updates_new":0, "gs_delta":0,
           "independent_exam":False, "training_admitted":False}
    try:
        verify_rule_revision(head)
        state = json.loads(git("show", f"{head}:janus_model/state/JANUS_MODEL_STATE.json"))
        need(state.get("checkpoint_sha256") == PARENT, "LEARNER_PARENT_CHANGED")
        if ready.exists():
            saved = json.loads(ready.read_bytes())
            need(verified(saved) and saved.get("protocol") == PROTOCOL
                 and saved.get("authority") is False and saved.get("training_admitted") is False
                 and saved.get("independent_exam") is False and saved.get("cutoff") == CUTOFF
                 and saved.get("rule_blob") == RULE_BLOB and saved.get("eval_blob") == EVAL_BLOB
                 and len(saved["groups"]) == 12, "READY_BIND")
            print("EPISTEMIC_INTAKE frozen training cohort", saved["sha256"])
            return
        # Existing native rule and already-opened real receipt serve as a diagnostic only.
        _, _, control_hash = receipt(LEGACY_CUTOFF, CONTROL)
        out["historical_control"] = {"path":CONTROL,"sha256":control_hash,"status":"REPLAY_PASS_NOT_TRAINING"}
        # A second real, already published rejection has a distinct gate reason.
        rejected_path = "janus_model/receipts/training-49078977940.json"
        _, _, rejected_hash = receipt(LEGACY_CUTOFF, rejected_path)
        out["historical_negative_control"] = {"path":rejected_path,"sha256":rejected_hash,"status":"REPLAY_PASS_NOT_TRAINING"}
        git("merge-base", "--is-ancestor", CUTOFF, head)
        commits = text("log","--first-parent","--full-history","--reverse","--format=%H",
                       CUTOFF+".."+head,"--",PATHS).splitlines()
        need(len(commits) <= 256, "COMMIT_BOUND")
        # Exclude duplicate new groups. Earlier corpus identities and actual
        # document-level disjointness remain separate S10 admission checks.
        seen_roots, seen_sources = set(), set()
        paths = text("ls-tree","-r","--name-only",CUTOFF,"--",PATHS).splitlines()
        need(len(paths) <= 5000, "HISTORY_BOUND")
        # Avoid expensive per-receipt Git scans: prior source identity remains a
        # separate S10 gate. New groups are distinct only within this collection.
        out["prior_receipt_count"] = sum(bool(PAT.fullmatch(p)) for p in paths)
        additions = 0
        stop = False
        for commit in commits:
            if stop:
                break
            changes = text("diff","--name-only","--diff-filter=A",commit+"^1",commit,"--",PATHS).splitlines()
            for path in sorted(changes):
                if not PAT.fullmatch(path):
                    continue
                additions += 1
                need(additions <= 512, "ADDITION_BOUND")
                try:
                    rule_pin(commit, RULE_BLOB, "PUBLICATION_RULE")
                    need(text("rev-parse",commit+":"+path) == text("rev-parse",head+":"+path), "RECEIPT_CHANGED")
                    r,g,sha = receipt(commit,path)
                    root,source = r["registry_source_digest"],r["source_digest"]
                    need(root not in seen_roots and source not in seen_sources,"DUPLICATE_CORPUS")
                    seen_roots.add(root);seen_sources.add(source)
                    out["groups"].append({"publication":commit,"path":path,"receipt_sha256":sha,
                        "git_blob":text("rev-parse",commit+":"+path),"registry_source_digest":root,
                        "source_digest":source,"source_commit":r["source_commit"],
                        "evaluation_contract":r["evaluation_contract_sha256"],"native_status":r["status"],
                        "candidate_checkpoint_sha256":r["candidate_checkpoint_sha256"],
                        "adaptive_within":g["adaptive_nonregression"],"anchor_within":g["anchor_nonregression"]})
                except (ValueError, KeyError, TypeError, ArithmeticError, subprocess.CalledProcessError) as exc:
                    out["excluded"].append({"path":path,"publication":commit,"reason":str(exc)[:100]})
                if len(out["groups"]) == 12:
                    stop = True
                    break
        out["scanned_additions"] = additions
        labels = [g[k] for g in out["groups"] for k in ("adaptive_within","anchor_within")]
        out["both_classes"] = set(labels) == {True,False}
        out["status"] = ("TRAIN_GROUPS_FROZEN__INDEPENDENT_ADMISSION_HOLD" if stop
                         else "HOLD_INCOMPLETE_TRAIN_COHORT")
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, SyntaxError, subprocess.SubprocessError) as exc:
        out["status"] = "HOLD_SOURCE_INTAKE"
        out["error"] = type(exc).__name__+":"+str(exc)[:100]
    out["scope"] = "New publication ancestry, exact receipt bytes and deterministic native gate replay only; source corpus bytes, prior exposure and independent examiner still require S10 verification. Not an external BEETLE knowledge transfer."
    DIR.mkdir(parents=True,exist_ok=True)
    dest = ready if out["status"] == "TRAIN_GROUPS_FROZEN__INDEPENDENT_ADMISSION_HOLD" else DIR/(os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]+".json")
    with dest.open("x",encoding="utf-8") as f:
        json.dump(seal(out),f,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("EPISTEMIC_INTAKE",out["status"],len(out["groups"]),"/12")

if __name__ == "__main__":
    main()
