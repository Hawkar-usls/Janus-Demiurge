"""R3V-A: frozen numeric-copy diagnostic on R3U previously examined real records.

Previously examined sources only: diagnostic, not new blind evidence. Raw observations
remain in the runner, neither uploaded nor admitted as training. Open-book
prompts contain the real record field as evidence, not a forced answer prefix.
Free decoding has a fixed global cap and does not receive the target length.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
import zipfile

ROOT = Path("runtime/r3s-replay")
RAW = ROOT / "r3v-private-records"
PLAN = ROOT / "r3v-source-plan.json"
RECEIPT = ROOT / "r3v-receipt.json"
CUTOFF = "2026-12-31T12:19:30Z"
R3T_RUN = "52969046000"
R3T_CODE = "21e92d74638e1105ddc056b8df48337d88a227da"
R3T_ID = 18331856146
R3T_ZIP = "cf8539c755bb1bedb79116b746d86f161e5477aff8b8ba9263f4da8523eb7d80"
R3T_FILE = "a050e86d63a4ed3112a10cc678a70aab07738228c75a273721d72c0f9304e163"
R3T_SEAL = "9940829dae11c499cac44af15a0afffbd01131078f421b534c54dbdc6ebe51fd"
# Exact externally observed run IDs; no run_number labels in code.
PAIRS = (
    ("python/cpython", 52965563768, 52969318335),
    ("pytorch/pytorch", 52970093239, 52970182293),
    ("rust-lang/rust", 52967169097, 52969345830),
    ("microsoft/vscode", 52965613048, 52966589425),
    ("nodejs/node", 52970191844, 52970205526),
    ("llvm/llvm-project", 52970252016, 52970337443),
    ("golang/go", 52963410129, 52963430385),
    ("tensorflow/tensorflow", 52963992553, 52964208812),
)
MODES = ("closed_identifier", "open_single_field", "open_multi_field_a", "open_multi_field_b")
OPEN = MODES[1:]
MAX_GENERATED = 16
QUERY = b'\nField: "run_number"\nValue: '


def need(ok, code):
    if not ok:
        raise RuntimeError(code)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def filehash(path):
    return sha(Path(path).read_bytes())


def verify(obj):
    return obj.get("sha256") == sha(canonical({k: v for k, v in obj.items() if k != "sha256"}))


def seal_write(path, obj):
    need(not path.exists(), "R3V_IMMUTABLE_OUTPUT")
    obj = dict(obj)
    obj["sha256"] = sha(canonical(obj))
    path.write_bytes(canonical(obj) + b"\n")
    return obj


def scope():
    need(os.environ.get("GITHUB_ACTIONS") == "true"
         and os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF") == "refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "R3V_SCOPE")


def fetch_record(repo, run_id):
    endpoint = "repos/" + repo + "/actions/runs/" + str(run_id)
    # Public read-only API. Use the runner token first; a public unauthenticated
    # read is a fallback only for these preregistered external public records.
    result = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github+json", endpoint],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=45)
    if result.returncode == 0:
        return result.stdout
    request = urllib.request.Request("https://api.github.com/" + endpoint,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "JANUS-R3V-public-evidence"})
    with urllib.request.urlopen(request, timeout=25) as response:
        need(response.status == 200, "R3V_PUBLIC_SOURCE_UNAVAILABLE")
        return response.read(2_000_001)


def parse_record(raw, repo, run_id):
    need(0 < len(raw) <= 2_000_000, "R3V_RAW_BOUND")
    d = json.loads(raw)
    need(d["id"] == run_id and d["repository"]["full_name"].casefold() == repo.casefold()
         and d["repository"]["private"] is False and d["status"] == "completed"
         and d["run_attempt"] == 1 and type(d["run_number"]) is int and d["run_number"] > 0
         and type(d["workflow_id"]) is int
         and re.fullmatch(r"[0-9a-f]{40}", d["head_sha"]) is not None
         and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", d["created_at"]) is not None
         and d["created_at"] > CUTOFF, "R3V_FRESH_PUBLIC_RUN_BIND")
    return d


def jsonb(obj):
    # Preserve the declared field order for each intervention.
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def target(d):
    return str(d["run_number"]).encode() + b"\n"


def prompts(repo, d):
    v = d["run_number"]
    id_ = d["id"]
    attempt = d["run_attempt"]
    out = {
        "closed_identifier": ("Source: " + repo + "@" + d["head_sha"]).encode() + QUERY,
        "open_single_field": b"Record: " + jsonb({"run_number": v}) + QUERY,
        "open_multi_field_a": b"Record: " + jsonb({"id": id_, "run_number": v, "run_attempt": attempt}) + QUERY,
        "open_multi_field_b": b"Record: " + jsonb({"run_number": v, "run_attempt": attempt, "id": id_}) + QUERY,
    }
    # The exact answer is absent from the entire closed prompt, and the open
    # value occurs solely in the factual record, never in an answer prefix.
    need(target(d).strip() not in out["closed_identifier"], "R3V_CLOSED_TARGET_OVERLAP")
    need(all(p.endswith(QUERY) and len(p) + MAX_GENERATED - 1 <= 128 for p in out.values()),
         "R3V_SHARED_CONTEXT_FIXED_CAP")
    return out


def historical_exclusions():
    # Bind the prior train/heldout split and previous 32 examination source
    # hashes. No old answer values are extracted or republished.
    from tools import janus_r3s_frozen_prefix_exam as s
    for key in ("plan", "exam"):
        need(filehash(ROOT / (key + ".zip")) == s.ARCHIVES[key][1], "R3V_HISTORIC_ZIP")
    with zipfile.ZipFile(ROOT / "plan.zip") as z:
        p = json.loads(z.read("plan.json"))
    with zipfile.ZipFile(ROOT / "exam.zip") as z:
        e = json.loads(z.read("r3o-unseen-source-exam.json"))
    need(verify(p) and verify(p["split"]) and verify(e)
         and p["sha256"] == s.PLAN_SEAL and e["sha256"] == s.EXAM_SEAL
         and e["plan"] == p["sha256"], "R3V_HISTORIC_EXCLUSION_CHAIN")
    frozen = {v["sha256"] for split in p["split"].values() if isinstance(split, list)
              for v in split if isinstance(v, dict) and isinstance(v.get("sha256"), str)}
    return frozen | set(e["unseen_source_sha256"])


def build_examples(records):
    examples = []
    heads = set()
    values = set()
    for pair_index, (repo, a, b) in enumerate(PAIRS):
        x, y = records[(repo, a)], records[(repo, b)]
        need(x["workflow_id"] == y["workflow_id"] and x["event"] == y["event"]
             and x["head_sha"] != y["head_sha"] and x["run_number"] != y["run_number"]
             and len(target(x)) == len(target(y)), "R3V_PAIRED_REAL_SCHEMA")
        px, py = prompts(repo, x), prompts(repo, y)
        need(all(len(px[m]) == len(py[m]) for m in MODES)
             and all(px[m] != py[m] for m in MODES), "R3V_EQUAL_LENGTH_PAIR")
        # Distinct GitHub events, heads and factual values. For the strict
        # single-field contrast the record value is the only changed content.
        for d, pp, alt in ((x, px, y), (y, py, x)):
            need(d["head_sha"] not in heads and d["run_number"] not in values, "R3V_UNIQUE_SOURCE")
            heads.add(d["head_sha"])
            values.add(d["run_number"])
            examples.append({"pair": pair_index, "prompts": pp, "target": target(d), "foil": target(alt)})
    need(len(examples) == 16 and len(heads) == len(values) == 16, "R3V_FRESH_16")
    return examples


def prepare():
    scope()
    need(not PLAN.exists() and not RAW.exists(), "R3V_PLAN_EXISTS")
    RAW.mkdir(parents=True)
    excluded = historical_exclusions()
    manifest, records = [], {}
    for index, (repo, a, b) in enumerate(PAIRS):
        for run_id in (a, b):
            raw = fetch_record(repo, run_id)
            record = parse_record(raw, repo, run_id)
            digest = sha(raw)
            need(digest not in excluded, "R3V_OLD_SOURCE_OVERLAP")
            path = RAW / (str(run_id) + ".json")
            need(not path.exists(), "R3V_SOURCE_EXISTS")
            path.write_bytes(raw)
            path.chmod(0o400)
            records[(repo, run_id)] = record
            manifest.append({"pair": index + 1, "repository": repo, "run_id": run_id,
                "created_at": record["created_at"], "head_sha": record["head_sha"],
                "raw_source_sha256": digest, "raw_source_bytes": len(raw)})
    need(len({v["raw_source_sha256"] for v in manifest}) == 16, "R3V_UNIQUE_RAW")
    build_examples(records)  # preflight all real prompts/labels, no model load
    plan = seal_write(PLAN, {"schema": "janus.r3v.new.real.evidence.plan.v1",
        "status": "R3V_A_REUSED_R3U_SOURCES_FROZEN_BEFORE_MODEL_LOAD",
        "phase": "R3V_A", "previously_examined_sources": True, "fresh_holdout": False, "run": os.environ["GITHUB_RUN_ID"], "code": os.environ["GITHUB_SHA"],
        "historical_training_completion_cutoff_utc": CUTOFF,
        "source_provider": "PUBLIC_GITHUB_ACTIONS_REST_API",
        "external_repositories": len(PAIRS), "source_pairs": len(PAIRS), "sources": len(manifest),
        "source_manifest": manifest, "source_manifest_sha256": sha(canonical(manifest)),
        "old_source_sha256_overlap": 0, "prior_source_set_excluded": True,
        "modes": list(MODES), "query_field": "run_number",
        "fixed_generation_cap": MAX_GENERATED, "stop_tokens": ["NEWLINE", "EOS"],
        "strict_exact_requires_newline": True,
        "closed_target_literal_absent": True, "open_target_present_only_as_real_source_field": True,
        "raw_sources_exported": False, "target_values_exported": False, "training_admission": False,
        "open_book_is_not_blind_acquisition": True, "r3v_b_not_executed": True, "production_authority": False})
    print("R3V_SOURCE_PLAN_FROZEN", plan["sha256"], flush=True)


def load_frozen():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    need(verify(plan) and plan["run"] == os.environ["GITHUB_RUN_ID"]
         and plan["code"] == os.environ["GITHUB_SHA"] and plan["sources"] == 16
         and plan["source_pairs"] == 8 and plan["modes"] == list(MODES)
         and plan["fixed_generation_cap"] == MAX_GENERATED
         and plan["source_manifest_sha256"] == sha(canonical(plan["source_manifest"])),
         "R3V_PLAN_BIND")
    expected = [(repo, run_id) for repo, a, b in PAIRS for run_id in (a, b)]
    need([(v["repository"], v["run_id"]) for v in plan["source_manifest"]] == expected, "R3V_IDS_BIND")
    records = {}
    for v in plan["source_manifest"]:
        repo, run_id = v["repository"], v["run_id"]
        data = (RAW / (str(run_id) + ".json")).read_bytes()
        need(sha(data) == v["raw_source_sha256"] and len(data) == v["raw_source_bytes"], "R3V_SOURCE_MUTATION")
        record = parse_record(data, repo, run_id)
        need(record["head_sha"] == v["head_sha"] and record["created_at"] == v["created_at"], "R3V_SOURCE_BIND")
        records[(repo, run_id)] = record
    return plan, sha(raw), build_examples(records)


def r3t_prior(s):
    need(s.c.filehash(ROOT / "r3t.zip") == R3T_ZIP, "R3V_R3T_ARCHIVE")
    with zipfile.ZipFile(ROOT / "r3t.zip") as z:
        need(z.namelist() == ["r3t-receipt.json"], "R3V_R3T_MEMBERS")
        raw = z.read("r3t-receipt.json")
    need(sha(raw) == R3T_FILE, "R3V_R3T_FILE")
    d = s.sealed_bytes(raw)
    need(d["sha256"] == R3T_SEAL and d["run"] == R3T_RUN and d["code"] == R3T_CODE
         and d["checkpoint_sha256"] == {"G66": s.PARENT, **s.CHECKPOINTS}
         and d["state_sha256_before"] == d["state_sha256_after"]
         and d["optimizer_steps"] == 0 and d["training_executed"] is False
         and d["r3o_decision"] == "HOLD_NO_UNSEEN_ACQUISITION", "R3V_R3T_CHAIN")
    return d


def evaluate_arm(model, examples, torch):
    # Free greedy outputs are independent of target length. Oracle prefix is diagnostic only.
    def greedy(prompt):
        context = list(prompt)
        prediction = []
        for _ in range(MAX_GENERATED):
            need(len(context) <= 128 <= model.config.context_length, "R3V_NO_CONTEXT_CROP")
            logits, _ = model(torch.tensor(context, dtype=torch.long)[None, :])
            token = int(logits[0, -1].argmax())
            prediction.append(token)
            if token in (10, 257):
                break
            context.append(token)
        return prediction

    def teacher(prompt, truth):
        context = list(prompt)
        loss = 0.0
        top = 0
        first = None
        for token in truth:
            logits, _ = model(torch.tensor(context, dtype=torch.long)[None, :])
            scores = logits[0, -1].float()
            logp = torch.log_softmax(scores, dim=-1)
            loss += float(-logp[token])
            top += int(int(scores.argmax()) == token)
            if first is None:
                first = {"correct": int(scores.argmax()) == token,
                         "rank": int((scores > scores[token]).sum()) + 1,
                         "probability": float(logp[token].exp())}
            context.append(token)
        return loss, top, first

    all_results = {mode: [] for mode in MODES}
    with torch.inference_mode():
        for item in examples:
            truth, foil = list(item["target"]), list(item["foil"])
            need(len(truth) == len(foil) and truth != foil, "R3V_FOIL_LENGTH")
            for mode in MODES:
                pp = item["prompts"][mode]
                dec = greedy(pp)
                loss, top, first = teacher(pp, truth)
                alternative, _, _ = teacher(pp, foil)
                oracle_dec = greedy(pp + bytes(truth[:1]))
                oracle_rest_correct = oracle_dec == truth[1:]
                free_first_digit_correct = bool(dec) and dec[0] == truth[0]
                exact = dec == truth
                terminated_exact = exact or dec == truth[:-1] + [257]
                all_results[mode].append({"pair": item["pair"], "pred": dec,
                    "exact": exact, "terminated_exact": terminated_exact,
                    "tokens": len(truth), "correct_tokens": sum(a == b for a, b in zip(dec, truth)),
                    "teacher_nll": loss, "teacher_correct": top,
                    "oracle_first_digit_rest_exact": oracle_rest_correct,
                    "free_first_digit_correct": free_first_digit_correct,
                    "foil_nll": alternative, "prefers_truth": loss < alternative - 1e-6,
                    "prefers_foil": loss > alternative + 1e-6, "first": first})
    aggregate = {}
    for mode, z in all_results.items():
        tokens = sum(v["tokens"] for v in z)
        pairs = [(z[i], z[i+1]) for i in range(0, len(z), 2)]
        need(len(z) == 16 and len(pairs) == 8, "R3V_DENOMINATORS")
        aggregate[mode] = {"sources": len(z), "pairs": len(pairs), "target_tokens": tokens,
            "free_exact_newline": sum(v["exact"] for v in z),
            "free_exact_newline_or_eos": sum(v["terminated_exact"] for v in z),
            "free_correct_tokens": sum(v["correct_tokens"] for v in z),
            "free_first_digit_correct": sum(v["free_first_digit_correct"] for v in z),
            "oracle_first_digit_rest_exact_diagnostic_only": sum(v["oracle_first_digit_rest_exact"] for v in z),
            "teacher_correct_tokens": sum(v["teacher_correct"] for v in z),
            "teacher_nll": sum(v["teacher_nll"] for v in z) / tokens,
            "foil_nll": sum(v["foil_nll"] for v in z) / tokens,
            "teacher_prefers_truth": sum(v["prefers_truth"] for v in z),
            "teacher_prefers_foil": sum(v["prefers_foil"] for v in z),
            "teacher_ties": sum(not v["prefers_truth"] and not v["prefers_foil"] for v in z),
            "first_token_correct": sum(v["first"]["correct"] for v in z),
            "mean_first_truth_rank": sum(v["first"]["rank"] for v in z) / len(z),
            "mean_first_truth_probability": sum(v["first"]["probability"] for v in z) / len(z),
            "pairs_both_exact_newline": sum(a["exact"] and b["exact"] for a,b in pairs),
            "pairs_both_exact_newline_or_eos": sum(a["terminated_exact"] and b["terminated_exact"] for a,b in pairs),
            "pairs_both_teacher_prefer_truth": sum(a["prefers_truth"] and b["prefers_truth"] for a,b in pairs),
            "pairs_changed_free_output": sum(a["pred"] != b["pred"] for a,b in pairs)}
    a, b = all_results["open_multi_field_a"], all_results["open_multi_field_b"]
    aggregate["multi_field_order_control"] = {"sources": len(a),
        "both_orders_exact_newline": sum(x["exact"] and y["exact"] for x,y in zip(a,b)),
        "both_orders_exact_newline_or_eos": sum(x["terminated_exact"] and y["terminated_exact"] for x,y in zip(a,b)),
        "same_generated_output": sum(x["pred"] == y["pred"] for x,y in zip(a,b))}
    # No returned/generated tokens, exact targets, or per-source probabilities.
    return aggregate


def exam():
    scope()
    from tools import janus_r3s_frozen_prefix_exam as s
    from tools import janus_r3t_source_grounding_exam as t
    from tools import registry_assimilation_r1 as r1
    from janus_model import train_registry as n
    from janus_model.extensions import generation67_proof as g67
    import torch
    s.h.scope()
    need(not RECEIPT.exists(), "R3V_RECEIPT_EXISTS")
    torch.optim.AdamW.step = s.forbid_step
    plan, plan_file_sha, examples = load_frozen()
    q, old_exam = s.archived_evidence()
    r3s = t.prior_receipt()
    prior = r3t_prior(s)
    need(prior["r3s_receipt_seal"] == r3s["sha256"]
         and prior["state_sha256_before"] == r3s["state_sha256_before"]
         and old_exam["status"] == "HOLD_NO_UNSEEN_ACQUISITION", "R3V_PRIOR_STATE_LINK")
    baseline = g67.load_protocol()["baseline"]
    parent_path = Path(baseline["checkpoint_path"])
    need(baseline["checkpoint_sha256"] == s.PARENT and s.c.filehash(parent_path) == s.PARENT, "R3V_PARENT")
    parent, opt, _ = s.h.recover_parent()
    optimizer_before = r1.custody.bind(opt.state_dict())
    models = {"G66": parent}
    for arm, digest in s.CHECKPOINTS.items():
        models[arm], _ = n.load_checkpoint(ROOT / (arm + ".pt"), expected_sha256=digest)
    for arm, model in models.items():
        model.eval()
        model.requires_grad_(False)
        need(model.config.context_length == (128 if arm == "G66" else 256)
             and not model.training and all(not x.requires_grad for x in model.parameters()), "R3V_FROZEN_MODEL")
    torch.set_num_threads(1)
    before = {arm: s.state_digest(model) for arm,model in models.items()}
    need(before == prior["state_sha256_before"], "R3V_SAME_R3T_MODEL_STATE")
    arms = {arm: evaluate_arm(model, examples, torch) for arm,model in models.items()}
    after = {arm: s.state_digest(model) for arm,model in models.items()}
    need(before == after and optimizer_before == r1.custody.bind(opt.state_dict())
         and s.c.filehash(parent_path) == s.PARENT, "R3V_MUTATION")
    for arm,digest in s.CHECKPOINTS.items():
        need(s.c.filehash(ROOT / (arm + ".pt")) == digest, "R3V_CHECKPOINT_MUTATION")
    for key,(_,digest) in s.ARCHIVES.items():
        need(s.c.filehash(ROOT / (key + ".zip")) == digest, "R3V_HISTORICAL_MUTATION")
    need(s.c.filehash(ROOT / "r3s.zip") == t.R3S_ZIP and s.c.filehash(ROOT / "r3t.zip") == R3T_ZIP,
         "R3V_PRIOR_ARCHIVE_MUTATION")
    need(filehash(PLAN) == plan_file_sha, "R3V_PLAN_MUTATION")
    load_frozen()  # recheck every source byte after inference
    for mode in MODES:
        need(len({(v[mode]["sources"],v[mode]["pairs"],v[mode]["target_tokens"]) for v in arms.values()}) == 1,
             "R3V_MATCHED_MODE_DENOMINATORS")
    result = seal_write(RECEIPT, {"schema": "janus.r3v.frozen.numeric.copy.diagnostic.v1",
        "status": "R3V_A_DIAGNOSTIC_COMPLETE__R3V_B_NOT_AUTHORIZED__R3O_HOLD_UNCHANGED",
        "run": os.environ["GITHUB_RUN_ID"], "code": os.environ["GITHUB_SHA"],
        "plan_seal": plan["sha256"], "plan_file_sha256": plan_file_sha,
        "source_manifest_sha256": plan["source_manifest_sha256"],
        "sources": 16, "source_pairs": 8, "external_repositories": 8,
        "phase": "R3V_A", "previously_examined_R3U_sources": True,
        "new_independent_holdout": False, "oracle_prefix_diagnostic_only": True,
        "historical_training_completion_cutoff_utc": CUTOFF, "old_source_sha256_overlap": 0,
        "r3t_run": R3T_RUN, "r3t_receipt_seal": R3T_SEAL, "r3t_archive_sha256": R3T_ZIP,
        "r3s_receipt_seal": r3s["sha256"], "r3o_receipt_seal": s.EXAM_SEAL,
        "checkpoint_sha256": {"G66": s.PARENT, **s.CHECKPOINTS},
        "state_sha256_before": before, "state_sha256_after": after,
        "state_matches_r3s_r3t": True, "fixed_generation_cap": MAX_GENERATED,
        "generation_uses_target_length": False, "closed_target_literal_absent": True,
        "open_answer_only_in_real_record_field": True,
        "raw_sources_exported": False, "target_values_exported": False, "predictions_exported": False,
        "optimizer_steps": 0, "parent_optimizer_unchanged": True,
        "training_executed": False, "training_admission": False, "synthetic_data": False,
        "open_book_is_not_blind_acquisition": True, "closed_identifier_is_no_evidence_control": True,
        "numerical_extraction_not_general_semantic_understanding": True,
        "production_authority": False, "formal_maat_five_axis_pass": False, "promotion_authorized": False,
        "r3o_decision": old_exam["status"], "arms": arms})
    print("R3V_A_RECEIPT_SEALED", result["sha256"], flush=True)
    print("R3V_A_DIAGNOSTIC_COMPLETE__R3O_HOLD_UNCHANGED", flush=True)


if __name__ == "__main__":
    need(len(sys.argv) == 2 and sys.argv[1] in ("prepare","exam"), "R3V_MODE")
    (prepare if sys.argv[1] == "prepare" else exam)()
