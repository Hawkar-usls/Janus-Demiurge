"""Return source-bound Champion League outcomes to the existing Conductor."""

import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

STATE = Path("demiurge/conductor/state")
R1 = STATE / "CHAMPION_LEAGUE_BIDIRECTIONAL_R1" / "f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9"
R2 = STATE / "CHAMPION_LEAGUE_ASYNC_R2" / "770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708"
INTAKE = STATE / "EPISTEMIC_ASSIMILATION_R2" / "R2_1"
FEEDBACK = STATE / "CLOSED_LEARNING_FEEDBACK_R1"
ACCEPTANCE = (
    "https://github.com/Hawkar-usls/janus-meta-registry/blob/"
    "35467c6f189cf677a46daad80488d9b4d6c353e5/"
    "data/JANUS-THREE-CLOSED-LEARNING-CYCLES-R1-ACCEPTANCE-2026-12-13.json"
)
AGENTS = ("CHAMPION", "SCOUT_GENESIS_17", "SCOUT_HRAIN_02")
ARMS = ("OWN", "SELECTIVE_DONOR")
HEX = re.compile(r"[0-9a-f]{64}")
RUN = re.compile(r"[1-9][0-9]{0,23}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    # Same JSON seal as temporal_address, with no Linux-only locking dependency.
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def sealed(record):
    return {**record, "sha256": digest(record)}


def verify(record):
    require(type(record) is dict, "RECEIPT_OBJECT")
    require(record.get("sha256") == digest({k: v for k, v in record.items() if k != "sha256"}), "RECEIPT_SEAL")
    require(record.get("authority") is False, "RECEIPT_AUTHORITY")


def loss(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "TARGET_LOSS")
    return value


def matched_feedback(prior, plan, result, intake):
    for receipt in (prior, plan, result, intake):
        verify(receipt)
    require(
        prior.get("schema") == "janus.champion_league.bidirectional.r1.result"
        and plan.get("schema") == "janus.champion_league.async.r2.plan"
        and result.get("status") == "MATCHED_ASYNC_TRAINING_COMPLETE__INDEPENDENT_SKILL_HOLD"
        and prior["sha256"] == R2.name == plan["source"] == result["source"]
        and plan["sha256"] == result["plan"]
        and prior["champion"] == plan["champion"]
        and prior["production_promotion"] is result["production_promotion"] is False,
        "LEAGUE_LINEAGE",
    )
    steps = plan["steps"]
    require(
        type(steps) is int and steps > 0 and plan["arms"] == list(ARMS)
        and result["exact_serial_parallel"] is True
        and result["unique_research_updates"] == len(AGENTS) * len(ARMS) * steps
        and result["benchmark_replay_updates"] == result["unique_research_updates"]
        and result["physical_updates"] == result["unique_research_updates"] * 2,
        "LEAGUE_ACCOUNTING",
    )
    operations, decisions = set(), {}
    for agent in AGENTS:
        inherited = prior["rows"][agent]["SELECTIVE_DONOR"]
        require(plan["parents"][agent] == inherited["tensor"], "AGENT_PARENT")
        require(plan["archives"][agent] == inherited["archive"]["sha256"], "AGENT_ARCHIVE")
        serial = result["modes"]["serial"]["workers"][agent]
        parallel = result["modes"]["parallel"]["workers"][agent]
        for worker in (serial, parallel):
            verify(worker)
            require(worker["agent"] == agent and worker["plan"] == plan["sha256"], "WORKER_LINEAGE")
        rows = parallel["rows"]
        require(rows == serial["rows"] and set(rows) == set(ARMS), "MATCHED_WORKERS")
        batches = [row["batch"] for row in plan["batches"][agent]]
        require(len(batches) == steps and len(set(batches)) == steps, "MATCHED_BATCH_PLAN")
        for arm, row in rows.items():
            require(
                type(row["updates"]) is int and row["updates"] == steps
                and row["optimizer_steps"] == inherited["optimizer_steps"] + steps
                and HEX.fullmatch(row["tensor"]) and row["tensor"] != inherited["tensor"]
                and [item["batch_sha256"] for item in row["trace"]] == batches,
                "MATCHED_UPDATE_TRACE",
            )
            operation = digest({"plan": plan["sha256"], "recipient": agent, "arm": arm, "parent": inherited["tensor"]})
            require(row["operation"] == operation and operation not in operations, "OPERATION_REPLAY")
            operations.add(operation)
        own, transfer = (rows[arm] for arm in ARMS)
        own_loss, transfer_loss = loss(own["target_loss"]), loss(transfer["target_loss"])
        gain = (own_loss - transfer_loss) / own_loss
        recorded = result["feedback"][agent]
        require(
            recorded["relative_gain_vs_own"] == gain
            and recorded["retention"] is transfer["retention"]
            and recorded["donor_steps"] == transfer["donor_steps"],
            "RECORDED_FEEDBACK_MISMATCH",
        )
        passed = gain > 0 and transfer["retention"] is True and transfer["donor_steps"] > 0
        decisions[agent] = {"relative_gain_vs_own": gain, "retention": transfer["retention"],
                            "screen_pass": passed, "operation": transfer["operation"]}

    require(intake.get("schema") == "janus.epistemic.assimilation.r2.intake.v1", "INTAKE_SCHEMA")
    groups = len(intake["groups"])
    require(groups <= 12, "INTAKE_GROUP_BOUND")
    blocked = [agent for agent, row in decisions.items() if not row["screen_pass"]]
    return sealed({
        "schema": "janus.champion_league.training_feedback.r1",
        "acceptance": ACCEPTANCE, "champion": prior["champion"],
        "league_result": result["sha256"], "intake_receipt": intake["sha256"],
        "agent_feedback": decisions, "blocked_transfer_recipients": blocked,
        "transfer_status": "HOLD_MATCHED_AGENT_RESULT" if blocked else "HOLD_INDEPENDENT_REVIEW",
        "prospective_groups": groups, "prospective_status": intake["status"],
        "intake_protocol": intake.get("protocol"), "intake_custody_amendment": intake.get("custody_amendment"),
        "independent_exam": False, "production_promotion": False,
        "complete_cycles_credited": 0, "new_gradient_updates": 0, "authority": False,
        "feedback_scope": "EXACT_HISTORICAL_MATCHED_LEAGUE_ONLY",
        "next_action": "REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS",
    })


def published(path):
    raw = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"], timeout=15,
                                  stderr=subprocess.DEVNULL)
    require(0 < len(raw) <= 1_000_000, "RECEIPT_SIZE")
    return json.loads(raw)


def live_training_feedback():
    """Project durable real experience onto the native admission lane.

    Source identities remain in provenance, never in the learner features.
    This is a staging contract, not a cohort admission or a gradient update.
    """
    from tools.beacon_external_receiver import check, sha
    from tools.conductor_live_experience_intake_r1 import validate_candidate, identity, LIMIT
    root_dir = STATE / "LIVE_EXPERIENCE_INTAKE_R1"
    try:
        live = published(root_dir / "latest.json")
    except subprocess.CalledProcessError:
        return None
    check(live)
    require(live["schema"] == "janus.live_experience.intake.r1"
            and live["authority"] is False and live["training_admitted"] is False
            and live["independent_exam"] is False
            and 0 <= live["candidate_groups"] == len(live["roots"]) <= LIMIT
            and live["candidate_tasks"] == sum(x["tasks"] for x in live["roots"]), "LIVE_INTAKE")
    roots, seen, features = set(), set(), {}
    counts = {"success": 0, "failure": 0}
    run_counts = {"success": 0, "failure": 0}
    for ref in live["roots"]:
        root = ref["root"]
        require(isinstance(root, str) and HEX.fullmatch(root) and root not in roots, "LIVE_ROOT")
        roots.add(root)
        obj = published(root_dir / "candidates" / (root + ".json"))
        validate_candidate(obj, root)
        ident = obj["identity"]
        conclusion = obj["run_metadata"]["conclusion"]
        require(conclusion in run_counts, "LIVE_RUN_CONCLUSION")
        run_counts[conclusion] += 1
        require(obj["sha256"] == ref["receipt_sha256"] and ident["repository"] == ref["repository"]
                and ident["run"] == ref["run"] and len(obj["tasks"]) == ref["tasks"]
                and 0 < len(obj["tasks"]) <= 256, "LIVE_ROOT_BIND")
        require(sha(identity({"repository": ident["repository"], "run_id": ident["run"],
                              "run_attempt": ident["attempt"], "head": ident["head"],
                              "workflow": ident["workflow"]})) == root, "LIVE_IDENTITY")
        # Derive labels from the reverified observed jobs; do not trust a task
        # merely because the enclosing candidate was sealed.
        observed = {}
        for job in obj["observed_jobs"]:
            for step in job["steps"]:
                key = sha([root, job["id"], step["number"]])
                require(key not in observed, "LIVE_OBSERVATION_DUPLICATE")
                observed[key] = (job["name"], step["name"], step["number"], step["outcome"])
        require(len(observed) == len(obj["tasks"]), "LIVE_OBSERVATION_COUNT")
        for task in obj["tasks"]:
            key, query, target = task["task_id"], task["input"], task["observed_target"]
            require(key in observed and key not in seen and target in counts
                    and task["target_kind"] == "EXACT_RECORDED_STEP_OUTCOME", "LIVE_TASK")
            seen.add(key)
            require((query["job"], query["step"], query["step_number"], target) == observed[key]
                    and query["repository"] == ident["repository"]
                    and query["workflow"] == ident["workflow"]
                    and query["run"] == ident["run"] and query["attempt"] == ident["attempt"], "LIVE_TASK_BIND")
            # No repository, run, attempt, head, final status or future steps.
            model_input = {k: query[k] for k in ("workflow", "job", "step")}
            require(all(isinstance(v, str) and 0 < len(v) <= 240 for v in model_input.values()), "LIVE_FEATURE")
            feature = digest(model_input)
            features.setdefault(feature, set()).add(target)
            counts[target] += 1
    return {
        **{k: live[k] for k in ("sha256", "candidate_groups", "candidate_tasks", "status", "training_admitted")},
        "feature_contract": "WORKFLOW_JOB_STEP_ONLY__NO_RUN_ID_OR_FUTURE_OUTCOME",
        "distinct_feature_count": len(features),
        "conflicting_feature_count": sum(len(labels) > 1 for labels in features.values()),
        "observed_class_counts": counts,
        "source_selection": "MATCHED_RUN_OUTCOMES" if all(run_counts.values()) else "INCOMPLETE_RUN_OUTCOMES",
        "observed_run_counts": run_counts,
        "trainer_stage": "MATCHED_NATIVE_TRAINER_CONNECTED__COHORT_AND_EXAM_PENDING" if all(run_counts.values()) else "HOLD_SUCCESS_RUN_COHORT",
        "independent_exam": False,
        "gradient_updates_new": 0,
        "complete_cycles_credited": 0,
    }


# G4 receipt is historical research evidence, not a new production checkpoint.
COLLECTIVE_G4 = STATE / "EXTERNAL_EVOLUTION_COALITIONS_R4" / "49268339826" / "g4"
COLLECTIVE_G4_SEAL = "88af47836be5c6cb74fca137af85d2a662bc4d22da778031b403f11a257b8384"
COLLECTIVE_FEEDBACK = STATE / "COLLECTIVE_LEARNING_FEEDBACK_R1"


def collective_feedback():
    """Select admissible *future research priors*, not production donors.

    A positive gain versus solo is insufficient when the same recipient does
    better with cold cooperation. Preserve this negative evidence and its
    exact state lineage, rather than globally blocking an agent or retraining
    on its already exposed held targets.
    """
    if not (COLLECTIVE_G4 / "result.json").is_file():
        return None
    r, p = (published(COLLECTIVE_G4 / name) for name in ("result.json", "plan.json"))
    verify(r)
    verify(p)
    require(r["sha256"] == COLLECTIVE_G4_SEAL and r["plan"] == p["sha256"]
            and r["generation"] == p["generation"] == 4
            and r["parent"] == p["parent"] and r["protocol"] == p["protocol"]
            and r["run"] == p["run"] == COLLECTIVE_G4.parent.name
            and r["commit"] == p["commit"]
            and r["production_promotion"] is False and r["independent_exam"] is False,
            "COLLECTIVE_G4_BIND")
    arms = ("bounded_cold", "bounded_history", "bounded_shuffled")
    agents = set(p["states"])
    require(set(r["reports"]) == set(arms) and len(agents) == 3, "COLLECTIVE_SCOPE")
    def matrix_hash(name, expected):
        require(re.fullmatch(r"[A-Za-z0-9_.-]+\.f32", name) and HEX.fullmatch(expected),
                "COLLECTIVE_MATRIX_PATH")
        path = COLLECTIVE_G4 / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == 132096,
                "COLLECTIVE_MATRIX_SIZE")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "COLLECTIVE_MATRIX_HASH")
    for a in sorted(agents):
        for kind in ("private", "velocity"):
            matrix_hash(a + "-" + kind + ".f32", p["states"][a][kind])
    decisions = {}
    for a in sorted(agents):
        c, h, s = (r["reports"][arm]["outcomes"][a] for arm in arms)
        require(c["mean_nll"]["private"] == h["mean_nll"]["private"] == s["mean_nll"]["private"]
                and all(v["tokens"] == h["tokens"] and len(v["documents"]) == 2 for v in (c,h,s)),
                "COLLECTIVE_MATCHED")
        cg, hg, sg = (float(v["paired_gain"]) for v in (c,h,s))
        require(all(math.isfinite(v) for v in (cg,hg,sg)) and
                math.isclose(hg-cg,r["inheritance_gain"][a],abs_tol=1e-12)
                and math.isclose(hg-sg,r["donor_specific_gain"][a],abs_tol=1e-12),
                "COLLECTIVE_GAIN")
        require(r["experience"][a] == r["reports"]["bounded_history"]["history"][a],
                "COLLECTIVE_EXPERIENCE_BIND")
        useful = hg > max(cg,sg,0.) and min(h["per_document_gain"]) >= 0
        chosen = "bounded_history" if useful else "bounded_cold"
        donors = {}
        for b, ex in r["reports"][chosen]["history"][a].items():
            require(b in agents-{a} and ex["used"] == sum(ex["counts"])
                    and len(ex["counts"]) == len(ex["sums"]) == 68
                    and math.isclose(math.fsum(ex["sums"])/h["tokens"],ex["actual_gain"],abs_tol=1e-12),
                    "COLLECTIVE_CREDIT")
            asset = p["arms"][chosen]["bids"][a]["assets"][b]
            require(asset["mask"] == ex["mask"] and asset["file"] == ex["file"], "COLLECTIVE_MASK_BIND")
            matrix_hash(ex["file"], ex["mask"])
            if ex["used"] > 0 and ex["actual_gain"] > 0 and ex["accepted_for_warm_start"] is True:
                donors[b] = {"file":ex["file"],"mask":ex["mask"],"used":ex["used"],
                             "gain":ex["actual_gain"],"counts":ex["counts"],"sums":ex["sums"]}
        decisions[a] = {"private":p["states"][a]["private"],"velocity":p["states"][a]["velocity"],
                        "history_minus_cold":hg-cg,"history_minus_shuffled":hg-sg,
                        "research_prior":chosen,"history_rejected":not useful,
                        "candidate_donors":donors,"must_refit_and_veto_on_fresh_local_data":True}
    return sealed({"schema":"janus.collective.learning.feedback.r1","source":r["sha256"],
                   "plan":p["sha256"],"source_run":r["run"],"agents":decisions,
                   "status":"RECIPIENT_SPECIFIC_RESEARCH_PRIORS__FRESH_LIVE_UTILITY_HOLD",
                   "next_action":"G5_REQUIRE_NEW_REAL_COALITION_AND_PROSPECTIVE_TASK",
                   "scope":"G4 associative side-memory matrices only; not general donor or champion admission",
                   "authority":False,"production_promotion":False,"independent_exam":False,
                   "gradient_updates_new":0,"complete_cycles_credited":0,"gs_delta":0})


def persist_collective_feedback():
    record = collective_feedback()
    if record is None:
        print("COLLECTIVE_FEEDBACK HOLD_NO_G4")
        return
    COLLECTIVE_FEEDBACK.mkdir(parents=True, exist_ok=True)
    path = COLLECTIVE_FEEDBACK / (record["source"] + ".json")
    if path.exists():
        require(json.loads(path.read_bytes()) == record, "COLLECTIVE_FEEDBACK_IMMUTABLE")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print("COLLECTIVE_FEEDBACK", record["sha256"],
          {a:v["research_prior"] for a,v in record["agents"].items()}, flush=True)


# Historical NIMB archive from MASS ENTITY R1.1, not a new population.
NIMB_ARCHIVE_REF = "713b35a3e55b3aa01ae9a1bd2df8afc40f5a4efc"
NIMB_ARCHIVE_PATH = "research/nimb_neural_population/48500713221"
NIMB_MANIFEST_BLOB = "53a6623f734c0f18cfe3bb57ee630b8f89111e44"
NIMB_REPORT_BLOB = "9e67d97948e11ced32816dcda2883e03e43b99dc"
NIMB_RECOVERY = STATE / "COLLECTIVE_LINEAGE_RECOVERY_R1"
NIMB_FIRST_COHORT = ("SCOUT_DEMIHEAD_08", "SCOUT_INAIHR_03", "SCOUT_LAPIS_12", "SCOUT_AIFC_16")


def recover_collective_lineage():
    """Reopen original full checkpoints in the normal Conductor lifecycle.

    The archive has weights and historical identity, not AdamW state.
    Do not overwrite G4 side memory or replace the more recent R7 lineages.
    A verified old checkpoint is eligible for consideration, not for automatic
    resident activation, training promotion or a claimed new coalition.
    """
    import tempfile
    import torch
    from janus_model import train_registry as n
    done = NIMB_RECOVERY / (NIMB_ARCHIVE_REF + ".json")
    if done.is_file():
        prior = json.loads(done.read_bytes())
        verify(prior)
        require(prior["archive_commit"] == NIMB_ARCHIVE_REF and
                set(prior["agents"]) == set(NIMB_FIRST_COHORT), "NIMB_RECOVERY_BIND")
        print("NIMB_COLLECTIVE_LINEAGE already verified", prior["sha256"], flush=True)
        return
    def git(*args, timeout=20):
        return subprocess.check_output(["git", *args], timeout=timeout, stderr=subprocess.DEVNULL)
    try:
        git("cat-file", "-e", NIMB_ARCHIVE_REF + "^{commit}")
    except subprocess.CalledProcessError:
        git("fetch", "--no-tags", "origin", NIMB_ARCHIVE_REF, timeout=55)
    def archive_bytes(name, maximum, blob=None):
        spec = NIMB_ARCHIVE_REF + ":" + NIMB_ARCHIVE_PATH + "/" + name
        size = int(git("cat-file", "-s", spec))
        require(0 < size <= maximum, "NIMB_ARCHIVE_BOUND")
        if blob is not None:
            require(git("rev-parse", spec).decode().strip() == blob, "NIMB_ARCHIVE_BLOB")
        data = git("show", spec)
        require(len(data) == size, "NIMB_ARCHIVE_READ")
        return data
    manifest = json.loads(archive_bytes("manifest.json", 65536, NIMB_MANIFEST_BLOB))
    raw = archive_bytes("report.json", 262144, NIMB_REPORT_BLOB)
    report = json.loads(raw)
    require(manifest["schema"] == "janus.nimb.neural_population.archive.v1"
            and manifest["manifest_sha256"] == "1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054"
            and hashlib.sha256(raw).hexdigest() == manifest["report_sha256"]
            and type(manifest["source_run"]) is int and manifest["source_run"] == 48500713221
            and type(report["run_id"]) is str and report["run_id"] == str(manifest["source_run"])
            and manifest["production_admitted"] is report["production_promotion"] is False
            and manifest["parent_checkpoint_sha256"] == report["parent_checkpoint_sha256"],
            "NIMB_MANIFEST_BIND")
    entries = manifest["entries"]
    rows = {v["resident_id"]:v for v in report["agents"]}
    require(len(entries) == len(rows) == 17 and set(entries) == set(rows)
            and len({v["tensor_sha256"] for v in entries.values()}) == 17
            and sum(v["native_gate"] is True for v in entries.values()) == 15,
            "NIMB_POPULATION_BIND")
    # Original historical digest format, different from R7 tensor digest.
    def tensor_digest(model):
        h = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()):
            h.update(k.encode() + b"\0")
            h.update(bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
        return h.hexdigest()
    restored = {}
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="janus-nimb-recovery-") as directory:
        for a in NIMB_FIRST_COHORT:
            e, row = entries[a], rows[a]
            require(e["path"] == "weights/" + a + ".pt" and e["native_gate"] is True
                    and row["native_promotion_gate"]["promote"] is True
                    and e["production_admitted"] is row["production_admitted"] is False
                    and e["sha256"] == row["checkpoint_sha256"]
                    and e["tensor_sha256"] == row["candidate_tensor_sha256"]
                    and e["biography_sha256"] == row["prior_biography_sha256"],
                    "NIMB_AGENT_BIND")
            data = archive_bytes(e["path"], 4 * 1024 * 1024)
            require(hashlib.sha256(data).hexdigest() == e["sha256"], "NIMB_CHECKPOINT_HASH")
            path = Path(directory) / (a + ".pt")
            path.write_bytes(data)
            model, obj = n.load_checkpoint(path, expected_sha256=e["sha256"])
            meta = obj["meta"]
            require(meta["resident_id"] == a and meta["candidate_only"] is True
                    and meta["prior_biography_sha256"] == e["biography_sha256"]
                    and meta["parent_checkpoint_sha256"] == manifest["parent_checkpoint_sha256"]
                    and tensor_digest(model) == e["tensor_sha256"], "NIMB_EXACT_RESTORE")
            restored[a] = {"checkpoint":e["sha256"],"tensor":e["tensor_sha256"],
                           "biography":e["biography_sha256"],"archive_path":e["path"],
                           "parameters":sum(v.numel() for v in model.parameters()),
                           "historical_gradient_steps":row["gradient_steps"],
                           "optimizer_restored":False,"configuration":model.config.to_dict(),
                           "exact_weight_restore":True,"native_gate_historical":True}
            del model, obj, data
            print("NIMB_COLLECTIVE_RESTORED", a, e["tensor_sha256"], flush=True)
    require(len({v["tensor"] for v in restored.values()}) == len(NIMB_FIRST_COHORT), "NIMB_IDENTITY_COLLAPSE")
    receipt = sealed({"schema":"janus.collective.lineage.recovery.r1",
                      "archive_commit":NIMB_ARCHIVE_REF,"manifest":manifest["manifest_sha256"],
                      "source_run":manifest["source_run"],"conductor_run":os.environ["GITHUB_RUN_ID"],
                      "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"agents":restored,
                      "archive_candidates":17,"historical_gate_pass":15,
                      "rejected_preserved":["SCOUT_COSMOS_04","SCOUT_SCOBY_11"],
                      "status":"EXACT_HISTORICAL_WEIGHTS_RESTORED__OPTIMIZER_AND_LIVE_UTILITY_HOLD",
                      "authority":False,"production_promotion":False,"independent_exam":False,
                      "gradient_updates_new":0,"gs_delta":0})
    done.parent.mkdir(parents=True, exist_ok=True)
    with done.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("NIMB_COLLECTIVE_LINEAGE", receipt["status"], receipt["sha256"], flush=True)


def native_feedback(champion):
    """Bind historical transfer to its parent; route live intake independently."""
    out = None
    try:
        result = published(FEEDBACK / "latest.json")
    except subprocess.CalledProcessError:
        result = None
    if result is not None:
        verify(result)
        require(result["schema"] == "janus.champion_league.training_feedback.r1"
                and result["production_promotion"] is False
                and result["complete_cycles_credited"] == 0, "FEEDBACK_SCHEMA")
        if result["champion"] == champion:
            out = {key: result[key] for key in (
                "sha256", "league_result", "blocked_transfer_recipients",
                "transfer_status", "prospective_groups", "prospective_status", "feedback_scope", "next_action",
            )}
    try:
        live = live_training_feedback()
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        print("LIVE_EXPERIENCE_FEEDBACK_HOLD", type(exc).__name__, str(exc)[:120])
        live = None
    if live is not None:
        if out is None:
            out = {"feedback_scope": "LIVE_EXPERIENCE_ONLY__NO_HISTORICAL_TRANSFER_AUTHORITY",
                   "next_action": "REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS"}
        out["live_experience_candidates"] = live
    try:
        collective = collective_feedback()
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        print("COLLECTIVE_FEEDBACK_HOLD", type(exc).__name__, str(exc)[:120])
        collective = None
    if collective is not None:
        if out is None:
            out = {"feedback_scope":"COLLECTIVE_RESEARCH_ONLY__NO_TRAINING_AUTHORITY",
                   "next_action":"REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS"}
        out["collective_research_feedback"] = collective
    try:
        lineage = published(NIMB_RECOVERY / (NIMB_ARCHIVE_REF + ".json"))
        verify(lineage)
        require(lineage["schema"] == "janus.collective.lineage.recovery.r1"
                and lineage["archive_commit"] == NIMB_ARCHIVE_REF
                and lineage["status"] == "EXACT_HISTORICAL_WEIGHTS_RESTORED__OPTIMIZER_AND_LIVE_UTILITY_HOLD"
                and lineage["production_promotion"] is False
                and set(lineage["agents"]) == set(NIMB_FIRST_COHORT),
                "NIMB_RECOVERY_FEEDBACK_BIND")
        if out is None:
            out = {"feedback_scope":"HISTORICAL_LINEAGE_RESEARCH_ONLY",
                   "next_action":"REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS"}
        out["collective_lineage_recovery"] = lineage
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        print("NIMB_LINEAGE_FEEDBACK_HOLD", type(exc).__name__, str(exc)[:120])
    return out


def main():
    require(os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
            and os.environ.get("GITHUB_REF") == "refs/heads/main", "SCOPE")
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    require(RUN.fullmatch(run) and RUN.fullmatch(attempt), "RUN_ID")
    try:
        persist_collective_feedback()
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        print("COLLECTIVE_FEEDBACK_HOLD", type(exc).__name__, str(exc)[:120], flush=True)
    try:
        recover_collective_lineage()
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError) as exc:
        print("NIMB_COLLECTIVE_LINEAGE_HOLD", type(exc).__name__, str(exc)[:160], flush=True)
    intake = INTAKE / f"{run}-{attempt}.json"
    if not intake.is_file():
        intake = INTAKE / "train-ready.json"
    if not intake.is_file():
        print("CLOSED_LEARNING_FEEDBACK HOLD_NO_CURRENT_INTAKE")
        return
    raw = intake.read_bytes()
    require(0 < len(raw) <= 1_000_000, "INTAKE_SIZE")
    from tools.conductor_epistemic_intake_r2 import (PROTOCOL, CUTOFF, RULE_BLOB, EVAL_BLOB,
        AMENDMENT, CONTRACT_SHA256, ANCHOR_BLOB, ANCHOR_SHA256)
    source = json.loads(raw)
    require(source.get("protocol") == PROTOCOL and source.get("cutoff") == CUTOFF
            and source.get("rule_blob") == RULE_BLOB and source.get("eval_blob") == EVAL_BLOB
            and source.get("custody_amendment") == AMENDMENT
            and source.get("evaluation_contract_sha256") == CONTRACT_SHA256
            and source.get("anchor_blob") == ANCHOR_BLOB and source.get("anchor_sha256") == ANCHOR_SHA256
            and source.get("authority") is False
            and source.get("training_admitted") is False and source.get("independent_exam") is False,
            "R21_INTAKE_BIND")
    report = matched_feedback(published(R1 / "result.json"), published(R2 / "plan.json"),
                              published(R2 / "result.json"), source)
    path = FEEDBACK / f"{run}-{attempt}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    latest = FEEDBACK / "latest.json"
    if latest.is_file():
        previous = json.loads(latest.read_bytes())
        verify(previous)
        keys = ("league_result", "intake_protocol", "intake_custody_amendment", "prospective_status", "prospective_groups",
                "agent_feedback", "next_action")
        if all(previous.get(key) == report[key] for key in keys):
            print("CLOSED_LEARNING_FEEDBACK UNCHANGED", previous["sha256"])
            return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    pending = latest.with_suffix(".tmp")
    pending.write_bytes(path.read_bytes())
    pending.replace(latest)
    print("CLOSED_LEARNING_FEEDBACK", report["transfer_status"],
          f"{report['prospective_groups']}/12", ",".join(report["blocked_transfer_recipients"]))


if __name__ == "__main__":
    main()
