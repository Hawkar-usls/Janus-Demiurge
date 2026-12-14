"""First bounded live cooperation cohort using original NIMB identities.

Runs only from the existing Conductor live-experience trainer. The source is
published, verified GitHub outcomes; this is not production admission, actual
engineering task completion, or a learned prediction of unseen teams.
"""
import copy
import gzip
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from tools import conductor_closed_learning as lane

ROOT = lane.STATE / "HEREDITARY_CIVILIZATION_R1"
CANDIDATES = lane.NIMB_FIRST_COHORT
FORMATION_ROOT = lane.STATE / "HEREDITARY_CIVILIZATION_FORMATION_R1"
FORMATION_POLICY = "FIT_ONLY_MUTUAL_DIRECTIONAL_COMPLEMENTARITY_R1"
ARMS = ("OWN", "SELECTIVE_PEER")
STEPS = 8
LR = 7.5e-6
RISK = .0005
SEED = 651503
CAP = 24 * 1024 * 1024
LABELS = ("success", "failure")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(lane.sealed(value), f, sort_keys=True, allow_nan=False)
        f.write("\n")
    return json.loads(path.read_bytes())


def published_recovery():
    try:
        r = lane.published(lane.NIMB_RECOVERY / (lane.NIMB_ARCHIVE_REF + ".json"))
        f = lane.published(lane.COLLECTIVE_FEEDBACK / (lane.COLLECTIVE_G4_SEAL + ".json"))
    except subprocess.CalledProcessError:
        return None, None
    for obj in (r, f):
        lane.verify(obj)
        need(obj["production_promotion"] is False and obj["independent_exam"] is False,
             "RESEARCH_SCOPE")
    need(r["schema"] == "janus.collective.lineage.recovery.r1"
         and r["archive_commit"] == lane.NIMB_ARCHIVE_REF
         and r["source_run"] == 48500713221
         and f["source"] == lane.COLLECTIVE_G4_SEAL
         and set(CANDIDATES).issubset(r["agents"])
         and all(r["agents"][a]["exact_weight_restore"] is True
                 and r["agents"][a]["optimizer_restored"] is False for a in CANDIDATES),
         "RECOVERY_BIND")
    return r, f


def historical_models(recovery, work, n):
    def git(*args):
        return subprocess.check_output(["git", *args], timeout=55, stderr=subprocess.DEVNULL)
    ref = recovery["archive_commit"]
    try:
        git("cat-file", "-e", ref + "^{commit}")
    except subprocess.CalledProcessError:
        git("fetch", "--no-tags", "origin", ref)
    models = {}
    for agent in CANDIDATES:
        entry = recovery["agents"][agent]
        relative = "weights/" + agent + ".pt"
        need(entry["archive_path"] == relative, "ARCHIVE_PATH")
        spec = ref + ":" + lane.NIMB_ARCHIVE_PATH + "/" + relative
        size = int(git("cat-file", "-s", spec))
        need(0 < size <= 4 * 1024 * 1024, "ARCHIVE_SIZE")
        raw = git("show", spec)
        need(len(raw) == size and hashlib.sha256(raw).hexdigest() == entry["checkpoint"],
             "ARCHIVE_HASH")
        path = work / (agent + ".pt")
        path.write_bytes(raw)
        model, obj = n.load_checkpoint(path, expected_sha256=entry["checkpoint"])
        need(obj["meta"]["resident_id"] == agent
             and obj["meta"]["prior_biography_sha256"] == entry["biography"]
             and model.config.to_dict() == entry["configuration"], "MODEL_ID")
        path.unlink()
        models[agent] = model.eval()
    need(all(m.config.to_dict() == models[CANDIDATES[0]].config.to_dict()
             for m in models.values()), "COHORT_CONFIGURATION")
    return models


def choose_pair(fit_losses, train, queue, recovery, parent_tensors):
    """Bounded KENSHI rule: each agent may refuse every partner.

    Only measured training-row losses are used. The positive-part differences
    are an oracle fit diagnostic, NOT a learned forecast of post-training gain.
    No held labels or G4 side-memory masks enter this model-space comparison.
    """
    need(set(fit_losses) == set(CANDIDATES) and
         all(len(v) == len(train) and all(math.isfinite(x) and x >= 0 for x in v)
             for v in fit_losses.values()), "FORMATION_FIT")
    bids = []
    for a, b in combinations(sorted(CANDIDATES), 2):
        gains = {}
        for recipient, donor in ((a,b),(b,a)):
            values = [max(0., x-y) for x,y in zip(fit_losses[recipient], fit_losses[donor])]
            gains[recipient] = {"donor": donor, "positive_fit_mean": math.fsum(values)/len(values),
                                "positive_rows": sum(v > 0 for v in values),
                                "fit_class_means": {
                                    k: math.fsum(v for v,r in zip(values,train) if r["target"]==k) /
                                       sum(r["target"]==k for r in train) for k in LABELS}}
        minimum = min(v["positive_fit_mean"] for v in gains.values())
        bids.append({"pair":[a,b], "directed_bids":gains, "minimum_bid":minimum,
                     "sum_bid":sum(v["positive_fit_mean"] for v in gains.values()),
                     "mutual_fit_support":minimum > 0})
    eligible = [v for v in bids if v["mutual_fit_support"]]
    # Maximize the weaker direction first, then total benefit; stable tie-break.
    selected = sorted(eligible, key=lambda v:(-v["minimum_bid"], -v["sum_bid"], v["pair"]))[0] if eligible else None
    value = {"schema":"janus.hereditary.civilization.formation.r1",
             "policy":FORMATION_POLICY,"source_queue":queue,"recovery":recovery,
             "parent_tensors":parent_tensors,"fit_tasks":[r["task"] for r in train],
             "fit_losses":fit_losses,"candidate_pairs":bids,
             "selected":selected["pair"] if selected else None,
             "status":"MUTUAL_FIT_BID_SELECTED" if selected else "HOLD_NO_MUTUAL_FIT_SUPPORT",
             "scope":"DETERMINISTIC_FIT_ROUTING__NOT_LEARNED_OR_PROSPECTIVE_TEAM_UTILITY",
             "authority":False,"production_promotion":False,"independent_exam":False,
             "gradient_updates_new":0,"gs_delta":0}
    FORMATION_ROOT.mkdir(parents=True, exist_ok=True)
    key = lane.digest({"policy":FORMATION_POLICY,"queue":queue,"recovery":recovery,
                       "parents":parent_tensors,"tasks":value["fit_tasks"]})
    path = FORMATION_ROOT/(key+".json")
    if path.exists():
        result = json.loads(path.read_bytes())
        lane.verify(result)
        need(result == lane.sealed(value), "FORMATION_REPLAY_MISMATCH")
    else:
        result = save_json(path, value)
    print("HEREDITARY_FORMATION",result["status"],result["selected"],result["sha256"],flush=True)
    return result


def source_rows(context, t, *, excluded=(), excluded_features=(), after=None):
    # Reuse full source/job/task verification already used by the native lane.
    from tools.conductor_live_experience_intake_r1 import validate_candidate
    feedback = lane.live_training_feedback()
    if feedback is None:
        return None
    base = lane.STATE / "LIVE_EXPERIENCE_INTAKE_R1"
    q = lane.published(base / "latest.json")
    t.check(q)
    need(q["sha256"] == feedback["sha256"], "QUEUE_BIND")
    previous = lane.published(t.ROOT / "plan.json")
    t.check(previous)
    old_roots = {v["root"] for v in previous["groups"]} | set(excluded)
    groups = []
    for ref in q["roots"]:
        if ref["root"] in old_roots:
            continue
        obj = lane.published(base / "candidates" / (ref["root"] + ".json"))
        validate_candidate(obj, ref["root"])
        need(obj["sha256"] == ref["receipt_sha256"], "SOURCE_RECEIPT")
        ident = obj["identity"]
        if after is not None and t.utc(obj["run_metadata"]["created_at"]) <= after:
            continue
        label = obj["run_metadata"]["conclusion"]
        if label not in LABELS:
            continue
        rows = []
        for task in obj["tasks"]:
            if task["observed_target"] != label:
                continue
            i = task["input"]
            ids = t.feature(ident["workflow"], i["job"], i["step"], context)
            if ids is not None and lane.digest(ids) not in excluded_features:
                rows.append({"root": obj["root"], "receipt": obj["sha256"],
                             "task": task["task_id"], "feature": ids, "target": label,
                             "identity": ident, "feature_sha256": lane.digest(ids)})
        if rows:
            groups.append({"created": t.utc(obj["run_metadata"]["created_at"]),
                           "root": obj["root"], "label": label,
                           "key": (ident["repository"], ident["workflow"]),
                           "head": ident["head"], "rows": rows})
    # Match workflows with distinct-head positive and negative runs. No IDs
    # or outcome labels are included in the input feature.
    matches = defaultdict(lambda: defaultdict(set))
    for g in groups:
        matches[g["key"]][g["label"]].add(g["head"])
    matched = {k for k, v in matches.items()
               if any(a != b for a in v["success"] for b in v["failure"])}
    groups = sorted((g for g in groups if g["key"] in matched),
                    key=lambda g: (g["created"], g["root"]))
    if len(matched) < 2 or len(groups) < 12:
        print("HEREDITARY_CIVILIZATION HOLD_MATCHED_GROUPS", len(matched), len(groups), flush=True)
        return None
    # Whole-run temporal split. No equal timestamp across the boundary.
    cut = len(groups) * 2 // 3
    while cut < len(groups) and groups[cut]["created"] == groups[cut-1]["created"]:
        cut += 1
    fit, held = groups[:cut], groups[cut:]
    if not held:
        return None
    seen = set()
    heads = set()
    def select(cohort, per_class):
        out = []
        for label in LABELS:
            selected = 0
            for group in cohort:
                if group["label"] != label:
                    continue
                key = (*group["key"], group["head"])
                if key in heads:
                    continue
                candidates = [row for row in group["rows"] if row["feature_sha256"] not in seen]
                if not candidates:
                    continue
                row = min(candidates, key=lambda v: v["task"])
                seen.add(row["feature_sha256"])
                heads.add(key)
                out.append(row)
                selected += 1
                if selected == per_class:
                    break
            if selected != per_class:
                return None
        return out
    train = select(fit, 4)
    exam = select(held, 2) if train is not None else None
    if train is None or exam is None:
        print("HEREDITARY_CIVILIZATION HOLD_BALANCED_DISJOINT_ROWS", flush=True)
        return None
    need(len(train) == STEPS and len(exam) == 4
         and not {v["root"] for v in train}.intersection(v["root"] for v in exam),
         "SOURCE_PARTITION")
    # Alternate labels, same exact task order across all arms.
    train = [v for pair in zip(train[:4], train[4:]) for v in pair]
    return q["sha256"], train, exam


def run():
    if (os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
            or os.environ.get("GITHUB_RUN_ATTEMPT") != "1"):
        return
    if (ROOT / "result.json").is_file():
        result = lane.published(ROOT / "result.json")
        lane.verify(result)
        need(result["schema"] == "janus.hereditary.civilization.r1.result", "FROZEN_RESULT")
        print("HEREDITARY_CIVILIZATION EXISTING_FROZEN_COHORT", result["sha256"], flush=True)
        from tools.conductor_hereditary_successor_r1 import run as successor
        successor(result)
        return
    need(not ROOT.exists(), "PARTIAL_ARCHIVE_HOLD")
    recovery, feedback = published_recovery()
    if recovery is None:
        print("HEREDITARY_CIVILIZATION HOLD_PUBLISHED_RECOVERY_AND_G4", flush=True)
        return
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c
    from tools import conductor_live_experience_train_r1 as t
    from tools.demiurge_agent_r53 import tensors

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="janus-live-civilization-") as tmp:
        work = Path(tmp)
        models = historical_models(recovery, work, n)
        context = min(m.config.context_length for m in models.values())
        data = source_rows(context, t)
        if data is None:
            return
        queue, train, held = data
        own, docs = t.own_streams(work)
        anchor = n.tokens(n.DEFAULT_ANCHOR)
        parent_tensors = {a: tensors(m) for a, m in models.items()}
        need(len(set(parent_tensors.values())) == len(CANDIDATES), "DISTINCT_PARENT")
        champion_before = t.filehash(t.PARENT)

        def input_for(row):
            return (torch.tensor([row["feature"]], dtype=torch.long),
                    torch.tensor([int(row["target"] == "failure")], dtype=torch.long))
        def pair_logits(model, x):
            logits, _ = model(x)
            return logits[:, -1, [t.LABEL["success"], t.LABEL["failure"]]]

        @torch.no_grad()
        def observed_loss(model, rows):
            model.eval()
            values = {k: [] for k in LABELS}
            for row in rows:
                x, y = input_for(row)
                values[row["target"]].append(float(F.cross_entropy(pair_logits(model, x), y)))
            return {"mean": sum(sum(v) for v in values.values()) / len(rows),
                    "classes": {k: sum(v) / len(v) for k, v in values.items()}}
        def protection(model):
            return {"own": t.fixed_eval(model, own[1], min(128, context), SEED+1),
                    "anchor": t.fixed_eval(model, anchor, min(128, context), SEED+1)}

        # KENSHI/AKINATOR: all original candidates make directional bids
        # against the identical training cohort before any optimizer step.
        with torch.no_grad():
            fit_losses = {}
            for a,m in models.items():
                fit_losses[a] = []
                for row in train:
                    x,y = input_for(row)
                    fit_losses[a].append(float(F.cross_entropy(pair_logits(m,x),y)))
        formation = choose_pair(fit_losses, train, queue, recovery["sha256"], parent_tensors)
        if formation["selected"] is None:
            return
        pair = tuple(formation["selected"])
        before = {a: protection(models[a]) for a in pair}
        fit_scores = {a: observed_loss(models[a], train) for a in pair}
        plan = save_json(work / "plan.json", {
            "schema": "janus.hereditary.civilization.r1.plan",
            "run": os.environ["GITHUB_RUN_ID"], "source_queue": queue,
            "recovery": recovery["sha256"], "g4_feedback": feedback["sha256"],
            "agents": list(pair), "parent_tensors": {a:parent_tensors[a] for a in pair},
            "parent_checkpoints": {a: recovery["agents"][a]["checkpoint"] for a in pair},
            "formation": formation["sha256"], "formation_policy": FORMATION_POLICY,
            "candidate_pool":list(CANDIDATES),
            "fit_only_suitability": fit_scores, "train": train, "held": held,
            "documents": docs, "steps_per_arm": STEPS, "lr": LR,
            "optimizer_origin": "NEW_ADAMW_EPOCH_ON_EXACT_INHERITED_WEIGHTS",
            "peer_rule": "FROZEN_PEER_LOWER_TASK_NLL_THEN_KL_AT_0_1",
            "risk_veto": RISK, "authority": False, "production_promotion": False,
            "independent_exam": False})
        outcomes = {}
        for a in pair:
            donor = next(b for b in pair if b != a)
            teacher = models[donor].eval()
            rows = {}
            for arm in ARMS:
                n.seed_everything(SEED)
                child = copy.deepcopy(models[a]).train()
                opt = torch.optim.AdamW(child.parameters(), lr=LR, weight_decay=.01)
                g = torch.Generator().manual_seed(SEED)
                trace, transfers = [], []
                cpu = time.process_time_ns()
                ident = {"parent": recovery["agents"][a]["checkpoint"],
                         "agent": a, "arm": arm, "plan": plan["sha256"],
                         "steps": STEPS, "lr": LR, "optimizer_step_offset": 0,
                         "seed": SEED, "config": child.config.to_dict()}
                for i, row in enumerate(train, 1):
                    n.seed_everything(SEED+i)
                    x, y = input_for(row)
                    z = pair_logits(child, x)
                    loss = F.cross_entropy(z, y)
                    used = False
                    if arm == "SELECTIVE_PEER":
                        with torch.no_grad():
                            peer = pair_logits(teacher, x)
                            gain = float(loss.detach() - F.cross_entropy(peer, y))
                        need(math.isfinite(gain), "DONOR_FINITE")
                        if gain > 0:
                            loss = loss + .1 * F.kl_div(F.log_softmax(z, dim=-1),
                                                       F.softmax(peer, dim=-1), reduction="batchmean")
                            used = True
                        transfers.append({"task": row["task"], "donor": donor,
                                          "fit_gain": gain, "used": used})
                    value = n.maat_guarded_step(child, opt, z, loss, i,
                                                training_identity=lane.digest(ident))
                    trace.append({"step": i, "batch_sha256": lane.digest(row),
                                  "loss_hex": float(value).hex()})
                trained = tensors(child)
                need(trained != parent_tensors[a]
                     and all(int(v["step"].item()) == STEPS for v in opt.state.values()),
                     "ACTUAL_GRADIENT_UPDATE")
                protected = protection(child)
                observed = observed_loss(child, held)
                guard = all(protected[k] <= before[a][k]*(1+RISK) for k in protected)
                continuity = work / (a + "-" + arm)
                receipt = c.save(continuity, ident, child, opt, g, trace)
                # Actual optimizer and RNG restoration, not merely a file hash.
                restored = copy.deepcopy(models[a])
                restored_opt = torch.optim.AdamW(restored.parameters(), lr=LR, weight_decay=.01)
                c.restore(continuity, ident, receipt["manifest_sha256"], restored,
                          restored_opt, torch.Generator())
                need(tensors(restored) == trained
                     and all(int(v["step"].item()) == STEPS for v in restored_opt.state.values()),
                     "OPTIMIZER_RESTORE")
                raw = (continuity / "latest.json").read_bytes()
                archive = gzip.compress(raw, compresslevel=6, mtime=0)
                name = a + "-" + arm + ".continuity.json.gz"
                (work / name).write_bytes(archive)
                need(gzip.decompress((work / name).read_bytes()) == raw, "ARCHIVE_ROUNDTRIP")
                rows[arm] = {"tensor": trained, "archive": name,
                             "archive_sha256": hashlib.sha256(archive).hexdigest(),
                             "manifest_sha256": receipt["manifest_sha256"],
                             "optimizer_steps": STEPS, "optimizer_origin": "NEW_EPOCH",
                             "restore_verified": True, "protected": protected,
                             "protected_no_harm": guard, "held": observed,
                             "transfers": transfers, "gradient_updates": STEPS,
                             "cpu_seconds": (time.process_time_ns()-cpu)/1e9}
            o, p = rows["OWN"], rows["SELECTIVE_PEER"]
            gain = o["held"]["mean"] - p["held"]["mean"]
            # Negative evidence is retained, even when the cooperative arm fails.
            outcomes[a] = {"arms": rows, "gain_vs_own": gain,
                           "eligible_for_future_review": bool(gain > 0
                               and o["protected_no_harm"] and p["protected_no_harm"]
                               and any(v["used"] for v in p["transfers"])
                               and all(p["held"]["classes"][k] <=
                                       o["held"]["classes"][k]*(1+RISK) for k in LABELS))}
        need(all(tensors(models[a]) == parent_tensors[a] for a in CANDIDATES)
             and t.filehash(t.PARENT) == champion_before, "PARENT_MUTATION")
        archives = sorted(work.glob("*.continuity.json.gz"))
        need(len(archives) == 4 and sum(p.stat().st_size for p in archives) <= CAP,
             "CUSTODY_BUDGET")
        result = save_json(work / "result.json", {
            "schema": "janus.hereditary.civilization.r1.result", "plan": plan["sha256"],
            "run": os.environ["GITHUB_RUN_ID"], "agents": outcomes,
            "source_queue": queue, "gradient_updates_new": 2*len(pair)*STEPS,
            "formation":formation["sha256"],
            "relationship_feedback":[{"recipient":a,"donor":next(b for b in pair if b!=a),
                 "recipient_parent":parent_tensors[a],
                 "donor_parent":parent_tensors[next(b for b in pair if b!=a)],
                 "fit_bid":next(v for v in formation["candidate_pairs"] if v["pair"]==list(pair))["directed_bids"][a],
                 "observed_held_gain_vs_own":outcomes[a]["gain_vs_own"],
                 "eligible_for_future_review":outcomes[a]["eligible_for_future_review"]} for a in pair],
            "status": "ACTUAL_MATCHED_LIVE_OUTCOME_TRAINING__PROSPECTIVE_MAAT_HOLD",
            "scope": "REAL_WORKFLOW_OUTCOME_PREDICTION__NOT_ENGINEERING_SKILL_OR_LEARNED_TEAM_FORECAST",
            "authority": False, "production_promotion": False, "independent_exam": False,
            "gs_delta": 0})
        ROOT.mkdir(parents=True, exist_ok=False)
        for p in [work/"plan.json", work/"result.json", *archives]:
            target = ROOT/p.name
            target.write_bytes(p.read_bytes())
            need(target.read_bytes() == p.read_bytes(), "CUSTODY_READBACK")
        print("HEREDITARY_CIVILIZATION", result["sha256"],
              {a: v["gain_vs_own"] for a,v in outcomes.items()}, flush=True)
