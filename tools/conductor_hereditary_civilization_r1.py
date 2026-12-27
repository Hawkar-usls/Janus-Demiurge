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
VERBOSE_ENCODING = "WORKFLOW_JOB_STEP_VERBOSE_R1"
COMPACT_ENCODING = "WORKFLOW_JOB_STEP_LOSSLESS_COMPACT_R2"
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


def encode_feature(workflow, job, step, t, encoding):
    # Apply the existing leak and secret screening before any representation.
    original=t.feature(workflow,job,step,None)
    if original is None:
        return None,None
    if encoding==VERBOSE_ENCODING:
        return original,original
    need(encoding==COMPACT_ENCODING,"FEATURE_ENCODING")
    parts=[workflow.rsplit("/",1)[-1],job,step]
    need(all("\n" not in v and "\r" not in v for v in parts),"FEATURE_DELIMITER")
    from janus_model import train_registry as n
    text="\n".join(parts)+"\nS/F:"
    encoded=n.ByteTokenizer.encode(text,bos=True)
    # All three original input fields remain present verbatim; no truncation,
    # target leakage, model-context expansion or synthetic task generation.
    need(bytes(encoded[1:]).decode("utf-8")==text,"FEATURE_ROUNDTRIP")
    return encoded,original


def canonical_feature_inventory(objects, context, t, encoding):
    """Re-use canonical first-attempt scope, audit both labels of every encoded input."""
    selected=t.scoped_live_objects(objects)
    by_label=defaultdict(set)
    for obj in selected:
        ident=obj["identity"]
        for task in obj["tasks"]:
            label=task["observed_target"]
            need(label in LABELS,"CANONICAL_COHORT_LABEL")
            raw=task["input"]
            ids,_=encode_feature(ident["workflow"],raw["job"],raw["step"],t,encoding)
            if ids is not None and len(ids)<=context:
                by_label[lane.digest(ids)].add(label)
    return {obj["root"]:obj for obj in selected}, {k for k,v in by_label.items() if len(v)>1}


def context_representation_shadow(objects, context, t, cutoff, excluded_roots):
    """Measure a lossless compact contextual encoding without admitting it.

    Only fixed, creation-time categories from validated receipts, no outcome,
    run ID, head hash, duration or retrospective log text in the input.
    This representation is NOT the frozen model/MAAT encoder.
    """
    from janus_model import train_registry as n
    by_feature=defaultdict(set)
    fresh=defaultdict(lambda:defaultdict(set))
    stats={label:{"rows":0,"context_missing":0,"encoder_rejected":0,"over_context":0}
           for label in LABELS}
    for obj in t.scoped_live_objects(objects):
        ident=obj["identity"]
        ctx=obj.get("preexecution_context")
        recent=(cutoff is not None and t.utc(obj["run_metadata"]["created_at"])>cutoff
                and obj["root"] not in excluded_roots)
        for task in obj["tasks"]:
            label=task["observed_target"]
            need(label in LABELS,"CONTEXT_SHADOW_LABEL")
            stats[label]["rows"]+=int(recent)
            if ctx is None:
                stats[label]["context_missing"]+=int(recent)
                continue
            raw=task["input"]
            compact,_=encode_feature(ident["workflow"],raw["job"],raw["step"],t,COMPACT_ENCODING)
            if compact is None:
                stats[label]["encoder_rejected"]+=int(recent)
                continue
            # Fixed short reversible category codes; no free text is added.
            events=("push","schedule","workflow_dispatch","workflow_run",
                    "repository_dispatch","pull_request","pull_request_target")
            prefix=f'C{events.index(ctx["trigger"])}{ctx["utc_weekday"]}{ctx["utc_six_hour_bucket"]}\n'
            text=prefix+bytes(compact[1:]).decode("utf-8")
            ids=n.ByteTokenizer.encode(text,bos=True)
            need(bytes(ids[1:]).decode("utf-8")==text,"CONTEXT_SHADOW_ROUNDTRIP")
            if len(ids)>context:
                stats[label]["over_context"]+=int(recent)
                continue
            key=lane.digest(ids)
            by_feature[key].add(label)
            if recent and label==obj["run_metadata"]["conclusion"]:
                fresh[label][key].add((ident["repository"],ident["workflow"],ident["head"]))
    conflicts={key for key,labels in by_feature.items() if len(labels)>1}
    for label in LABELS:
        good={k:v for k,v in fresh[label].items() if k not in conflicts}
        stats[label].update(clean_features=len(good),
                            distinct_heads=len({(r,h) for group in good.values() for r,_,h in group}),
                            workflow_families=len({(r,w) for group in good.values() for r,w,_ in group}))
    return {"schema":"janus.live.context_representation.shadow.r1",
            "encoding":"LOSSLESS_COMPACT_PLUS_CREATION_CATEGORIES_R1",
            "context":context,"conflicting_features":len(conflicts),"fresh":stats,
            "model_encoder_changed":False,"training_admitted":False,
            "independent_exam":False,"authority":False}


def source_rows(context, t, *, excluded=(), excluded_features=(), after=None,
                encoding=COMPACT_ENCODING, excluded_heads=(), canonical_only=False):
    need(encoding in (VERBOSE_ENCODING,COMPACT_ENCODING),"FEATURE_ENCODING")
    need(type(canonical_only) is bool,"CANONICAL_SCOPE_TYPE")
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
    excluded_heads=set(excluded_heads)
    def head_identity(group):
        return (group["key"][0],group["head"]) if canonical_only or excluded_heads else (*group["key"],group["head"])
    groups = []
    source_exclusions={"queue_roots":len(q["roots"]),"historical_or_previous_root":0,
                       "historical_head":0,"before_or_at_cutoff":0,
                       "unsupported_outcome":0,"candidate_groups_after_source_gates":0,
                       "candidate_groups_with_eligible_features":0}
    filtering={k:{"source_rows":0,"leak_or_scrub_rejected":0,"verbose_over_context":0,
                  "selected_over_context":0,"lossless_rescued":0,
                  "previous_feature":0,"eligible":0} for k in LABELS}
    canonical={};conflicts=set()
    if canonical_only:
        # Conflict quarantine includes all verified published canonical receipts,
        # even historical/nonselected groups or tasks with opposite run outcome.
        objects=[]
        # Enumerate committed archive entries, not just today's bounded queue.
        # Keep the active window as the cohort reservoir; archived rows only
        # contribute to conflict quarantine, never to fresh admission.
        files=t.git("ls-tree","-r","--name-only","-z","HEAD","--",str(base/"candidates"))
        archived=set()
        active={ref["root"]:ref["receipt_sha256"] for ref in q["roots"]}
        for raw in files.split(b"\x00"):
            if not raw:
                continue
            path=Path(raw.decode("utf-8"))
            if path.parent!=base/"candidates" or path.suffix!=".json":
                continue
            root=path.stem
            obj=lane.published(path)
            validate_candidate(obj,root)
            need(obj["root"]==root and (root not in active or obj["sha256"]==active[root]),"SOURCE_RECEIPT")
            archived.add(root)
            objects.append(obj)
        need(set(active)<=archived,"SOURCE_ARCHIVE_MISSING_ACTIVE")
        source_exclusions["archived_roots_verified"]=len(archived)
        canonical,conflicts=canonical_feature_inventory(objects,context,t,encoding)
        print("LIVE_CONTEXT_REPRESENTATION_SHADOW",json.dumps(
            context_representation_shadow(objects,context,t,after,old_roots),sort_keys=True),flush=True)
        source_exclusions["noncanonical_or_retry"]=len(objects)-len(canonical)
        source_exclusions["conflicting_feature_count"]=len(conflicts)
        for stats in filtering.values():stats["conflicting_feature"]=0
    for ref in q["roots"]:
        if canonical_only and ref["root"] not in canonical:
            continue
        if ref["root"] in old_roots:
            source_exclusions["historical_or_previous_root"]+=1
            continue
        if canonical_only:
            obj=canonical[ref["root"]]
        else:
            obj = lane.published(base / "candidates" / (ref["root"] + ".json"))
            validate_candidate(obj, ref["root"])
            need(obj["sha256"] == ref["receipt_sha256"], "SOURCE_RECEIPT")
        ident = obj["identity"]
        if (ident["repository"],ident["head"]) in excluded_heads:
            source_exclusions["historical_head"]+=1
            continue
        if after is not None and t.utc(obj["run_metadata"]["created_at"]) <= after:
            source_exclusions["before_or_at_cutoff"]+=1
            continue
        label = obj["run_metadata"]["conclusion"]
        if label not in LABELS:
            source_exclusions["unsupported_outcome"]+=1
            continue
        source_exclusions["candidate_groups_after_source_gates"]+=1
        rows = []
        for task in obj["tasks"]:
            if task["observed_target"] != label:
                continue
            i = task["input"]
            stats=filtering[label]
            stats["source_rows"]+=1
            ids,original=encode_feature(ident["workflow"],i["job"],i["step"],t,encoding)
            if ids is None:
                stats["leak_or_scrub_rejected"]+=1
                continue
            stats["verbose_over_context"]+=int(len(original)>context)
            if len(ids)>context:
                stats["selected_over_context"]+=1
                continue
            stats["lossless_rescued"]+=int(len(original)>context)
            if lane.digest(ids) in excluded_features:
                stats["previous_feature"]+=1
                continue
            if lane.digest(ids) in conflicts:
                stats["conflicting_feature"]+=1
                continue
            stats["eligible"]+=1
            if ids is not None:
                rows.append({"root": obj["root"], "receipt": obj["sha256"],
                             "task": task["task_id"], "feature": ids, "target": label,
                             "identity": ident, "feature_sha256": lane.digest(ids)})
        if rows:
            source_exclusions["candidate_groups_with_eligible_features"]+=1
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
    # Source-only audit: show what prevents a family from contributing.
    # No labels beyond the real observed result and no model evaluation here.
    family_coverage=[]
    for key in sorted(matches):
        rows=[z for z in groups if z["key"]==key]
        labels={}
        for label in LABELS:
            same=[z for z in rows if z["label"]==label]
            labels[label]={"groups":len(same),"heads":len({head_identity(z) for z in same}),
                           "features":len({r["feature_sha256"] for z in same for r in z["rows"]})}
        family_coverage.append({"repository":key[0],"workflow":key[1],
                                "matched":key in matched,"labels":labels})
    groups = sorted((g for g in groups if g["key"] in matched),
                    key=lambda g: (g["created"], g["root"]))
    matched_ready=len(matched)>=2 and len(groups)>=12
    # The previous single 2/3 cut plus greedy task choice can reject an
    # otherwise feasible cohort. Search only source metadata and feature
    # identities, NEVER model losses or measured held performance.
    # Preserve 4+4 fit, 2+2 held, strict time order, unique roots/heads/features.
    target = len(groups)*2//3
    cuts = sorted((i for i in range(8,len(groups)-3)
                   if groups[i-1]["created"] < groups[i]["created"]),
                  key=lambda i:(abs(i-target),i)) if matched_ready else []
    diagnostics=[]
    nodes=0
    limit=50000
    chosen=None
    for cut in cuts:
        pools={}
        for part, cohort, quota in (("fit",groups[:cut],4),("held",groups[cut:],2)):
            for label in LABELS:
                rows=[]
                for group in cohort:
                    if group["label"]!=label:
                        continue
                    dedup={}
                    for row in sorted(group["rows"],key=lambda v:v["task"]):
                        dedup.setdefault(row["feature_sha256"],row)
                    if dedup:
                        rows.append((group,list(dedup.values())))
                pools[(part,label)]=(quota,rows)
        coverage={part+"_"+label:{"groups":len(rows),
                     "features":len({r["feature_sha256"] for _,rs in rows for r in rs}),
                     "heads":len({head_identity(g) for g,_ in rows})}
                  for (part,label),(quota,rows) in pools.items()}
        feasible=all(min(coverage[p+"_"+l].values())>=quota
                     for (p,l),(quota,_) in pools.items())
        diagnostics.append({"cut":cut,"coverage":coverage,"coverage_feasible":feasible})
        if not feasible:
            continue
        order=sorted(pools,key=lambda k:(len(pools[k][1])/pools[k][0],k))
        used_heads=set()
        used_features=set()
        picked=defaultdict(list)
        def search(slot, offset):
            nonlocal nodes
            nodes+=1
            if nodes>limit:
                return False
            if slot==len(order):
                return len({(r["identity"]["repository"],r["identity"]["workflow"])
                            for rs in picked.values() for r in rs})>=2
            key=order[slot]
            quota, pool=pools[key]
            if len(picked[key])==quota:
                return search(slot+1,0)
            remaining=quota-len(picked[key])
            for i in range(offset,len(pool)-remaining+1):
                group,rows=pool[i]
                head=head_identity(group)
                if head in used_heads:
                    continue
                for row in rows:
                    feature=row["feature_sha256"]
                    if feature in used_features:
                        continue
                    used_heads.add(head);used_features.add(feature);picked[key].append(row)
                    if search(slot,i+1):
                        return True
                    picked[key].pop();used_features.remove(feature);used_heads.remove(head)
                    if nodes>limit:
                        return False
            return False
        if search(0,0):
            chosen=(cut,[r for label in LABELS for r in picked[("fit",label)]],
                        [r for label in LABELS for r in picked[("held",label)]])
            break
        if nodes>limit:
            break
    # Persist a bounded source-coverage witness, including failed searches.
    # The receipt is not an admission decision or neural activity.
    audit_root=lane.STATE/"HEREDITARY_CIVILIZATION_COHORT_COVERAGE_R1"
    audit_root.mkdir(parents=True,exist_ok=True)
    audit={"schema":"janus.hereditary.civilization.cohort.coverage.r1",
           "policy":"BALANCED_DISJOINT_TEMPORAL_FEASIBILITY_R2",
           "queue":q["sha256"],"context":context,"feature_encoding":encoding,"filtering":filtering,
           "source_exclusions":source_exclusions,
           "excluded":sorted(old_roots),
           "excluded_features":sorted(excluded_features),
           "excluded_heads":[list(x) for x in sorted(excluded_heads)],
           "after":after.isoformat() if after is not None else None,
           "eligible_groups":len(groups),"matched_workflows":len(matched),"family_coverage":family_coverage,
           "cuts":diagnostics,"nodes":nodes,"node_limit":limit,
           "selected_cut":chosen[0] if chosen else None,
           "status":"COHORT_FOUND" if chosen else
                    "HOLD_MATCHED_GROUPS" if not matched_ready else
                    "HOLD_SEARCH_BUDGET" if nodes>limit else "HOLD_NO_BALANCED_DISJOINT_COHORT",
           "authority":False,"production_promotion":False,"independent_exam":False}
    if canonical_only:
        audit["source_scope"]="CANONICAL_FIRST_ATTEMPT__ALL_PUBLISHED_CONFLICT_QUARANTINE"
    audit_key=lane.digest(audit)
    audit_path=audit_root/(audit_key+".json")
    if not audit_path.exists():
        save_json(audit_path,audit)
    else:
        need(json.loads(audit_path.read_bytes())==lane.sealed(audit),"COHORT_AUDIT_REPLAY")
    print("HEREDITARY_SOURCE_EXCLUSIONS",json.dumps(source_exclusions,sort_keys=True),flush=True)
    print("HEREDITARY_COHORT_COVERAGE",audit["status"],len(groups),len(matched),
          len(diagnostics),nodes,audit_key,flush=True)
    if chosen is None:
        return None
    _,train,exam=chosen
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
        inherited = min(m.config.context_length for m in models.values())
        need(all(m.config.context_length==inherited for m in models.values()),
             "ARCUS_COHORT_CONTEXT")
        # Existing ARCUS execution envelope. Try the smallest feasible tier
        # using source metadata only, before reading model losses.
        from tools.arcus_elastic_context import plan_context
        cap=t.BOOTSTRAP_CAP
        need(inherited<=cap and cap**2<=t.ELASTIC_ATTENTION_PAIRS,
             "ARCUS_COHORT_BUDGET")
        context=inherited
        tried=[]
        while True:
            data=source_rows(context,t)
            tried.append({"context":context,"cohort_found":data is not None})
            if data is not None or context==cap:
                break
            context=min(context*2,cap)
        if data is None:
            print("HEREDITARY_ARCUS HOLD_NO_FEASIBLE_COHORT",tried,flush=True)
            return
        queue, train, held = data
        own, docs = t.own_streams(work)
        anchor = n.tokens(n.DEFAULT_ANCHOR)
        demand=plan_context(inherited,[len(r["feature"]) for r in train+held],
                            attention_pairs=t.ELASTIC_ATTENTION_PAIRS,
                            checkpoint_limit=cap)
        need(demand["chosen"]<=context and all(len(r["feature"])<=context for r in train+held),
             "ARCUS_DEMAND_BIND")
        probe=torch.tensor([train[0]["feature"][:inherited]],dtype=torch.long)
        migrations={}
        for a,m in models.items():
            historical=tensors(m)
            with torch.no_grad():
                original={k:t.fixed_eval(m,stream,min(128,inherited),SEED+1)
                          for k,stream in (("own",own[1]),("anchor",anchor))}
                expanded,record=t.elastic_parent(m,probe,context)
                protected={k:t.fixed_eval(expanded,stream,min(128,inherited),SEED+1)
                           for k,stream in (("own",own[1]),("anchor",anchor))}
            need(tensors(m)==historical,"ARCUS_HISTORICAL_MUTATION")
            good=all(math.isfinite(original[k]) and math.isfinite(protected[k])
                     and protected[k]<=original[k]*(1+RISK) for k in original)
            migrations[a]={**record,"historical_tensor":historical,
                           "candidate_tensor":tensors(expanded),
                           "original_protected":original,"expanded_protected":protected,
                           "protected_no_harm":good}
            models[a]=expanded
        elastic={"schema":"janus.hereditary.arcus.context.r1","inherited":inherited,
                 "chosen":context,"cap":cap,"tried":tried,"demand":demand,
                 "agents":migrations,"source_queue":queue,
                 "status":"LOCAL_MIGRATION_SCREEN_PASS" if all(v["protected_no_harm"] for v in migrations.values())
                           else "HOLD_MIGRATION_RETENTION",
                 "authority":False,"production_promotion":False,"independent_exam":False}
        arcus_root=lane.STATE/"HEREDITARY_CIVILIZATION_ARCUS_R1"
        arcus_root.mkdir(parents=True,exist_ok=True)
        arcus_path=arcus_root/(lane.digest(elastic)+".json")
        if not arcus_path.exists():
            save_json(arcus_path,elastic)
        else:
            need(json.loads(arcus_path.read_bytes())==lane.sealed(elastic),"ARCUS_AUDIT_REPLAY")
        print("HEREDITARY_ARCUS",elastic["status"],inherited,context,flush=True)
        if elastic["status"]!="LOCAL_MIGRATION_SCREEN_PASS":
            return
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
        before = {a: migrations[a]["original_protected"] for a in pair}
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
            "feature_encoding": COMPACT_ENCODING,
            "elastic_context":elastic,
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
                peer_meter={"queries":0,"cpu_ns":0,"attention_pairs":0,"tasks":[]}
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
                            started=time.process_time_ns()
                            peer = pair_logits(teacher, x)
                            peer_meter["cpu_ns"]+=max(1,time.process_time_ns()-started)
                            peer_meter["queries"]+=1
                            peer_meter["attention_pairs"]+=int(x.shape[1])**2
                            peer_meter["tasks"].append(row["task"])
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
                             "peer_meter":peer_meter,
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
