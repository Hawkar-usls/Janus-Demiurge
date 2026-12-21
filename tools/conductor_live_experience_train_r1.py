"""Bounded native champion research training on published live experience.

No production promotion, no new scheduler. The prospective evaluator is a
separate invocation on a subsequent checkout; its result requires MAAT review.
"""
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import resource
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
import torch
from janus_model import train_registry as n, corpus
from janus_model.extensions.native_continuity import batch_digest
from tools import conductor_closed_learning as lane
from tools.arcus_elastic_context import plan_context, BOOTSTRAP_CAP
from tools import conductor_live_experience_intake_r1 as intake
from tools.conductor_success_attractor_r1 import (POLICY as SUCCESS_ATTRACTOR_POLICY,
    build_schedule as success_attractor_schedule, summarize_centres as summarize_success_centres,
    scope_source_objects)
from tools.beacon_external_receiver import seal, check, sha
from tools.conductor_organism_observation import gh_read
from tools.demiurge_agent_r53 import tensors

ROOT=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
PARENT=Path("janus_model/checkpoints/promoted.pt")
STEPS=24
LR=7.5e-6
SEED=651401
MIN_GROUPS=8
MIN_FAILURE_FEATURES=6
MIN_MATCHED_WORKFLOWS=2
MAX_GROUPS=12
ELASTIC_ATTENTION_PAIRS=BOOTSTRAP_CAP**2  # first experiment; no unreviewed budget increase
ELASTIC_CHECKPOINT_LIMIT=8192  # existing checked_config bound; changes require separate review
ELASTIC_SEED=651402
LABEL={"success":ord("S"),"failure":ord("F")}
HEX=re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
LEAK=re.compile(r"\b(?:success|failure|failed|passed|cancelled|canceled)\b|[0-9]{5,}|[a-f0-9]{16,}",re.I)
def need(v,msg):
    if not v:raise ValueError(msg)
def git(*args):
    return subprocess.check_output(["git",*map(str,args)],timeout=30)
def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def utc(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))
def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(seal(value),f,sort_keys=True,allow_nan=False);f.write("\n")
def read(path):
    x=json.loads(path.read_bytes());check(x);return x
def feature(workflow,job,step,context=None):
    parts=[workflow.rsplit("/",1)[-1],job,step]
    if any(not isinstance(x,str) or not x or LEAK.search(x) or corpus.scrub(x)!=x for x in parts):
        return None
    prompt="Workflow: "+parts[0]+"\nJob: "+parts[1]+"\nStep: "+parts[2]+"\nOutcome S/F:"
    ids=n.ByteTokenizer.encode(prompt,bos=True)
    if context is not None and len(ids)>context:return None
    return ids
@torch.no_grad()
def elastic_parent(parent, probe, target):
    """Research-only positional extension; no canonical checkpoint write."""
    old=parent.config.context_length
    need(old<=target<=ELASTIC_CHECKPOINT_LIMIT and target**2<=ELASTIC_ATTENTION_PAIRS,"ELASTIC_PARENT_CONTEXT")
    need(probe.ndim==2 and 0<probe.shape[1]<=old,"ELASTIC_REAL_PROBE_BOUND")
    parent.eval()
    if old==target:
        return parent,{"parent_context":old,"candidate_context":old,"migration":False,
                       "prefix_max_abs_delta":0.0,"inherited_positions":old}
    original=parent.pos.weight.detach()
    g=torch.Generator(device="cpu").manual_seed(ELASTIC_SEED)
    new=torch.randn((target-old,original.shape[1]),generator=g,dtype=original.dtype)
    new=(new*original.std().clamp_min(1e-6)+original.mean()).to(original.device)
    child=copy.deepcopy(parent)
    child.pos=torch.nn.Embedding.from_pretrained(torch.cat((original,new),dim=0),freeze=False)
    child.config=replace(parent.config,context_length=target)
    before=parent.state_dict();after=child.state_dict()
    need(set(before)==set(after),"ELASTIC_STATE_KEYS")
    for name,value in before.items():
        inherited=after[name][:old] if name=="pos.weight" else after[name]
        need(torch.equal(value,inherited),"ELASTIC_INHERITANCE:"+name)
    need(child.lm_head.weight is child.token.weight,"ELASTIC_TIED_WEIGHTS")
    child.eval()
    a,_=parent(probe);b,_=child(probe)
    need(bool(torch.isfinite(a).all() and torch.isfinite(b).all()),"ELASTIC_FINITE")
    delta=float((a-b).abs().max().item())
    need(torch.allclose(a,b,rtol=1e-6,atol=1e-6),"ELASTIC_PREFIX_REGRESSION")
    return child,{"parent_context":old,"candidate_context":target,"migration":True,
                  "prefix_max_abs_delta":delta,"inherited_positions":old,
                  "new_positions":target-old,"initialization":"DETERMINISTIC_UNTRAINED_ROWS",
                  "probe_tokens":int(probe.numel()),"probe_sha256":sha(probe.tolist())}

@torch.no_grad()
def fixed_eval(model,stream,context,seed):
    """Same 128-token protected inputs across expanded and original models."""
    model.eval()
    g=torch.Generator().manual_seed(seed)
    values=[]
    for _ in range(8):
        x,y=n.batch_from(stream,4,context,g)
        _,loss=model(x,y)
        need(bool(torch.isfinite(loss)),"ELASTIC_PROTECTED_NONFINITE")
        values.append(float(loss.item()))
    return sum(values)/len(values)

def version(ident):
    response=gh_read(f"repos/{ident['repository']}/contents/{ident['workflow']}?ref={ident['head']}")
    need(isinstance(response,dict) and response.get("type")=="file"
         and response.get("path")==ident["workflow"] and isinstance(response.get("sha"),str)
         and HEX.fullmatch(response["sha"]),"WORKFLOW_VERSION_UNVERIFIED")
    return response["sha"]
def own_streams(work,*,ref="HEAD"):
    paths=git("ls-tree","-r","--name-only",ref,"--","docs","README.md").decode().splitlines()
    data=[bytearray(),bytearray()];records=[];seen=set()
    for path in sorted(paths):
        if not path.endswith(".md") or corpus.SECRETISH.search(Path(path).name):continue
        raw=git("show",ref+":"+path)
        if not 1024<=len(raw)<=150000:continue
        clean=corpus.scrub(raw.decode("utf-8",errors="replace")).encode()
        h=hashlib.sha256(clean).hexdigest()
        if h in seen:continue
        seen.add(h);split=int(int(h[:8],16)%5==0)
        if len(data[split])>=100000:continue
        clean=clean[:100000-len(data[split])]
        data[split].extend(clean+b"\n")
        records.append({"path":path,"sha256":h,"split":split,"bytes":len(clean)})
    need(min(map(len,data))>=4096,"OWN_CORPUS_BOUND")
    streams=[]
    for i,raw in enumerate(data):
        p=work/f"own-{i}.txt";p.write_bytes(raw);streams.append(n.tokens(p));p.unlink()
    return streams,records
def cohort(parent_context):
    # Reuse existing full source/task validation. Read only published roots.
    feedback=lane.live_training_feedback()
    if feedback is None or feedback["candidate_groups"]<MIN_GROUPS:return None
    queue=lane.published(intake.ROOT/"latest.json");check(queue)
    objects=[]
    for ref in queue["roots"]:
        obj=lane.published(intake.ROOT/"candidates"/(ref["root"]+".json"))
        intake.validate_candidate(obj,ref["root"])
        need(obj["sha256"]==ref["receipt_sha256"],"ROOT_RECEIPT")
        objects.append(obj)
    # Training evidence must originate in this canonical repository only.
    # Other repositories may remain in the global intake queue, but cannot
    # contribute rows, labels, or group counts to this native JANUS learner.
    published_objects = len(objects)
    objects = scope_source_objects(objects)
    print("LIVE_SOURCE_REPOSITORY_SCOPE", json.dumps({
        "required_repository": SUCCESS_ATTRACTOR_POLICY["repository_scope"],
        "published_objects": published_objects,
        "eligible_janus_objects": len(objects),
        "excluded_other_repositories": published_objects - len(objects),
    }, sort_keys=True), flush=True)
    # Keep whole run groups; one source version/run head per group, balanced
    # selection across run outcomes and comparable workflows.
    by=defaultdict(lambda:defaultdict(list))
    for obj in objects:
        i=obj["identity"];c=obj["run_metadata"]["conclusion"]
        if c in LABEL:by[(i["repository"],i["workflow"])][c].append(obj)
    matched=[k for k,v in sorted(by.items()) if all(v[c] for c in LABEL)]
    if len(matched)<MIN_MATCHED_WORKFLOWS:return None
    # Preserve matched workflow controls, but spend remaining group slots on
    # distinct negative features instead of repeated instances of one failure.
    candidates=[];used=set();covered=set()
    from math import isqrt
    planning_cap=min(isqrt(ELASTIC_ATTENTION_PAIRS),ELASTIC_CHECKPOINT_LIMIT)
    def features(obj):
        out=set()
        for task in obj["tasks"]:
            q=task["input"]
            ids=feature(obj["identity"]["workflow"],q["job"],q["step"],planning_cap)
            if ids is not None:out.add((sha(ids),task["observed_target"]))
        return out
    cached={obj["root"]:features(obj) for obj in objects}
    def head_key(obj):
        i=obj["identity"];return i["repository"],i["workflow"],i["head"]
    def rank(obj):
        novel=cached[obj["root"]]-covered
        return (sum(c=="failure" for _,c in novel),len(novel),obj["run_metadata"]["created_at"],obj["root"])
    def add(obj):
        used.add(head_key(obj));candidates.append(obj);covered.update(cached[obj["root"]])
    # Only workflows with distinct-head success/failure pairs are eligible.
    eligible=[]
    for k in matched:
        pairs=[(a,b) for a in by[k]["success"] for b in by[k]["failure"]
               if head_key(a)!=head_key(b) and cached[a["root"]]
               and any(c=="failure" for _,c in cached[b["root"]])]
        if pairs:eligible.append((k,pairs))
    eligible.sort(key=lambda entry:max(rank(b) for a,b in entry[1]),reverse=True)
    eligible=eligible[:min(6,MAX_GROUPS//2)]
    for k,pairs in eligible:
        a,b=max(pairs,key=lambda pair:(rank(pair[1]),rank(pair[0])))
        add(a);add(b)
    pool=[obj for k,_ in eligible for c in LABEL for obj in by[k][c]]
    while len(candidates)<MAX_GROUPS:
        remaining=[obj for obj in pool if head_key(obj) not in used and cached[obj["root"]]-covered]
        if not remaining:break
        add(max(remaining,key=rank))
    if len(candidates)<MIN_GROUPS:return None
    # Decide capacity from the source-bound selected cohort, not future exam labels.
    lengths=[]
    for obj in candidates:
        for task in obj["tasks"]:
            q=task["input"]
            ids=feature(obj["identity"]["workflow"],q["job"],q["step"])
            if ids is not None:lengths.append(len(ids))
    decision=plan_context(parent_context,lengths,attention_pairs=ELASTIC_ATTENTION_PAIRS,
                          checkpoint_limit=ELASTIC_CHECKPOINT_LIMIT)
    context=decision["chosen"]
    print("LIVE_ELASTIC_DEMAND",json.dumps(decision,sort_keys=True),flush=True)
    rows=[];groups=[];seen=set()
    for obj in candidates:
        i=obj["identity"];v=version(i);before=len(rows)
        for task in obj["tasks"]:
            q=task["input"];ids=feature(i["workflow"],q["job"],q["step"],context)
            target=task["observed_target"]
            if ids is None:continue
            key=sha([ids,target])
            if key in seen:continue
            seen.add(key)
            rows.append({"root":obj["root"],"feature":ids,"target":target,
                         "workflow":i["workflow"],"job":q["job"],"step":q["step"]})
        if len(rows)>before:
            groups.append({"root":obj["root"],"receipt":obj["sha256"],"identity":i,
                           "workflow_blob":v,"conclusion":obj["run_metadata"]["conclusion"]})
    counts=Counter(x["target"] for x in rows)
    pairs=defaultdict(set)
    for g in groups:pairs[(g["identity"]["repository"],g["identity"]["workflow"])].add(g["conclusion"])
    print("LIVE_CONTEXT_COHORT",json.dumps({"limit":context,"groups":len(groups),
          "labels":dict(counts),"fixed_128_rows":sum(len(r["feature"])<=128 for r in rows),
          "extended_rows":sum(len(r["feature"])>128 for r in rows),
          "extended_failure_rows":sum(len(r["feature"])>128 and r["target"]=="failure" for r in rows)},sort_keys=True),flush=True)
    if (len(groups)<MIN_GROUPS or counts["failure"]<MIN_FAILURE_FEATURES or counts["success"]<MIN_FAILURE_FEATURES
        or sum(len(v)==2 for v in pairs.values())<MIN_MATCHED_WORKFLOWS):return None
    return queue["sha256"],groups,rows,decision
def retrospective_causal_context(queue, groups, rows):
    """ARCUS RETROCAUSALIS R1: immutable evidence, not future labels."""
    roots={g["root"]:g for g in groups}
    need(len(roots)==len(groups),"RETRO_DUPLICATE_ROOT")
    evidence=[]
    for root,g in sorted(roots.items()):
        obj=lane.published(intake.ROOT/"candidates"/(root+".json"))
        intake.validate_candidate(obj,root)
        need(obj["sha256"]==g["receipt"],"RETRO_RECEIPT_BIND")
        evidence.append({"root":root,"receipt":g["receipt"],
                         "identity":g["identity"],
                         "event_created_at":obj["run_metadata"]["created_at"],
                         "workflow_blob":g["workflow_blob"]})
    by_feature=defaultdict(set)
    for row in rows:
        need(row["root"] in roots,"RETRO_ROW_SOURCE_BIND")
        by_feature[sha(row["feature"])].add(row["target"])
    return {"schema":"janus.arcus.retrocausalis.context.r1",
            "source":queue,"evidence":evidence,
            "ambiguous_feature_count":sum(len(v)>1 for v in by_feature.values()),
            "policy":"RETROSPECTIVE_PROVENANCE_ONLY__NO_FUTURE_LABELS",
            "physical_retrocausality_proven":False,
            "training_policy_changed":False,"authority":False}

def historical_method_context():
    """Bind verified registry audit as method provenance, never training labels."""
    path=Path("runtime/meta-registry-experience-audit.json")
    if not path.is_file():
        return {"status":"REGISTRY_AUDIT_NOT_PRESENT","training_rows":0}
    need(not path.is_symlink() and path.stat().st_size<=2_000_000,"REGISTRY_AUDIT_FILE_BOUND")
    audit=json.loads(path.read_bytes())
    need(audit.get("schema")=="janus.meta_registry.experience_intake.audit.r1"
         and audit.get("registry_repository")=="Hawkar-usls/janus-meta-registry"
         and audit.get("native_trainer_admitted_rows")==0
         and audit.get("gradient_updates")==0
         and audit.get("production_promotion") is False
         and audit.get("authority") is False,"REGISTRY_AUDIT_POLICY")
    return {"status":"HISTORICAL_METHOD_PROVENANCE_ONLY",
            "audit_sha256":filehash(path),
            "registry_commit":audit["registry_commit"],
            "verified_primary_runs":audit["primary_runs_verified"],
            "source_identities_reconstructed":audit["source_identities_reconstructed"],
            "training_rows":0,
            "policy":"METHOD_SELECTION_EVIDENCE_ONLY__NO_ARCHIVE_LABELS_OR_EXAM_LEAKAGE"}

# Inherit the append-only method-memory and cost discipline from META REGISTRY.
ECONOMY_HERITAGE={
    "AUTODIDACT_R43":"78b97cdc071fbf74c2bfe408497fdd0a6d87c457",
    "EPISTEMIC_ECONOMY_R38":"1afa1ff235fae74ca0a200795848e47c900170ba",
    "LIVE_PROSPECTIVE_ADMISSION":"15bf4c37d3e570dab5601ca9b3d31472dd7f72be",
}
ARMS=("OWN","EXPERIENCE","REPLAY_BALANCED")
METHOD_COMPARISON={"OWN":"protected own-corpus control",
    "EXPERIENCE":"alternating own/live updates",
    "REPLAY_BALANCED":"two own updates per live update; balanced outcome replay",
    "same_parent":True,"same_cohort":True,"same_optimizer":True,
    "same_total_steps":STEPS,"method_claim":"PROSPECTIVE_EXAM_REQUIRED"}

def training_recipe(ref):
    """Compare actual optimizer implementation, not queue, source head or method name."""
    source=git("show",ref+":tools/conductor_live_experience_train_r1.py").decode()
    nodes=ast.parse(source).body
    functions={node.name:ast.dump(node,include_attributes=False)
               for node in nodes if isinstance(node,ast.FunctionDef)}
    constants={target.id:ast.dump(node,include_attributes=False) for node in nodes
               if isinstance(node,ast.Assign) for target in node.targets
               if isinstance(target,ast.Name) and target.id in ("LABEL","ELASTIC_SEED","LEAK","HEX")}
    # The original training/evaluation loop remains unchanged by this admission guard.
    loop=source.split("\n    # Same inherited tensors",1)[1].split("\n    need(filehash(PARENT)==parent",1)[0]
    dependencies=("janus_model/train_registry.py","janus_model/model.py",
                  "janus_model/eval_contract.py","janus_model/checkpoint_admission.py",
                  "janus_model/corpus.py","janus_model/extensions/native_continuity.py",
                  "janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt",
                  "tools/conductor_success_attractor_r1.py")
    return sha({"scope":"MATCHED_NATIVE_TRAINING_RECIPE_R1","loop":loop,
                "functions":{name:functions[name] for name in ("feature","elastic_parent","fixed_eval","own_streams")},
                "constants":constants,
                "dependencies":{path:git("rev-parse",ref+":"+path).decode().strip() for path in dependencies}})

def legacy_live_schedule(rows,steps=STEPS):
    """Reconstruct the exact pre-R1 schedule for immutable historical receipts."""
    pools={c:sorted((r for r in rows if r["target"]==c),
                    key=lambda r:(-len(r["feature"]),sha(r["feature"]))) for c in LABEL}
    need(all(pools.values()),"ECONOMY_EMPTY_CLASS")
    schedule={}
    for arm in ARMS:
        used=[]
        for j in range(steps):
            if ((arm=="EXPERIENCE" and j%2) or (arm=="REPLAY_BALANCED" and j%3==2)):
                c=("failure","success")[(j//2)%2];item=pools[c][(j//4)%len(pools[c])]
                used.append([j+1,sha(item["feature"]),item["target"]])
        schedule[arm]=used
    return schedule

def live_schedule(rows,steps=STEPS):
    """Success-attractor curriculum over verified real outcomes, with contrast."""
    experience=[j+1 for j in range(steps) if j%2]
    replay=[j+1 for j in range(steps) if j%3==2]
    return {
        "OWN": [],
        "EXPERIENCE": success_attractor_schedule(rows,experience),
        "REPLAY_BALANCED": success_attractor_schedule(rows,replay),
    }

def experiment_key(plan,schedule,recipe):
    elastic=plan["elastic_context"]
    return sha({"schema":"janus.live_experience.economy.identity.r1",
                "parent":plan["parent"],"steps":plan["steps_per_arm"],
                "seed":plan["seed"],"lr":plan["lr"],"optimizer":plan["optimizer_origin"],
                "documents":plan["own_documents"],"methods":plan["method_comparison"],
                "context":[elastic[k] for k in ("parent_context","candidate_context","protected_context")],
                "recipe":recipe,"live_schedule":schedule})

def historical_rows(plan):
    """Reconstruct only the exact previously frozen train rows; no new labels."""
    rows=[];seen=set();context=plan["elastic_context"]["candidate_context"]
    for g in plan["groups"]:
        obj=lane.published(intake.ROOT/"candidates"/(g["root"]+".json"))
        intake.validate_candidate(obj,g["root"])
        need(obj["sha256"]==g["receipt"] and obj["identity"]==g["identity"],"ECONOMY_SOURCE_BIND")
        i=g["identity"]
        for task in obj["tasks"]:
            q=task["input"];ids=feature(i["workflow"],q["job"],q["step"],context)
            target=task["observed_target"]
            if ids is None:continue
            key=sha([ids,target])
            if key in seen:continue
            seen.add(key)
            rows.append({"root":g["root"],"feature":ids,"target":target,
                         "workflow":i["workflow"],"job":q["job"],"step":q["step"]})
    need(sha(rows)==plan["rows_sha256"],"ECONOMY_HISTORICAL_ROWS_BIND")
    return rows

def witnessed_schedule(result,rows,steps):
    by_example={sha(row):row for row in rows};out={}
    need(set(result["arms"])==set(ARMS) and set(result["traces"])==set(ARMS)
         and result["gradient_updates_new"]==len(ARMS)*steps,"ECONOMY_COMPLETED_ARMS")
    for arm in ARMS:
        traces=result["traces"][arm]
        need(len(traces)==steps and result["arms"][arm]["updates"]==steps,"ECONOMY_COMPLETED_STEPS")
        used=[]
        for ordinal,trace in enumerate(traces,1):
            need(trace["ordinal"]==ordinal and trace["source"] in ("OWN","LIVE"),"ECONOMY_TRACE_ORDER")
            if trace["source"]=="LIVE":
                row=by_example[trace["example"]]
                used.append([ordinal,sha(row["feature"]),row["target"]])
            else:
                need(isinstance(trace["batch"],str) and HEX.fullmatch(trace["batch"]),"ECONOMY_OWN_BATCH")
        out[arm]=used
    # Old published receipts retain their original sampler identity. Check
    # that deterministic historical schedule first: tuple construction would
    # eagerly evaluate the new sampler and incorrectly HOLD legacy cohorts
    # whose old schedule is valid but lacks a clean attractor contrast pool.
    if out != legacy_live_schedule(rows,steps):
        try:
            current=live_schedule(rows,steps)
        except ValueError:
            current=None
        need(out==current,"ECONOMY_TRACE_SCHEDULE")
    return out

def published_experiment(canonical,plan,schedule,recipe):
    """Use completed, immutable Git receipts. Worktree-only candidates never qualify."""
    successors=canonical.parent/"LIVE_EXPERIENCE_SUCCESSORS_R1"
    paths=git("ls-tree","-r","--name-only","HEAD","--",canonical,successors).decode().splitlines()
    key=experiment_key(plan,schedule,recipe)
    # Compare cheap method coordinates before reconstructing historical inputs.
    base=experiment_key(plan,{},recipe)
    for path in paths:
        p=Path(path)
        if p.name!="plan.json" or not (p.parent==canonical or p.parent.parent==successors):
            continue
        result_path=p.parent/"result.json"
        if result_path.as_posix() not in paths:continue
        try:
            prior=lane.published(p);check(prior)
            if prior["parent"]!=plan["parent"] or prior.get("method_comparison")!=METHOD_COMPARISON:
                continue
            if experiment_key(prior,{},recipe)!=base or training_recipe(prior["source_head"])!=recipe:
                continue
            if prior.get("economic_input_key") not in (None,key):continue
            prior_rows=historical_rows(prior)
            if experiment_key(prior,live_schedule(prior_rows),recipe)!=key:continue
            result=lane.published(result_path);check(result)
            need(result["plan"]==prior["sha256"] and result["parent"]==plan["parent"]
                 and result["producer_run"]==prior["producer_run"]
                 and result["authority"] is False and result["production_promotion"] is False
                 and result["status"]=="MATCHED_TRAINING_COMPLETE__PROSPECTIVE_EXAM_HOLD"
                 and witnessed_schedule(result,prior_rows,STEPS)==schedule,"ECONOMY_RESULT_BIND")
            # A receipt without recoverable candidate bytes does not justify skipping.
            for arm in ARMS:
                need(hashlib.sha256(git("show","HEAD:"+str(p.parent/(arm+".pt")))).hexdigest()
                     ==result["arms"][arm]["checkpoint"],"ECONOMY_CHECKPOINT_BIND")
            need(hashlib.sha256(git("show","HEAD:"+str(p.parent/"frozen-parent.pt"))).hexdigest()
                 ==plan["parent"],"ECONOMY_FROZEN_PARENT_BIND")
            return {"plan":prior["sha256"],"result":result["sha256"],
                    "producer_run":result["producer_run"],"path":p.parent.as_posix(),
                    "historical_gradient_updates":result["gradient_updates_new"],
                    "historical_arm_cpu_ns":sum(a["arm_cpu_ns"] for a in result["arms"].values()),
                    "shared_roots":len({g["root"] for g in prior["groups"]}&{g["root"] for g in plan["groups"]})}
        except (ValueError,KeyError,TypeError,IndexError,OSError,subprocess.SubprocessError) as exc:
            print("LIVE_ECONOMY_UNVERIFIED_HISTORY",str(p),type(exc).__name__,str(exc)[:100],flush=True)
    return None

def train():
    global ROOT
    canonical=ROOT
    # An old publication is immutable, but its parent and source are not the
    # identity of all future experiments. Only compare published inputs below.
    old_plan=None
    if (canonical/"result.json").exists():
        prior=lane.published(canonical/"result.json");check(prior)
        old_plan=lane.published(canonical/"plan.json");check(old_plan)
        need(prior["schema"]=="janus.live_experience.native_matched.result.v1" and
             prior["plan"]==old_plan["sha256"],"LIVE_TRAIN_HISTORICAL_PLAN_BIND")
    else:
        need(not ROOT.exists(),"LIVE_TRAIN_PARTIAL_HOLD")
    state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_bytes())
    parent=state["checkpoint_sha256"];need(filehash(PARENT)==parent,"PARENT_BIND")
    model,_=n.load_checkpoint(PARENT,expected_sha256=parent)
    protected_context=min(128,model.config.context_length)
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    need(anchor.numel()>=protected_context,"ELASTIC_REAL_ANCHOR_BOUND")
    torch.set_num_threads(2)
    data=cohort(model.config.context_length)
    if data is None:
        queue_path=intake.ROOT/"latest.json"
        diagnostic={"status":"HOLD_INCOMPLETE_PUBLISHED_MATCHED_COHORT",
                    "training_executed":False,"champion_modified":False,
                    "required_groups":MIN_GROUPS,
                    "required_matched_workflows":MIN_MATCHED_WORKFLOWS,
                    "required_failure_features":MIN_FAILURE_FEATURES}
        if queue_path.is_file():
            receipt=lane.published(queue_path);check(receipt)
            diagnostic["published_groups"]=receipt.get("candidate_groups")
            diagnostic["published_tasks"]=receipt.get("candidate_tasks")
            diagnostic["published_success_groups"]=receipt.get("success_groups")
            diagnostic["published_failure_groups"]=receipt.get("failure_groups")
        print("LIVE_NATIVE_TRAIN",json.dumps(diagnostic,sort_keys=True),flush=True)
        return
    queue,groups,rows,decision=data
    # The intake step may have written a newer worktree receipt. The cohort
    # and the experiment must use the same committed receipt, not that file.
    published_queue=lane.published(intake.ROOT/"latest.json");check(published_queue)
    need(queue==published_queue["sha256"],"ECONOMY_PUBLISHED_SOURCE_BIND")
    try:
        schedule=live_schedule(rows)
    except ValueError as exc:
        diagnostic={"status":"HOLD_SUCCESS_ATTRACTOR_EVIDENCE",
                    "reason":str(exc),"training_executed":False,
                    "champion_modified":False,"production_promotion":False,
                    "independent_exam":False,"authority":False}
        print("LIVE_NATIVE_TRAIN",json.dumps(diagnostic,sort_keys=True),flush=True)
        return
    work=Path("runtime/live-experience-train-r1")
    work.mkdir(parents=True,exist_ok=False)
    streams,documents=own_streams(work)
    frequency=defaultdict(Counter)
    for row in rows:frequency[sha(row["feature"])][row["target"]]+=1
    source_head=git("rev-parse","HEAD").decode().strip()
    plan={"schema":"janus.live_experience.native_matched.plan.v1","source":queue,
          "parent":parent,"source_head":source_head,
          "producer_run":os.environ["GITHUB_RUN_ID"],"groups":groups,
          "rows_sha256":sha(rows),"row_counts":dict(Counter(x["target"] for x in rows)),
          "own_documents":documents,"train_feature_frequencies":{k:dict(v) for k,v in frequency.items()},"steps_per_arm":STEPS,"experience_steps":STEPS//2,
          "seed":SEED,"lr":LR,"optimizer_origin":"FRESH_MATCHED_ADAMW_ON_INHERITED_CHAMPION_WEIGHTS",
          "elastic_context":{"parent_context":model.config.context_length,"candidate_context":decision["chosen"],
                             "protected_context":protected_context},
          "method_comparison":METHOD_COMPARISON,
          "live_curriculum":{"policy":SUCCESS_ATTRACTOR_POLICY,"centres":summarize_success_centres(rows),
                             "schedule_sha256":sha(schedule),
                             "success_examples":sum(x[2]=="success" for arm_rows in schedule.values() for x in arm_rows),
                             "failure_contrasts":sum(x[2]=="failure" for arm_rows in schedule.values() for x in arm_rows)},
          "prospective_exam":"STRICTLY_POST_PUBLICATION_DIFFERENT_SOURCE_VERSION",
          "authority":False}
    recipe=training_recipe(source_head)
    identity=experiment_key(plan,schedule,recipe)
    previous=published_experiment(canonical,plan,schedule,recipe)
    if previous is not None:
        work.rmdir()
        diagnostic={"schema":"janus.live_experience.economy.receipt.r1",
                    "run":os.environ["GITHUB_RUN_ID"],"source":queue,"parent":parent,
                    "economic_input_key":identity,"recipe":recipe,
                    "status":"REUSE_PUBLISHED_MATCHED_EXPERIMENT","prior":previous,
                    "heritage":ECONOMY_HERITAGE,"groups":len(groups),
                    "feature_target_pairs":sum(len(v) for v in frequency.values()),
                    "gradient_updates_new":0,"planned_updates_not_repeated":len(ARMS)*STEPS,
                    "training_executed":False,"candidate_replaced":False,
                    "production_promotion":False,"independent_exam":False,"authority":False,
                    "gs_delta":0,"measured_net_cpu_saving_ns":None}
        write(canonical/("economy-reuse-"+os.environ["GITHUB_RUN_ID"]+".json"),diagnostic)
        print("LIVE_NATIVE_ECONOMY",json.dumps(diagnostic,sort_keys=True),flush=True)
        return
    if old_plan is not None:
        ROOT=canonical.parent/"LIVE_EXPERIENCE_SUCCESSORS_R1"/(old_plan["sha256"][:16]+"-"+identity[:16])
        need(not ROOT.exists(),"ECONOMY_SUCCESSOR_PARTIAL_OR_UNVERIFIED_HOLD")
        print("LIVE_NATIVE_TRAIN NOVEL_SEMANTIC_EXPERIMENT",identity,str(ROOT),flush=True)
    # Test exact positional inheritance before the first update.
    probe_context=min(model.config.context_length,int(anchor.numel()))
    model,migration=elastic_parent(model,anchor[:probe_context].reshape(1,-1),decision["chosen"])
    print("LIVE_ELASTIC_INHERITANCE",json.dumps(migration,sort_keys=True),flush=True)
    plan.update({"elastic_context":{**migration,"protected_context":protected_context,
                             "policy":"FULL_ACTUAL_LENGTH_UP_TO_DEMAND_TIER__NO_PADDING_OR_TRUNCATION_IN_EXPERIENCE",
                             "demand_decision":decision,
                             "fixed_rows":sum(len(r["feature"])<=protected_context for r in rows),
                             "extended_rows":sum(len(r["feature"])>protected_context for r in rows)},
                 "historical_method_context":historical_method_context(),
                 "retrospective_causal_context":retrospective_causal_context(queue,groups,rows),
                 "economic_input_key":identity,"economic_recipe":recipe,
                 "economic_heritage":ECONOMY_HERITAGE})
    write(work/"plan.json",plan)
    plan=read(work/"plan.json")
    # Same inherited tensors, own corpus, update count, learning rate and RNG
    # schedule; alternate experience updates replace (not add to) own updates.
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base={"own":fixed_eval(model,streams[1],protected_context,SEED+3),
          "anchor":fixed_eval(model,anchor,protected_context,SEED+3)}
    g=torch.Generator().manual_seed(SEED+1)
    batches=[n.batch_from(streams[0],4,protected_context,g) for _ in range(STEPS)]
    selected={(entry[1],entry[2]):next(r for r in rows if sha(r["feature"])==entry[1] and r["target"]==entry[2])
              for arm_rows in schedule.values() for entry in arm_rows}
    traces={};arms={}
    for arm in ("OWN","EXPERIENCE","REPLAY_BALANCED"):
        wall_start=time.perf_counter_ns();cpu_start=time.process_time_ns()
        child=copy.deepcopy(model).train()
        opt=torch.optim.AdamW(child.parameters(),lr=LR,weight_decay=.01)
        trace=[]
        for j,(x,y) in enumerate(batches):
            n.seed_everything(SEED+j)
            if ((arm=="EXPERIENCE" and j%2) or (arm=="REPLAY_BALANCED" and j%3==2)):
                scheduled=next(entry for entry in schedule[arm] if entry[0]==j+1)
                item=selected[(scheduled[1],scheduled[2])]
                inp=torch.tensor([item["feature"]],dtype=torch.long)
                logits,_=child(inp)
                pair=logits[:,-1,[LABEL["success"],LABEL["failure"]]]
                loss=torch.nn.functional.cross_entropy(pair,torch.tensor([int(c=="failure")]))
                value=n.maat_guarded_step(child,opt,logits,loss,j+1)
                trace.append({"ordinal":j+1,"source":"LIVE","example":sha(item),"loss":value,
                              "sequence_tokens":int(inp.shape[1]),"batch_size":1})
            else:
                logits,loss=child(x,y)
                value=n.maat_guarded_step(child,opt,logits,loss,j+1)
                trace.append({"ordinal":j+1,"source":"OWN","batch":batch_digest(x,y),"loss":value,
                              "sequence_tokens":int(x.shape[1]),"batch_size":int(x.shape[0])})
        need(all(int(v["step"].item())==STEPS for v in opt.state.values()),"OPTIMIZER_STEP_COUNT")
        after={"own":fixed_eval(child,streams[1],protected_context,SEED+3),
               "anchor":fixed_eval(child,anchor,protected_context,SEED+3)}
        gate=n.promotion_gate(candidate_loss=after["own"],incumbent_loss=base["own"],
                              candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base["anchor"])
        dest=work/(arm+".pt")
        n.save_checkpoint(dest,child,{"scope":"LIVE_RESEARCH_ONLY","parent_sha256":parent,"plan":plan["sha256"],"arm":arm})
        h=filehash(dest);restored,_=n.load_checkpoint(dest,expected_sha256=h)
        tensor=tensors(child)
        need(tensor!=tensors(model) and tensors(restored)==tensor and dest.stat().st_size<=8*1024*1024,"CHECKPOINT_CUSTODY")
        arms[arm]={"checkpoint":h,"tensor":tensor,"updates":STEPS,"losses":after,"protected_gate":gate,
                   "tokens_processed":sum(r["batch_size"]*r["sequence_tokens"] for r in trace),
                   "attention_pair_proxy":sum(r["batch_size"]*r["sequence_tokens"]**2 for r in trace),
                   "arm_wall_ns":time.perf_counter_ns()-wall_start,
                   "arm_cpu_ns":time.process_time_ns()-cpu_start,
                   "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "resource_scope":"LINUX_PROCESS_HIGH_WATER_NOT_ARM_ISOLATED"}
        traces[arm]=trace
    need(filehash(PARENT)==parent,"PARENT_MUTATION")
    need(witnessed_schedule({"arms":arms,"traces":traces,"gradient_updates_new":len(ARMS)*STEPS},
                            rows,STEPS)==schedule,"ECONOMY_EXECUTED_SCHEDULE_BIND")
    shutil.copyfile(PARENT,work/"frozen-parent.pt")
    need(filehash(work/"frozen-parent.pt")==parent,"FROZEN_PARENT_CUSTODY")
    write(work/"result.json",{"schema":"janus.live_experience.native_matched.result.v1","plan":plan["sha256"],
          "producer_run":os.environ["GITHUB_RUN_ID"],"parent":parent,"base":base,"arms":arms,"traces":traces,
          "gradient_updates_new":3*STEPS,"status":"MATCHED_TRAINING_COMPLETE__PROSPECTIVE_EXAM_HOLD",
          "independent_exam":False,"production_promotion":False,"complete_cycles_credited":0,"authority":False,"gs_delta":0})
    ROOT.parent.mkdir(parents=True,exist_ok=True)
    work.rename(ROOT)
    print("LIVE_NATIVE_TRAIN MATCHED_TRAINING_COMPLETE",flush=True)
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    train()
    # Same live Conductor step and source intake; no standalone workflow.
    from tools.conductor_hereditary_civilization_r1 import run as civilization
    try:
        civilization()
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError, FloatingPointError) as exc:
        print("HEREDITARY_CIVILIZATION_HOLD", type(exc).__name__, str(exc)[:160], flush=True)
if __name__=="__main__":main()
