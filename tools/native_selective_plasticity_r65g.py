"""R65G heritage preparation, research-only. No production admission.

P01C actual AdamW displacement, SURVIVE transactional protection, and the
existing R60 Replay baseline. This module does not start training on import.
The agent diagnostic gate is necessary, not independent native evidence.
"""
import copy
import math
import random
import subprocess
from pathlib import Path

from tools import conductor_closed_learning as lane

STATE = lane.STATE
G2 = STATE / "HEREDITARY_CIVILIZATION_G2_R1" / "result.json"
ARMS = ("REPLAY", "P01C_STATIC", "SURVIVE_SELECTIVE")
RISK = .0005


def need(ok, code):
    if not ok:
        raise ValueError(code)


def agent_gate(adaptive, control, source_g2):
    """Verify matched historical agent receipts; never grants weight authority."""
    for row in (adaptive, control):
        lane.verify(row)
        need(row["source_g2"] == source_g2 and row["authority"] is False
             and row["production_promotion"] is False and row["independent_exam"] is False
             and row["proposed_optimizer_steps"] == 12
             and row["protected_corpus_matches_original"] is True,
             "R65G_AGENT_RECEIPT")
    need(control["source_r6b"] == adaptive["sha256"] and control["matched_control"] is True
         and all(adaptive[k] == control[k] for k in
                 ("validation_sha256", "optimization_fit_sha256", "protected_corpus_sha256"))
         and set(adaptive["agents"]) == set(control["agents"]) == set(control["matched_comparison"])
         and len(adaptive["agents"]) == 2, "R65G_MATCHED_AGENT_BIND")
    rows = {}
    for name, a in adaptive["agents"].items():
        b = control["agents"][name]
        comparison = control["matched_comparison"][name]
        x, y = a["current_held"]["mean"], b["current_held"]["mean"]
        need(all(math.isfinite(z) and z > 0 for z in (x, y))
             and comparison["adaptive_held_nll"] == x and comparison["fixed_held_nll"] == y,
             "R65G_MATCHED_AGENT_LOSS")
        rows[name] = {"adaptive_nll": x, "fixed_nll": y,
                      "relative_gain": (y-x)/y,
                      "retention": a["retention"]["passed"] is True,
                      "dual_pass": a["local_dual_pass"] is True,
                      "accepted_updates": a["gradient_updates"]}
    eligible = all(v["retention"] and v["dual_pass"] and v["accepted_updates"] > 0
                   and v["relative_gain"] > 0 for v in rows.values())
    blockers = {name: [reason for reason, failed in (
        ("RETENTION_FAILED", not row["retention"]),
        ("DUAL_GATE_FAILED", not row["dual_pass"]),
        ("NO_ACCEPTED_UPDATES", row["accepted_updates"] <= 0),
        ("ADAPTIVE_NOT_BETTER_THAN_MATCHED_CONTROL", row["relative_gain"] <= 0),
    ) if failed] for name, row in rows.items()}
    return {"status": "AGENT_DIAGNOSTIC_PASS__NATIVE_RESEARCH_PLAN_REQUIRED" if eligible
            else "HOLD_AGENT_MATCHED_EVIDENCE", "agents": rows,
            "blockers": blockers, "matched_research_admissible": eligible,
            "adaptive": adaptive["sha256"], "control": control["sha256"],
            "production_promotion": False, "independent_exam": False, "authority": False}


def r8_agent_gate(plan, result, source_g2):
    """A completed R8 comparison can admit only a fresh native research plan."""
    lane.verify(plan)
    lane.verify(result)
    need(plan["schema"] == "janus.survive.r8.fresh.paired.plan.v1"
         and result["schema"] == "janus.survive.r8.fresh.result.v1"
         and plan["source_g2"] == result["source_g2"] == source_g2
         and result["plan"] == plan["sha256"]
         and plan["arms"] == ["FIXED","ADAPTIVE"]
         and plan["method"] == "FIT_ONLY_PAIRED_SMOOTH_WORST_CLASS_NLL_V1"
         and plan["risk"] == RISK and result["gs_delta"] == 0
         and all(v[k] is False for v in (plan,result)
                 for k in ("authority","production_promotion","independent_exam")),
         "R65G_R8_BIND")
    need(set(plan["agents"]) == set(result["agents"]) ==
         {"SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03"}, "R65G_R8_AGENTS")
    expected = [(r["root"],r["task"],r["target"]) for r in plan["held"]]
    need(len(expected) == len(set(expected)) == 4
         and all(sum(k[2] == label for k in expected)==2 for label in ("success","failure")),
         "R65G_R8_HELD")
    def score(obj):
        rows = obj["per_group"]
        need([(r["root"],r["task"],r["target"]) for r in rows] == expected
             and all(r["prediction"] in ("success","failure")
                     and math.isfinite(r["nll"]) and r["nll"]>=0 for r in rows)
             and math.fsum(r["nll"] for r in rows)/len(rows)==obj["mean"],
             "R65G_R8_SCORE")
        return obj["mean"]
    agents={}
    blockers={}
    for name,arms in sorted(result["agents"].items()):
        need(set(arms)=={"FIXED","ADAPTIVE"},"R65G_R8_ARMS")
        a,b=arms["ADAPTIVE"],arms["FIXED"]
        need(a["parent_held"]==b["parent_held"],"R65G_R8_PARENT")
        parent=score(a["parent_held"]);x=score(a["current_held"]);y=score(b["current_held"])
        for r in (a,b):
            need(type(r["accepted"]) is int and type(r["rejected"]) is int
                 and 0<=r["accepted"]<=6 and r["accepted"]+r["rejected"]==6,
                 "R65G_R8_DOSE")
        aq=a["task_acquisition"]
        original=a["parent_held"]["per_group"]
        child=a["current_held"]["per_group"]
        gains=sum(o["prediction"]!=o["target"] and c["prediction"]==c["target"]
                  for o,c in zip(original,child,strict=True))
        losses=sum(o["prediction"]==o["target"] and c["prediction"]!=c["target"]
                   for o,c in zip(original,child,strict=True))
        both=all(any(c["target"]==label and c["prediction"]==label for c in child)
                 for label in ("success","failure"))
        need(aq["new_correct"]==gains and aq["lost_held"]==losses
             and aq["independent_exam"] is False, "R65G_R8_ACQUISITION_BIND")
        tests={
            "RETENTION_FAILED": a["retention"]["passed"] is not True,
            "PROTECTED_LOSS_FAILED": a["protected_no_harm"] is not True,
            "DUAL_GATE_FAILED": a["local_dual_pass"] is not True or x>=parent,
            "NO_ACCEPTED_UPDATES": a["accepted"]<=0,
            "ADAPTIVE_NOT_BETTER_THAN_MATCHED_CONTROL": x>=y,
            "NO_FUNCTIONAL_ACQUISITION": not (gains>0 and losses==0 and aq["lost_previous"]==0
                       and both and aq["functional_gain_local"] is True),
        }
        blockers[name]=[key for key,failed in tests.items() if failed]
        agents[name]={"adaptive_nll":x,"fixed_nll":y,"parent_nll":parent,
                      "accepted_updates":a["accepted"],"new_correct":gains,
                      "lost_held":losses,"both_classes_correct":both}
    eligible=not any(blockers.values())
    return {"status":"AGENT_DIAGNOSTIC_PASS__NATIVE_RESEARCH_PLAN_REQUIRED" if eligible
            else "HOLD_AGENT_MATCHED_EVIDENCE",
            "source_r8_plan":plan["sha256"],"source_r8_result":result["sha256"],
            "agents":agents,"blockers":blockers,"matched_research_admissible":eligible,
            "adaptive":lane.digest({"result":result["sha256"],"arm":"ADAPTIVE"}),
            "control":lane.digest({"result":result["sha256"],"arm":"FIXED"}),
            "production_promotion":False,"independent_exam":False,"authority":False}


def preflight():
    try:
        g2 = lane.published(G2)
        lane.verify(g2)
        digest = g2["sha256"]
        need(len(digest) == 64 and all(x in "0123456789abcdef" for x in digest), "R65G_G2_ID")
        # Do not re-admit historical R6B after a newer R8 has been sealed.
        # Its held set is already spent and can never serve as native MAAT.
        from tools import conductor_survive_r8_admit as r8
        if (r8.ROOT/digest).is_dir():
            from tools import conductor_hereditary_civilization_r1 as g1
            parent=lane.published(g1.ROOT/"result.json")
            src=r8.source_context(parent,g2)
            need(src is not None,"R65G_R8_SOURCE")
            plan=r8.committed_plan(g2,src)
            if plan is not None:
                result=r8.completed_result(g2,src,plan)
                if result is None:
                    return {"status":"HOLD_R8_COMPARISON_PENDING","authority":False}
                return r8_agent_gate(plan,result,digest)
        paths = [STATE / k / digest / "result.json" for k in
                 ("SURVIVE_SELECTIVE_META_R6B", "SURVIVE_FIXED_META_CONTROL_R6B")]
        if not all(p.is_file() for p in paths):
            return {"status": "HOLD_AGENT_RECEIPTS_NOT_PUBLISHED", "authority": False}
        return agent_gate(*(lane.published(p) for p in paths), digest)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        return {"status": "HOLD_AGENT_RECEIPT_INVALID_OR_MISSING", "error": type(exc).__name__,
                "authority": False}


def static_names(model):
    """Original P01C mask, only for the native architecture with two blocks."""
    names = {k for k, _ in model.named_parameters()}
    need(model.config.n_layers == 2 and any(k.startswith("blocks.layers.1.") for k in names),
         "R65G_P01C_ARCHITECTURE")
    return {k for k in names if k.startswith(("blocks.layers.1.", "norm."))}


def actual_step_transaction(model, optimizer, generator, propose, protect, measure, accept):
    """Isolated candidate transaction. All evaluation callbacks must use fit only.
    propose uses the existing MAAT guarded_step; protect may correct displacement.
    Rejection (including an exception) restores parameters, optimizer and RNG.
    No heldout labels or promotion path are provided here.
    """
    import torch
    weights = copy.deepcopy(model.state_dict())
    before = {k: v.detach().clone() for k,v in model.named_parameters()}
    moments = copy.deepcopy(optimizer.state_dict())
    cpu_rng, py_rng = torch.get_rng_state().clone(), random.getstate()
    sampler_rng = generator.get_state().clone()
    modes = [(m, m.training) for m in model.modules()]
    grads = {k: None if v.grad is None else v.grad.detach().clone() for k,v in model.named_parameters()}
    committed = False
    try:
        propose()
        diagnostic = protect(before)
        need(all(bool(torch.isfinite(v).all()) for v in model.parameters()), "R65G_FINITE")
        measured = measure()
        committed = bool(accept(measured)) and any(not torch.equal(v,before[k]) for k,v in model.named_parameters())
        return {"accepted": committed, "protection": diagnostic, "fit": measured}
    finally:
        if not committed:
            model.load_state_dict(weights, strict=True)
            optimizer.load_state_dict(moments)
            torch.set_rng_state(cpu_rng)
            random.setstate(py_rng)
            generator.set_state(sampler_rng)
            for k,v in model.named_parameters():
                v.grad = grads[k]
        for m, mode in modes:
            m.training = mode


def p01c_displacement(model, before, retention, trainable):
    """Historical first-order projection after AdamW, with rounded residual check.
    Frozen mask requires optimizer to exclude frozen parameters before propose.
    """
    import torch
    items = dict(model.named_parameters())
    need(set(items) == set(before) and trainable <= set(items) and bool(trainable)
         and set(retention) == trainable, "R65G_P01C_BIND")
    with torch.no_grad():
        need(all(torch.equal(items[k],before[k]) for k in items if k not in trainable),
             "R65G_FROZEN_DRIFT")
        keys = sorted(trainable)
        d = {k: items[k].double()-before[k].double() for k in keys}
        r = {k: retention[k].double() for k in keys}
        need(all(d[k].shape == r[k].shape and bool(torch.isfinite(r[k]).all()) for k in keys),
             "R65G_REFERENCE")
        dot = sum(float((d[k]*r[k]).sum()) for k in keys)
        norm = sum(float(r[k].square().sum()) for k in keys)
        need(math.isfinite(dot) and math.isfinite(norm), "R65G_GEOMETRY")
        if dot > 0 and norm > 1e-20:
            for k in keys:
                items[k].copy_(before[k].double()+d[k]-(dot/norm)*r[k])
        residual = sum(float(((items[k].double()-before[k].double())*r[k]).sum()) for k in keys)
        # Rounding can undo projection. Fail closed; caller restores transaction.
        need(math.isfinite(residual) and residual <= 1e-6*max(abs(dot),1e-12)+1e-12,
             "R65G_ROUNDED_RESIDUAL")
        return {"dot_before": dot, "dot_after": residual, "corrected": dot > 0 and norm > 1e-20,
                "frozen_exact": True}


# The committed plan is a separate, immutable admission input. A positive
# agent diagnostic alone cannot create one or select training/evaluation data.
PLAN = Path("janus_model/state/r65g-native-selective/plan.json")
RESULTS = PLAN.parent
PARENT = Path("janus_model/checkpoints/promoted.pt")
NATIVE_STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
STEPS = 6
BATCH = 12
LR = .0000075
SEED = 20261215


def checked_plan(plan, evidence, parent):
    import re
    lane.verify(plan)
    need(evidence["status"] == "AGENT_DIAGNOSTIC_PASS__NATIVE_RESEARCH_PLAN_REQUIRED",
         "R65G_AGENT_GATE")
    need(plan["schema"] == "janus.native.r65g.matched.plan.v1"
         and plan["parent"] == parent and re.fullmatch("[a-f0-9]{64}",parent)
         and plan["agent_adaptive"] == evidence["adaptive"]
         and plan["agent_control"] == evidence["control"]
         and plan["arms"] == list(ARMS) and plan["steps"] == STEPS
         and plan["batch_size"] == BATCH and plan["lr"] == LR and plan["seed"] == SEED
         and plan["risk"] == RISK and plan["production_promotion"] is False
         and plan["independent_exam"] is False, "R65G_PLAN_BIND")
    if "source_r8_result" in evidence:
        need(all(plan.get(k)==evidence[k] for k in ("source_r8_plan","source_r8_result")),
             "R65G_R8_NATIVE_PLAN_BIND")
        from tools import native_g66_state_recovery_r1 as recovery
        need(parent==recovery.EXPECTED_G66 and plan["parent_continuity"]=={
            "recovery_run":"50774519602","manifest":recovery.EXPECTED_MANIFEST,
            "survive_capsule":recovery.EXPECTED_SURVIVE},"R65G_G66_PINNED_CUSTODY")
    groups = plan["documents"]
    need(set(groups) == {"fit","memory","validation","held","anchor"}
         and len(groups["fit"]) == STEPS and len(groups["memory"]) == 8
         and len(groups["validation"]) == 2
         and all(2 <= len(groups[k]) <= 8 for k in ("held","anchor")),
         "R65G_DOCUMENT_BUDGET")
    rows = [row for group in groups.values() for row in group]
    need(all(set(row) == {"path","sha256"} and re.fullmatch("[a-f0-9]{64}",row["sha256"])
             for row in rows), "R65G_DOCUMENT_SCHEMA")
    need(len({r["sha256"] for r in rows}) == len(rows)
         and len({r["path"] for r in rows}) == len(rows), "R65G_DOCUMENT_OVERLAP")
    return plan


def committed_bytes(row, limit):
    import hashlib
    path = Path(row["path"])
    need(not path.is_absolute() and ".." not in path.parts
         and not path.is_symlink() and path.is_file()
         and 0 < path.stat().st_size <= limit, "R65G_SOURCE_PATH")
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == row["sha256"]
         and subprocess.check_output(["git","show",f"HEAD:{path.as_posix()}"],
                                     timeout=15) == raw, "R65G_SOURCE_HASH")
    return raw


def fit_gate(initial, previous, measured, current_before):
    mem, val, current = measured["memory"], measured["validation"], measured["current"]
    need(len(mem)==len(initial["memory"])==len(previous["memory"])==8
         and len(val)==len(initial["validation"])==len(previous["validation"])==2
         and all(math.isfinite(x) and x>=0 for x in
                 [*mem,*val,current,current_before,*initial["memory"],*previous["memory"],
                  *initial["validation"],*previous["validation"]]), "R65G_FIT_FINITE")
    return (all(y<=min(x,z) for x,y,z in zip(initial["memory"],mem,previous["memory"]))
            and math.fsum(val)<=math.fsum(previous["validation"])
            and all(y<=x*(1+RISK) for x,y in zip(initial["validation"],val))
            and current<current_before)


def save_research_state(root, name, identity, state):
    """Data-only typed archive, including mixed AdamW steps in the static arm."""
    import gzip
    from janus_model.extensions import native_continuity as c,native_portable as p
    tree,raw=p.pack(state)
    meta=p.seal({"schema":"janus.native.r65g.state.v1","identity":identity,"tree":tree,
                 "payload_sha256":p.digest(raw),"payload_bytes":len(raw),"authority":False})
    packed=gzip.compress(raw,mtime=0)
    need(gzip.decompress(packed)==raw,"R65G_ARCHIVE_COMPRESSION")
    c.atomic(root/(name+".bin.gz"),packed)
    c.atomic(root/(name+".json"),p.canonical(meta)+b"\n")
    decoded=p.unpack(meta["tree"],gzip.decompress((root/(name+".bin.gz")).read_bytes()))
    rebuilt,bytes_again=p.pack(decoded)
    need(rebuilt==tree and bytes_again==raw,"R65G_ARCHIVE_EXACT")
    return {"manifest":meta["sha256"],"payload":meta["payload_sha256"],
            "archive_sha256":p.digest(packed),"exact_roundtrip":True}


def parent_runtime_binding(historical, current, *, r8_custody):
    """Exact replay for legacy lanes; new G66 research uses the audited
    state-recovery runtime contract. CPU drift is recorded, never called
    bitwise replay or used as evidence of retention.
    """
    if not r8_custody:
        need(historical == current, "R65G_EXACT_RUNTIME")
    else:
        # Same seven semantic fields as restore_for_research. Do not allow
        # omitted/extra fields, software drift, or a malformed CPU identity.
        semantic = {"torch", "python", "machine", "threads",
                    "interop_threads", "deterministic", "mkldnn"}
        keys = semantic | {"cpu"}
        need(type(historical) is dict and type(current) is dict
             and set(historical) == set(current) == keys
             and all(type(historical[k]) is type(current[k])
                     and historical[k] == current[k] for k in semantic)
             and all(type(r["cpu"]) is dict and bool(r["cpu"])
                     for r in (historical, current)), "R65G_G66_RUNTIME_SEMANTICS")
    return {"historical": historical, "current": current,
            "full_fingerprint_match": historical == current,
            "scope": "G66_NEW_RESEARCH_STATE_RESTORE" if r8_custody else "LEGACY_EXACT_RUNTIME",
            "bitwise_replay_claimed": False}


def run_matched(plan, evidence, work):
    import gzip
    import json
    import time
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c,native_portable as p
    from tools import native_causal_gradient_r60 as grad
    from tools import conductor_hereditary_successor_r1 as survive

    state=lane.published(NATIVE_STATE)
    parent=state["checkpoint_sha256"]
    checked_plan(plan,evidence,parent)
    need(c.filehash(PARENT)==parent,"R65G_PARENT_CHANGED")
    c.configure()
    # Exact parent optimizer, RNG and weights. No reset fallback.
    source=plan["parent_continuity"]
    work=Path(work);work.mkdir(parents=True,exist_ok=False)
    source_dir=work/"source";source_dir.mkdir()
    r8_custody = "source_r8_result" in evidence
    recovery_root=None
    if r8_custody:
        # Only a positive, sealed R8 result AND a distinct committed native
        # plan reach this branch. Reuse the original audited archive, not a
        # candidate from an earlier experiment or a fresh AdamW.
        recovery_root=source_dir/"original"
        recovery_root.mkdir()
        subprocess.run(["gh","run","download","50774519602","--repo",
                        "Hawkar-usls/Janus-Demiurge","--name",
                        "janus-g66-native-state-recovery-50774519602","--dir",
                        str(recovery_root)],check=True,timeout=120)
        archive=recovery_root/"runtime/native-continuity/latest.json"
        need(archive.is_file() and not archive.is_symlink() and
             0<archive.stat().st_size<=c.MAX_FILE,"R65G_G66_ARCHIVE")
        raw=archive.read_bytes()
    else:
        raw=committed_bytes(source,c.MAX_FILE)
        if source["path"].endswith(".gz"):
            import io
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                raw=stream.read(c.MAX_FILE+1)
    need(0<len(raw)<=c.MAX_FILE,"R65G_CONTINUITY_SIZE")
    c.atomic(source_dir/"latest.json",raw)
    wrapper=json.loads(raw)
    ident=wrapper["manifest"]["identity"]
    manifest=source["manifest"] if "manifest" in source else None
    need(manifest==wrapper["manifest"]["sha256"],"R65G_SOURCE_MANIFEST")
    runtime_binding=parent_runtime_binding(ident["runtime"],c.fingerprint(),r8_custody=r8_custody)
    inherited,_=c.read(source_dir,ident,manifest)
    teacher,_=n.load_checkpoint(PARENT,expected_sha256=parent)
    need(ident["config"]==teacher.config.to_dict()
         and set(inherited["model"])==set(teacher.state_dict())
         and all(torch.equal(v,teacher.state_dict()[k]) for k,v in inherited["model"].items()),
         "R65G_PARENT_CONTINUITY_BIND")
    teacher.eval()
    for v in teacher.parameters():v.requires_grad_(False)

    # Real committed documents only. Distinct exact document hashes are not
    # proof of semantic independence. Never put held or anchor into fit.
    docs={}
    for group,rows in plan["documents"].items():
        docs[group]=[]
        for row in rows:
            committed_bytes(row,1_000_000)
            stream=n.tokens(Path(row["path"]))
            docs[group].append(stream)
    # Use one immutable paired schedule, not a schedule that shifts on rejection.
    schedule_gen=torch.Generator();schedule_gen.set_state(inherited["batch_rng"])
    fixed={k:[n.batch_from(v,BATCH,teacher.config.context_length,schedule_gen)
              for v in values] for k,values in docs.items()}
    pair_hashes=[c.batch_digest(*b) for group in fixed.values() for b in group]

    def scores(m, group):
        m.eval()
        with torch.no_grad():
            return [float(m(*batch)[1]) for batch in fixed[group]]

    def reference(m, batch, functional=False):
        m.eval()
        items=[(k,v) for k,v in m.named_parameters() if v.requires_grad]
        logits,loss=m(*batch)
        target=logits.square().sum() if functional else loss
        return {k:v.detach() for (k,_),v in zip(items,torch.autograd.grad(
                    target,[v for _,v in items]),strict=True)}

    def measure(m, batch):
        m.eval()
        with torch.no_grad():current=float(m(*batch)[1])
        return {"memory":scores(m,"memory"),"validation":scores(m,"validation"),"current":current}

    results=[]
    for arm in ARMS:
        started=time.process_time_ns()
        m,_=n.load_checkpoint(PARENT,expected_sha256=parent)
        group=inherited["optimizer"]["param_groups"]
        need(len(group)==1,"R65G_ADAMW_GROUP")
        opts={k:v for k,v in group[0].items() if k!="params"}
        opt=torch.optim.AdamW(m.parameters(),**opts)
        g=torch.Generator()
        inherited_info=None
        inherited_attenuation=None
        if r8_custody:
            from types import SimpleNamespace
            from tools import native_g66_state_recovery_r1 as recovery
            import shutil
            protected=source_dir/("verified-"+arm)
            args=SimpleNamespace(g66_inheritance_dir=recovery_root/"runtime/native-continuity",
                g66_survive_map_dir=recovery_root/"survive-maps",continuity_dir=protected,lr=LR)
            inherited_info,inherited_attenuation=recovery.restore_for_research(args,m,opt,g,teacher,parent)
            _,inherited_maps=recovery.verify_survive_maps(recovery_root/"survive-maps",m,return_maps=True)
            shutil.rmtree(protected)
        else:
            c.restore(source_dir,ident,manifest,m,opt,g)
        for pg in opt.param_groups:pg["lr"]=LR
        g.set_state(schedule_gen.get_state())
        initial={"memory":scores(m,"memory"),"validation":scores(m,"validation")}
        anchor={k:v.detach().clone() for k,v in m.named_parameters()}
        names=set(anchor)
        if arm=="P01C_STATIC":
            names=static_names(m)
            for k,v in m.named_parameters():v.requires_grad_(k in names)
        coeff={key:{"fisher":1.,"mas":1.} for key in grad.groups(m)}
        maps={};normalized={};importance_evals=0
        if arm=="SURVIVE_SELECTIVE":
            maps={"fisher":{},"mas":{}}
            survive.survive_importance([reference(m,b) for b in fixed["memory"]],
                                       [reference(m,b,True) for b in fixed["memory"]],maps=maps)
            importance_evals=16
            for kind,values in maps.items():
                normalized[kind]={k:(v/float(v.mean())).clamp(max=10.) if float(v.mean())>0
                                  else torch.zeros_like(v) for k,v in values.items()}
        ceiling=.5
        observations=[]
        for step,batch in enumerate(fixed["fit"],1):
            before_fit=measure(m,batch)
            refs=[reference(m,b) for b in fixed["memory"]]
            mean_ref={k:sum(row[k] for row in refs)/len(refs) for k in names}
            next_coeff=coeff
            detail={}
            def propose():
                m.train()
                # Same dropout schedule for each arm and ordinal.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(SEED+step)
                    logits,new_loss=m(*batch)
                    mx,my=fixed["memory"][(step-1)%8]
                    memory_logits,memory_loss=m(mx,my)
                    loss=(new_loss+memory_loss)*.5
                    if arm=="P01C_STATIC":
                        with torch.no_grad():old,_=teacher(mx)
                        loss=loss+2.*F.kl_div(F.log_softmax(memory_logits/2,dim=-1),
                                             F.softmax(old/2,dim=-1),reduction="none").sum(-1).mean()*4.
                    # Apply the same inherited protection to every R8-derived arm.
                    # The static mask has absent gradients by design; attenuate only
                    # parameters participating in that arm using the pinned maps.
                    if r8_custody:
                        def inherited_guard(model):
                            for name,v in model.named_parameters():
                                if v.requires_grad:
                                    need(v.grad is not None,"R65G_G66_GRADIENT_MISSING")
                                    v.grad.mul_(torch.reciprocal(1.0+inherited_maps["combined"][name].to(v.grad)))
                        n.maat_guarded_step(m,opt,logits,loss,step,gradient_transform=inherited_guard)
                    else:
                        n.maat_guarded_step(m,opt,logits,loss,step)
            def protect(before):
                nonlocal next_coeff
                if arm=="P01C_STATIC":
                    detail["projection"]=p01c_displacement(m,before,mean_ref,names)
                elif arm=="SURVIVE_SELECTIVE":
                    effective,next_coeff,pressure=survive.survive_selective_weights(
                        m,before,refs,normalized,coeff,grad)
                    survive.survive_importance_displacement(m,before,anchor,effective)
                    detail["projection"]=survive.survive_guard_displacement(m,before,refs,grad)
                    detail["pressure"]=pressure
                # Identical train-only actual-loss backtracking budget for all arms.
                with torch.no_grad():
                    delta={k:v.detach().double()-before[k].double() for k,v in m.named_parameters()}
                    trials=[]
                    for scale in (ceiling,ceiling*.5,ceiling*.25,ceiling*.125,ceiling*.0625):
                        for k,v in m.named_parameters():v.copy_(before[k].double()+scale*delta[k])
                        after=measure(m,batch)
                        ok=fit_gate(initial,before_fit,after,before_fit["current"])
                        changed=any(not torch.equal(v,before[k]) for k,v in m.named_parameters())
                        trials.append({"scale":scale,"fit":after,"pass":ok and changed})
                        if ok and changed:break
                    else:
                        for k,v in m.named_parameters():v.copy_(before[k])
                    detail["trials"]=trials
                return detail
            try:
                outcome=actual_step_transaction(m,opt,g,propose,protect,
                    lambda:measure(m,batch),lambda v:fit_gate(initial,before_fit,v,before_fit["current"]))
            except ValueError as exc:
                if str(exc)!="R65G_ROUNDED_RESIDUAL":raise
                outcome={"accepted":False,"fit":before_fit,"protection":{"rejection":str(exc)}}
            selected=detail.get("trials",[{"scale":0.}])[-1]["scale"] if outcome["accepted"] else 0.
            ceiling=survive.survive_arcus_ceiling(ceiling,outcome["accepted"],selected)
            if outcome["accepted"]:coeff=next_coeff
            observations.append({"ordinal":step,"batch":c.batch_digest(*batch),"outcome":outcome,
                                 "ceiling_next":ceiling,"layer_coefficients":coeff})
        if arm=="P01C_STATIC":
            need(all(torch.equal(v,anchor[k]) for k,v in m.named_parameters() if k not in names),
                 "R65G_STATIC_FROZEN")
        accepted=sum(x["outcome"]["accepted"] for x in observations)
        child_state={"model":dict(m.state_dict()),"optimizer":opt.state_dict(),
                     "python_rng":random.getstate(),"torch_rng":torch.get_rng_state(),
                     "batch_rng":g.get_state(),"method":{"layer_coefficients":coeff,"ceiling":ceiling,
                     "proposal_cursor":STEPS,"accepted":accepted}}
        identity={"plan":plan["sha256"],"parent":parent,"source_manifest":manifest,"arm":arm}
        custody=save_research_state(work,arm,identity,child_state)
        if maps:
            custody["maps"]={k:save_research_state(work,arm+"-"+k,identity,v) for k,v in maps.items()}
            custody["anchor"]=save_research_state(work,arm+"-anchor",identity,anchor)
        results.append({"arm":arm,"accepted":accepted,"rejected":STEPS-accepted,
                        "memory_gradient_evaluations":8*STEPS,"importance_gradient_evaluations":importance_evals,
                        "trainable_parameters":sum(v.numel() for v in m.parameters() if v.requires_grad),
                        "observations":observations,"custody":custody,
                        **({"g66_exact_inheritance":inherited_info} if r8_custody else {}),
                        "cpu_ns_including_setup_custody":time.process_time_ns()-started})
        # No final-exam values inform training or coefficient selection.
        del m,opt
    baseline={k:scores(teacher,k) for k in ("held","anchor")}
    for row in results:
        # Reopen the sealed state from disk rather than evaluate a live branch.
        meta=json.loads((work/(row["arm"]+".json")).read_bytes())
        raw=gzip.decompress((work/(row["arm"]+".bin.gz")).read_bytes())
        need(p.verify(meta) and meta["sha256"]==row["custody"]["manifest"]
             and p.digest(raw)==meta["payload_sha256"],"R65G_EXAM_ARCHIVE")
        saved=p.unpack(meta["tree"],raw)
        child,_=n.load_checkpoint(PARENT,expected_sha256=parent)
        child.load_state_dict(saved["model"],strict=True)
        measured={k:scores(child,k) for k in baseline}
        need(all(math.isfinite(x) and x>0 for v in measured.values() for x in v),
             "R65G_EXAM_FINITE")
        row["historical_exam"]=measured
        row["retention_pass"]=all(y<=x*(1+RISK) for x,y in zip(baseline["anchor"],measured["anchor"]))
        row["new_held_gain"]=(math.fsum(baseline["held"])-math.fsum(measured["held"]))/math.fsum(baseline["held"])
        row["numeric_gate"]=n.promotion_gate(
            candidate_loss=math.fsum(measured["held"])/len(measured["held"]),
            incumbent_loss=math.fsum(baseline["held"])/len(baseline["held"]),
            candidate_anchor_loss=math.fsum(measured["anchor"])/len(measured["anchor"]),
            incumbent_anchor_loss=math.fsum(baseline["anchor"])/len(baseline["anchor"]))
    need(c.filehash(PARENT)==parent,"R65G_PARENT_CHANGED")
    result=lane.sealed({"schema":"janus.native.r65g.matched.result.v1","plan":plan["sha256"],
                        "parent":parent,"source_manifest":manifest,"paired_batches":pair_hashes,
                        "runtime":c.fingerprint(),"parent_runtime_binding":runtime_binding,
                        "baseline":baseline,"arms":results,
                        "gradient_updates_new":sum(v["accepted"] for v in results),
                        "status":"MATCHED_RESEARCH_COMPLETE__INDEPENDENT_EXAM_HOLD",
                        "independent_exam":False,"production_promotion":False,"authority":False})
    c.atomic(work/"result.json",p.canonical(result)+b"\n")
    return result


def execute_if_admitted():
    import os
    import json
    import tempfile
    evidence=preflight()
    if evidence["status"]!="AGENT_DIAGNOSTIC_PASS__NATIVE_RESEARCH_PLAN_REQUIRED":
        return evidence
    need(os.environ.get("GITHUB_ACTIONS")=="true"
         and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
         and os.environ.get("GITHUB_JOB")=="native","R65G_EXECUTION_SCOPE")
    if not PLAN.is_file():return {"status":"HOLD_NATIVE_PLAN_NOT_PUBLISHED","authority":False}
    plan=lane.published(PLAN)
    parent=lane.published(NATIVE_STATE)["checkpoint_sha256"]
    checked_plan(plan,evidence,parent)
    dest=RESULTS/parent/plan["sha256"]
    if (dest/"result.json").is_file():
        result=lane.published(dest/"result.json");lane.verify(result)
        need(result["parent"]==parent and result["plan"]==plan["sha256"],"R65G_RESULT_BIND")
        return {"status":"EXISTING_RESEARCH__NO_REPEAT","result":result["sha256"],"authority":False}
    need(not dest.exists(),"R65G_PARTIAL_RESULT_HOLD")
    with tempfile.TemporaryDirectory(prefix="r65g-",dir="runtime") as tmp:
        work=Path(tmp)/"research"
        result=run_matched(plan,evidence,work)
        # Do not retain a duplicate parent archive.
        import shutil
        shutil.rmtree(work/"source")
        need(sum(x.stat().st_size for x in work.iterdir())<=48*1024*1024,"R65G_ARCHIVE_BUDGET")
        dest.parent.mkdir(parents=True,exist_ok=True)
        work.rename(dest)
    Path("runtime/r65g-persist-path.txt").write_text(dest.as_posix()+"\n")
    return {"status":result["status"],"result":result["sha256"],"authority":False}


if __name__ == "__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    print("R65G_PREFLIGHT",json.dumps(execute_if_admitted() if args.execute else preflight(),
                                      sort_keys=True,allow_nan=False),flush=True)
