"""JANUS registry assimilation R1: bounded continuation of the real G66 lineage.

Five-axis research exam, no production promotion or candidate-67 modification.
All training and answer targets are source-bound real registry bytes/JSON values.
The archive is a research descendant of the original NIMB parent, not a new organism.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from janus_model import corpus, train_registry as n
from janus_model.model import JanusTinyTransformer, parameter_count
from janus_model.extensions import native_continuity as c, native_portable as p, generation67_proof as g67
from tools import maat_g67_parent_r1 as custody
from tools.arcus_elastic_context import plan_context
from tools.conductor_live_experience_train_r1 import elastic_parent

OUT = Path("runtime/registry-assimilation-r1")
REG = Path("runtime/registry-assimilation-source")
STEPS = 24
NEW_CONTEXT_CAP = 256
LR = 7.5e-6
RISK = .0005
SEED = 671316


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, obj):
    c.atomic(path, p.canonical(obj) + b"\n")


def protection_scope():
    need(os.getenv("GITHUB_ACTIONS") == "true"
         and os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
         and os.getenv("GITHUB_REF") == "refs/heads/main", "ASSIMILATION_SCOPE")
    need(not OUT.exists(), "ASSIMILATION_OUTPUT_ALREADY_EXISTS")
    OUT.mkdir(parents=True)
    return g67.load_protocol()


def restore_parent(plan):
    """Reuse exact NIMB archived state and prior G67 parent custody contract."""
    baseline = plan["baseline"]
    old = custody.read_bound(custody.HISTORICAL, custody.HISTORICAL_BLOB, 2_000_000)
    trained = custody.read_bound(custody.TRAINING, custody.TRAINING_BLOB, 2_000_000)
    wrapper = custody.read_bound(custody.SOURCE/"latest.json", custody.STATE_BLOB, c.MAX_FILE)
    rec = custody.read_bound(custody.SOURCE/"latest-receipt.json", custody.RECEIPT_BLOB, 1_000_000)
    ident = wrapper["manifest"]["identity"]
    need(p.verify(rec) and p.verify(old) and rec["sha256"] == custody.RECEIPT
         and rec["manifest_sha256"] == custody.MANIFEST and rec["payload_sha256"] == custody.PAYLOAD
         and old["source_manifest"] == custody.MANIFEST and old["source_payload"] == custody.PAYLOAD
         and old["parent_checkpoint_sha256"] == baseline["checkpoint_sha256"]
         and trained["candidate_checkpoint_sha256"] == baseline["checkpoint_sha256"]
         and trained["continuity"]["receipt"] == rec and trained["status"] == "PROMOTED",
         "ASSIMILATION_PARENT_PROVENANCE")
    c.configure()
    parent, _ = n.load_checkpoint(baseline["checkpoint_path"], expected_sha256=baseline["checkpoint_sha256"])
    state, m = c.read(custody.SOURCE, ident, custody.MANIFEST)
    need(ident["config"] == parent.config.to_dict() == baseline["configuration"]
         and m["step"] == 24 and rec["step"] == 24
         and all(torch.equal(v, state["model"][k]) for k,v in parent.state_dict().items())
         and p.digest(p.canonical(state["trace"])) == rec["trace_sha256"], "ASSIMILATION_PARENT_TENSORS")
    opt = torch.optim.AdamW(parent.parameters(), lr=ident["lr"], weight_decay=.01)
    gen = torch.Generator()
    c.restore(custody.SOURCE, ident, custody.MANIFEST, parent, opt, gen)
    need(custody.bind(opt.state_dict()) == custody.bind(state["optimizer"])
         and all(v["step"].item() == 24 for v in opt.state.values())
         and random.getstate() == state["python_rng"]
         and torch.equal(torch.get_rng_state(), state["torch_rng"])
         and torch.equal(gen.get_state(), state["batch_rng"]), "ASSIMILATION_PARENT_RESTORE")
    return parent, opt, gen


def source_data():
    """Actual hash split, known offered sources are replay *material*, not learned facts."""
    manifest = json.loads(Path("janus_model/state/LAST_CORPUS_MANIFEST.json").read_text())
    offered = {r["sha256"] for r in manifest["records"] if r["split"] == "train"}
    fresh, replay, protected, semantic_holdout = [], [], [], []
    seen = set()
    count = total = 0
    # Read the original EYE-approved source iterator, not arbitrary local files.
    for path in corpus.iter_source_files(REG):
        if path.is_symlink():
            continue
        rel = path.relative_to(REG).as_posix()
        # Preserve protocol and exam data outside the new study.
        if any(s in rel.casefold() for s in ("generation67", "generation_67", "g67-", "g67_", "g67/", "g67-custody")):
            continue
        raw = path.read_bytes()
        count += 1
        total += len(raw)
        h = sha(raw)
        if h in seen:
            continue
        seen.add(h)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if corpus.scrub(text) != text or len(raw) < NEW_CONTEXT_CAP + 1:
            continue
        row = {"path": rel, "sha256": h, "raw": raw, "fact": None}
        held = int(h[:8],16) % 10 == 0
        if path.suffix.lower() == ".json":
            try:
                obj = json.loads(text)
            except (ValueError, RecursionError):
                obj = None
            # Deterministic extraction of actual top-level fields. Neither key
            # nor target is invented; only the serialization is normalized.
            if isinstance(obj, dict):
                for k,v in sorted(obj.items()):
                    if not isinstance(k,str) or corpus.SECRETISH.search(k):
                        continue
                    if v is None or type(v) not in (str,int,float,bool):
                        continue
                    if type(v) is float and not math.isfinite(v):
                        continue
                    prefix = ("Source: " + rel + "\nField: " + json.dumps(k,ensure_ascii=False) + "\nValue: ").encode()
                    target = (json.dumps(v,ensure_ascii=False,allow_nan=False) + "\n").encode()
                    if len(prefix) + len(target) <= NEW_CONTEXT_CAP and 2 <= len(target) <= 48:
                        row["fact"] = (prefix,target)
                        break
        if held:
            if len(protected) < 24:
                protected.append(row)
            if row["fact"] and len(semantic_holdout) < 12:
                semantic_holdout.append(row)
        elif h in offered:
            if len(replay) < 24:
                replay.append(row)
        elif len(fresh) < 48 and row["fact"]:
            fresh.append(row)
    # We deliberately require distinct real rows. Never fill a deficit with synthetic files.
    need(len(fresh) >= STEPS and len(replay) >= STEPS and len(protected) >= 12
         and len(semantic_holdout) >= 8, "ASSIMILATION_REAL_SOURCE_COHORT_HOLD")
    rng = random.Random(SEED)
    for rows in (fresh,replay,protected,semantic_holdout):
        rng.shuffle(rows)
    fresh, replay = fresh[:STEPS], replay[:STEPS]
    protected, semantic_holdout = protected[:12], semantic_holdout[:8]
    all_rows = fresh+replay+protected+semantic_holdout
    need(not ({x["sha256"] for x in fresh+replay} & {x["sha256"] for x in protected+semantic_holdout}),
         "ASSIMILATION_SPLIT_LEAK")
    return fresh,replay,protected,semantic_holdout,{"source_files":count,"source_bytes":total,
        "unique_source_hashes":len(seen),"training_fresh_sources":len(fresh),"replay_offered_sources":len(replay),
        "protection_sources":len(protected),"semantic_holdout_sources":len(semantic_holdout),
        "registry_commit":subprocess.check_output(["git","-C",str(REG),"rev-parse","HEAD"],text=True).strip()}


def pair(row, ctx, gen):
    raw = row["raw"]
    start = int(torch.randint(0, len(raw)-ctx, (1,), generator=gen).item())
    t = torch.tensor(list(raw[start:start+ctx+1]), dtype=torch.long)
    return t[:-1][None,:], t[1:][None,:], {
        "path":row["path"],"source_sha256":row["sha256"],"offset":start,
        "bytes":ctx+1,"window_sha256":sha(raw[start:start+ctx+1])}


def fact_pair(row):
    prompt, target = row["fact"]
    t = torch.tensor(list(prompt+target),dtype=torch.long)
    x,y = t[:-1][None,:],t[1:][None,:].clone()
    y[:,:len(prompt)-1] = -100
    return x,y,{"path":row["path"],"source_sha256":row["sha256"],
        "prompt_sha256":sha(prompt),"literal_value_sha256":sha(target),"target_bytes":len(target),
        "kind":"EXTRACTIVE_JSON_FIELD_FROM_REAL_SOURCE"}


@torch.no_grad()
def widen(parent, old_opt, probe, target):
    """Preserve exact inherited tensor slices; widen FFN, extending positions via ARCUS."""
    old_ctx = parent.config.context_length
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        extended, migration = elastic_parent(parent, probe, target)
        cfg = replace(extended.config,ff_mult=min(8,2*extended.config.ff_mult))
        child = JanusTinyTransformer(cfg)
        sd = child.state_dict()
        original = extended.state_dict()
        for name,v in original.items():
            dst = sd[name]
            if dst.shape == v.shape:
                dst.copy_(v)
            elif name.endswith("linear1.weight") or name.endswith("linear1.bias"):
                dst[:v.shape[0]].copy_(v)
            elif name.endswith("linear2.weight"):
                dst.zero_()
                dst[:,:v.shape[1]].copy_(v)
            else:
                raise ValueError("ASSIMILATION_UNKNOWN_GROWTH:"+name)
        child.load_state_dict(sd,strict=True)
    # Prove the inherited prefix is bit-exact before the first gradient.
    for name,v in parent.state_dict().items():
        dst = child.state_dict()[name]
        slices = tuple(slice(0,k) for k in v.shape)
        need(torch.equal(v,dst[slices]),"ASSIMILATION_LOST_PARENT_TENSOR:"+name)
    need(child.token.weight is child.lm_head.weight,"ASSIMILATION_TIE")
    parent.eval();child.eval()
    a,_ = parent(probe);b,_ = child(probe)
    delta=float((a-b).abs().max().item())
    need(torch.allclose(a,b,rtol=1e-5,atol=1e-5),"ASSIMILATION_GROWTH_PREFIX")
    new_opt = torch.optim.AdamW(child.parameters(),lr=LR,weight_decay=.01)
    old_named = dict(parent.named_parameters())
    # Per-parameter AdamW steps and moment values are migrated, not reset.
    # Newly created dimensions begin with zero moments; the tensor step is shared.
    for name,param in child.named_parameters():
        old = old_named[name]
        src = old_opt.state[old]
        dst = {"step": src["step"].clone()}
        for key in ("exp_avg","exp_avg_sq"):
            d=torch.zeros_like(param)
            slices=tuple(slice(0,k) for k in old.shape)
            d[slices].copy_(src[key])
            need(torch.equal(d[slices],src[key]),"ASSIMILATION_OPTIMIZER_PREFIX")
            dst[key]=d
        new_opt.state[param]=dst
    return child,new_opt,{"arcus":migration,"old_context":old_ctx,"new_context":target,
        "old_ff_mult":parent.config.ff_mult,"new_ff_mult":child.config.ff_mult,
        "old_parameters":parameter_count(parent),"new_parameters":parameter_count(child),
        "prefix_logit_max_abs_delta":delta,"exact_inherited_tensor_slices":True,
        "adamw_moments_prefix_exact":True,"adamw_steps_inherited":24,"new_dimensions_zero_moments":True}


@torch.no_grad()
def measure(model, windows, facts, anchor):
    model.eval()
    groups={}
    for x,y,m in windows:
        _,loss=model(x,y)
        groups[m["source_sha256"]]=float(loss)
    values=[]
    for x,y,m in facts:
        logits,loss=model(x,y)
        keep=y!=-100
        values.append({"source_sha256":m["source_sha256"],"nll":float(loss),
            "target_tokens":int(keep.sum()),"exact_teacher_forced":bool(torch.equal(logits.argmax(-1)[keep],y[keep]))})
    # Existing frozen anchor uses original context; exact same rows and seeds.
    anchor_losses=[]
    for x,y in anchor:
        _,loss=model(x,y)
        anchor_losses.append(float(loss))
    return {"protected_groups":groups,"anchor_nll":sum(anchor_losses)/len(anchor_losses),
        "semantic_nll":sum(v["nll"] for v in values)/len(values),
        "semantic_exact_teacher_forced":sum(v["exact_teacher_forced"] for v in values),
        "semantic_rows":values}


def run():
    plan=protection_scope()
    parent,old_opt,g=restore_parent(plan)
    fresh,replay,protected,semantic_holdout,inventory=source_data()
    old_context=parent.config.context_length
    probe=pair(protected[0],old_context,torch.Generator().manual_seed(SEED))[0]
    context_decision=plan_context(old_context,[min(len(x["raw"])-1,NEW_CONTEXT_CAP) for x in fresh],
        attention_pairs=NEW_CONTEXT_CAP**2,checkpoint_limit=8192)
    child,opt,migration=widen(parent,old_opt,probe,context_decision["chosen"])
    target=child.config.context_length
    need(target>old_context and parameter_count(child)>parameter_count(parent),"ASSIMILATION_GROWTH_NOT_EXERCISED")
    fixed=torch.Generator().manual_seed(SEED+1)
    protected_batch=[pair(r,old_context,fixed) for r in protected]
    semantic_batch=[fact_pair(r) for r in semantic_holdout]
    # Use the exact original common context for protected semantic comparisons.
    semantic_batch=[(x,y,m) for x,y,m in semantic_batch if x.shape[1]<=old_context]
    if len(semantic_batch)<4:
        # Select only actually present short fields; do not truncate the targets.
        raise ValueError("ASSIMILATION_SHORT_SEMANTIC_EXAM_HOLD")
    anchor_stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor_gen=torch.Generator().manual_seed(n.EVAL_ANCHOR_SEED if hasattr(n,"EVAL_ANCHOR_SEED") else 1366)
    anchor_batches=[n.batch_from(anchor_stream,8,old_context,anchor_gen) for _ in range(24)]
    before=measure(parent,protected_batch,semantic_batch,anchor_batches)
    initial=measure(child,protected_batch,semantic_batch,anchor_batches)
    need(max(abs(initial["protected_groups"][k]-v) for k,v in before["protected_groups"].items())<1e-5,
         "ASSIMILATION_INITIAL_PROTECTED_DRIFT")
    trace=[];exposure=[]
    parent.eval()
    for i in range(STEPS):
        # Exactly one distinct fresh document and one distinct replay root per update.
        x,y,raw_meta=pair(fresh[i],target,g)
        rx,ry,replay_meta=pair(replay[i],old_context,g)
        sx,sy,semantic_meta=fact_pair(fresh[i])
        child.train()
        logits,raw_loss=child(x,y)
        sem_logits,sem_loss=child(sx,sy)
        with torch.no_grad():
            teacher,_=parent(rx)
        student,replay_nll=child(rx,ry)
        kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
        loss=.55*raw_loss+.20*sem_loss+.15*replay_nll+.10*kl
        need(bool(torch.isfinite(sem_logits).all() and torch.isfinite(student).all()),"ASSIMILATION_NONFINITE")
        value=n.maat_guarded_step(child,opt,logits,loss,i+1)
        bh=sha(p.canonical([c.batch_digest(x,y),c.batch_digest(rx,ry),c.batch_digest(sx,sy)]))
        trace.append({"step":i+1,"batch_sha256":bh,"loss_hex":float(value).hex()})
        exposure.append({"step":i+1,"fresh":raw_meta,"replay":replay_meta,"semantic":semantic_meta,"batch_sha256":bh,
                         "loss":value,"raw_nll":float(raw_loss.detach()),"semantic_nll":float(sem_loss.detach()),
                         "replay_nll":float(replay_nll.detach()),"parent_kl":float(kl.detach())})
        print("REGISTRY_ASSIMILATION_STEP",i+1,"LOSS",round(value,6),flush=True)
    after=measure(child,protected_batch,semantic_batch,anchor_batches)
    regressions={k:(after["protected_groups"][k]/v-1) for k,v in before["protected_groups"].items()}
    anchor_delta=after["anchor_nll"]/before["anchor_nll"]-1
    semantic_gain=1-after["semantic_nll"]/before["semantic_nll"]
    no_lost=all(not b["exact_teacher_forced"] or a["exact_teacher_forced"]
        for b,a in zip(before["semantic_rows"],after["semantic_rows"]))
    retained=all(v<=RISK for v in regressions.values()) and anchor_delta<=RISK
    protected_pass=retained and no_lost
    local_gain=semantic_gain>=RISK and protected_pass
    # Preserve the expanded lineage, including AdamW/RNG/sampler, in the original portable codec.
    write(OUT/"gradient-exposure.json",exposure)
    ident={"parent":plan["baseline"]["checkpoint_sha256"],"registry_commit":inventory["registry_commit"],
        "train":sha(p.canonical(exposure)),"config":child.config.to_dict(),"steps":STEPS,
        "optimizer_step_offset":24,"lr":LR,"runtime":c.fingerprint(),"research_only":True}
    sealed=c.save(OUT/"continuity",ident,child,opt,g,trace)
    n.save_checkpoint(OUT/"research-candidate.pt",child,{"scope":"REGISTRY_ASSIMILATION_R1_RESEARCH_ONLY",
        "parent_checkpoint_sha256":ident["parent"],"continuity_sha256":sealed["sha256"],"production_authority":False})
    need(all(v["step"].item()==24+STEPS for v in opt.state.values()),"ASSIMILATION_OPTIMIZER_STEPS")
    need(c.filehash(plan["baseline"]["checkpoint_path"])==ident["parent"],"ASSIMILATION_WORKING_PARENT_CHANGED")
    report=p.seal({"schema":"janus.registry.assimilation.r1","status":"LOCAL_GAIN_REVIEW_REQUIRED" if local_gain else "LOCAL_HOLD_OR_REGRESSION",
        "source":inventory,"parent":ident["parent"],"migration":migration,"context_decision":context_decision,
        "gradient_updates":STEPS,"optimizer_step":24+STEPS,"fresh_unique_gradient_sources":len({r["fresh"]["source_sha256"] for r in exposure}),
        "replay_unique_gradient_sources":len({r["replay"]["source_sha256"] for r in exposure}),
        "semantic_unique_gradient_sources":len({r["semantic"]["source_sha256"] for r in exposure}),
        "actual_fresh_payload_bytes":sum(r["fresh"]["bytes"] for r in exposure),
        "exposure_sha256":c.filehash(OUT/"gradient-exposure.json"),
        "before":before,"initial_expanded":initial,"after":after,"protected_relative_regressions":regressions,
        "anchor_relative_regression":anchor_delta,"semantic_relative_nll_gain":semantic_gain,
        "retention_local_pass":protected_pass,"meaningful_semantic_local_gain":local_gain,
        "functional_application_proved":False,"semantic_exam_scope":"HELDOUT_REAL_JSON_FIELD_LIKELIHOOD_NOT_INDEPENDENT_APPLICATION",
        "checkpoint_sha256":c.filehash(OUT/"research-candidate.pt"),"continuity":sealed,
        "run":os.getenv("GITHUB_RUN_ID"),"code_commit":os.getenv("GITHUB_SHA"),
        "production_authority":False,"independent_exam":False,"promotion_count_delta":0,"gs_delta":0})
    write(OUT/"result.json",report)
    print("REGISTRY_ASSIMILATION_RESULT="+json.dumps(report,sort_keys=True,allow_nan=False),flush=True)


if __name__ == "__main__":
    run()
