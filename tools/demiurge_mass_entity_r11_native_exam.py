"""R1.1: native checkpoint derivatives for original resident identities.
Bounded read-only experiment; not autonomous dispatch or production admission.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, random, resource, sys, time
from pathlib import Path
import torch
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.train_registry import (load_checkpoint, save_checkpoint, tokens,
    batch_from, eval_loss, promotion_gate, sha256_file)
from janus_model.eval_contract import DEFAULT_ANCHOR, contract_identity
from tools import demiurge_scout_swarm as scout

TIERS=(1,2,4,8,17)
STEPS=8
TRAIN_BATCH=4
RSS_LIMIT_KIB=3*1024*1024
TIME_LIMIT=900
SEED=1337

def digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode()+b"\0")
        h.update(bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()

def rss():
    return int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS:")))

def require(ok,reason):
    if not ok: raise RuntimeError(reason)

def train(model,stream,aid,start):
    seed=int.from_bytes(hashlib.sha256(aid.encode()).digest()[:4],"big") & 0x7fffffff
    random.seed(seed);torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed)
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    losses=[]
    for _ in range(STEPS):
        require(rss()<RSS_LIMIT_KIB and time.monotonic()-start<TIME_LIMIT,"RESOURCE_HOLD")
        x,y=batch_from(stream,TRAIN_BATCH,model.config.context_length,g)
        opt.zero_grad(set_to_none=True);_,loss=model(x,y)
        require(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses

def main():
    p=argparse.ArgumentParser();p.add_argument("--corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","RUNNER_BOUNDARY")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    report={"schema":"janus.mass_entity.r11.native_population.v1","run_id":os.getenv("GITHUB_RUN_ID"),
        "control_sha":os.getenv("GITHUB_SHA"),"status":"HOLD","scope":"ORIGINAL_SCOUT_IDENTITIES_NATIVE_CHECKPOINT_DERIVATIVES",
        "production_promotion":False,"gs_measured":False,"gs_delta":None,"provider_calls":0,
        "steps_per_agent_per_arm":STEPS,"max_original_cohort":17,"hardware_limit_reached":False,
        "concurrent_gradient_execution":False,"tiers":[],"agents":[]}
    start=time.monotonic()
    try:
        manifest=json.loads((a.corpus/"corpus_manifest.json").read_text())
        require(manifest.get("eye_exclusions_enforced") is True and manifest.get("keymaster_contributor_count")==8,"CORPUS_FIREWALL")
        require(manifest.get("anchor_is_training_source") is False,"ANCHOR_FIREWALL")
        contract=contract_identity(seed=SEED)
        require(manifest.get("evaluation_contract_sha256")==contract["contract_sha256"],"EVAL_CONTRACT")
        stream=tokens(a.corpus/"train.txt");hold=tokens(a.corpus/"holdout.txt");anchor=tokens(DEFAULT_ANCHOR)
        parent=preflight(PROMOTED);original,_=load_checkpoint(PROMOTED);original.eval()
        origin_weights=digest(original)
        report.update(parent_checkpoint_sha256=parent,parent_tensor_sha256=origin_weights,
            corpus_source_sha=manifest["source_commit"],corpus_source_digest=manifest["source_digest"],
            train_sha256=sha256_file(a.corpus/"train.txt"),holdout_sha256=sha256_file(a.corpus/"holdout.txt"),
            evaluation_contract=contract,contributors=manifest["keymaster_contributors"])
        ids=list(scout.agent_map())
        require(len(ids)==17 and len(set(ids))==17,"ORIGINAL_COHORT")
        lineage={}
        for aid in ids:
            old=scout.load_previous_agent_state(aid)
            require(old is not None and old.get("agent_id")==aid,"MISSING_AGENT_LINEAGE:"+aid)
            lineage[aid]=scout.canonical_hash(old)
        def evaluate(m):
            return (eval_loss(m,hold,contract["adaptive"]["batches"],contract["adaptive"]["batch_size"],contract["adaptive"]["seed"]),
                eval_loss(m,anchor,contract["anchor"]["batches"],contract["anchor"]["batch_size"],contract["anchor"]["seed"]))
        base=evaluate(original);report["incumbent_losses"]={"adaptive":base[0],"anchor":base[1]}
        # Matched baseline: independent checkpoint load and actual gradient updates per original resident.
        baseline={}
        for aid in ids:
            t=time.monotonic();m,_=load_checkpoint(PROMOTED);losses=train(m,stream,aid,start)
            baseline[aid]={"tensor_sha256":digest(m),"seconds":time.monotonic()-t,"losses":losses}
            require(baseline[aid]["tensor_sha256"]!=origin_weights,"NO_GRADIENT_UPDATE")
            del m
        resident={}; previous=0
        for n in TIERS:
            require(rss()<RSS_LIMIT_KIB and time.monotonic()-start<TIME_LIMIT,"CAPACITY_RESOURCE_HOLD")
            tick=time.monotonic()
            for aid in ids[previous:n]:
                resident[aid]=copy.deepcopy(original)
                require(rss()<RSS_LIMIT_KIB,"CAPACITY_MEMORY_HOLD")
            residency_rss=rss();batch_rows=[]
            for aid in ids[previous:n]:
                m=resident[aid];losses=train(m,stream,aid,start);h=digest(m)
                require(h==baseline[aid]["tensor_sha256"],"TRAINING_PARITY_HOLD:"+aid)
                batch_rows.append((aid,h,losses))
            elapsed=time.monotonic()-tick
            report["tiers"].append({"resident_population":n,"new_agents_trained":n-previous,
                "rss_kib":residency_rss,"batch_seconds":elapsed,
                "matched_baseline_seconds":sum(baseline[x]["seconds"] for x in ids[previous:n]),
                "weights_parity":True,"parallel_gradient_updates":False})
            for aid,h,losses in batch_rows:
                m=resident[aid];cand=evaluate(m)
                gate=promotion_gate(candidate_loss=cand[0],incumbent_loss=base[0],
                    candidate_anchor_loss=cand[1],incumbent_anchor_loss=base[1])
                path=out/"weights"/(aid+".pt")
                save_checkpoint(path,m,{"parent_checkpoint_sha256":parent,"resident_id":aid,
                    "prior_biography_sha256":lineage[aid],"candidate_only":True})
                ph=sha256_file(path);restored,_=load_checkpoint(path,expected_sha256=ph)
                require(digest(restored)==h,"CHECKPOINT_RESTORE_PARITY_HOLD")
                del restored
                report["agents"].append({"resident_id":aid,"prior_biography_sha256":lineage[aid],
                    "parent_tensor_sha256":origin_weights,"candidate_tensor_sha256":h,
                    "checkpoint_sha256":ph,"gradient_steps":STEPS,"baseline_candidate_parity":True,
                    "train_losses":losses,"adaptive_loss":cand[0],"anchor_loss":cand[1],
                    "native_promotion_gate":gate,"production_admitted":False,"gs":None})
            previous=n
            print("MASS_ENTITY_NATIVE_TIER "+json.dumps(report["tiers"][-1]),flush=True)
        require(digest(original)==origin_weights and preflight(PROMOTED)==parent,"INCUMBENT_MUTATION")
        require(len({r["candidate_tensor_sha256"] for r in report["agents"]})==len(ids),"CANDIDATE_COLLAPSE")
        report.update(status="NATIVE_CANDIDATE_POPULATION_MEASURED__GS_AND_FULL_SYMBIOSIS_HOLD",
            max_tested_resident_population=len(resident),unique_updated_weight_sets=len(ids),
            candidate_gradient_updates=len(ids)*STEPS,baseline_gradient_updates=len(ids)*STEPS,
            native_gate_pass_count=sum(bool(r["native_promotion_gate"]["promote"]) for r in report["agents"]),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception as exc:
        report["error"]=scout.scrub(f"{type(exc).__name__}:{exc}")[:500]
        raise
    finally:
        report["elapsed_seconds"]=time.monotonic()-start
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("MASS_ENTITY_NATIVE_REPORT "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__": main()
