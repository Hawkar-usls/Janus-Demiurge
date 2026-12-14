"""R1.2: bounded neural descendants, actual SPAWNCH trajectory and Kenshi handoff.
Research candidates only. Shared frozen checkpoint + individual trainable final norm.
Resident count is not simultaneous execution count. No fabricated GS.
"""
import argparse, concurrent.futures, copy, hashlib, json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import torch
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.train_registry import load_checkpoint, tokens, batch_from, eval_loss, promotion_gate, sha256_file
from janus_model.eval_contract import DEFAULT_ANCHOR, contract_identity
from janus_model.extensions.native_continuity import configure, atomic

TIERS=(32,64,128,256)
STEPS=2
MAX_WALL=900
MAX_WORKER_RSS=1250*1024
MAX_MAIN_RSS=650*1024
C={}
def require(ok,reason):
    if not ok: raise RuntimeError(reason)
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def tensorhash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b"\0")
        h.update(bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()
def rss():return int(next(x.split()[1] for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmRSS:")))
def evaluate(m):
    con=C["contract"]
    return (eval_loss(m,C["hold"],con["adaptive"]["batches"],con["adaptive"]["batch_size"],con["adaptive"]["seed"]),
            eval_loss(m,C["anchor"],con["anchor"]["batches"],con["anchor"]["batch_size"],con["anchor"]["seed"]))
def init_worker(corpus,archive):
    configure()
    corpus=Path(corpus);archive=Path(archive)
    manifest=json.loads((corpus/"corpus_manifest.json").read_text())
    contract=contract_identity(seed=1337)
    require(manifest["evaluation_contract_sha256"]==contract["contract_sha256"] and manifest["eye_exclusions_enforced"] and manifest["keymaster_contributor_count"]==8,"CORPUS")
    require(manifest["anchor_is_training_source"] is False,"ANCHOR_FIREWALL")
    packs={}
    for x in manifest["keymaster_contributors"]:
        p=corpus.parent/"keymaster"/"packs"/(x["id"]+".txt")
        require(sha256_file(p)==x["training_pack_sha256"],"PACK_HASH")
        packs[x["id"]]=tokens(p)
    C.update(archive=archive,contract=contract,hold=tokens(corpus/"holdout.txt"),anchor=tokens(DEFAULT_ANCHOR),
             packs=packs,cache={},manifest=manifest)
def parent_model(spec):
    key=spec["parent_sha"]
    if key not in C["cache"]:
        path=Path(spec["parent_path"]);m,_=load_checkpoint(path,expected_sha256=key);m.eval()
        C["cache"][key]=(m,evaluate(m),tensorhash(m))
    return C["cache"][key]
def work(spec):
    started=time.monotonic_ns()
    require(rss()<MAX_WORKER_RSS,"WORKER_RSS")
    frozen,base,parent_tensor=parent_model(spec)
    m=copy.deepcopy(frozen);m.train()
    params={k:p for k,p in m.named_parameters() if k in {"norm.weight","norm.bias"}}
    require(set(params)=={"norm.weight","norm.bias"},"NORM_ADAPTER")
    for k,p in m.named_parameters():p.requires_grad_(k in params)
    seed=int(sha(spec["agent_id"].encode())[:8],16)&0x7fffffff
    random.seed(seed);torch.manual_seed(seed);g=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(list(params.values()),lr=2e-4,weight_decay=0)
    grad=[];losses=[]
    train_start=time.monotonic_ns()
    for _ in range(STEPS):
        x,y=batch_from(C["packs"][spec["pack_id"]],4,m.config.context_length,g)
        opt.zero_grad(set_to_none=True);_,loss=m(x,y)
        require(bool(torch.isfinite(loss)),"LOSS")
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0))
        require(math.isfinite(norm) and norm>0,"GRAD")
        opt.step();grad.append(norm);losses.append(float(loss.detach()))
    train_end=time.monotonic_ns()
    adapter={k:p.detach().tolist() for k,p in params.items()}
    require(any(not torch.equal(p.detach(),dict(frozen.named_parameters())[k].detach()) for k,p in params.items()),"NO_UPDATE")
    m.eval();cand=evaluate(m)
    gate=promotion_gate(candidate_loss=cand[0],incumbent_loss=base[0],candidate_anchor_loss=cand[1],incumbent_anchor_loss=base[1])
    rebuilt=copy.deepcopy(frozen)
    with torch.no_grad():
        for k,v in adapter.items():dict(rebuilt.named_parameters())[k].copy_(torch.tensor(v))
    h=tensorhash(m)
    require(tensorhash(rebuilt)==h and tensorhash(frozen)==parent_tensor,"RESTORE_OR_PARENT_MUTATION")
    require(rss()<MAX_WORKER_RSS,"WORKER_RSS_AFTER")
    return {"agent_id":spec["agent_id"],"parent_sha":spec["parent_sha"],"pack_id":spec["pack_id"],
        "pack_sha":spec["pack_sha"],"adapter":adapter,"adapter_sha256":sha(canonical(adapter)),
        "candidate_tensor_sha256":h,"parent_tensor_sha256":parent_tensor,"train_steps":STEPS,
        "train_losses":losses,"gradient_norms":grad,"adaptive_before":base[0],"anchor_before":base[1],
        "adaptive_after":cand[0],"anchor_after":cand[1],"native_gate":gate,
        "production_admitted":False,"gs":None,"pid":os.getpid(),"started_ns":started,
        "gradient_started_ns":train_start,"gradient_ended_ns":train_end,"ended_ns":time.monotonic_ns(),"rss_kib":rss()}
def core(row):return {k:v for k,v in row.items() if k not in {"pid","started_ns","gradient_started_ns","gradient_ended_ns","ended_ns","rss_kib"}}
def overlap(rows):
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a["pid"]!=b["pid"] and max(a["gradient_started_ns"],b["gradient_started_ns"])<min(a["gradient_ended_ns"],b["gradient_ended_ns"]):return True
    return False
def main():
    p=argparse.ArgumentParser()
    for arg in ("corpus","archive","spawnch","ancestral","swarm","out"):p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","RUNNER")
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();report={"schema":"janus.mass_entity.r12.neural_swarm.v1","status":"HOLD","run_id":os.getenv("GITHUB_RUN_ID"),
       "control_sha":os.getenv("GITHUB_SHA"),"production_admitted":False,"gs_measured":False,"provider_calls":0,
       "scope":"bounded local two-process neural training; resident identities not simultaneous model residency",
       "tiers":[],"original_sources":{"spawnch":"217b14b3448b739fbe494ff909c655781343a258","ancestral":"9c0d8adae171ec91317e33b6a95e3d0de3db9a96","swarm":"49481969ef6b092d40f423532d87da6c59230d02"}}
    try:
        sys.path.insert(0,str(a.spawnch.resolve()/"tools"))
        from spawnch_poroelastic_r11 import trajectory,current_rss
        sys.path.insert(0,str(a.ancestral.resolve()/"research/ancestral"))
        from native_agent_continuity_r11 import JanusAgent,capture,wake
        sys.path.insert(0,str(a.swarm.resolve()/"tools"))
        from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
        manifest=json.loads((a.archive/"manifest.json").read_text())
        require(manifest["manifest_sha256"]==sha(canonical({k:v for k,v in manifest.items() if k!="manifest_sha256"})),"ARCHIVE_MANIFEST")
        require(manifest["manifest_sha256"]=="1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054","ARCHIVE_PIN")
        require(preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"INCUMBENT_PIN")
        init_worker(str(a.corpus),str(a.archive))
        restored=0
        for aid,v in manifest["entries"].items():
            m,_=load_checkpoint(a.archive/v["path"],expected_sha256=v["sha256"])
            require(tensorhash(m)==v["tensor_sha256"],"HISTORICAL_RESTORE:"+aid)
            restored+=1;del m
        report["restored_historical_weights"]=restored
        report["corpus_source_sha"]=C["manifest"]["source_commit"]
        report["corpus_source_digest"]=C["manifest"]["source_digest"]
        pack_rows={x["id"]:x for x in C["manifest"]["keymaster_contributors"]}
        packs=list(pack_rows)
        original=list(manifest["entries"])
        good=[x for x in original if manifest["entries"][x]["native_gate"]]
        require(len(original)==17 and len(good)==15,"ORIGINAL_COHORT")
        swarm=KenshiSpiralSwarmRuntime()
        specs=[];births={};receipts={}
        config=dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.)
        def register(aid,parent,pack,existing):
            info=manifest["entries"][parent]
            admitted=info["native_gate"]
            pp=a.archive/info["path"] if admitted else PROMOTED
            ph=info["sha256"] if admitted else manifest["parent_checkpoint_sha256"]
            spec={"agent_id":aid,"parent_scout_id":parent,"parent_path":str(pp.resolve()),"parent_sha":ph,
                "pack_id":pack,"pack_sha":pack_rows[pack]["training_pack_sha256"],"historical_resident":existing,
                "birth_state_sha256":None if existing else sha(canonical(births[aid])),
                "prior_biography_sha256":info["biography_sha256"] if existing else None}
            swarm.register_agent(aid,"NEURAL_RESEARCH_CANDIDATE",lineage_id="JANUS:"+aid,
                local_state={"parent_sha":ph,"pack_sha":spec["pack_sha"],"production_admitted":False})
            specs.append(spec)
        for i,aid in enumerate(original):
            # Match real contributor IDs where available; other residents get explicit routed source packs.
            matches=[k for k in packs if k in aid]
            register(aid,aid,matches[0] if matches else packs[i%len(packs)],True)
        # Actual original class constructs new identities, no historical Scout IDs cloned.
        # SPAWNCH determines expansion tiers; its old planted-SAT workload is not used.
        plan=[n for _,phase,n in trajectory(tiers=TIERS,cycles=1) if phase=="EXPAND"]
        require(plan==list(TIERS),"SPAWNCH_TRAJECTORY")
        def route(spec):
            sender=next(x for x in original if x!=spec["agent_id"])
            ev=swarm.handoff(sender,[spec["agent_id"]],{"kind":"VERIFIED_TRAINING_PACK_POINTER","pack_id":spec["pack_id"],"pack_sha256":spec["pack_sha"],"source_sha":pack_rows[spec["pack_id"]]["head_sha"]})
            return ev.event_id
        # Matched serial baseline for original resident cohort only.
        for spec in specs:receipts[spec["agent_id"]]=route(spec)
        t=time.monotonic();baseline={r["agent_id"]:core(r) for r in map(work,specs)};report["serial_original_seconds"]=time.monotonic()-t
        report["baseline_agents"]=len(baseline)
        results=[];previous=0
        with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker,initargs=(str(a.corpus.resolve()),str(a.archive.resolve()))) as pool:
            for n in plan:
                require(time.monotonic()-start<MAX_WALL and current_rss()<MAX_MAIN_RSS,"RESOURCE_GUARD")
                while len(specs)<n:
                    i=len(specs);parent=good[(i-17)%len(good)]
                    agent=JanusAgent(config.copy());aid=agent.id
                    state=capture(agent);require(canonical(capture(wake(state)))==canonical(state),"BIRTH_RESTORE")
                    require(aid not in births and aid not in original,"DUPLICATE_ID")
                    births[aid]=state;register(aid,parent,packs[i%len(packs)],False)
                    receipts[aid]=route(specs[-1])
                t=time.monotonic()
                new=list(pool.map(work,specs[previous:n],chunksize=1))
                sec=time.monotonic()-t
                for r in new:
                    aid=r["agent_id"]
                    if aid in baseline:require(core(r)==baseline[aid],"SERIAL_PARALLEL_PARITY:"+aid)
                    spec=next(s for s in specs if s["agent_id"]==aid)
                    require(r["pack_sha"]==spec["pack_sha"] and r["parent_sha"]==spec["parent_sha"],"ROUTE_BINDING")
                    swarm.commit_turn(aid,{"adapter_sha256":r["adapter_sha256"],"parent_sha":r["parent_sha"],"native_gate":r["native_gate"]["promote"],"gs":None},
                        trigger_event_ids=[receipts[aid]],promoted=False,outcome="RESEARCH_CANDIDATE_HELD")
                    atomic(out/"adapters"/(aid+".json"),canonical({**core(r),"spec":{k:v for k,v in spec.items() if k!="parent_path"}})+b"\n")
                    results.append(r)
                row={"resident_count":n,"new_agents":n-previous,"completed":len(results),"new_work_seconds":sec,
                    "worker_processes":len({x["pid"] for x in new}),"overlapping_gradients":overlap(new),
                    "native_gate_pass_total":sum(x["native_gate"]["promote"] for x in results),
                    "max_worker_rss_kib":max(x["rss_kib"] for x in new),"main_rss_kib":current_rss()}
                report["tiers"].append(row);print("NEURAL_SWARM_TIER "+json.dumps(row),flush=True)
                previous=n
                require(time.monotonic()-start<MAX_WALL,"WALL_GUARD")
        swarm.validate();swarm.save(out/"swarm.json")
        atomic(out/"births.json",canonical(births)+b"\n")
        require(len({x["agent_id"] for x in results})==len(specs)==256,"POPULATION")
        report.update(status="BOUNDED_NEURAL_SWARM_MEASURED__PRODUCTION_AND_GS_HOLD",original_residents=17,
            new_original_class_births=len(births),completed_candidates=len(results),gradient_steps=len(results)*STEPS,
            serial_control_steps=len(baseline)*STEPS,serial_parallel_parity=len(baseline),
            max_tested_resident_count=len(results),maximum_hardware_capacity_reached=False,
            gradient_overlap_observed=overlap(results),native_gate_pass=sum(x["native_gate"]["promote"] for x in results),
            unique_candidate_tensor_sets=len({x["candidate_tensor_sha256"] for x in results}),
            swarm_events=len(swarm.blackboard.events),routed_training_packs=len(receipts),
            trainable_parameters_per_agent=sum(len(v) for v in results[0]["adapter"].values()),
            parent_checkpoint_unchanged=preflight(PROMOTED)==manifest["parent_checkpoint_sha256"])
        require(report["parent_checkpoint_unchanged"] and report["gradient_overlap_observed"],"INVARIANT")
    except Exception as e:
        report["status"]="HOLD";report["error"]=str(type(e).__name__)+":"+str(e)[:250]
        raise
    finally:
        report["elapsed_seconds"]=time.monotonic()-start
        atomic(out/"report.json",canonical(report)+b"\n")
        print("NEURAL_SWARM_REPORT "+json.dumps(report),flush=True)
if __name__=="__main__":main()
