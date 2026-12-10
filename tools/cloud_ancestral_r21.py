"""Cloud ancestral integration: real donor calls, isolated research candidate only."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, random, sys, traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from spiral_evolution import SpiralLedger, fingerprint_payload
from auto_evolution import AutoEvolution
from swarm_optimizer import SwarmOptimizer
from janus_core.convergence_engine import PartialSolutionMemory, SolutionField, ConvergenceEngine
from trainer import AdaptiveTransformer

def digest_state(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def make_data():
    rng=random.Random(4617)
    rows=set()
    while len(rows)<384:
        a,b=rng.randrange(32),rng.randrange(32)
        seq=[a,b]
        for _ in range(7):
            seq.append((seq[-1]+seq[-2])%32)
        rows.add(tuple(seq))
    rows=sorted(rows); rng.shuffle(rows)
    assert len(set(rows))==384
    return tuple(torch.tensor(x,dtype=torch.long) for x in (rows[:256],rows[256:320],rows[320:]))

def train(config, seed, train_data, eval_data, steps=24):
    torch.manual_seed(seed)
    model=AdaptiveTransformer(16,2,1,block_size=8).cpu()
    initial=digest_state(model.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"])
    g=torch.Generator().manual_seed(seed+1000)
    model.train(); norms=[]
    for _ in range(steps):
        batch=train_data[torch.randint(len(train_data),(16,),generator=g)]
        optimizer.zero_grad(set_to_none=True)
        logits=model(batch[:,:-1])*config["gain"]/config["temperature"]
        loss=F.cross_entropy(logits.reshape(-1,32),batch[:,1:].reshape(-1))
        if not torch.isfinite(loss): raise ValueError("nonfinite_loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        norms.append(float(norm))
        optimizer.step()
    model.eval()
    with torch.no_grad():
        logits=model(eval_data[:,:-1])*config["gain"]/config["temperature"]
        loss=float(F.cross_entropy(logits.reshape(-1,32),eval_data[:,1:].reshape(-1)))
        accuracy=float((logits.argmax(-1)==eval_data[:,1:]).float().mean())
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    final=digest_state(state)
    if initial==final or not math.isfinite(loss): raise ValueError("no_finite_weight_update")
    return {"loss":loss,"accuracy":accuracy,"initial_sha256":initial,"weights_sha256":final,"steps":steps,"gradient_norm_max":max(norms)},state

def numeric(config):
    return {k:float(config[k]) for k in ("lr","gain","temperature")}

def bounded(config):
    c=numeric(config)
    limits={"lr":(.0001,.005),"gain":(.7,1.3),"temperature":(.7,1.3)}
    return {k:max(lo,min(hi,c[k])) for k,(lo,hi) in limits.items()}

def optional(report,name,fn):
    try:
        report[name]={"status":"EXECUTED","result":fn()}
    except Exception as e:
        report[name]={"status":"HOLD","error_type":type(e).__name__,"error":str(e)[:240]}
    return report[name]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); p.add_argument("--agape",type=Path); args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); random.seed(4617); np.random.seed(4617)
    fit,cal,test=make_data()
    baseline={"lr":.001,"gain":1.,"temperature":1.}
    memory=PartialSolutionMemory(max_size=3)
    field=SolutionField(frontier_size=3)
    convergence=ConvergenceEngine(window=3)
    swarm=SwarmOptimizer(n_particles=3,n_embd_options=[16],n_head_options=[2],n_layer_options=[1])
    ledger=SpiralLedger("CLOUD_ANCESTRAL_R21")
    calls={}; trials=[]; search_steps=0
    active=baseline.copy(); active_score=-1.
    def evaluate(config,origin):
        nonlocal active,active_score,search_steps
        c=bounded(config); m,_=train(c,4618,fit,cal); search_steps+=m["steps"]
        # actual validation loss, never the donor heuristic Verifier
        score=1/(1+m["loss"])
        before=active.copy(); before_score=active_score
        improve=score>active_score
        if improve: active=c.copy(); active_score=score
        memory.store(c.copy(),score)
        field.add(c.copy(),verify_score=score,compression=0.,progress=0.)
        trials.append({"origin":origin,"config":c,"validation":m,"score":score})
        convergence.update({str(i):x["score"] for i,x in enumerate(trials)})
        ledger.ascend(state_before=before,candidate_state=c,active_state_after=active.copy(),score_before=before_score,score_candidate=score,promoted=improve,lessons=[] if improve else ["retain nonimproving measured configuration"])
        return score
    evaluate(baseline,"baseline")
    for _ in range(3):
        cfg,idx=swarm.ask(); swarm.tell(idx,evaluate(cfg,"SwarmOptimizer"))
    rec=memory.recombine()
    if rec is not None: evaluate(rec,"PartialSolutionMemory")
    assert len(memory.fragments.all_items())==len(trials)
    assert len(field.lineage)==len(trials)
    assert field.best()==active
    assert len(ledger.turns)==len(trials)
    calls["PartialSolutionMemory"]={"status":"EXECUTED","fragments":len(memory.fragments.all_items()),"archived":len(memory.fragments.archive)}
    calls["SwarmOptimizer"]={"status":"EXECUTED","state":swarm.get_spiral_state()}
    calls["SolutionField"]={"status":"EXECUTED","lineage":len(field.lineage),"frontier":len(field.pool)}
    calls["ConvergenceEngine"]={"status":"EXECUTED","turns":convergence.spiral_turn}
    # Donor AutoEvolution calls real validation training via an evaluator adapter.
    class MeasuredEvolution(AutoEvolution):
        def evaluate_core(self, core, janus, env, steps=20):
            return evaluate({"lr":core.alpha/100,"gain":core.gamma,"temperature":.7+core.epsilon},"AutoEvolution")
    evo=MeasuredEvolution()
    core=SimpleNamespace(alpha=active["lr"]*100,gamma=min(.999,max(.8,active["gain"])),epsilon=min(.9,max(.01,active["temperature"]-.7)))
    _,improved=evo.evolve(core,None,None)
    calls["AutoEvolution"]={"status":"EXECUTED","promoted_in_donor":improved,"history":evo.history}
    def cache_probe():
        from tools.cloud_ancestral_cache_probe import CacheProbe
        import time
        probe=CacheProbe(interval=.05,size_mb=1)
        try:
            deadline=time.monotonic()+4.
            while time.monotonic()<deadline:
                stats=probe.get_metrics()
                if stats["elapsed"]>0 and stats["baseline"] is not None: break
                time.sleep(.05)
            assert stats["elapsed"]>0 and stats["baseline"]>0
            return {k:float(v) for k,v in stats.items()}
        finally:
            probe.stop()
            probe._thread.join(timeout=2.)
            assert not probe._thread.is_alive()
    cache=optional(calls,"CacheProbe",cache_probe)
    cache_metrics={"cache_ratio":cache["result"]["ratio"]} if cache["status"]=="EXECUTED" else None
    # Original EvolutionaryMemory receives measured outcomes in an isolated state directory.
    def evolutionary_memory():
        from memory import EvolutionaryMemory
        em=EvolutionaryMemory()
        for t in list(trials):
            c={**t["config"],"n_embd":16,"n_head":2,"n_layer":1}
            em.commit(c,float(t["score"]),False,{"val_loss":t["validation"]["loss"]})
        cfg,mutated,_=em.propose(current_metrics=cache_metrics,max_attempts=3)
        if cfg is not None:
            value=evaluate(cfg,"EvolutionaryMemory")
            em.commit({**bounded(cfg),"n_embd":16,"n_head":2,"n_layer":1},value,bool(mutated))
        return {"history":len(em.history),"proposal":cfg is not None}
    optional(calls,"EvolutionaryMemory",evolutionary_memory)
    def genome_species():
        from architect_ai import ArchitectureGenome
        from species_engine import SpeciesEngine
        parent=ArchitectureGenome(arch_type="transformer")
        child=parent.mutate()
        assert child.generation==parent.generation+1 and child.parent_fingerprint
        engine=SpeciesEngine(registry_path=str(args.out/"species.json"))
        species=engine.create_species("ancestral","transformer")
        species.add_agent("ancestral-model")
        species.update_fitness({"ancestral-model":SimpleNamespace(score=active_score)})
        weak=engine.create_species("alternative","transformer")
        weak.fitness_history.append(active_score/4)
        engine.ascend_weak_species()
        assert not weak.extinct and weak.lineage
        engine.save()
        return {"parent":parent.to_dict(),"candidate":child.to_dict(),"architecture_candidate_not_admitted":True,"species":len(engine.species_list)}
    optional(calls,"ArchitectureGenome_SpeciesEngine",genome_species)
    def world_controller():
        from janus_genesis.world import JanusWorld
        from janus_genesis.demiurge import Demiurge
        w=JanusWorld(save_file=str(args.out/"world.json"))
        agent=w.spawn_agent({"lr":active["lr"],"gain":active["gain"],"temperature":active["temperature"],"n_embd":16,"n_head":2,"n_layer":1})
        w.reward_agent(agent,active_score); w.adapt_content()
        controller=Demiurge()
        state=SimpleNamespace(health=100,max_health=100,np_series_results=[])
        analysis=controller.analyze({"last_score":active_score,"val_loss":trials[-1]["validation"]["loss"],"temp_f":60.},w,state,w.memory)
        decisions=controller.decide(analysis); turn=controller.apply(decisions,w,state)
        return {"agent_id":str(agent.id),"population":len(w.population),"turn":turn,"simulated_world_only":True}
    optional(calls,"JanusWorld_Demiurge",world_controller)
    def tachyon():
        from tachyon_engine import TachyonEngine
        te=TachyonEngine(model_path=str(args.out/"tachyon_candidate.joblib"))
        for t in trials:
            c=t["config"]
            features={"event_type":"RECORD","importance":c["gain"]/2,"prompt_len":c["temperature"]*50,"steps":24,"seed_mod":4618%1000}
            te.add_sample(features,{"quality":t["validation"]["accuracy"],"time":0.,"size":0.,"score":t["score"]})
        return {"observed_samples":len(te.dataset),"training":bool(te.train()),"prediction":te.predict_outcome({"event_type":"RECORD","importance":active["gain"]/2,"prompt_len":active["temperature"]*50,"steps":24,"seed_mod":4618%1000}),"time_size_placeholders":True,"promotion":False}
    optional(calls,"TachyonEngine",tachyon)
    # Holdout used only after candidate selection. New native weights, no production checkpoint touched.
    paired=[]; weights={}
    for seed in (4621,4622,4623):
        b,bs=train(baseline,seed,fit,test); c,cs=train(active,seed,fit,test)
        assert b["initial_sha256"]==c["initial_sha256"]
        paired.append({"seed":seed,"baseline":b,"candidate":c,"loss_delta":b["loss"]-c["loss"],"accuracy_delta":c["accuracy"]-b["accuracy"]})
        weights[str(seed)]={"baseline":bs,"candidate":cs}
    torch.save(weights,args.out/"candidate_weights.pt")
    restored=torch.load(args.out/"candidate_weights.pt",map_location="cpu",weights_only=True)
    assert all(digest_state(restored[str(row["seed"])][k])==row[k]["weights_sha256"] for row in paired for k in ("baseline","candidate"))
    # AGAPE's actual feature and prediction functions: only measured training outcomes.
    # No ethics claims, no promoted AGAPE weights, no heldout leakage into candidate selection.
    def agape():
        if args.agape is None: raise ValueError("AGAPE_SOURCE_REQUIRED")
        sys.path.insert(0,str(args.agape.resolve()/"agape"))
        from value_learning import features, metrics
        from protected_plasticity import init, train as train_agape, paramhash
        rows=[(f"lr {t['config']['lr']:.5f} gain {t['config']['gain']:.3f} temperature {t['config']['temperature']:.3f}",int(t["score"]>trials[0]["score"])) for t in trials]
        if len(set(y for _,y in rows))<2: return {"status":"HOLD_CLASS_SUPPORT","samples":len(rows)}
        x,y=features(rows); pars=init(np.random.default_rng(4617)); before=paramhash(pars)
        train_agape(pars,x,y,4617,epochs=4)
        after=paramhash(pars); assert before!=after
        np.savez_compressed(args.out/"agape_utility_candidate.npz",w=pars[0],b=pars[1],v=pars[2],c=pars[3])
        return {"status":"TRAINING_ONLY_NO_GENERALIZATION_CLAIM","samples":len(rows),"initial":before,"final":after,"fit_metrics":metrics(x,y,*pars)}
    optional(calls,"AGAPE",agape)
    report={"schema":"janus.cloud.ancestral.integration.v1","source_commit":os.environ.get("GITHUB_SHA"),"experiment":"synthetic modular recurrence; not production JANUS skill exam","search_steps":search_steps,"paired_training_steps":sum(x[k]["steps"] for x in paired for k in ("baseline","candidate")),"candidate":active,"trials":trials,"paired_holdout":paired,"donor_calls":calls,"spiral":[t.to_dict() for t in ledger.turns],"candidate_weight_file_sha256":hashlib.sha256((args.out/"candidate_weights.pt").read_bytes()).hexdigest(),"weights_reload_equal":True,"candidate_gate": "CANDIDATE_GAIN" if all(x["loss_delta"]>0 and x["accuracy_delta"]>=0 for x in paired) else "HOLD_OR_ROLLBACK","promotion":False,"independent_ego_snap_exam":False,"gs_delta":0,"paid_api_calls":0}
    (args.out/"receipt.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+"\n",encoding="utf-8")
    print(json.dumps({"candidate_gate":report["candidate_gate"],"search_steps":search_steps,"donors":{k:v["status"] for k,v in calls.items()},"promotion":False}))

if __name__=="__main__":
    main()
