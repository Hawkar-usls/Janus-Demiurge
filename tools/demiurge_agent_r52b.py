"""R5.2B: paired multi-seed specialization replication; no production promotion."""
import copy, json, os, statistics, time
from pathlib import Path
import torch
from janus_model import train_registry as n
from tools import demiurge_agent_r52a as pilot
from janus_model.extensions.native_continuity import batch_digest

OUT=Path("runtime/r52b")
A,B=pilot.AGENTS
SEEDS=(52101,52102,52103,52104,52105)
HEADS={A:"ff27e675d8eca0f2f406a7c57df9454757218f08",B:"ef3f0ee730f0f93ac1b8ba998cabbb1dbe03bab6"}
PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
PILOT=Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pilot.OUT=OUT
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prior=json.loads(PILOT.read_bytes())
    assert pilot.sha(PILOT.read_bytes())=="7622a09d27f57e40a707de317b71181026b13680e919a272a3df671dfac45c1b"
    assert pilot.sha(pilot.PARENT.read_bytes())==PARENT
    parent,_=n.load_checkpoint(pilot.PARENT,expected_sha256=PARENT)
    datasets={a:pilot.build(a) for a in (A,B)}
    for a in (A,B):
        assert datasets[a][1]["head"]==HEADS[a]
        assert datasets[a][1]["stream_sha256"]==prior["corpora"][a]["stream_sha256"]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    def evaluate(model):
        return {k:statistics.mean(n.eval_loss(model,s,8,8,seed) for seed in (1729,1733,1737))
                for k,s in [(A,datasets[A][0][1]),(B,datasets[B][0][1]),("anchor",anchor)]}
    base=evaluate(parent)
    results=[]
    for seed in SEEDS:
        arms={}
        for arm in (A,B,"MIXED"):
            n.seed_everything(seed)
            model=copy.deepcopy(parent).train()
            generators={a:torch.Generator().manual_seed(seed+1) for a in (A,B)}
            opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
            batches=[]; losses=[]; start=time.monotonic()
            for i in range(24):
                source=arm if arm!="MIXED" else (A,B)[i%2]
                x,y=n.batch_from(datasets[source][0][0],12,model.config.context_length,generators[source])
                batches.append({"source":source,"sha256":batch_digest(x,y)})
                logits,loss=model(x,y)
                losses.append(n.maat_guarded_step(model,opt,logits,loss,i+1))
            after=evaluate(model)
            delta={k:after[k]/base[k]-1 for k in base}
            arms[arm]=dict(after=after,delta=delta,batches=batches,train_losses=losses,
                           seconds=time.monotonic()-start,updates=24)
        # Positive margins mean the specialist beats the other specialist and mixed control.
        margins={a:{"other":arms[b]["delta"][a]-arms[a]["delta"][a],
                    "mixed":arms["MIXED"]["delta"][a]-arms[a]["delta"][a]}
                 for a,b in ((A,B),(B,A))}
        gates={a:n.promotion_gate(candidate_loss=arms[a]["after"][a],incumbent_loss=base[a],
                     candidate_anchor_loss=arms[a]["after"]["anchor"],incumbent_anchor_loss=base["anchor"]) for a in (A,B)}
        row=dict(seed=seed,arms=arms,margins=margins,gates=gates)
        results.append(row)
        print("R52B_PAIRED="+json.dumps({"seed":seed,"delta":{k:v["delta"] for k,v in arms.items()},
              "margins":margins,"local_gates":{a:gates[a]["promote"] for a in (A,B)}},allow_nan=False),flush=True)
    summary={a:{"beats_other":sum(r["margins"][a]["other"]>0 for r in results),
                "beats_mixed":sum(r["margins"][a]["mixed"]>0 for r in results),
                "local_gate_passes":sum(r["gates"][a]["promote"] for r in results),
                "mean_other_margin":statistics.mean(r["margins"][a]["other"] for r in results),
                "mean_mixed_margin":statistics.mean(r["margins"][a]["mixed"] for r in results)} for a in (A,B)}
    report=dict(schema="janus.demiurge.r52b.replication.v1",run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
                parent_sha256=PARENT,base=base,results=results,summary=summary,optimizer_updates=360,
                status="HOLD_INDEPENDENT_CORPUS_AND_RESIDENCE",gs_delta=0,authority_delta=0,
                production_promotion=False,limitations=["same pilot documents","one shared parent","five optimization seeds not five independent corpora","no target code modification"])
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("R52B_SUMMARY="+json.dumps(summary),flush=True)
if __name__=="__main__":
    main()
