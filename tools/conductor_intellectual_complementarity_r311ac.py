"""R3.11AC: read-only complementarity of original G2/G3 agents.
No replay of archived optimization, no transfer admission, no synthetic data.
"""
import json,os,time,sys,statistics,math
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import temporal_address as t
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p,demiurge_agent_r53 as r,demiurge_agent_r54a as old
from tools import conductor_agent_causal_symbiosis_r54c as sym
ROOT=Path("runtime/complementarity-r311ac")
REPORT="a7616be424a66e9478d713e64a35305463a9f7a9fd67809297167a790ab57956"
SEEDS=(5301,5303,5307)
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(f):return json.loads(f.read_bytes())
def write(name,v):ROOT.mkdir(parents=True,exist_ok=True);(ROOT/name).write_bytes(t.canonical(v)+b"\n")
def main(root):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    g2=root/"agent-r53/48881598842/1";g3=root/"agent-r54c/48881598842"
    r.verify(g2);sym.verify(g3)
    report=read(g3/"report.json");need(r.hashfile(g3/"report.json")==REPORT and report["parents"]==old.G2,"REPORT")
    ROOT.mkdir(parents=True,exist_ok=True);p.OUT=ROOT
    pilot=read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    datasets={a:p.build(a) for a in p.AGENTS}
    for a in p.AGENTS:
        need(all(datasets[a][1][k]==pilot["corpora"][a][k] for k in ("head","stream_sha256")),"CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"CROSS_REPO_DUPLICATE")
    ids={a:{"G2":old.G2[a],"G3":report["results"][a]["arms"]["DEMAND"]["candidate_sha256"]} for a in p.AGENTS}
    models={g:{a:r.load((g2/f"{a}-g2.pt") if g=="G2" else (g3/f"{a}-g3-demand.pt"),ids[a][g])[0] for a in p.AGENTS} for g in ("G2","G3")}
    for group in models.values():
        for model in group.values():model.requires_grad_(False);model.eval()
    plan=t.seal({"schema":"janus.intellectual_complementarity.r311ac.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source_report_sha256":REPORT,"weights":ids,"corpora":{a:datasets[a][1]["stream_sha256"] for a in p.AGENTS},"seeds":list(SEEDS),"batches_per_seed":8,"batch_size":8,"local_gain_threshold":0.1,"scope":"historical held corpus and exact archived request batches; no fresh independent tasks; oracle uses real next-token labels only in evaluation","authority":False})
    write("plan.json",plan)
    def pair(group,a,x,y):
        peer=next(z for z in p.AGENTS if z!=a)
        l1=group[a](x)[0];l2=group[peer](x)[0]
        a_loss=old.tokenloss(l1,y);b_loss=old.tokenloss(l2,y)
        gain=a_loss-b_loss
        need(torch.isfinite(gain).all().item(),"FINITE")
        # Candidate label-free inference heuristic: higher own top-1 confidence.
        # Confidence is not calibrated; both model forwards charged.
        use=l2.softmax(-1).amax(-1)>l1.softmax(-1).amax(-1)
        own_ok=l1.argmax(-1)==y;peer_ok=l2.argmax(-1)==y
        sel=gain>.1
        return {"tokens":gain.numel(),"own_nll_sum":float(a_loss.double().sum()),"peer_nll_sum":float(b_loss.double().sum()),"mean_gain":float(gain.mean()),"local_gain_count":int(sel.sum()),"local_gain_sum":float(gain[sel].double().sum()),"donor_only_correct":int((peer_ok&~own_ok).sum()),"recipient_only_correct":int((own_ok&~peer_ok).sum()),"own_correct":int(own_ok.sum()),"oracle_nll_sum":float(torch.minimum(a_loss,b_loss).double().sum()),"confidence_nll_sum":float(torch.where(use,b_loss,a_loss).double().sum()),"confidence_correct":int(torch.where(use,peer_ok,own_ok).sum()),"confidence_routes":int(use.sum())}
    requests={};held_results={};start=time.monotonic_ns()
    with torch.inference_mode():
        for a in p.AGENTS:
            rows={};g=torch.Generator().manual_seed(sym.SEED+1)
            oldrows=report["results"][a]["arms"]
            for i in range(12):
                x,y=n.batch_from(datasets[a][0][0],12,models["G2"][a].config.context_length,g)
                digest=batch_digest(x,y);need(all(v["trace"][i]["batch"]==digest for v in oldrows.values()),"BATCH_REPLAY")
                observed=[v["trace"][i] for v in oldrows.values() if v["trace"][i]["requested"]]
                if not observed:continue
                q=pair(models["G2"],a,x,y)
                need(all(abs(q["mean_gain"]-v["peer_gain"])<1e-6 and v["coefficient"]==0 for v in observed),"HISTORICAL_GAIN_REPLAY")
                rows[digest]=q|{"step":i+1,"original_queries":len(observed),"original_gate_rejected":True}
            requests[a]=rows
        for generation,group in models.items():
            held_results[generation]={}
            for a in p.AGENTS:
                rows=[]
                for seed in SEEDS:
                    g=torch.Generator().manual_seed(seed)
                    for i in range(8):
                        x,y=n.batch_from(datasets[a][0][1],8,group[a].config.context_length,g)
                        tick=time.monotonic_ns();q=pair(group,a,x,y)
                        rows.append(q|{"seed":seed,"batch":batch_digest(x,y),"wall_ns":time.monotonic_ns()-tick})
                count=sum(q["tokens"] for q in rows)
                totals={k:sum(q[k] for q in rows) for k in ("own_nll_sum","peer_nll_sum","local_gain_count","local_gain_sum","donor_only_correct","recipient_only_correct","own_correct","oracle_nll_sum","confidence_nll_sum","confidence_correct","confidence_routes")}
                held_results[generation][a]={"tokens":count,"batches":len(rows),"own_nll":totals["own_nll_sum"]/count,"peer_nll":totals["peer_nll_sum"]/count,"oracle_nll":totals["oracle_nll_sum"]/count,"confidence_nll":totals["confidence_nll_sum"]/count,"local_gain_fraction":totals["local_gain_count"]/count,"donor_only_correct":totals["donor_only_correct"],"recipient_only_correct":totals["recipient_only_correct"],"own_correct":totals["own_correct"],"confidence_correct":totals["confidence_correct"],"confidence_routes":totals["confidence_routes"],"forward_passes":2*len(rows),"wall_ns":sum(q["wall_ns"] for q in rows),"rows":rows}
    need(sum(len(q) for q in requests.values())==10,"REQUEST_SCOPE")
    for a in p.AGENTS:
        need(r.hashfile(g2/f"{a}-g2.pt")==ids[a]["G2"] and r.hashfile(g3/f"{a}-g3-demand.pt")==ids[a]["G3"],"SOURCE_MUTATION")
    result=t.seal({"schema":"janus.intellectual_complementarity.r311ac.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"historical_requests":requests,"held":held_results,"elapsed_ns":time.monotonic_ns()-start,"gradient_updates":0,"actual_transfer":None,"independent_capability_gain":None,"authority":False,"gs_delta":0,"scope":"observed local donor advantages and label-free confidence baseline; oracle ceiling uses labels after inference, no production routing; no task independence or calibrated transfer benefit"})
    write("observation.json",result)
    print("R311AC_RESULT",json.dumps({"sha256":result["sha256"],"plan":plan["sha256"],"requests":{a:{"unique_batches":len(rows),"tokens":sum(v["tokens"] for v in rows.values()),"local_gain_count":sum(v["local_gain_count"] for v in rows.values()),"donor_only_correct":sum(v["donor_only_correct"] for v in rows.values()),"recipient_only_correct":sum(v["recipient_only_correct"] for v in rows.values())} for a,rows in requests.items()},"held":{g:{a:{k:v for k,v in q.items() if k!="rows"} for a,q in group.items()} for g,group in held_results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
