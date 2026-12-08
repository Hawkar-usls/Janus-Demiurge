"""R1.2 adaptive same-target fusion, forward-only settlements on a common live-generated pulse.
Use the original Tachyon and BrainWave; no production activation or independent exam claim.
"""
import argparse,collections,copy,json,math,pathlib,statistics,time
from swarm_tachyon_conductor_r38 import Tachyon,H
from swarm_beatmaker_r37 import BrainWave,clip
from swarm_key_prime_evolution import digest
import organism_musical_pulse_r1 as r
import organism_living_pulse_r11 as live
from tachyon_self_triforce_r11 import Ledger,read,write,sha,mean
from tachyon_triforce_r1 import make_view,recover
STATE_SHA="b245a0c38b19ccab6cf5a71ae2f5f829e2f2ab36431e3ea735b3e172696bd37b"
ROOT="3c16c52abd00ffe68d1ddfc2325fda9bca055f371fa4a7fd3e271afbee7c0059"
def check_chain(p,root,expected):
    rows=[];prev=root
    for line in p.read_text(encoding="utf8").splitlines():
        x=json.loads(line);y=dict(x);h=y.pop("sha256")
        assert y["previous_sha256"]==prev and y["seq"]==len(rows) and digest(y)==h
        rows.append(x);prev=h
    assert prev==expected
    return rows
def restore(src,living):
    p=src/"live-state.json";assert sha(p)==STATE_SHA
    old=read(src/"result.json");s=read(p);assert s["last_receipt"]==ROOT==old["music"]["ledger_final"]
    ledger=check_chain(src/"nimb-live.jsonl",old["music"]["ledger_root"],ROOT)
    assert len(ledger)==old["music"]["ledger_events"]==64
    prior=read(living/"living-checkpoint.json");report=read(living/"living-report.json")
    # Recreate exact producer digest of the living checkpoint's integer maps.
    normalized=copy.deepcopy(prior);normalized["brain"]["memory"]={int(k):v for k,v in normalized["brain"]["memory"].items()}
    for ch in list(normalized["bitmaker"].values())+list(normalized["tachyon"].values())+list(normalized["system"].values()):
        for k in ("w","confidence","updates","lr","errors"):
            if k in ch:ch[k]={int(h):v for h,v in ch[k].items()}
    assert digest(normalized)==report["checkpoint_sha256"]=="33fd447eaf7a5c5e796caafa21cb24c3b008943afac2fefc711403bdf917111a"
    brain=BrainWave();brain.__dict__.update(copy.deepcopy(s["brain"]));brain.memory={int(k):tuple(v) for k,v in brain.memory.items()}
    models={}
    for name in ("bitmaker","tachyon"):
        m=live.restore_predictor(s[name]);ema=prior["outer"][name+"_mae"]
        histories=[]
        for ch in r.CHANNELS:
            before=prior[name][ch]["errors"]["1"];after=s[name][ch]["errors"]["1"];assert after[:len(before)]==before
            histories.append(after[len(before):])
        assert len({len(x) for x in histories})==1
        for batch in zip(*histories):ema=.9*ema+.1*statistics.mean(x["error"] for x in batch)
        m.mae=ema
        for ch in m.models.values():ch.boundary()
        models[name]=m
    for k,m in models["tachyon"].models.items():assert digest(m.w)==old["music"]["final_weight_hashes"][k]
    direct_error=live.restore_t(s["self_tachyon"]);direct_error.boundary()
    return brain,models["bitmaker"],models["tachyon"],direct_error,ledger,s
class Gate:
    """Paired historical regret with conservative dispersion penalty.
    Not a confidence interval: temporal samples are dependent.
    """
    def __init__(self):self.samples=collections.defaultdict(lambda:collections.deque(maxlen=32))
    def update(self,ch,h,direct,fusion,actual,eligible):
        if eligible:self.samples[ch,h].append(abs(actual-direct)-abs(actual-fusion))
    def decide(self,ch,h,direct,fusion,eligible,unknown):
        x=list(self.samples[ch,h]);mu=mean(x);se=statistics.stdev(x)/math.sqrt(len(x)) if len(x)>1 else None
        score=mu-1.645*se if se is not None else None
        use=eligible and not unknown and len(x)>=12 and score is not None and score>.05 and abs(direct-fusion)<=3
        return bool(use),{"n":len(x),"mean_advantage":mu,"dispersion_penalty":se,"conservative_score":score,"eligible":eligible,"unknown":unknown}
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    brain,bit,tach,selfdirect,oldledger,state=restore(a.parent,a.living)
    gate=Gate();selffusion=Tachyon();prev_fusion=None;prev_direct=None
    for row in oldledger:
        if row["kind"]!="OBSERVATION_SETTLEMENT":continue
        f1=[]
        for x in row["payload"]["settled"]:
            f=x["forecast"];gate.update(f["channel"],f["h"],f["direct"],f["fusion"],x["actual"],bool(f["prior_same_target"]))
            if f["h"]==1:f1.append(x)
        if f1:
            prev_fusion=mean([x["errors"]["fusion"] for x in f1]);prev_direct=mean([x["errors"]["direct"] for x in f1])
            selffusion.observe(prev_fusion);selffusion.issue()
    selffusion.boundary()
    initial={k:digest(m.w) for k,m in tach.models.items()}
    write(a.out/"contract.json",{"parent_sha256":STATE_SHA,"parent_ledger":ROOT,"cycles":6,"notes_per_cycle":12,"modes":["direct","r11_fusion","equal","persistence","adaptive"],"selector":"last 32 settled paired advantages; >=12 observations; mean - 1.645*SE > 0.05; spread <=3; source coverage guard","gate":"adaptive no worse than direct by >0.01 each horizon, aggregate improvement >=0.5%, at least 12 nonidentical fusion selections; self forecast reported separately","flow":"avoid fusion calculation when no prior horizon (F3); fixed poll/step budget, no paid calls","anarchy":"missing observation abstention, low coverage disables fusion, no remote actuation","scope":"shared prospective generated pulse, not independent real-world future or native neural admission; no audio or free speech"})
    pending=collections.defaultdict(list);issued=collections.defaultdict(list)
    oldweights=collections.defaultdict(lambda:1.,{tuple(k):v for k,v in state["fusion_weights"]})
    errors=collections.defaultdict(list);selferrs=collections.defaultdict(list);selfpending={}
    choices=collections.Counter();eligible=collections.Counter();snapshots=[];coverage=[];unknown=0
    prior={};note=None;i=0;feedback_gate=0.;ledger=Ledger(a.out/"nimb-r12.jsonl",ROOT)
    for cycle in range(6):
        pitch=note["semi"] if note else 0
        order=sorted(live.REPOS,key=lambda k:(min((int(digest(k)[:8],16)%12-pitch)%12,(pitch-int(digest(k)[:8],16)%12)%12),k))
        snap={k:live.poll(k) for k in order};frame,new=live.pulse_frame(snap,prior,bit,tach,note)
        snapshots.append({"cycle":cycle,"frame":frame,"snapshots":snap})
        if frame["observed_repositories"]==0 or frame["failure_fraction"] is None:
            ledger.add("UNKNOWN_SOURCE",{"cycle":cycle});unknown+=1
            for m in list(bit.models.values())+list(tach.models.values())+[selfdirect,selffusion]:m.boundary()
            pending.clear();issued.clear();selfpending.clear();continue
        cov=sum(v["status"]!="UNKNOWN" for v in frame["organ_channels"].values())
        coverage.append({"cycle":cycle,"repos":frame["observed_repositories"],"observed_channels":cov,"total_channels":len(live.SLOTS)})
        low_coverage=frame["observed_repositories"]<12 or cov<20
        activity=clip(frame["active_workflows"]/max(1,frame["observed_repositories"]*10));fail=frame["failure_fraction"];diversity=12*cov/len(live.SLOTS)
        for slot in range(12):
            bp=bit.issue();tp=tach.issue();sd=selfdirect.issue();sf=selffusion.issue()
            if sd and sf and prev_direct is not None and prev_fusion is not None:
                selfpending[i]={"direct":sd["1"]["entropy"],"fusion":sf["1"]["entropy"],"direct_base":prev_direct,"fusion_base":prev_fusion}
            forecasts=[]
            for ch in r.CHANNELS:
                if not tp[ch]:continue
                for h in H:
                    target=i+h-1;d=tp[ch][str(h)]["entropy"];history=[(hh,v) for hh,v in issued[ch,target] if hh>h]
                    if history:
                        allv=[(h,d)]+history
                        f=sum(oldweights[ch,hh]*v for hh,v in allv)/sum(oldweights[ch,hh] for hh,v in allv);eq=mean([v for _,v in allv])
                    else:f=eq=d
                    distinct=bool(history) and abs(f-d)>1e-12
                    use,reason=gate.decide(ch,h,d,f,distinct,low_coverage)
                    rec={"channel":ch,"h":h,"target":target,"direct":d,"r11_fusion":f,"equal":eq,"persistence":tach.models[ch].history[-1],"adaptive":f if use else d,"use_fusion":use,"eligible":distinct,"reason":reason}
                    forecasts.append(rec);pending[target].append(rec);issued[ch,target].append((h,d))
            pre=ledger.add("FORECAST_PRECOMMIT",{"index":i,"snapshot_cycle":cycle,"snapshot_digest":digest(snap),"forecasts":forecasts,"self_error":selfpending.get(i),"prior_adaptive_error_feedback":feedback_gate})
            # The previous settled adaptive error enters the next note's drift.
            # Every comparator is evaluated on this same stream (not a feedback ablation).
            feedback=clip((bit.mae+tach.mae)/12);drift=clip(.9*feedback+.1*feedback_gate)
            brain.state(entropy=diversity,loss=5*fail+feedback,fit=1-fail,sync=1-fail,activity=activity,attention=clip(.5*activity+.5*feedback),drift=drift)
            note=brain.note();brain.remember(note["semi"],1-fail)
            numeric=dict(zip(r.CHANNELS,r.encode(note)));ctx=digest({"index":i,"note":note})
            v=[make_view(k,i,ctx,x) for k,x in zip(("raw_note","numeric_channel","derived_pitch"),(r.encode(note)[0],numeric["pitch"],clip((note["semi"]+24)/4,0,12)))]
            recovered,_=recover(v,i,ctx);assert recovered is not None and abs(recovered-numeric["pitch"])<1e-9
            settled=[];f1=[]
            for f in pending.pop(i,[]):
                ch=f["channel"];h=f["h"];y=numeric[ch];e={k:abs(y-f[k]) for k in ("direct","r11_fusion","equal","persistence","adaptive")}
                for k,err in e.items():errors[ch,h,k].append(err)
                eligible[h]+=int(f["eligible"]);choices[h]+=int(f["use_fusion"])
                gate.update(ch,h,f["direct"],f["r11_fusion"],y,f["eligible"])
                oldweights[ch,h]=max(.05,.9*oldweights[ch,h]+.1/(1+e["direct"]))
                settled.append({"forecast":f,"actual":y,"errors":e})
                if h==1:f1.append(e)
            selfsettlement=None
            if f1:
                prev_direct=mean([x["direct"] for x in f1]);prev_fusion=mean([x["r11_fusion"] for x in f1])
                if i in selfpending:
                    sp=selfpending.pop(i)
                    selfsettlement={"actual_direct":prev_direct,"actual_fusion":prev_fusion,"forecast":sp}
                    for k,y in (("direct",prev_direct),("fusion",prev_fusion)):
                        selferrs[k].append(abs(y-sp[k]));selferrs[k+"_base"].append(abs(y-sp[k+"_base"]))
                selfdirect.observe(prev_direct);selffusion.observe(prev_fusion)
                feedback_gate=clip(mean([x["adaptive"] for x in f1])/12)
            bit.observe(note,bp);tach.observe(note,tp)
            ledger.add("OBSERVATION_SETTLEMENT",{"index":i,"precommit":pre,"note":note,"numeric":numeric,"settled":settled,"self_settlement":selfsettlement})
            i+=1
        if cycle<5:time.sleep(4)
    assert check_chain(a.out/"nimb-r12.jsonl",ROOT,ledger.last)
    modes=("direct","r11_fusion","equal","persistence","adaptive");stats={}
    for h in H:
        stats[str(h)]={k:{"mae":mean([v for ch in r.CHANNELS for v in errors[ch,h,k]]),"n":sum(len(errors[ch,h,k]) for ch in r.CHANNELS)} for k in modes}
    assert all(len({v["n"] for v in stats[str(h)].values()})==1 for h in H)
    d=[v for ch in r.CHANNELS for h in H for v in errors[ch,h,"direct"]];ad=[v for ch in r.CHANNELS for h in H for v in errors[ch,h,"adaptive"]]
    assert d and len(d)==len(ad)
    gain=1-mean(ad)/mean(d) if mean(d)>0 else 0.
    checks={"no_material_horizon_regression":all(stats[str(h)]["adaptive"]["mae"]<=stats[str(h)]["direct"]["mae"]+.01 for h in H),"aggregate_gain_ge_half_percent":gain>=.005,"nontrivial_fusion":sum(choices.values())>=12,"parent_unchanged":sha(a.parent/"live-state.json")==STATE_SHA}
    st={"brain":vars(brain),"bitmaker":bit.snapshot(),"tachyon":tach.snapshot(),"self_direct":vars(selfdirect),"self_fusion":vars(selffusion),"selector":[[list(k),list(v)] for k,v in sorted(gate.samples.items())],"fusion_weights":[[list(k),v] for k,v in sorted(oldweights.items())],"last_receipt":ledger.last}
    write(a.out/"state.json",st);write(a.out/"snapshots.json",snapshots)
    result={"status":"SHADOW_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"notes":i,"coverage":coverage,"unknown_cycles":unknown,"stats":stats,"aggregate":{"direct_mae":mean(d),"adaptive_mae":mean(ad),"gain":gain,"n":len(d)},"selected_fusion":dict(choices),"eligible_fusion":dict(eligible),"self_error":{k:{"mae":mean(selferrs[k]),"n":len(selferrs[k])} for k in ("direct","direct_base","fusion","fusion_base")},"initial_weight_hashes":initial,"final_weight_hashes":{k:digest(m.w) for k,m in tach.models.items()},"parent_sha256":STATE_SHA,"state_sha256":sha(a.out/"state.json"),"ledger_final":ledger.last,"ledger_events":ledger.n,"limitations":["same-source generated pulse on four-plus live snapshot cycles; no independent causal feedback ablation","confidence penalty heuristic, not independent CI","FLOW bounded budget/skip F3 only; ANARCHY source coverage guard, not whole organ integration","EGO independent criticism and free language prediction remain HOLD","no native admission, no paid calls, no PC"],"gs_delta":0,"paid_calls":0,"pc_used":False}
    write(a.out/"result.json",result);print("ADAPTIVE_TRIFORCE_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",type=pathlib.Path,required=True);p.add_argument("--living",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args())
