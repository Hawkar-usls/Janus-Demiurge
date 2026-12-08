"""R1.1: inherited original Tachyon, prospective within-run music, archived voice prediction.
Forecasts committed before note generation, settled only afterward; no independent timestamp witness.
"""
import argparse,collections,copy,hashlib,json,math,os,pathlib,random,statistics,time
from datetime import datetime,timezone
from swarm_tachyon_conductor_r38 import Tachyon,H
from swarm_beatmaker_r37 import BrainWave,clip
from swarm_key_prime_evolution import digest
import organism_musical_pulse_r1 as r
import organism_living_pulse_r11 as live
from tachyon_triforce_r1 import make_view,recover
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def mean(a):return statistics.mean(a) if a else None
def restore(src):
    p=src/"living-checkpoint.json";report=read(src/"living-report.json");s=read(p)
    s["brain"]["memory"]={int(k):tuple(v) for k,v in s["brain"]["memory"].items()}
    for channel in list(s["bitmaker"].values())+list(s["tachyon"].values())+list(s["system"].values()):
        for k in ("w","confidence","updates","lr","errors"):
            if k in channel:channel[k]={int(h):v for h,v in channel[k].items()}
    assert digest(s)==report["checkpoint_sha256"]
    last=report["parent_receipt"]
    rows=[json.loads(l) for l in (src/"living-music.jsonl").read_text().splitlines() if l]
    for row in rows:
        x=dict(row);h=x.pop("receipt_sha256");assert x["previous_sha256"]==last and digest(x)==h;last=h
    assert last==report["final_receipt"]==s["last_receipt"] and len(rows)==report["new_notes"]
    brain=BrainWave();brain.__dict__.update(copy.deepcopy(s["brain"]))
    bit=live.restore_predictor(s["bitmaker"]);tach=live.restore_predictor(s["tachyon"])
    bit.mae=s["outer"]["bitmaker_mae"];tach.mae=s["outer"]["tachyon_mae"]
    # Start new forecast ledger at a new domain boundary. Preserve learned weights.
    for m in list(bit.models.values())+list(tach.models.values()):m.boundary()
    return brain,bit,tach,report,sha(p)
class Ledger:
    def __init__(self,p,root):self.p=p;self.last=root;self.n=0
    def add(self,kind,payload):
        a={"seq":self.n,"previous_sha256":self.last,"kind":kind,"time":now(),"payload":payload}
        a["sha256"]=digest(a)
        with self.p.open("a",encoding="utf8") as f:
            f.write(json.dumps(a,ensure_ascii=False,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        self.last=a["sha256"];self.n+=1;return self.last
def music(src,out):
    brain,bit,tach,report,parent_sha=restore(src)
    initial={k:digest(m.w) for k,m in tach.models.items()}
    ledger=Ledger(out/"nimb-live.jsonl",report["final_receipt"])
    pending=collections.defaultdict(list);issued=collections.defaultdict(list)
    errors=collections.defaultdict(list);weights=collections.defaultdict(lambda:1.)
    selfmodel=Tachyon();self_pending={};self_errors=[];self_base=[];previous_error=None
    prior={};note=None;coverage=[];snapshots=[];i=0;unknown=0
    for cycle in range(4):
        pitch=note["semi"] if note else 0
        order=sorted(live.REPOS,key=lambda k:(min((int(digest(k)[:8],16)%12-pitch)%12,(pitch-int(digest(k)[:8],16)%12)%12),k))
        snap={k:live.poll(k) for k in order}
        frame,new=live.pulse_frame(snap,prior,bit,tach,note);snapshots.append({"cycle":cycle,"frame":frame,"snapshots":snap})
        if frame["observed_repositories"]==0 or frame["failure_fraction"] is None:
            ledger.add("UNKNOWN_SOURCE",{"cycle":cycle});unknown+=1;continue
        coverage.append({"cycle":cycle,"repos":frame["observed_repositories"],"observed_channels":sum(v["status"]!="UNKNOWN" for v in frame["organ_channels"].values()),"total_channels":len(live.SLOTS)})
        activity=clip(frame["active_workflows"]/max(1,frame["observed_repositories"]*10))
        fail=frame["failure_fraction"];diversity=12*coverage[-1]["observed_channels"]/len(live.SLOTS)
        for slot in range(8):
            bp=bit.issue();tp=tach.issue();sf=selfmodel.issue()
            if sf and previous_error is not None:self_pending[i]=(sf["1"]["entropy"],previous_error)
            forecasts=[]
            for ch in r.CHANNELS:
                if not tp[ch]:continue
                for h in H:
                    t=i+h-1;direct=tp[ch][str(h)]["entropy"]
                    historical=[(hh,v) for hh,v in issued[ch,t] if hh>h]
                    allv=[(h,direct)]+historical
                    weighted=sum(weights[ch,hh]*v for hh,v in allv)/sum(weights[ch,hh] for hh,v in allv)
                    equal=mean([v for _,v in allv])
                    forecasts.append({"channel":ch,"h":h,"target":t,"direct":direct,"fusion":weighted,"equal":equal,"persistence":tach.models[ch].history[-1],"prior_same_target":historical})
                    issued[ch,t].append((h,direct));pending[t].append(forecasts[-1])
            rec=ledger.add("FORECAST_PRECOMMIT",{"index":i,"snapshot_cycle":cycle,"snapshot_hash":digest(snap),"forecasts":forecasts,"self_error_f1":self_pending.get(i),"prior_error":previous_error})
            feedback=clip((bit.mae+tach.mae)/12)
            brain.state(entropy=diversity,loss=5*fail+feedback,fit=1-fail,sync=1-fail,activity=activity,attention=clip(.5*activity+.5*feedback),drift=feedback)
            note=brain.note();brain.remember(note["semi"],1-fail)
            numeric=dict(zip(r.CHANNELS,r.encode(note)));context=digest({"index":i,"note":note})
            # Same-source structural check: raw note, numeric encoding and decoded/re-encoded pitch.
            v=[make_view(k,i,context,x) for k,x in zip(("raw_note","numeric_channel","derived_pitch"),(r.encode(note)[0],numeric["pitch"],clip((note["semi"]+24)/4,0,12)))]
            recovered,_=recover(v,i,context);assert recovered is not None and abs(recovered-numeric["pitch"])<1e-9
            settled=[];f1=[]
            for f in pending.pop(i,[]):
                ch=f["channel"];h=f["h"];y=numeric[ch]
                e={k:abs(y-f[k]) for k in ("direct","fusion","equal","persistence")}
                for k,x in e.items():errors[ch,h,k].append(x)
                weights[ch,h]=max(.05,.9*weights[ch,h]+.1/(1+e["direct"]))
                if h==1:f1.append(e["direct"])
                settled.append({"forecast":f,"actual":y,"errors":e})
            if f1:
                realized=mean(f1)
                if i in self_pending:
                    f,b=self_pending.pop(i);self_errors.append(abs(realized-f));self_base.append(abs(realized-b))
                selfmodel.observe(realized,learn=True);previous_error=realized
            bit.observe(note,bp);tach.observe(note,tp)
            ledger.add("OBSERVATION_SETTLEMENT",{"index":i,"precommit":rec,"note":note,"numeric":numeric,"settled":settled,"self_error_realized":mean(f1)})
            i+=1
        if cycle<3:time.sleep(5)
    write(out/"live-snapshots.json",snapshots)
    stats={}
    for h in H:
        stats[str(h)]={k:{"mae":mean([x for ch in r.CHANNELS for x in errors[ch,h,k]]),"n":sum(len(errors[ch,h,k]) for ch in r.CHANNELS)} for k in ("direct","fusion","equal","persistence")}
    state={"brain":vars(brain),"bitmaker":bit.snapshot(),"tachyon":tach.snapshot(),"self_tachyon":vars(selfmodel),"fusion_weights":[[list(k),v] for k,v in sorted(weights.items())],"pending_future":[[k,v] for k,v in sorted(pending.items())],"last_receipt":ledger.last}
    write(out/"live-state.json",state)
    result={"source_checkpoint_file_sha256":parent_sha,"source_checkpoint_unchanged":sha(src/"living-checkpoint.json")==parent_sha,"notes":i,"coverage":coverage,"unknown_cycles":unknown,"forecast_stats":stats,"self_error":{"mae":mean(self_errors),"persistence_mae":mean(self_base),"n":len(self_errors)},"initial_weight_hashes":initial,"final_weight_hashes":{k:digest(m.w) for k,m in tach.models.items()},"ledger_root":report["final_receipt"],"ledger_final":ledger.last,"ledger_events":ledger.n,"state_file_sha256":sha(out/"live-state.json"),"scope":"prospective within a bounded runner; music generated by inherited BrainWave from live GitHub proxies held between polls; no independent timestamp authority"}
    return result
def voices(src,out):
    # Forecast actual generated tokens, not gold answers. Hold out entire meaning keys.
    reports=[];ledger=Ledger(out/"nimb-voice-replay.jsonl","0"*64)
    for seed in (83,84):
        p=src/f"{seed}-after.json";z=read(p);groups=z["raw"]
        keys=sorted({tuple(g["meaning"]) for g in groups});rng=random.Random(seed+171);rng.shuffle(keys);train=set(keys[:40]);test=set(keys[40:])
        assert train.isdisjoint(test) and len(test)==18
        # Learned conditional categorical forecasts using current prompt, role, language,
        # position and already emitted prefix. Fit ONLY on training meanings.
        cond=collections.defaultdict(collections.Counter);base=collections.defaultdict(collections.Counter)
        def features(g,a,prefix,h):
            return [("src",a["role"],a["language"],g["source_language"],h,len(prefix),w) for w in g["source"].split()]+[("prefix",a["language"],h,len(prefix),tuple(prefix[-2:])),("position",a["language"],h,len(prefix))]
        for g in groups:
            if tuple(g["meaning"]) not in train:continue
            for a in g["responses"]:
                tok=a["tokens"]
                for i in range(len(tok)):
                    for h in H:
                        j=i+h-1
                        if j>=len(tok):continue
                        base[a["language"],h][tok[j]]+=1
                        for k in features(g,a,tok[:i],h):cond[k][tok[j]]+=1
        totals=collections.Counter();hits=collections.Counter();bhits=collections.Counter();raw=[]
        for g in groups:
            if tuple(g["meaning"]) not in test:continue
            for a in g["responses"]:
                tok=a["tokens"]
                for i in range(len(tok)):
                    for h in H:
                        j=i+h-1
                        # In replay, evaluation boundary only; prefix is revealed sequentially.
                        if j>=len(tok):continue
                        bc=base[a["language"],h];c=collections.Counter()
                        for k in features(g,a,tok[:i],h):
                            cc=cond[k]
                            if cc:
                                for t,n in cc.items():c[t]+=n/sum(cc.values())
                        f=max(c or bc,key=lambda t:((c or bc)[t],-t));b=max(bc,key=lambda t:(bc[t],-t))
                        pre=ledger.add("VOICE_FORECAST",{"seed":seed,"meaning":g["meaning"],"role":a["role"],"language":a["language"],"prefix":tok[:i],"horizon":h,"predicted_token":f,"baseline":b})
                        y=tok[j];ledger.add("VOICE_SETTLEMENT",{"precommit":pre,"actual":y})
                        k=(a["role"],h);totals[k]+=1;hits[k]+=f==y;bhits[k]+=b==y
        reports.append({"seed":seed,"source_sha256":sha(p),"train_meanings":len(train),"test_meanings":len(test),"per_role_horizon":[{"role":k[0],"h":k[1],"correct":hits[k],"baseline":bhits[k],"total":totals[k]} for k in sorted(totals)],"scope":"offline conditional categorical token forecasting; not native free dialogue; horizon scored only where recorded tokens exist"})
    return {"reports":reports,"ledger_final":ledger.last,"ledger_events":ledger.n,"ego":{"status":"HOLD_NO_INDEPENDENT_CRITIC_OUTCOMES","forecast":None}}
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/"contract.json",{"source_runs":{"living":47958886483,"unison":48082686425},"horizons":[1,2,3],"live_cycles":4,"notes_per_cycle":8,"voice_split":"40/18 disjoint meanings per seed","gate":"report matched coverage and MAE; no promotion; EGO independent unavailable","self_error":"forecast next settled F1 mean absolute error from past only","triforce":"same-target temporal alignment; distinct horizons not forced equal"})
    result={"status":"BOUNDED_RESEARCH_RESULT","music":music(a.music,a.out),"voices":voices(a.voices,a.out),"native_admission":"HOLD","independent_custody":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(a.out/"result.json",result);print("SELF_TRIFORCE_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--music",type=pathlib.Path,required=True);p.add_argument("--voices",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args())
