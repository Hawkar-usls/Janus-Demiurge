"""Organism pulse -> original BrainWave -> lossless music JSON -> TACHYON.
First replay of real GitHub activity with a closed-loop read-only local router.
Not continuous production integration or evidence of all organs' internal activity.
"""
import copy,hashlib,json,math,os,statistics
from pathlib import Path
from datetime import datetime
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from swarm_beatmaker_r37 import BrainWave,clip
from swarm_tachyon_conductor_r38 import Tachyon
from swarm_key_prime_evolution import digest
from genome0001_micro_self_tachyon_r12 import canon_state
REPOS=("Hawkar-usls/Janus-Demiurge","Hawkar-usls/janus-lapis","Hawkar-usls/Janus_Genesis")
CHANNELS=("pitch","tick","duration","kind","theta","pattern")
def epoch(s):return datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()
def get(url):
    headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-pulse-r1"}
    token=os.environ.get("GH_TOKEN")
    if token:headers["Authorization"]="Bearer "+token
    try:
        with urlopen(Request(url,headers=headers),timeout=20) as f:return json.load(f)
    except Exception:
        # public-only fallback, no additional credentials.
        if not token:raise
        headers.pop("Authorization",None)
        with urlopen(Request(url,headers=headers),timeout=20) as f:return json.load(f)
def gather():
    rows=[];coverage={}
    for repo in REPOS:
        try:
            data=get("https://api.github.com/repos/"+repo+"/actions/runs?"+urlencode({"status":"completed","per_page":100}))
            a=[]
            for x in data["workflow_runs"]:
                if x.get("status")!="completed" or not x.get("updated_at") or not x.get("created_at"):continue
                # updated_at is a retrospective observation timestamp, not guaranteed finish time.
                if x.get("name")=="JANUS organism musical pulse R1":continue
                a.append({"repo":repo,"run_id":x["id"],"attempt":x.get("run_attempt",1),"workflow":x["name"],"created_at":x["created_at"],"observed_at":x["updated_at"],"conclusion":x["conclusion"],"duration_proxy_s":max(0,epoch(x["updated_at"])-epoch(x["created_at"]))})
            rows.extend(a);coverage[repo]={"status":"OBSERVED_HISTORY","n":len(a)}
        except Exception as e:coverage[repo]={"status":"UNKNOWN","reason":type(e).__name__}
    rows=list({(x["repo"],x["run_id"],x["attempt"]):x for x in rows}.values())
    rows.sort(key=lambda x:(epoch(x["observed_at"]),x["repo"],x["run_id"],x["attempt"]))
    if len(rows)<40:raise ValueError("insufficient observed workflow history")
    return rows,coverage
def encode(note):
    # Exact musical event kept separately; these are bounded numerical channels for original Tachyon.
    return [clip((note["semi"]+24)/48*12,0,12),clip(note["tick_ms"]/160*12,0,12),clip(note["duration_ms"]/120*12,0,12),12. if note["kind"]=="bass" else 0.,note["theta"]/255*12,note["pattern"]/7*12]
def decode(name,v):
    return {"pitch":v*4-24,"tick":v*160/12,"duration":v*10,"kind":("bass" if v>=6 else "arp"),"theta":v*255/12,"pattern":v*7/12}[name]
def pack(note,frame,forecasts,selection,seq,previous):
    # No quantization of raw note or numeric source values; JSON is canonical and reversible.
    obj={"schema":"janus.music.pulse.v1","seq":seq,"previous_sha256":previous,"music":copy.deepcopy(note),"numeric_channels":dict(zip(CHANNELS,encode(note))),"pulse":copy.deepcopy(frame),"forecasts_issued_before_note":copy.deepcopy(forecasts),"executed_readonly_action":selection}
    obj["receipt_sha256"]=digest(obj)
    assert json.loads(json.dumps(obj,allow_nan=False))["music"]==note
    return obj
class MusicPredictor:
    def __init__(self,learn=True):
        self.models={k:Tachyon() for k in CHANNELS};self.learn=learn;self.last=None;self.mae=0.;self.count=0
    def issue(self):
        return {k:m.issue() for k,m in self.models.items()}
    def observe(self,note,pre):
        values=encode(note);e=[]
        for k,v in zip(CHANNELS,values):
            if pre.get(k):e.append(abs(v-pre[k]["1"]["entropy"]))
            self.models[k].observe(v,learn=self.learn)
        if e:self.mae=.9*self.mae+.1*statistics.mean(e);self.count+=1
        self.last=values
    def snapshot(self):
        return {k:{"w":m.w,"history":m.history,"pending":m.pending,"confidence":m.confidence,"updates":m.updates,"lr":m.lr,"tick":m.tick,"errors":m.errors} for k,m in self.models.items()}
    def report(self,cut):
        out={}
        for k,m in self.models.items():
            out[k]={str(h):{"n":len(m.errors[h][cut:]),"mae":statistics.mean(x["error"] for x in m.errors[h][cut:]) if m.errors[h][cut:] else None,"persistence_mae":statistics.mean(x["baseline"] for x in m.errors[h][cut:]) if m.errors[h][cut:] else None,"updates":m.updates[h]} for h in (1,2,3)}
        return out
def organ_key(row):return row["repo"]+"/"+row["workflow"]
def select(queue,note,counts,feedback):
    if not queue:return None
    if not feedback:return min(queue,key=lambda r:(r["observed_at"],r["run_id"]))
    def score(r):
        key=organ_key(r);p=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%12
        d=min((p-note["semi"])%12,(note["semi"]-p)%12)
        return (.65*(1-d/6)+.35/(1+counts.get(key,0)),-r["run_id"])
    return max(queue,key=score)
def restore_brain():
    p=Path("inherited/r12-candidates.json")
    report=json.loads(Path("inherited/r12-report.json").read_text())
    s=canon_state(json.loads(p.read_text())["online_micro"]["semantic"])
    assert digest(s)==report["arms"]["online_micro"]["state_after_sha256"]
    x=s["conductor"]["brain"];b=BrainWave()
    for k in ("step","pattern","theta"):setattr(b,k,x[k])
    b.memory={int(k):tuple(v) for k,v in x["memory"].items()}
    return b,digest(s)
def trial(rows,mode):
    brain,parent=restore_brain();source_brain=digest(vars(brain))
    bit=MusicPredictor(learn=mode!="frozen");tach=MusicPredictor(learn=mode!="frozen")
    queue=[];counts={};history=[];chain="0"*64;previous=None;seen=[];total=0;previous_feedback=0.
    system={k:Tachyon() for k in ('activity','failure','diversity','bitmaker_error','tachyon_error')}
    # Replay batches of three arrivals, two drain steps then one extra every third.
    # No actual remote workflow is triggered: only local verified evidence processing.
    for i in range(0,len(rows),3):
        batch=rows[i:i+3];queue.extend(batch);seen.extend(batch)
        for slot in range(len(batch)):
            step=len(history)
            if not queue:break
            past=seen[-24:];failure=sum(r["conclusion"]!="success" for r in past)/len(past)
            organs={organ_key(r):sum(organ_key(t)==organ_key(r) for t in past) for r in past}
            e=12*len(organs)/max(1,len(past));activity=min(1,len(queue)/12)
            dt=0 if previous is None else max(0,epoch(batch[-1]["observed_at"])-previous)
            previous=epoch(batch[-1]["observed_at"])
            bp=bit.issue();tp=tach.issue();sp={k:m.issue() for k,m in system.items()}
            # Both predictions are issued before the next note. Feedback uses only
            # previous settled prediction errors and already available forecasts.
            pred_tension=0. if not bp["pitch"] else abs(bp["pitch"]["2"]["entropy"]-tp["pitch"]["2"]["entropy"])/12
            system_forecast=sp['activity']['2']['entropy']/12 if sp['activity'] else activity
            fb=clip((bit.mae+tach.mae)/12+pred_tension/3+abs(system_forecast-activity)/3) if mode=="closed" else 0.
            frame={"clock":"historical_completed_workflow_replay","arrival_time_proxy":batch[-1]["observed_at"],"observed_workflow_counts":organs,"failure_fraction":failure,"backlog":len(queue),"arrival_gap_seconds":dt,"processed_counts":copy.deepcopy(counts),"bitmaker":{"settled_mae_ema":bit.mae,"settled_count":bit.count,"weight_sha256":digest({k:m.w for k,m in bit.models.items()})},"tachyon":{"settled_mae_ema":tach.mae,"settled_count":tach.count,"weight_sha256":digest({k:m.w for k,m in tach.models.items()})},"feedback_applied":fb,"previous_action_feedback":previous_feedback}
            # Causal pulse: own forecast error and prior local action change original
            # BrainWave's state. Pitch in turn chooses actual local processing order.
            brain.state(entropy=e,loss=min(5,5*failure+fb),fit=1-failure,sync=1-failure,activity=activity,attention=clip(.5*activity+.5*previous_feedback),drift=fb)
            pre={"bitmaker":bp,"tachyon":tp,"tachyon_system":sp}
            note=brain.note()
            selected=select(queue,note,counts,mode=="closed")
            queue.remove(selected);key=organ_key(selected);counts[key]=counts.get(key,0)+1;total+=1
            receipt={"source":selected,"processed_sha256":digest(selected),"action":"LOCAL_READONLY_EVIDENCE_PROCESSING"}
            previous_feedback=1/(1+counts[key])
            brain.remember(note["semi"],clip(.5*(1-failure)+.5*previous_feedback))
            row=pack(note,frame,pre,receipt,step,chain);chain=row["receipt_sha256"];history.append(row)
            bit.observe(note,bp);tach.observe(note,tp)
            for k,v in zip(system,(12*activity,12*failure,e,bit.mae,tach.mae)):system[k].observe(v,learn=mode!='frozen')
    assert total==len(rows) and not queue
    for i,row in enumerate(history):
        x=dict(row);h=x.pop("receipt_sha256");assert digest(x)==h and x["seq"]==i
        assert x["previous_sha256"]==("0"*64 if i==0 else history[i-1]["receipt_sha256"])
    return history,{"events":len(history),"source_parent":parent,"brain_before":source_brain,"brain_after":digest(vars(brain)),"bitmaker":bit.report(len(history)//2),"tachyon":tach.report(len(history)//2),"system_forecasts":{k:{str(h):{"updates":m.updates[h],"mae":statistics.mean(x["error"] for x in m.errors[h]) if m.errors[h] else None} for h in (1,2,3)} for k,m in system.items()},"processed":total,"final_receipt":chain},{"brain":vars(brain),"bitmaker":bit.snapshot(),"tachyon":tach.snapshot(),"system":{k:{"weights":m.w,"updates":m.updates,"history":m.history,"pending":m.pending,"lr":m.lr,"confidence":m.confidence,"tick":m.tick} for k,m in system.items()}}
def main():
    rows,coverage=gather();report={"schema":"janus.organism.musical.pulse.r1","status":"PILOT_ONLY","source_coverage":coverage,"source_events":len(rows),"source_sha256":digest(rows),"native_admission":"HOLD","gs_changed":False,"remote_actions_triggered":0,"paid_provider_calls":0,"arms":{}}
    states={}
    for mode in ("closed","open","frozen"):
        history,summary,state=trial(rows,mode);report["arms"][mode]=summary;states[mode]=state
        with Path("pulse-"+mode+".jsonl").open("w",encoding="utf-8") as f:
            for r in history:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
        print("PULSE_ARM",json.dumps({"mode":mode,**summary},separators=(",",":")),flush=True)
    report["limitations"]=["GitHub historical run activity proxy, not complete real-time all-organ pulse","completed-run updated_at is retrospective timestamp proxy","original BrainWave phrase memory restored; ephemeral state reset as in prior experiments","music forecasts new separate original Tachyon heads, no overwrite of inherited weights","both musical predictors have same input and initialization; their musical forecasts may match; TACHYON additionally forecasts system activity and both predictors' errors","closed-loop affects local read-only processing order and feedback, not remote organ activation","open/frozen comparison has different note stream when feedback disabled; no causal accuracy superiority claim","musical duration and tick numeric encodings, not audio recording"]
    for name,obj in (("pulse-source",rows),("pulse-report",report),("pulse-checkpoint",states)):
        Path(name+".json").write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+"\n")
    print("PULSE_COMPLETE_NATIVE_HOLD",flush=True)
if __name__=="__main__":main()
