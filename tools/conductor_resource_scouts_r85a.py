"""R8.5A: two tiny online neural resource scouts, actual successive guest samples.
Prequential forecasts before SGD; independent from production weights and admission.
No synthetic observations, external providers, additional runner or replay training.
"""
import json,math,random,re,subprocess,time
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
ROOT=Path("demiurge/conductor/state/R85_RESOURCE_SCOUTS")
HEAD=ROOT/"head.json"
SENSE=Path("demiurge/conductor/state/R83_RESOURCE_SENSE")
VERSION="janus.resource.scouts.r85a.v1"
N=7
H=4
LR=.05
def need(v,m):
    if not v:raise ValueError(m)
def finite(x):
    return type(x) in (int,float) and math.isfinite(x)
def unit(x):
    return finite(x) and 0<=x<=1
def git_json(path,limit):
    raw=subprocess.check_output(["git","show","HEAD:"+str(path)],timeout=8)
    need(0<len(raw)<=limit,"R85A_RECEIPT_BOUND")
    obj=json.loads(raw);need(verified(obj),"R85A_SEAL");return obj
class Scout:
    def __init__(self,seed,state=None):
        if state is None:
            rng=random.Random(seed)
            self.w=[rng.uniform(-.12,.12) for _ in range(H*N+H+H+1)]
            self.steps=0
        else:
            need(type(state["steps"]) is int and state["steps"]>=0,"R85A_STEP")
            need(len(state["weights"])==H*N+H+H+1 and all(finite(v) and abs(v)<=8 for v in state["weights"]),"R85A_WEIGHTS")
            self.w=list(state["weights"]);self.steps=state["steps"]
    def forward(self,x):
        need(len(x)==N and all(unit(v) for v in x),"R85A_FEATURE")
        h=[math.tanh(sum(self.w[j*N+i]*v for i,v in enumerate(x))+self.w[H*N+j]) for j in range(H)]
        z=sum(self.w[H*N+H+j]*h[j] for j in range(H))+self.w[-1]
        y=1/(1+math.exp(-z))
        return h,y
    def predict(self,x):return self.forward(x)[1]
    def learn(self,x,target,prediction):
        need(unit(target),"R85A_TARGET")
        h,y=self.forward(x);need(y==prediction,"R85A_FORECAST_DRIFT")
        delta=(y-target)*y*(1-y)
        grad=[0.]*len(self.w)
        for j in range(H):
            d=delta*self.w[H*N+H+j]*(1-h[j]**2)
            for i,v in enumerate(x):grad[j*N+i]=d*v
            grad[H*N+j]=d;grad[H*N+H+j]=delta*h[j]
        grad[-1]=delta
        next_w=[w-LR*g for w,g in zip(self.w,grad)]
        need(all(finite(v) and abs(v)<=8 for v in next_w),"R85A_SGD")
        changed=next_w!=self.w;self.w=next_w;self.steps+=1
        return {"loss":.5*(y-target)**2,"gradient_norm":math.sqrt(sum(g*g for g in grad)),"weights_changed":changed}
    def state(self):return {"weights":self.w,"steps":self.steps}
class ResidualScout(Scout):
    """Bounded correction to persistence. No authority over admission."""
    SCALE=.25
    VERSION="janus.resource.scouts.residual.r85a1.v1"
    def __init__(self,seed,index,legacy,state=None):
        super().__init__(seed,state)
        self.index=index
        if state is None:
            # Retain the hidden representation but initialize the new output
            # head to zero. This is a new research line, not old SGD steps.
            self.w=list(legacy.w[:H*N+H])+[0.]*(H+1)
    def forward(self,x):
        need(len(x)==N and all(unit(v) for v in x),"R85A1_FEATURE")
        h=[math.tanh(sum(self.w[j*N+i]*v for i,v in enumerate(x))+self.w[H*N+j]) for j in range(H)]
        z=sum(self.w[H*N+H+j]*h[j] for j in range(H))+self.w[-1]
        correction=self.SCALE*math.tanh(z)
        return h, min(1.,max(0.,x[self.index]+correction)), correction
    def predict(self,x):return self.forward(x)[1]
    def learn(self,x,target,prediction):
        need(unit(target),"R85A1_TARGET")
        h,y,correction=self.forward(x)
        need(y==prediction,"R85A1_FORECAST_DRIFT")
        # Optimize the unclipped residual error; score the bounded prediction.
        # This avoids a zero derivative at a clipped physical boundary.
        raw=x[self.index]+correction
        delta=(raw-target)*self.SCALE*(1-(correction/self.SCALE)**2)
        grad=[0.]*len(self.w)
        for j in range(H):
            d=delta*self.w[H*N+H+j]*(1-h[j]**2)
            for i,v in enumerate(x):grad[j*N+i]=d*v
            grad[H*N+j]=d;grad[H*N+H+j]=delta*h[j]
        grad[-1]=delta
        new=[w-LR*g for w,g in zip(self.w,grad)]
        need(all(finite(v) and abs(v)<=8 for v in new),"R85A1_SGD")
        changed=new!=self.w;self.w=new;self.steps+=1
        return {"loss":.5*(raw-target)**2,"gradient_norm":math.sqrt(sum(g*g for g in grad)),"weights_changed":changed,"correction":correction}

def features(prev,row):
    g=row["guest"];p=prev["guest"]
    a=p.get("cpu_ticks");b=g.get("cpu_ticks")
    if not isinstance(a,list) or not isinstance(b,list) or len(a)!=8 or len(b)!=8 or not all(type(v) is int for v in a+b):return None
    d=[y-x for x,y in zip(a,b)]
    if min(d)<0 or sum(d)<=0:return None
    utilization=(sum(d)-d[3]-d[4])/sum(d)
    cap=g.get("guest_memory_total_bytes");limit=g.get("cgroup_memory_limit_bytes");avail=g.get("visible_memory_available_bytes");quota=g.get("effective_cpu_quota")
    if not finite(cap) or cap<=0 or not finite(avail) or avail<0 or not finite(quota) or quota<=0:return None
    if finite(limit) and limit>0:cap=min(cap,limit)
    ram=avail/cap
    cpu=g.get("cpu_pressure_avg10");mem=g.get("memory_pressure_avg10");load=row.get("load_1m_per_effective_cpu")
    if not unit(ram) or not unit(utilization) or not finite(cpu) or not finite(mem) or not 0<=cpu<=100 or not 0<=mem<=100 or not finite(load) or load<0:return None
    return [utilization,ram,cpu/100,mem/100,min(1.,quota/16),min(1.,load/4)]
class Scouts:
    def __init__(self,run,attempt):
        need(re.fullmatch("[0-9]+",run) and attempt=="1","R85A_RUN")
        self.run=run;self.prev=None;self.pending=None;self.events=[];self.skipped=0;self.parent=None
        state=None
        if HEAD.exists():
            head=git_json(HEAD,32768)
            need(head["schema"]==VERSION+".head" and head["authority"] is False and re.fullmatch("[0-9]+",head["run"]) and head["run"]!=run,"R85A_HEAD")
            r=git_json(SENSE/(head["run"]+"-1.json"),5_000_000)
            need(r["sha256"]==head["receipt_sha256"] and r["run"]==head["run"] and r["authority_delta"]==0,"R85A_PARENT_RECEIPT")
            state=r["resource_scouts_r85a"]
            need(state["schema"]==VERSION and state["authority"] is False and state["status"]=="OBSERVED" and state["updates"]>0,"R85A_PARENT_STATE")
            self.parent={"run":head["run"],"receipt_sha256":r["sha256"]}
        self.models={name:Scout(seed,state["models"][name] if state else None) for name,seed in (("CPU",8501),("RAM",8502))}
        self.initial_steps={name:m.steps for name,m in self.models.items()}
        residual=state.get("residual_r85a1") if state else None
        if residual is not None:
            need(residual["schema"]==ResidualScout.VERSION and residual["authority"] is False and residual["status"]=="OBSERVED" and set(residual["models"])==set(self.models),"R85A1_PARENT")
        self.residual={name:ResidualScout(seed,i,self.models[name],residual["models"][name] if residual else None) for i,(name,seed) in enumerate((("CPU",8501),("RAM",8502)))}
        self.residual_initial={name:m.steps for name,m in self.residual.items()}
        self.residual_parent=self.parent if residual else None
    def step(self,row,interval):
        # Forecast is made on observed features only. Never cross a run boundary.
        x=features(self.prev,row) if self.prev is not None else None
        self.prev=row
        if x is None or not finite(interval) or not 5<=interval<=30:
            self.pending=None;self.skipped+=1;return {"status":"UNKNOWN_NO_VALID_TRANSITION","authority":False}
        stamp=row["monotonic_ns"]
        realized=None
        if self.pending is not None:
            last=self.pending;dt=(stamp-last["stamp"])/1e9
            if dt>0 and abs(dt-last["horizon"])<=max(1.,.25*last["horizon"]):
                realized={"forecast_stamp_ns":last["stamp"],"realized_stamp_ns":stamp,"actual_horizon_seconds":dt,"forecasts":{}}
                for i,name in enumerate(("CPU","RAM")):
                    pred=last["prediction"][name];actual=x[i];base=last["x"][i]
                    update=self.models[name].learn(last["x"],actual,pred)
                    realized["forecasts"][name]={"predicted":pred,"actual":actual,"persistence":base,"absolute_error":abs(pred-actual),"persistence_error":abs(base-actual),**update}
                    rp=last["residual_prediction"][name]
                    ru=self.residual[name].learn(last["x"],actual,rp)
                    realized["forecasts"][name]["residual"]={"predicted":rp,"absolute_error":abs(rp-actual),**ru}
                self.events.append(realized)
            else:self.skipped+=1
        vector=x+[interval/30.]
        prediction={name:m.predict(vector) for name,m in self.models.items()}
        residual_prediction={name:m.predict(vector) for name,m in self.residual.items()}
        self.pending={"x":vector,"stamp":stamp,"horizon":interval,"prediction":prediction,"residual_prediction":residual_prediction}
        return {"status":"FORECAST","forecast_stamp_ns":stamp,"horizon_seconds":interval,"prediction":prediction,"residual_prediction":residual_prediction,"realized":realized,"authority":False}
    def summary(self):
        updates=sum(m.steps-self.initial_steps[n] for n,m in self.models.items())
        metrics={}
        for name in self.models:
            e=[v["forecasts"][name] for v in self.events]
            metrics[name]={"forecasts_scored":len(e),"mae":sum(z["absolute_error"] for z in e)/len(e) if e else None,"persistence_mae":sum(z["persistence_error"] for z in e)/len(e) if e else None,"weights_changed_steps":sum(z["weights_changed"] for z in e),"initial_steps":self.initial_steps[name],"final_steps":self.models[name].steps}
        need(updates==2*len(self.events),"R85A_ACCOUNT")
        residual_updates=sum(m.steps-self.residual_initial[n] for n,m in self.residual.items())
        need(residual_updates==updates,"R85A1_PAIRED_ACCOUNT")
        residual_metrics={}
        for name in self.residual:
            e=[v["forecasts"][name] for v in self.events]
            residual_metrics[name]={"forecasts_scored":len(e),"mae":sum(z["residual"]["absolute_error"] for z in e)/len(e) if e else None,"persistence_mae":metrics[name]["persistence_mae"],"absolute_scout_mae":metrics[name]["mae"],"weights_changed_steps":sum(z["residual"]["weights_changed"] for z in e),"initial_steps":self.residual_initial[name],"final_steps":self.residual[name].steps}
        residual_summary={"schema":ResidualScout.VERSION,"status":"OBSERVED" if residual_updates else "HOLD_NO_REALIZED_TRANSITIONS","parent":self.residual_parent,"initialization":"inherited residual state" if self.residual_parent else "legacy hidden weights, zero correction output head, new step counter","updates":residual_updates,"parameters_per_scout":H*N+H+H+1,"models":{n:m.state() for n,m in self.residual.items()},"metrics":residual_metrics,"correction_bound":ResidualScout.SCALE,"lr":LR,"scope":"same real transitions and horizons as absolute scouts and persistence; forecasts before update; no replay training, no scheduling authority","authority":False,"gs_delta":0}
        return {"schema":VERSION,"status":"OBSERVED" if updates else "HOLD_NO_REALIZED_TRANSITIONS","parent":self.parent,"updates":updates,"parameters_per_scout":H*N+H+H+1,"models":{n:m.state() for n,m in self.models.items()},"residual_r85a1":residual_summary,"metrics":metrics,"skipped_or_warmup":self.skipped,"scope":"two 7-4-1 MLPs with analytic SGD on actual guest telemetry, forecast-before-update, comparable horizon; no resident full-model agent training, no independent resource-policy admission","authority":False,"gs_delta":0}
def publish_head(run,receipt):
    scout=receipt["resource_scouts_r85a"]
    if scout["status"]!="OBSERVED":return
    ROOT.mkdir(parents=True,exist_ok=True)
    obj=seal({"schema":VERSION+".head","run":run,"receipt_sha256":receipt["sha256"],"authority":False})
    temp=HEAD.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,sort_keys=True)+"\n")
    temp.replace(HEAD)
