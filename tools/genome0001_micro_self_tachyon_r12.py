"""R1.2 bounded micro-update forecast audit, inherited R1.1 adaptive weights.
Forecast before mutation; settle self-update on the next event, avoiding circular labels.
No provider calls or native admission."""
import copy,hashlib,json,math,random,statistics
from pathlib import Path
import genome0001_symphony_r11 as r
from swarm_key_prime_evolution import digest
from swarm_tachyon_conductor_r38 import Tachyon,PredictiveConductor

PARENT_RUN=47956812371
KINDS=("adapter","embedding","horizon_group","conductor_credit","self_tachyon")
SEED=84129
def flatten(x):
    if isinstance(x,dict):
        for k in sorted(x,key=str):yield from flatten(x[k])
    elif isinstance(x,(list,tuple)):
        for v in x:yield from flatten(v)
    elif isinstance(x,(float,int)) and not isinstance(x,bool):yield float(x)
def norm(x):return math.sqrt(sum(v*v for v in x))
def delta(a,b):
    assert len(a)==len(b)
    return norm([x-y for x,y in zip(a,b)])
def transform(v):return math.log1p(1000*v)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def canon_state(s):
    for key in ("protected_pool","adapters"):s[key]={int(k):v for k,v in s[key].items()}
    c=s["conductor"]
    for key in ("weights","updates","confidence","lr"):c[key]={int(k):v for k,v in c[key].items()}
    c["brain"]["memory"]={int(k):v for k,v in c["brain"]["memory"].items()}
    return s
def load():
    raw=Path("genome0001.json").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==r.GENOME_BLOB
    doc=json.loads(raw)
    report=json.loads(Path("inherited/r11-report.json").read_text())
    assert report["source_blob"]==r.GENOME_BLOB and report["status"]=="PILOT_ONLY"
    states=json.loads(Path("inherited/r11-candidates.json").read_text())
    s=canon_state(states["adaptive"])
    assert digest(s)==report["arms"]["adaptive"]["after_sha256"],"parent state hash mismatch"
    assert set(s["adapters"])==set(range(1,38))
    return doc,s,report
def restore(s):
    c=r.conductor(s);m=r.SelfTachyon();m.w=copy.deepcopy(s["meta"]["weights"]);m.last=s["meta"]["last"][:];m.updates=s["meta"]["updates"]
    return copy.deepcopy(s["protected_pool"]),copy.deepcopy(s["protected_shared"]),c,copy.deepcopy(s["adapters"]),copy.deepcopy(s["embeddings"]),m
class Micro:
    def __init__(self,learn=True):
        self.learn=learn;self.w={k:[[0.]*7,[0.]*7] for k in KINDS};self.last={k:[0.,0.] for k in KINDS};self.ema=copy.deepcopy(self.last);self.count={k:0 for k in KINDS};self.pending=None;self.rows=[];self.chain="0"*64;self.update_count=0
    def change(self,k,head,x,error):
        # bounded normalized online gradient; targets are measured only after event.
        lr=.12/(.1+dot(x,x))
        self.w[k][head]=[r.clip(v+lr*r.clip(error,-3,3)*f,-8,8) for v,f in zip(self.w[k][head],x)]
        self.update_count+=1
    def perform(self,k,get,fn,signal=0.):
        a=list(flatten(get()));previous=self.last[k][:]
        x=[1.,min(1,math.log1p(norm(a))/5),min(1,len(a)/5000),math.tanh(signal),previous[0]/8,previous[1]/8,min(1,self.count[k]/500)]
        pred=[r.clip(self.ema[k][j]+dot(self.w[k][j],x),0,12) for j in range(2)]
        pre={"seq":len(self.rows),"kind":k,"x":x,"forecast":pred,"persistence":previous,"ema":self.ema[k][:],"before":digest(a),"previous_receipt":self.chain,"micro_before":digest(self.w)}
        receipt=digest(pre)
        result=fn();b=list(flatten(get()))
        actual=transform(delta(a,b))
        before=list(flatten(self.w))
        # Settle previous own-state forecast, never the one still being generated.
        if self.learn:
            if self.pending:
                pk,px,pp,py=self.pending
                self.change(pk,1,px,py-pp)
            self.change(k,0,x,actual-pred[0])
        self_change=transform(delta(before,list(flatten(self.w))))
        self.pending=(k,x,pred[1],self_change)
        self.last[k]=[actual,self_change]
        self.ema[k]=[.85*u+.15*v for u,v in zip(self.ema[k],self.last[k])]
        self.count[k]+=1
        row={"pre":pre,"receipt":receipt,"actual":[actual,self_change],"after":digest(b),"micro_after":digest(self.w),"settled_previous_self":len(self.rows)>0 and self.learn}
        self.chain=digest(row);self.rows.append(row)
        return result
    def report(self,start=0):
        rows=self.rows[start:];out={}
        for k in KINDS:
            a=[v for v in rows if v["pre"]["kind"]==k]
            if not a:continue
            out[k]={"n":len(a),"nonzero":sum(v["actual"][0]>0 for v in a),"mae":[statistics.mean(abs(v["actual"][j]-v["pre"]["forecast"][j]) for v in a) for j in range(2)],"persistence_mae":[statistics.mean(abs(v["actual"][j]-v["pre"]["persistence"][j]) for v in a) for j in range(2)],"ema_mae":[statistics.mean(abs(v["actual"][j]-v["pre"]["ema"][j]) for v in a) for j in range(2)]}
        return out
def instrument(m):
    tr,et,st,ob,cs=r.train,r.embtrain,r.SelfTachyon.settle,Tachyon.observe,PredictiveConductor.settle
    def train(model,x,y):return m.perform("adapter",lambda:[model["hidden"],model["out"]],lambda:tr(model,x,y),signal=y)
    def emb(t,q,c,y):return m.perform("embedding",lambda:t,lambda:et(t,q,c,y),signal=0)
    def self_settle(s,x,p,a,learn):
        if not learn:return st(s,x,p,a,learn)
        return m.perform("self_tachyon",lambda:s.w,lambda:st(s,x,p,a,learn),signal=p[0])
    def observe(s,e,learn=True):
        if not learn or not any(p["target"]==s.tick+1 for p in s.pending):return ob(s,e,learn)
        return m.perform("horizon_group",lambda:s.w,lambda:ob(s,e,learn),signal=e/12)
    def credit(s,key,reward,learn=True):
        if key is None or not learn:return cs(s,key,reward,learn)
        return m.perform("conductor_credit",lambda:[s.credit.get(key,(0.,0))[0]],lambda:cs(s,key,reward,learn),signal=0)
    r.train,r.embtrain,r.SelfTachyon.settle,Tachyon.observe,PredictiveConductor.settle=train,emb,self_settle,observe,credit
    def reset():
        r.train,r.embtrain,r.SelfTachyon.settle,Tachyon.observe,PredictiveConductor.settle=tr,et,st,ob,cs
    return reset
def main():
    doc,parent,prior=load();before=digest(parent)
    # Different numeric seeds from R1.1; semantic repeat is retention, not new blind material.
    r.SEED=SEED
    tr,rr,te=r.build(doc)
    training=r.semantic(tr[:32])+r.numbers(doc,"train")[:80]
    # Even-length training and test for exactly equal mean 23-agent budget.
    test=r.semantic(rr+te)+r.numbers(doc,"test")
    random.Random(SEED).shuffle(training);random.Random(SEED+1).shuffle(test)
    result={"schema":"janus.genome0001.r12.micro_self_tachyon.v1","parent_run":PARENT_RUN,"parent_sha256":before,"source_blob":r.GENOME_BLOB,"status":"PILOT_ONLY","native_admission":"HOLD","gs_changed":False,"external_provider_calls":0,"target_units":"log1p(1000 * L2 delta)","arms":{}}
    states={};logs={}
    for arm in ("online_micro","frozen_micro"):
        s=restore(parent);p0=digest([s[0],s[1]])
        m=Micro(learn=arm=="online_micro")
        pre=r.run(copy.deepcopy(s),test,"adaptive",False,SEED)
        reset=instrument(m)
        try:
            first=r.run(s,training[:56],"adaptive",True,SEED+2);cut=len(m.rows)
            second=r.run(s,training[56:],"adaptive",True,SEED+3)
        finally:reset()
        post=r.run(copy.deepcopy(s),test,"adaptive",False,SEED)
        assert digest([s[0],s[1]])==p0 and digest(parent)==before
        assert len(m.rows)>0 and sum(v["actual"][0]>0 for v in m.rows)>0
        assert m.update_count==(2*len(m.rows)-1 if m.learn else 0)
        if m.learn:assert any(v["actual"][1]>0 for v in m.rows)
        # Check all receipts and chain; no later rewriting of precommit.
        chain="0"*64
        for ix,row in enumerate(m.rows):
            assert row["pre"]["seq"]==ix and row["pre"]["previous_receipt"]==chain
            assert digest(row["pre"])==row["receipt"];chain=digest(row)
        assert chain==m.chain
        summary={"before_accuracy":pre["accuracy"],"after_accuracy":post["accuracy"],"by_role":post["by_role"],"training_calls":first["calls"]+second["calls"],"events":len(m.rows),"forecast_updates":m.update_count,"all":m.report(),"second_half":m.report(cut),"chain_sha256":m.chain,"state_after_sha256":digest(r.snap(s)),"self_final_pending":bool(m.pending)}
        result["arms"][arm]=summary
        states[arm]={"semantic":r.snap(s),"micro":{"weights":m.w,"last":m.last,"ema":m.ema,"counts":m.count,"pending":m.pending,"updates":m.update_count}}
        logs[arm]=m.rows
        print("R12_ARM",json.dumps(summary,separators=(",",":")),flush=True)
    assert result["arms"]["online_micro"]["training_calls"]==result["arms"]["frozen_micro"]["training_calls"]
    result["limitations"]=["micro predictor observes but does not yet change learning rate or routing","per adapter gradient step, embedding update batch, group of settled F1-F3 gradients, credit update and SelfTachyon joint step; not per scalar weight","self predictor predicts its whole two-head update including delayed self settlement; final pending target stored","frozen arm uses EMA and persistence still evolving as nonparametric baselines; its own weight delta is zero, not comparable to online self targets","numeric holdout newly seeded; semantic questions are retention, not new generalization","precommit hash chain is internal, not independent external timestamp","prediction of update magnitude, not full vector or future generalization"]
    for name,o in (("r12-report",result),("r12-candidates",states),("r12-micro-ledger",logs)):
        Path(name+".json").write_text(json.dumps(o,ensure_ascii=False,allow_nan=False)+"\n")
    print("R12_COMPLETE_NATIVE_HOLD",flush=True)
if __name__=="__main__":main()
