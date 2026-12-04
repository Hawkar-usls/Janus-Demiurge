"""R8.4 utility memory and conservative router, offline candidate.
Records paired evaluator outcomes, not model self-ratings. The trusted caller
must authenticate evaluator receipts; this module cannot establish independence.
No network, credential access, paid fallback, or automatic admission.
"""
import math, re, sqlite3
from tools.pantheon_r8 import Hold

PROVIDERS=frozenset({"nvidia","openrouter","groq","gemini","cloudflare"})
HEX=re.compile(r"[a-f0-9]{64}")
TASK=re.compile(r"[a-z][a-z0-9_.-]{0,63}")

class UtilityMemory:
    def __init__(self,path):
        self.path=str(path)
        if self.path==":memory:": raise Hold("persistent path required")
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS outcomes (
                receipt TEXT PRIMARY KEY, case_id TEXT NOT NULL,
                provider TEXT NOT NULL, task TEXT NOT NULL,
                baseline INTEGER NOT NULL, external INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL, requests INTEGER NOT NULL,
                UNIQUE(provider,task,case_id))""")
    def record(self, *, receipt, case_id, provider, task, baseline, external,
               latency_ms, requests, evaluator_approved=False):
        if evaluator_approved is not True: raise Hold("evaluator approval missing")
        if (not isinstance(receipt,str) or not HEX.fullmatch(receipt) or
            not isinstance(case_id,str) or not HEX.fullmatch(case_id) or
            provider not in PROVIDERS or not isinstance(task,str) or not TASK.fullmatch(task) or
            type(baseline) is not bool or type(external) is not bool or
            type(latency_ms) is not int or not 0<=latency_ms<=600000 or
            type(requests) is not int or not 1<=requests<=16):
            raise Hold("invalid paired evidence")
        try:
            with sqlite3.connect(self.path,timeout=10) as db:
                db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?)",
                           (receipt,case_id,provider,task,int(baseline),int(external),latency_ms,requests))
        except sqlite3.IntegrityError: raise Hold("duplicate evidence") from None
    def forecast(self,provider,task):
        if provider not in PROVIDERS or not isinstance(task,str) or not TASK.fullmatch(task):
            raise Hold("invalid route")
        with sqlite3.connect(self.path) as db:
            rows=db.execute("SELECT baseline,external,latency_ms,requests FROM outcomes WHERE provider=? AND task=?",(provider,task)).fetchall()
        n=len(rows)
        wins=sum(a==0 and b==1 for a,b,_,_ in rows)
        losses=sum(a==1 and b==0 for a,b,_,_ in rows)
        # Conservative Hoeffding bound on paired delta in [-1,1].
        lower=(wins-losses)/n-math.sqrt(2*math.log(20)/n) if n else -1
        return {"n":n,"wins":wins,"losses":losses,"lower_delta":max(-1,lower),
                "mean_requests":sum(r for _,_,_,r in rows)/n if n else None,
                "mean_latency_ms":sum(t for _,_,t,_ in rows)/n if n else None,
                "status":"EMPIRICAL_CANDIDATE" if n>=30 and lower>0 else "INSUFFICIENT_GAIN_EVIDENCE",
                "independence_verified":False}
    def decide(self,task,*,baseline_pass,authorized_trial=False,public_input=False,
               eligible_providers=(),request_penalty=0.01,latency_penalty_per_second=0.001):
        if type(baseline_pass) is not bool: raise Hold("trusted baseline verdict required")
        if baseline_pass:return {"decision":"LOCAL_SUFFICIENT","provider":None}
        if authorized_trial is not True or public_input is not True:
            return {"decision":"HOLD","provider":None}
        if not all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in (request_penalty,latency_penalty_per_second)):
            raise Hold("invalid cost policy")
        candidates=[]
        for p in sorted(set(eligible_providers)):
            f=self.forecast(p,task)
            if f["status"]!="EMPIRICAL_CANDIDATE":continue
            net=f["lower_delta"]-request_penalty*f["mean_requests"]-latency_penalty_per_second*f["mean_latency_ms"]/1000
            if net>0:candidates.append((net,p,f))
        if not candidates:return {"decision":"HOLD_NO_POSITIVE_LOWER_BOUND","provider":None}
        net,p,f=max(candidates,key=lambda x:(x[0],x[1]))
        return {"decision":"SHADOW_CANDIDATE","provider":p,"net_lower_utility":net,"forecast":f,
                "admission":"HOLD_INDEPENDENT_SNAP_REQUIRED","authority_delta":0}
