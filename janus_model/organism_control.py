"""JANUS typed organism control. Session-scoped; no credentials or shell execution."""
from __future__ import annotations
import json, re, time, hashlib, math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ROLES={"CORTEX":"memory search","META_REGISTRY":"archive through verified Cortex",
       "CHRONOS":"Kyiv clock and elapsed time","DEMI_HEAD":"evidence accounting",
       "HRAiN":"association","AURA":"semantic context","AUTODIDACT":"learning",
       "RETINA":"observations","BEACON":"telemetry","TACHYON":"temporal analysis",
       "TOPA":"source research","GENESIS":"continuity","VOICE":"neural dialogue",
       "WATCHER":"self-review","BEETLE":"intake","DEMIURGE":"agent management"}
CAPS=("organ.list","clock.read","time.limit","time.status","memory.query",
      "agent.create","agent.run","agent.list","agent.stop","repo.propose")
def seal(r):
    return {**r,"sha256":hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()}
class Control:
    def __init__(self,clock=None,query=None,head=None,monotonic=time.monotonic):
        self.clock=clock or self.default_clock;self.query=query;self.head=head;self.now=monotonic
        self.agents={};self.proposals=[];self.timer=None;self.ledger=[];self.calls=0
    @staticmethod
    def default_clock():
        now=datetime.now(timezone.utc)
        return {"utc":now.isoformat(),"kyiv":now.astimezone(ZoneInfo("Europe/Kyiv")).isoformat(),"accuracy":"SYSTEM_CLOCK_UNCALIBRATED"}
    def create_time_limit(self,mode,seconds=300):
        if mode not in ("focus","rest","workout") or type(seconds) is not int or not 1<=seconds<=1800:
            raise ValueError("INVALID_TIME_LIMIT")
        self.timer={"mode":mode,"start":self.now(),"seconds":seconds}
        return self.time_status()
    def time_status(self):
        if self.timer is None:return {"mode":"idle","remaining_seconds":0}
        t=self.timer;remain=max(0,math.ceil(t["seconds"]-(self.now()-t["start"])))
        return {"mode":t["mode"] if remain else "idle","remaining_seconds":remain,
                "scope":"this session only; no sleeping runner, organ or schedule shutdown"}
    def execute(self,request):
        if not isinstance(request,dict) or set(request)!={"tool","args"} or request["tool"] not in CAPS or not isinstance(request["args"],dict):
            raise ValueError("UNKNOWN_REQUEST")
        tool=request["tool"];a=request["args"];self.calls+=1
        if self.calls>24:raise ValueError("SESSION_CALL_BUDGET")
        fields={"organ.list":set(),"clock.read":set(),"time.limit":{"mode","seconds"},"time.status":set(),
          "memory.query":{"query"},"agent.create":{"id","role"},"agent.run":{"id","query"},"agent.list":set(),"agent.stop":{"id"},
          "repo.propose":{"title","description"}}[tool]
        if set(a)!=fields:raise ValueError("ARGUMENT_SCHEMA")
        if self.head is not None:
            decision=self.head(tool)
            if not isinstance(decision,dict) or decision.get("authority_delta")!=0 or decision.get("high_impact_class") is True:
                raise ValueError("DEMIHEAD_HOLD")
        if tool=="organ.list":
            live={"CHRONOS","DEMIURGE"}|({"CORTEX","META_REGISTRY"} if self.query else set())|({"DEMI_HEAD"} if self.head else set())
            result={k:{"role":v,"status":"CONNECTED_SESSION" if k in live else "REGISTERED_NOT_CONNECTED"} for k,v in ROLES.items()}
        elif tool=="clock.read":result=self.clock()
        elif tool=="time.limit":result=self.create_time_limit(**a)
        elif tool=="time.status":result=self.time_status()
        elif tool=="memory.query":
            q=a["query"]
            if not isinstance(q,str) or not 1<=len(q)<=120:raise ValueError("QUERY_BUDGET")
            if self.query is None:raise ValueError("CORTEX_UNAVAILABLE")
            result=self.query(q)
        elif tool=="agent.create":
            i=a["id"];role=a["role"]
            if not isinstance(i,str) or not re.fullmatch("[a-z][a-z0-9_-]{0,23}",i) or role not in ("archive","clock","review"):
                raise ValueError("AGENT_SCHEMA")
            if i in self.agents or len(self.agents)>=4:raise ValueError("AGENT_LIMIT")
            self.agents[i]={"role":role,"state":"READY","runs":0};result=dict(id=i,**self.agents[i])
        elif tool=="agent.list":result={i:dict(x) for i,x in self.agents.items()}
        elif tool=="agent.stop":
            self.agents[a["id"]]["state"]="STOPPED";result=dict(id=a["id"],**self.agents[a["id"]])
        elif tool=="agent.run":
            i=a["id"];q=a["query"];agent=self.agents[i]
            if agent["state"]!="READY" or agent["runs"]>=3:raise ValueError("AGENT_BUDGET")
            if not isinstance(q,str) or not 1<=len(q)<=120:raise ValueError("QUERY_BUDGET")
            if self.time_status()["mode"]=="rest":raise ValueError("SESSION_REST")
            role=agent["role"]
            if role=="archive":
                if self.query is None:raise ValueError("CORTEX_UNAVAILABLE")
                value=self.query(q)
            elif role=="clock":value=self.clock()
            else:value={"status":"REVIEW_REQUEST_RECORDED","claim":q,"verified_truth":False}
            agent["runs"]+=1;result={"id":i,"role":role,"result":value,"runs":agent["runs"],"neural_agent":False}
        else:
            title=a["title"];description=a["description"]
            if not isinstance(title,str) or not isinstance(description,str) or not 1<=len(title)<=120 or not 1<=len(description)<=2000 or len(self.proposals)>=4:raise ValueError("PROPOSAL_BUDGET")
            result={"repository":"Hawkar-usls/Janus-Demiurge","title":title,"description":description,
                    "state":"PROPOSED_ONLY","requires_review":True,"repository_mutated":False}
            self.proposals.append(result)
        rec=seal({"tool":tool,"args":a,"result":result,"external_effect":False,"authority_delta":0})
        self.ledger.append(rec);return rec
def self_test():
    t=[0.];c=Control(clock=lambda:{"kyiv":"fixture"},query=lambda q:{"query":q,"fixture":True},monotonic=lambda:t[0])
    def call(tool,**args):return c.execute({"tool":tool,"args":args})["result"]
    assert call("clock.read")["kyiv"]=="fixture"
    assert call("organ.list")["RETINA"]["status"]=="REGISTERED_NOT_CONNECTED"
    assert call("time.limit",mode="rest",seconds=10)["remaining_seconds"]==10
    call("agent.create",id="reader",role="archive")
    try:call("agent.run",id="reader",query="memory")
    except ValueError as e:assert str(e)=="SESSION_REST"
    else:raise AssertionError("rest ignored")
    t[0]=11.;assert call("time.status")["mode"]=="idle"
    assert call("agent.run",id="reader",query="memory")["result"]["fixture"]
    call("agent.stop",id="reader")
    try:call("agent.run",id="reader",query="memory")
    except ValueError:pass
    else:raise AssertionError("stopped agent ran")
    assert call("repo.propose",title="test",description="review")["repository_mutated"] is False
    for request in ({"tool":"shell.run","args":{}},{"tool":"time.limit","args":{"mode":"rest","seconds":1801}},
                    {"tool":"clock.read","args":{"url":"bad"}}):
        try:c.execute(request)
        except ValueError:pass
        else:raise AssertionError("invalid action")
    return {"status":"PASS","checks":"clock, inventory, rest expiry, agent lifecycle, proposal, invalid action refusal","scope":"local synthetic controls"}
if __name__=="__main__":print(json.dumps(self_test(),ensure_ascii=False))
