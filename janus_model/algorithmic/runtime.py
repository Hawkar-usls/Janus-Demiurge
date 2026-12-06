"""Typed, bounded capability gateway. Research execution is not HOME promotion."""
import hashlib,json,math
from pathlib import Path
from janus_model.algorithmic.rashomon import resolve
from janus_model.algorithmic.skill_coverage import exact,greedy,synthesize
from janus_model.logical_cortex import classify
ROOT=Path(__file__).resolve().parents[2]
REG=ROOT/"protocol/ALGORITHMIC_GENOME_R18.json"
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def load():
    g=json.loads(REG.read_text())
    if g["schema"]!="janus.algorithmic.genome.v1" or g["limits"]!={"paid_budget":0,"network":False,"arbitrary_code":False,"production_admission":False}:raise ValueError("registry scope")
    for s in g["sources"]:
        raw=(ROOT/s["local"]).read_bytes()
        if s["id"]=="SKILL_COVERAGE":raw=raw.replace(b"from janus_model.algorithmic.rashomon import resolve",b"from cinema.rashomon import resolve")
        obj=b"blob "+str(len(raw)).encode()+b"\0"+raw
        fn=hashlib.sha256 if len(s["blob"])==64 else hashlib.sha1
        if fn(obj).hexdigest()!=s["blob"]:raise ValueError("source digest")
    c=dict(g["r17"]["candidate"]);h=c.pop("candidate_sha256")
    if digest(c)!=h:raise ValueError("candidate digest")
    return g
def validate(req):
    if not isinstance(req,dict) or len(json.dumps(req,allow_nan=False).encode())>32000:raise ValueError("request size")
    kind=req.get("kind");expected={"evidence":{"kind","reports"},"team":{"kind","required","agents","budget"},"gated_team":{"kind","required","agents","budget","reports"},"theme":{"kind","text"}}
    if kind not in expected or set(req)!=expected[kind]:raise ValueError("request type")
    if "reports" in req:
        if not isinstance(req["reports"],list) or len(req["reports"])>128:raise ValueError("reports")
        for r in req["reports"]:
            if not isinstance(r,dict) or set(r)!={"root","value","verified"} or type(r["verified"]) is not bool or any(not isinstance(r[k],str) or not 1<=len(r[k])<=160 for k in ("root","value")):raise ValueError("report shape")
    return kind
def run(req,g=None):
    kind=validate(req);g=load() if g is None else g
    # No dispatch on arbitrary paths or dynamically imported code.
    if kind=="evidence":method="RASHOMON";result=resolve(req["reports"])
    elif kind=="team":
        # A feasible greedy solution is only a bound; exact is required unless a cheap lower bound certifies optimum.
        q=greedy(req["required"],req["agents"],req["budget"])
        lower=min((a["cost"] for a in req["agents"]),default=math.inf)
        if q["status"]=="COVERED" and q["cost"]==lower:method="SKILL_GREEDY_CERTIFIED";result=q
        else:method="SKILL_EXACT";result=exact(req["required"],req["agents"],req["budget"])
    elif kind=="gated_team":method="RASHOMON_THEN_EXACT";result=synthesize(req["required"],req["agents"],req["budget"],req["reports"])
    else:
        method="LOGICAL_CORTEX";result=classify(g["r17"]["candidate"]["logical"],req["text"])
        if result["matched"]==0 or result["margin"]<=0:result={"status":"HOLD","reason":"NO_DISCRIMINATING_LEXICAL_EVIDENCE","label":None}
        else:result={"status":"CANDIDATE","label":result["label"],"margin":result["margin"],"matched":result["matched"]}
    out={"schema":"janus.algorithmic.execution.v1","genome_sha256":digest(g),"request_sha256":digest(req),"method":method,"result":result,"authority":"BOUNDED_RESEARCH_EXECUTION","neural_calls":0,"provider_calls":0,"home_admission":False}
    out["receipt_sha256"]=digest(out);return out
