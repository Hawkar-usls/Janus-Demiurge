"""R17 bounded research orchestrator. No provider execution or production authority."""
import hashlib,json,re
from pathlib import Path
from tools.golem_r15_federation import manifest
from tools.scavenger_r21_atlas import choose
from nimb_r2 import Journal
ROOT=Path(__file__).resolve().parents[1]
PIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def allocation():
    d=json.loads((ROOT/"protocol/GOLEM_COGNITIVE_ORGAN_ALLOCATION_R16_3.json").read_text())
    rows={p["id"]:p for p in d["providers"]}
    if len(rows)!=16 or len(d["providers"])!=16: raise ValueError("inventory")
    for p in manifest()["providers"]:
        r=rows[p["id"]]
        if set(r["roles"])!=set(p["capabilities"]) or r["repo"]!=p["repo"] or r["execution"]!="HOLD":
            raise ValueError("role drift")
    if any(p["execution"]!="HOLD" for p in rows.values()): raise ValueError("execution grant")
    return rows
def plan(organ,capability,repository,routes,ledger,now,*,baseline_pass,public_input):
    rows=allocation()
    valid=[]
    for r in routes:
        p=rows.get(r.get("provider"))
        if (p and p.get("repo")==repository and p["kind"]=="inference"
            and organ in p["roles"].get(capability,[])
            and r.get("training_rights_reviewed") is True):
            valid.append(r)
    return {**choose(valid,ledger,now,baseline_pass=baseline_pass,public_input=public_input),
            "execution_authority":False,"scope":"LOCAL_SHADOW_ONLY"}
def task(language,a,b,kind):
    if language not in ("ru","en") or kind not in ("add","lookup") or type(a)!=int or type(b)!=int or not 0<=a<=99 or not 0<=b<=99:
        raise ValueError("invalid task")
    question={("ru","add"):"Сумма?",("en","add"):"Sum?",("ru","lookup"):"Значение x?",("en","lookup"):"Value of x?"}[language,kind]
    return {"language":language,"a":a,"b":b,"kind":kind,"prompt":f"x={a}; y={b}. {question} Answer:"}
def oracle(t):
    if t!=task(t["language"],t["a"],t["b"],t["kind"]):raise ValueError("task changed")
    return str(t["a"]+t["b"] if t["kind"]=="add" else t["a"])
def exchange(j,branch,t,father,spirit):
    """Fixture teacher proposals, not genuine external or Trinity model speech."""
    gold=oracle(t); tid=digest(t)
    for role,answer in (("FATHER",father),("SPIRIT",spirit)):
        if not isinstance(answer,str) or not re.fullmatch(r"[0-9]{1,3}",answer):raise ValueError("invalid answer")
        j.record(branch,tid+":"+role,"SUCCESS" if answer==gold else "FAILURE",
                 {"role":role,"source":"DETERMINISTIC_FIXTURE","task":t,"answer":answer})
    accepted=father==spirit==gold
    j.record(branch,tid+":SON","SUCCESS" if accepted else "DEFERRED",
             {"role":"SON","task":t,"eligible":accepted,"source":"EXACT_ORACLE","answer":gold if accepted else None})
    return {"task":t,"answer":gold} if accepted else None
def new_journal(path):
    j=Journal(path); s=j.state({"checkpoint_sha256":PIN,"scope":"R17_RESEARCH"})
    return j,s,j.fork(0,s)
def retention(base,candidate):
    if set(base["items"])!=set(candidate["items"]):raise ValueError("different exam")
    if any(type(v)!=bool for x in (base,candidate) for v in x["items"].values()):raise ValueError("invalid scores")
    import math
    if not all(type(x["anchor_nll"]) in (int,float) and math.isfinite(x["anchor_nll"]) and x["anchor_nll"]>=0 for x in (base,candidate)):raise ValueError("invalid anchor")
    loss=sum(v and not candidate["items"][k] for k,v in base["items"].items())
    gain=sum(v and not base["items"][k] for k,v in candidate["items"].items())
    delta=candidate["anchor_nll"]-base["anchor_nll"]
    return {"new_items":gain,"old_item_losses":loss,"anchor_delta":delta,
            "research_gate":gain>0 and loss==0 and delta<=0.02,
            "production_admission":False}
