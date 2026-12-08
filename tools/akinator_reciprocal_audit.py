"""Separate replay gate; not an independent EGO evaluation."""
import json,hashlib
from pathlib import Path
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
def main():
    d=json.loads(Path("akinator-r12-result.json").read_text());w=json.loads(Path("akinator-r12-weights.json").read_text());events=d["events"];rows=d["rows"];ids=set(d["agents"])
    assert len(ids)==17 and len(rows)==136 and len(events)==408
    prev=None;last={};seen=set()
    for i,item in enumerate(events):
        assert item["seq"]==i and item["prev"]==prev and item["hash"]==digest({k:v for k,v in item.items() if k!="hash"});prev=item["hash"]
    for i,row in enumerate(rows):
        p,a,s=[e["event"] for e in events[3*i:3*i+3]]
        assert p["kind"]=="PRECOMMIT" and a["kind"]=="PEER_ANSWER" and s["kind"]=="SETTLE"
        assert p["sha256"]==digest({k:v for k,v in p.items() if k!="sha256"}) and p["sha256"] not in seen;seen.add(p["sha256"])
        assert p["agent"]==s["agent"]==row["agent"] and p["target"]==a["agent"]==row["target"] and p["question"]==a["question"]==row["question"]
        assert a["precommit"]==s["precommit"]==p["sha256"] and s["answer"]==row["answer"]
        assert p["weight_sha"]==s["before"] and (p["agent"] not in last or last[p["agent"]]==s["before"])
        if row["answer"] is None or not row["train"]:assert s["before"]==s["after"]
        last[p["agent"]]=s["after"]
    assert {r["agent"] for r in rows}=={r["target"] for r in rows}==ids
    assert all(x["sha256"]==digest(x["weights"])==last[x["agent"]] for x in w)
    hold=[r for r in rows if not r["train"] and type(r["answer"]) is bool]
    for m in ("p","frequency","uniform"):
        assert d["brier"][m]==(sum((r[m]-int(r["answer"]))**2 for r in hold)/len(hold) if hold else None)
    print("AKINATOR_R12_REPLAY PASS; promotion HOLD; independent EGO/SNAP not run")
if __name__=="__main__":main()
