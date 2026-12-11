"""Recheck paired outcomes outside training. Original EGO receives UNKNOWN."""
import hashlib, json, os, statistics, sys
from pathlib import Path
sys.path.insert(0,str(Path("inputs/ego/research/ego").resolve()))
from critic import review

root=Path("runtime/r46")
def load(name,key):
    b=(root/name).read_bytes()
    if hashlib.sha256(b).hexdigest()!=os.environ[key]:
        raise ValueError(key)
    return json.loads(b)

p=load("policy.json","POLICY")
r=load("report.json","REPORT")
assert p["commit"]==os.environ["GITHUB_SHA"] and r["policy"]==os.environ["POLICY"]
assert r["decision"]==p["decision"] and len(r["shards"])==2 and not r["production_authority"]
seen=set(p["exclude_hash"])
counts={"kept":0,"avoided_best_regression":0,"missed_gate":0,"missed_probe":0}
for s in r["shards"]:
    for ids in s["ids"]:
        assert ids and not seen.intersection(ids) and len(ids)==len(set(ids))
        seen.update(ids)
    assert [t["seed"] for t in s["trials"]]==[46001,46002,46003]
    for t in s["trials"]:
        assert len(t["batches"])==24 and set(t["arms"])==set("ABCL")
        for k,a in t["arms"].items():
            assert len(a["values"])==len(s["base"])==3
            assert a["delta"]==[v/b-1 for v,b in zip(a["values"],s["base"])]
        if p["decision"]=="KEEP":
            counts["kept"]+=1
            counts["avoided_best_regression"]+=max(t["arms"][p["best"]]["delta"][:2])>0
            counts["missed_gate"]+=any(t["arms"][k]["gate"]["promote"] for k in "ABC")
            counts["missed_probe"]+=t["arms"]["L"]["gate"]["promote"]
    for k,a in s["summary"].items():
        assert a["delta"]==[statistics.mean(t["arms"][k]["delta"][i] for t in s["trials"]) for i in range(3)]
        assert a["passes"]==sum(t["arms"][k]["gate"]["promote"] for t in s["trials"])
head=p["commit"]
ego=review(head,{"AUTONOMOUS_ENGINEERING":{"verdict":"UNKNOWN","receipt_sha256":os.environ["REPORT"],"change_sha":head}})
assert not ego["independent_verification"]
(root/"critic.json").write_text(json.dumps(dict(counts=counts,ego=ego,report=os.environ["REPORT"],gs_delta=0)))
print("R46_CRITIC",counts,ego["results"]["AUTONOMOUS_ENGINEERING"]["verdict"])
