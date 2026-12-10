"""ANARCHY R1.7 cross-job witness transport and merge.
A cell is a transport worker, not an independent source of CI truth.
Content hashes protect integrity, not sender authentication.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from anarchy_r11_journal import digest
from anarchy_coverage import SEED, seed_ids
from anarchy_r15_homeostasis import plan, autoimmune_gate

def verify_report(report):
    body=dict(report)
    claimed=body.pop("digest",None)
    if body.get("schema")!="janus.anarchy.public-witness.v1.6" or claimed!=digest(body):
        raise ValueError("report digest/schema")
    if body.get("organ_health_confirmed")!=0 or body.get("native_admission") is not False:
        raise ValueError("scope escalation")
    rows=body["rows"]
    if len(rows)!=body["declared_count"] or len({r["repository"].lower() for r in rows})!=len(rows):
        raise ValueError("incomplete/duplicate inventory")
    if any(r["organ_health"]!="UNKNOWN" for r in rows): raise ValueError("health escalation")
    return claimed

def packet(report,cell,total=2):
    root=verify_report(report)
    if type(cell) is not int or type(total) is not int or not 0<=cell<total<=16:
        raise ValueError("partition")
    rows=sorted(report["rows"],key=lambda r:r["repository"].lower())
    body=dict(schema="janus.anarchy.immune.packet.v1.7",source_root=root,
        cell=cell,total=total,rows=[r for i,r in enumerate(rows) if i%total==cell],
        authority=False,source_independence_added=0)
    return dict(body,digest=digest(body))

def merge(report,packets,total=2):
    root=verify_report(report)
    expected={i:packet(report,i,total) for i in range(total)}
    unique={}; conflicts=[]; rejected=0
    for p in packets:
        body=dict(p); h=body.pop("digest",None)
        if digest(body)!=h or body.get("source_root")!=root:
            rejected+=1; continue
        cell=body.get("cell")
        if type(cell) is not int or cell not in expected or p!=expected[cell]:
            conflicts.append(h);continue
        unique[h]=p
    present={p["cell"] for p in unique.values()}
    missing=sorted(set(expected)-present)
    rows=sorted([r for p in unique.values() for r in p["rows"]],key=lambda r:r["repository"].lower())
    complete=not missing and not conflicts and not rejected
    return dict(schema="janus.anarchy.immune.union.v1.7",source_root=root,
        packet_hashes=sorted(unique),missing_cells=missing,conflict_hashes=sorted(set(conflicts)),
        rejected=rejected,rows=rows,complete_transport=complete,
        source_root_count=1 if unique else 0,source_independence_added=0,
        native_health="UNKNOWN",native_admission=False)

def profiles(seed,union):
    # Include newly declared repositories even when absent in the old seed.
    ids=seed_ids(seed)|{"repo:"+r["repository"].lower() for r in union["rows"]}
    current={"repo:"+r["repository"].lower():r for r in union["rows"]}
    states={i:dict(state="UNKNOWN",receipt=None) for i in ids}
    coverage=dict(states=states,inventory_hash=digest(sorted(ids)))
    # No validated dependency graph in this input. Never invent links.
    advice=plan(coverage,{})
    out=[]
    for r in advice["rows"]:
        i=r["id"]; witness=current.get(i)
        assert autoimmune_gate(r["state"],r["action"])=="ADVISORY_ONLY"
        out.append(dict(id=i,health="UNKNOWN",profile_status="UNCONFIGURED",
            scoped_ci_receipts=len(witness["ci"]) if witness else 0,
            observation_action=r["action"],authority=False))
    return dict(schema="janus.anarchy.immune.profiles.v1.7",inventory_count=len(ids),
        profiles=out,source_root=union["source_root"],transport_complete=union["complete_transport"],
        dependency_graph="HOLD",cascade_prediction="HOLD",budget_authority="NONE",
        rubicon_requests=[dict(id=r["id"],action=r["observation_action"],authority=False) for r in out],
        native_admission=False,global_health="HOLD",paid_model_calls=0,external_effects=0,gs_delta=0)

def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def self_test():
    rows=[dict(repository="Hawkar-usls/"+x,organ_health="UNKNOWN",ci=[]) for x in ("A","B","C")]
    report=dict(schema="janus.anarchy.public-witness.v1.6",rows=rows,declared_count=3,
                organ_health_confirmed=0,native_admission=False)
    report["digest"]=digest(report)
    a,b=packet(report,0),packet(report,1)
    m=merge(report,[a,b,a])
    assert m==merge(report,[b,a])
    assert m["complete_transport"] and len(m["rows"])==3 and m["source_root_count"]==1
    assert merge(report,[a])["missing_cells"]==[1]
    bad=dict(a);bad["rows"]=[]
    assert merge(report,[bad,b])["rejected"]==1
    bad["digest"]=digest({k:v for k,v in bad.items() if k!="digest"})
    assert merge(report,[a,b,bad])["conflict_hashes"]
    seed=load(SEED)
    p=profiles(seed,m)
    assert p["inventory_count"]==len(seed_ids(seed)|{"repo:"+r["repository"].lower() for r in rows})
    assert all(x["health"]=="UNKNOWN" and not x["authority"] for x in p["profiles"])
    assert p["paid_model_calls"]==p["external_effects"]==p["gs_delta"]==0
    print("ANARCHY R1.7 transport integrity and source independence exam PASS")

def main():
    p=argparse.ArgumentParser();p.add_argument("--report");p.add_argument("--cell",type=int)
    p.add_argument("--packets",nargs="+");p.add_argument("--out")
    args=p.parse_args()
    if not args.report:self_test();return
    report=load(args.report)
    if not args.out:p.error("--out required")
    if args.cell is not None:
        write(args.out,packet(report,args.cell));return
    if not args.packets:p.error("--packets required")
    m=merge(report,[load(x) for x in args.packets])
    p=profiles(load(SEED),m)
    write(args.out,dict(union=m,profiles=p))
    print(f"Transport complete={m['complete_transport']}; rows={len(m['rows'])}; profiles={p['inventory_count']}; independent source roots={m['source_root_count']}")
    if not m["complete_transport"]:raise SystemExit(1)

if __name__=="__main__":main()
