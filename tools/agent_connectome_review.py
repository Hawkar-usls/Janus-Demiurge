"""Live artifact audit on original inherited SPAWNCH agent UUIDs.
Read-only documentary review; no synthetic births, network operations or training.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import os

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/"_agent_source"
PARENT_MANIFEST="100572b6d2a2546bc5e981e0117db2bdba3aaa238a9d3ba22ae0c47d7270456f"
PARENT_REPORT="2be01bb3e8a02e170623ed1d8d24683413d7d31efa33e24bcbe1ac785cb6c092"
HRAIN_RUN=48345066336
PARENT_RUN=48286984136
def canon(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
def main():
    # Original historical codec creates only a package shell and loads exact old classes.
    old=load("native_agent_continuity_r11",OLD/"research/ancestral/native_agent_continuity_r11.py")
    orig=(OLD/"janus_genesis/agent.py").read_bytes()
    new=(ROOT/"janus_genesis/agent.py").read_bytes()
    stripped=re.sub(rb"    # BEGIN HRAIN CONNECTOME REVIEW R1\n.*?    # END HRAIN CONNECTOME REVIEW R1\n\n",b"",new,flags=re.S)
    require(stripped==orig,"UNRELATED_AGENT_CODE_CHANGE")
    require((OLD/"janus_genesis/inventory.py").read_bytes()==(ROOT/"janus_genesis/inventory.py").read_bytes(),"INVENTORY_CODE_CHANGE")
    load("janus_genesis.module_integrator",ROOT/"janus_genesis/module_integrator.py")
    Agent=load("janus_genesis.agent_candidate",ROOT/"janus_genesis/agent.py").JanusAgent
    Demiurge=load("janus_genesis.demiurge_candidate",ROOT/"janus_genesis/demiurge.py").Demiurge
    base=Path(os.environ["RUNNER_TEMP"])/"spawnch-parent"
    graph_path=Path(os.environ["RUNNER_TEMP"])/"hrain-connectome/CONNECTOME.json"
    graph_raw=graph_path.read_bytes();graph=json.loads(graph_raw)
    audit_raw=(ROOT/"_audit_source/data/JANUS-FULL-ORGANISM-AUDIT-2026-12-09.json").read_bytes()
    audit=json.loads(audit_raw)
    require(graph["audit_sha256"]==sha(audit_raw),"HRAIN_AUDIT_BINDING")
    require(graph["status"]=="DOCUMENTARY_CONNECTOME_ONLY" and graph["runtime_edges_verified"]==0,"GRAPH_AUTHORITY")
    report=json.loads((base/"continuous-report.json").read_bytes())
    require(report["receipt_sha256"]==PARENT_REPORT==sha(canon({k:v for k,v in report.items() if k!="receipt_sha256"})),"PARENT_REPORT")
    require(report["next_parent_manifest"]==PARENT_MANIFEST and report["next_parent_path"]=="pair-22-baseline","PARENT_PATH")
    base=base/"pair-22-baseline"
    raw=(base/"population-manifest.json").read_bytes()
    require(sha(raw)==PARENT_MANIFEST,"PARENT_MANIFEST")
    records=json.loads(raw)
    require(len(records)==4096 and len({r["id"] for r in records})==4096,"PARENT_POPULATION")
    repos=sorted(r["repo"] for r in audit["repositories"])
    require(0<len(repos)<=64 and len(set(repos))==len(repos),"REPOSITORY_LIMIT")
    # Preserve originals, migrate only in disposable RAM after exact source/field proof.
    agents=[];before={}
    for rec in sorted(records,key=lambda x:x["index"])[:len(repos)]:
        data=(base/"parked"/f'{rec["index"]}.json').read_bytes()
        require(sha(data)==rec["sha256"],"AGENT_BYTES")
        snapshot=json.loads(data)
        a=old.wake(snapshot)
        require(a.id==rec["id"] and old.canonical(old.capture(a))==data,"AGENT_WAKE")
        pre=old.capture(a);pre.pop("rng")
        a.__class__=Agent
        post=old.capture(a);post.pop("rng")
        require(pre==post,"CLASS_MIGRATION_CHANGED_STATE")
        before[a.id]=pre;agents.append(a)
    result=Demiurge.audit_organ_population(agents,repos,graph,max_parallel=16)
    for a in agents:
        after=old.capture(a);after.pop("rng")
        require(after==before[a.id],"AUDIT_MUTATED_AGENT")
    require(result["assigned"]==len(repos),"ASSIGNMENT_COUNT")
    require(all(r["result"]["write_authority"] is False and r["result"]["runtime_verified"] is False for r in result["receipts"]),"AUTHORITY_CEILING")
    result.update({"schema":"janus.demiurge.agent_connectome_review.r1","parent_run":PARENT_RUN,
       "hrain_run":HRAIN_RUN,"hrain_sha256":sha(graph_raw),"audit_sha256":sha(audit_raw),
       "original_population":4096,"historical_uuids_restored":len(agents),"new_births":0,
       "status":"READ_ONLY_HISTORICAL_AGENT_REVIEW","agent_state_unchanged":True,
       "runtime_edges_verified":0,"native_training":False,"production_migration":False,
       "resource_scope":"single public GitHub runner, max 16 concurrent read-only tasks"})
    result["receipt_sha256"]=sha(canon(result))
    out=ROOT/"runtime/agent-connectome";out.mkdir(parents=True,exist_ok=False)
    (out/"RECEIPT.json").write_bytes(canon(result)+b"\n")
    from collections import Counter
    print("AGENT_CONNECTOME_REVIEW",json.dumps({"assigned":result["assigned"],"historical_uuids_restored":len(agents),"max_concurrent_audit_tasks":result["max_concurrent_audit_tasks"],"statuses":dict(Counter(r["result"]["status"] for r in result["receipts"])),"runtime_edges_verified":0,"receipt_sha256":result["receipt_sha256"]},sort_keys=True))
if __name__=="__main__":main()
