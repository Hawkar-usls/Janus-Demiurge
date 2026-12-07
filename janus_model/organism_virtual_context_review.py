"""Organism-wide disposition and research evidence routing.
Reuses canonical gateway spiral packet; no organ invocation, write or admission.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen,Request

COVERAGE_KEYS=("legacy_modules","gear_score_slots","federated_members","additional_review_candidates")
REQUIRED_GS={"AURA","AUTODIDACT","TACHYON","SAMURAI","NIMB","MEMORY_CORTEX","I0","ROWAN","RUBICON","ARMOR_OF_GOD","SNAP","BEACON","CHRONOS","HRAIN","CORTEX_ROUTER","RELATIONAL_CORTEX","LOGICAL_CORTEX","SEMANTIC_FUSION","VERSION_MEMORY","TRINITY"}
REQUIRED_EXTRA={"KEY","HOME","RENAISSANCE","NIMB_GLOW","iNaiHR","DEMI_HEAD","APMA","AIFC","RUBICON_FORGE","AXLE_CHRONOS"}
REQUIRED_MEMBERS={"gateway","memory","left_context","right_association","guardian_cortex","orchestrator","measurement_bench","causal_witness","proof_spine","simulation_habitat","hypothesis_metabolism","anomaly_lab"}

def seal(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def fetch_pinned(commit,path,blob=None):
    if len(commit)!=40 or any(c not in "0123456789abcdef" for c in commit) or not path.startswith("data/") or ".." in path:raise ValueError("PIN")
    url="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/"+commit+"/"+path
    with urlopen(Request(url,headers={"User-Agent":"JANUS-ORGANISM-RESEARCH"}),timeout=30) as r:raw=r.read(1000001)
    if len(raw)>1000000:raise ValueError("BYTE_BUDGET")
    if blob is not None and hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()!=blob:raise ValueError("BLOB")
    return json.loads(raw)

def validate_evidence(record):
    if record["id"]!="JANUS_ORGANISM_VIRTUAL_CONTEXT_EVIDENCE_20261207" or record["production_admitted"] is not False:raise ValueError("EVIDENCE_SCOPE")
    by={}
    for x in record["evidence"]:
        name=x["name"]
        if name in by:raise ValueError("DUPLICATE_EVIDENCE")
        d=json.loads(x["raw_json"])
        if d["sha256"]!=x["receipt_sha256"] or d["production_admitted"] is not False or d["paid_provider_calls"]!=0:raise ValueError("RECEIPT_SCOPE")
        full=x["receipt_scope"]=="FULL_RECEIPT"
        if full and seal({k:v for k,v in d.items() if k!="sha256"})!=d["sha256"]:raise ValueError("RECEIPT_HASH")
        by[name]=(d,x,full)
    if set(by)!={"atlas","real_knowledge","dynamic_receptors","continuity"}:raise ValueError("EVIDENCE_COVERAGE")
    checkpoints={d.get("checkpoint",d.get("checkpoint_sha256")) for d,_,_ in by.values()}
    if len(checkpoints)!=1 or None in checkpoints:raise ValueError("CHECKPOINT_BINDING")
    a=by["atlas"][0];r=by["real_knowledge"][0];g=by["dynamic_receptors"][0];c=by["continuity"][0]
    ds=[s["DYNAMIC"] for layout in g["scores"].values() for s in layout.values()]
    cs=list(c["scores"].values())
    summary={"verified_routes":a["verified_two_hop_routes"],"routes_total":a["candidate_routes"],
       "real_literal_correct":r["neural_literal_comparison_correct"],"real_literal_total":r["neural_literal_comparison_total"],
       "dynamic_correct":sum(x["correct"] for x in ds),"dynamic_total":sum(x["tasks"] for x in ds),
       "dynamic_pairs_correct":sum(x["pairs_correct"] for x in ds),
       "continuity_matches":sum(x["semantic_matches"] for x in cs),"continuity_total":sum(x["tasks"] for x in cs),
       "task_specific_vcs_pages":c["candidate_vcs_pages"],"general_vcs_pages":g["candidate_vcs_pages"],
       "full_receipts_hash_verified":sum(full for _,_,full in by.values()),"log_projections_not_full_receipts":sum(not full for _,_,full in by.values())}
    return summary,[{"name":k,"run":x["run"],"job":x["job"],"receipt_sha256":x["receipt_sha256"],"full_payload_hash_verified":full} for k,(_,x,full) in by.items()]

def plan(cov,canonical,gateway,private):
    members=canonical["members"];rows=[]
    def add(ns,key,role,disp,why):
        rows.append({"namespace":ns,"id":key,"role":role,"disposition":disp,"reason":why,"live_execution":False})
    if cov["policy"]["paid_budget"]!=0 or cov["policy"]["cross_repo_write_default"]!="DENY":raise ValueError("POLICY")
    for x in cov["legacy_modules"]:add("legacy",x["id"],x["type"],"HOLD_MISSING_INTERFACE","Historical ID; alias and runtime contract unresolved")
    for x in cov["gear_score_slots"]:
        k=x["id"];add("gs",k,x["proposed_role"],"REQUIRED" if k in REQUIRED_GS else "CONDITIONAL","Capability review; no GS credit or execution inferred")
    if set(cov["federation_members"])!=set(members):raise ValueError("FEDERATION_DRIFT")
    if set(gateway)!=set(k for k,v in members.items() if v["class"]!="PRIVATE_GATED"):raise ValueError("PUBLIC_GATEWAY_DRIFT")
    for k,v in members.items():
        gated=v["class"]=="PRIVATE_GATED"
        if not gated and gateway[k]!=v["repo"]:raise ValueError("REPO_DRIFT")
        add("federation",k,v["role"],"HOLD_MISSING_INTERFACE" if gated else "REQUIRED" if k in REQUIRED_MEMBERS else "CONDITIONAL",
            "Private access requires explicit binding" if gated else "Canonical member; typed route and receipt required for live use")
    for x in cov["additional_review_candidates"]:
        k=x["id"];add("additional",k,"REVIEW","REQUIRED" if k in REQUIRED_EXTRA else "HOLD_MISSING_INTERFACE","Resolve aliases and verify actual contract before use")
    for k in sorted(set(private)-set(members)):add("gateway_private_extra",k,"PRIVATE_GATED","HOLD_MISSING_INTERFACE","Not a canonical member; explicit binding required; locator not exported")
    keys=[(x["namespace"],x["id"]) for x in rows]
    expected=sum(cov["counts"][k] for k in COVERAGE_KEYS)
    if len(keys)!=len(set(keys)) or len(rows)!=expected+len(set(private)-set(members)):raise ValueError("COVERAGE")
    return rows,expected

def run(gateway_root,out):
    sys.path.insert(0,str(gateway_root.resolve()))
    from mcp_gateway.organism_tools import ORGAN_REPOS,PRIVATE_ORGAN_ENVS,build_spiral_pass_packet,validate_spiral_transition
    canonical=json.loads((gateway_root/"organism/JANUS_ORGANISM_v1.json").read_text())
    cov=fetch_pinned("d55d016830999fc86f2df9ffd1368f5cda7c9076","data/JANUS-CINEMA-R23-ALL-MODULE-COVERAGE.json","6b8caaff3b3043b5d0aa9e5ab6706a26cafe7e5f")
    evidence=fetch_pinned("f70b468f9e5affda4862c910c0231409ab643575","data/JANUS_ORGANISM_VIRTUAL_CONTEXT_EVIDENCE_20261207.json")
    summary,refs=validate_evidence(evidence)
    rows,count=plan(cov,canonical,ORGAN_REPOS,PRIVATE_ORGAN_ENVS)
    # Reuse existing gateway's canonical spiral packet and transition law.
    packet=build_spiral_pass_packet("Assess verified virtual-memory capability; preserve rejected dynamic receptors and route future real knowledge tasks.",turn=1,
        active_constraints=["FREE_ONLY","READ_ONLY","NO_AUTHORITY_EXPANSION","NO_PRODUCTION_ADMISSION","NO_USER_PC","PRESERVE_NEGATIVE_RESULTS"],
        evidence_refs=[f"gh-run:{x['run']}:receipt:{x['receipt_sha256']}" for x in refs])
    next_hash=seal({"parent":packet["input_state_hash"],"observed":summary})
    transition=validate_spiral_transition(packet["input_state_hash"],next_hash,["NEW_EVIDENCE","FALSIFIED_BRANCH"])
    # Explicit read-only contract bindings, not pretend execution of the organs.
    requirements={"left_context":"STRUCTURAL_GRAPH","right_association":"SEMANTIC_GRAPH","guardian_cortex":"BOUNDED_REVIEW","memory":"ARCHIVAL_RECORD","measurement_bench":"MATCHED_CONTROL_RESULT","causal_witness":"WITNESS_RECEIPT","proof_spine":"COUNTEREXAMPLE","orchestrator":"SCOUT_REPORT","simulation_habitat":"PORTABLE_STATE"}
    route=[]
    for k,typ in requirements.items():
        m=canonical["members"][k]
        if typ not in m["emits"] or k not in ORGAN_REPOS:raise ValueError("TYPED_ROUTE_HOLD")
        route.append({"member":k,"requested_output":typ,"execution_authorized":False,"status":"CONTRACT_PRESENT_LIVE_UNVERIFIED"})
    result={"schema":"janus.organism.virtual_context.review.v1","coverage_positions":count,"gateway_extra_private_positions":len(rows)-count,
        "unique_module_total":None,"coverage_rows":rows,"evidence_summary":summary,"evidence_refs":refs,"spiral_packet":packet,
        "spiral_transition":transition,"typed_review_plan":route,"live_organ_calls":0,"durable_nimb_runtime":False,
        "home":"HOLD","gs_delta":0,"paid_provider_calls":0,"production_admitted":False}
    result["sha256"]=seal(result)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({k:v for k,v in result.items() if k not in ("coverage_rows","spiral_packet","spiral_transition","typed_review_plan","evidence_refs")},sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--gateway",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.gateway,a.out)
