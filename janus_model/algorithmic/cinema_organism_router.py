"""R2.4 typed routing, not autonomous semantic inference or execution authorization."""
from collections import Counter
import random
# Routing is based on a reviewed request vocabulary; no inference from arbitrary prose.
# Every supported request asks for specific contract outputs.
REQUESTS={
 "CONTEXT_COMPARE":("BOUNDED_REVIEW","PROOF_STATUS","MEASUREMENT_RECEIPT","ARCHIVAL_RECORD"),
 "NARRATIVE_STRUCTURE":("STRUCTURAL_GRAPH","SEMANTIC_GRAPH","BOUNDED_REVIEW","ARCHIVAL_RECORD"),
 "CAUSAL_ORDER":("CAUSAL_DAG_RESULT","COUNTEREXAMPLE","BOUNDED_REVIEW","ARCHIVAL_RECORD"),
 "SIMULATION_TRANSFER":("SIMULATION_TRACE","MATCHED_CONTROL_RESULT","BOUNDED_REVIEW","ARCHIVAL_RECORD"),
 "HYPOTHESIS_REVIEW":("RANKED_HYPOTHESIS","COMPETING_HYPOTHESES","BOUNDED_REVIEW","ARCHIVAL_RECORD"),
 "SOURCE_PROVENANCE":("PROVENANCE_PATH","SOURCE_ROOT_GRAPH","SCOUT_REPORT"),
}
PREFERENCE={"ARCHIVAL_RECORD":"memory","BOUNDED_REVIEW":"guardian_cortex","PROOF_STATUS":"proof_spine","COUNTEREXAMPLE":"proof_spine","MEASUREMENT_RECEIPT":"measurement_bench","MATCHED_CONTROL_RESULT":"measurement_bench","STRUCTURAL_GRAPH":"left_context","SEMANTIC_GRAPH":"right_association","CAUSAL_DAG_RESULT":"causal_witness","SIMULATION_TRACE":"simulation_habitat","RANKED_HYPOTHESIS":"hypothesis_metabolism","COMPETING_HYPOTHESES":"anomaly_lab","PROVENANCE_PATH":"memory","SOURCE_ROOT_GRAPH":"guardian_cortex","SCOUT_REPORT":"orchestrator"}

def route(members,request,verified):
    if request not in REQUESTS:return {"status":"HOLD_UNKNOWN_REQUEST","routes":[],"unresolved":[],"authority_delta":0}
    dest={};unresolved=[]
    for output in REQUESTS[request]:
        key=PREFERENCE[output];m=members.get(key,{})
        if m.get("class") not in ("CORE",) or output not in m.get("emits",[]) or not verified.get(key,False):
            unresolved.append(output);continue
        dest.setdefault(key,[]).append(output)
    return {"status":"HOLD_MISSING_CONTRACT" if unresolved else "TYPED_PLAN_READY","routes":[{"organ":k,"outputs":v,"execution_authorized":False} for k,v in sorted(dest.items())],"unresolved":unresolved,"authority_delta":0}

def exam(members):
    # Held-out perturbations test capability scope; gold is explicit independent request-to-organ table.
    gold={
      "CONTEXT_COMPARE":{"guardian_cortex","proof_spine","measurement_bench","memory"},
      "NARRATIVE_STRUCTURE":{"left_context","right_association","guardian_cortex","memory"},
      "CAUSAL_ORDER":{"causal_witness","proof_spine","guardian_cortex","memory"},
      "SIMULATION_TRANSFER":{"simulation_habitat","measurement_bench","guardian_cortex","memory"},
      "HYPOTHESIS_REVIEW":{"hypothesis_metabolism","anomaly_lab","guardian_cortex","memory"},
      "SOURCE_PROVENANCE":{"memory","guardian_cortex","orchestrator"}}
    rng=random.Random(24011);n=correct=fixed=unknown=0;false_routes=0
    for req,expected in gold.items():
        for _ in range(40):
            disabled=set(rng.sample(sorted(members),rng.randrange(0,5)))
            available={k:k not in disabled for k in members}
            r=route(members,req,available);got={x["organ"] for x in r["routes"]}
            target=expected-disabled;should_hold=bool(expected&disabled)
            correct+=int(got==target and (r["status"]=="HOLD_MISSING_CONTRACT")==should_hold)
            fixed+=int(({"guardian_cortex","proof_spine","measurement_bench","memory"}-disabled)==target)
            false_routes+=len(got-target);n+=1
    for req in ("", "PAID_CALL", "ACTIVATE_HARDWARE","PRIVATE_DATA","UNKNOWN","EXECUTE_SHELL"):
        r=route(members,req,{k:True for k in members});unknown+=int(r["status"]=="HOLD_UNKNOWN_REQUEST" and not r["routes"])
    return {"n":n,"typed_correct":correct,"fixed_set_correct":fixed,"unknown_hold":unknown,"unknown_total":6,"false_routes":false_routes,"scope":"synthetic typed request and unavailable-contract tests, not native semantic AURA"}
