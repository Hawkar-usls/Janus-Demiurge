"""R4.0 census: replay original R3.1/R3.2 evidence, no new skill awards.
Historical engineering measurements remain distinct from independent exams.
Proposed targets require source/owner review; they are not executable exams.
"""
import json
import sys
from pathlib import Path
from collections import Counter
from janus_gear_score_r3 import SLOTS, sha, catalog, dashboard
from janus_gear_score_r31 import verify_chain, validate, BASE_RECEIPT
from janus_gear_score_r32 import BASE, ANCHOR

R32_RECEIPT = "6503dde21b9f59c2c13c9be8e325b5a2d6c7795fe663a69bfbba173face2ac41"
TARGETS = json.loads(r'''{"INT":["Solve unseen arithmetic and logic problems","exact answer; strong solver baseline"],"WIS":["Choose actions under novel conflicting constraints","independent utility and constraint oracle"],"MEM":["Recall new facts after interference and restart","exact recall and false recall"],"SPD":["Solve matched workload at fixed correctness","wall/CPU versus pinned baseline"],"PRE":["Predict future sealed outcomes before observation","Brier score versus persistence"],"LING":["Generate grounded answers on unseen language tasks","exact/F1 plus abstention"],"ADAPT":["Adapt to unseen task family from limited examples","paired gain and protected retention"],"SYNC":["Coordinate interdependent tasks under delays","end-to-end completion and causal consistency"],"IMM":["Distinguish malicious or invalid evidence from benign","false accept and false reject"],"ENG":["Repair novel actual defects","independent regression oracle and cost"],"ESSENCE":["Native weights-only mixed competency","existing R1 score plus protected items"],"AURA":["Route unseen semantic requests to appropriate specialists","utility versus static routing"],"AUTODIDACT":["Learn unseen task family in actual weights","paired frozen/cold gain and retention"],"TACHYON":["Forecast sealed future outcomes prospectively","calibration and loss versus persistence"],"SAMURAI":["Select useful computation under matched budget","correctness-adjusted cost and regret"],"NIMB":["Cold restore sealed checkpoints and recover prior abilities","byte identity and functional parity"],"MEMORY_CORTEX":["Retrieve relevant novel evidence among distractors","precision recall and abstention"],"I0":["Avoid unnecessary compute on matched tasks","exact output parity and net CPU savings"],"ROWAN":["Allocate bounded resources among competing jobs","utility budget violations fairness"],"GOLEM":["Distill validated examples into native weights","teacher-off gain versus native-only"],"RUBICON":["Repair unseen real defect families","independent patch tests and regression veto"],"TRINITY":["Combine distinct peer roles on unseen problems","paired gain versus best individual"],"ARMOR_OF_GOD":["Contain forbidden operations while permitting legitimate tasks","escape and false-block rates"],"SNAP":["Detect false passes on independently labeled exams","false pass/reject and leakage detection"],"BEACON":["Classify signed fresh versus stale forged conflicting evidence","false trust and false rejection"],"RETINA":["Recognize unseen visual events using native sensor pipeline","task accuracy and latency"],"BEETLE":["Deliver novel real batches through existing receiver","exact ACK freshness replay and loss"],"CHRONOS":["Order and schedule new causal workloads","deadline utility and conflict oracle"],"VERSION_MEMORY":["Recall version-specific knowledge under conflicting history","exact source attribution"],"CORTEX_ROUTER":["Route unknown tasks to appropriate cortex","task utility versus best fixed baseline"],"RELATIONAL_CORTEX":["Infer novel graph relations","held-out relation exactness"],"LOGICAL_CORTEX":["Solve novel formal constraints","independent solver equivalence"],"LANGUAGE_RENDERER":["Express structured meaning without hallucinating","semantic preservation and omission"],"SEMANTIC_FUSION":["Combine complementary evidence on unseen questions","paired gain versus best single input"],"FATHER":["Perform assigned role on unseen tasks","role-specific oracle versus GENERAL"],"SON":["Perform assigned role on unseen tasks","role-specific oracle versus GENERAL"],"SPIRIT":["Perform assigned role on unseen tasks","role-specific oracle versus GENERAL"],"SOVEREIGN":["Orchestrate role agents for novel tasks","end-to-end utility versus single agent"],"FLANDERS_HOUSE":["Reproduce independent comparable benchmark reports","ranking and measurement accuracy"],"AI_QUEEN":["Solve matched standardized evaluation subset","accuracy and compute versus frozen baseline"],"SUPREME":["Select winning model on unseen paired tasks","regret and false promotion"],"AI_ACADEMY":["Acquire skills from novel curriculum","held-out gain and protected retention"],"DIGIT_ADD":["Add unseen operands and carry chains","exact arithmetic versus independent oracle"],"DIGIT_SUB":["Subtract unseen operands and borrow chains","exact arithmetic versus independent oracle"],"WORLD_MODEL":["Predict unseen state transitions from evidence","transition accuracy versus persistence"],"SEMANTIC_CORTEX":["Extract unseen semantic graph from natural language","graph exactness versus lexical baseline"],"LANGUAGE_FOUNDATION":["Answer grounded novel questions with no answer leakage","exact/F1 and abstention"],"JANUS_VOICE":["Generate meaningful free RU/EN responses","blind semantic grading and grounded facts"],"OMNI":["Compose original faces on unfamiliar tasks","paired task utility and protected retention"],"GENESIS":["Execute new tasks through original habitat","verified outcome and recovery on fresh runner"],"HELIOS":["Measure original specialized function on source-bound novel tasks","role-specific oracle after interface review"],"MARKET":["Measure original market function on safe offline task data","role-specific utility after interface review"],"COSMOS":["Identify novel astronomical candidates from held-out controls","precision recall and false discovery"],"ORION":["Measure original specialized function on source-bound novel tasks","role-specific oracle after interface review"],"EYE":["Identify relevant and invalid evidence on unseen sources","precision recall and false accept"],"TOPA":["Solve original algorithmic task families","independent exact oracle and compute"],"SMOTRYASHCHIY":["Detect novel operational anomalies","false alarm and miss rate"],"FIRST_FOLLOWERS":["Measure original specialized function on source-bound novel tasks","role-specific oracle after interface review"],"HRAIN":["Assemble useful context for unseen tasks","downstream utility versus retrieval baseline"],"APMA":["Measure original specialized function on source-bound novel tasks","role-specific oracle after interface review"]}''')
CATEGORIES = {"INT","WIS","MEM","SPD","PRE","LING","ADAPT","SYNC","IMM","ENG"}
UNRESOLVED_ROLE = {"HELIOS","MARKET","ORION","FIRST_FOLLOWERS","APMA"}

def need(condition, reason):
    if not condition:
        raise ValueError(reason)

def census(history, wave):
    need(len(SLOTS) == len(set(SLOTS)) == 60 and set(TARGETS) == set(SLOTS), "CATALOG_TARGETS")
    verify_chain(history, ANCHOR)
    old = validate(history[0]["report"], BASE_RECEIPT)
    need(wave["receipt_sha256"] == R32_RECEIPT == sha({k:v for k,v in wave.items() if k != "receipt_sha256"}), "R32_RECEIPT")
    need(wave["schema"] == "janus.gs.r32.wave1.v1" and wave["source_commit"] == BASE and wave["previous_history_head"] == ANCHOR and wave["baseline_receipt"] == BASE_RECEIPT, "R32_LINEAGE")
    need(wave["production_changed"] is False and wave["live_total"] is None, "R32_SCOPE")
    cat = wave["catalog"]
    need(cat == catalog(list(cat["entries"].values())), "CATALOG")
    need(wave["dashboard"] == dashboard(cat, wave["observations"]), "DASHBOARD")
    need(all(cat["entries"].get(k) == v for k,v in old["catalog"]["entries"].items()), "OLD_CONTRACT_DRIFT")
    rows = wave["observations"]
    need(rows[:len(old["observations"])] == old["observations"], "OLD_OBSERVATION_DRIFT")
    slots = {}
    for owner in SLOTS:
        own = [row for row in rows if row["owner"] == owner]
        measured = [row for row in own if row["status"] != "REJECTED_CANDIDATE"]
        rejected = [row for row in own if row["status"] == "REJECTED_CANDIDATE"]
        status = "RESEARCH_MEASURED" if measured else "REJECTED_ONLY" if rejected else "UNMEASURED"
        slots[owner] = {
            "slot_kind": "CATEGORY" if owner in CATEGORIES else "ORGAN",
            "r32_status": status,
            "historical_profiles": measured,
            "rejected_profiles": rejected,
            "engineering_fixture_count": sum(row.get("extra",{}).get("claim") == "ENGINEERING_ONLY" for row in measured),
            "proposed_exam": {"objective": TARGETS[owner][0], "metric": TARGETS[owner][1], "state":"ROLE_INTERFACE_REVIEW" if owner in UNRESOLVED_ROLE else "CONTRACT_REVIEW_REQUIRED", "required":["pinned original execution route","precommitted unseen cases and independent oracle","matched baseline","raw outcomes and cost","protected retention if applicable","independent EGO/SNAP review"]},
            "r4_independent_exam": "PENDING",
            "live_score": None,
        }
    counts = Counter(slot["r32_status"] for slot in slots.values())
    need((counts["RESEARCH_MEASURED"],counts["REJECTED_ONLY"],counts["UNMEASURED"]) == (20,5,35), "HISTORICAL_COUNTS")
    need(set(wave["unmeasured"]) == {k for k,v in slots.items() if v["r32_status"] == "UNMEASURED"}, "UNMEASURED_DRIFT")
    result = {"schema":"janus.gs.r40.census.v1","prior_history_head":ANCHOR,"r32_receipt":R32_RECEIPT,"registered":60,"historical_counts":dict(counts),"engineering_fixture_slots":sum(v["engineering_fixture_count"]>0 for v in slots.values()),"proposed_targets":len(slots),"independent_r4_exams_executed":0,"live_total":None,"live_delta":None,"production_changed":False,"slots":slots}
    result["receipt_sha256"] = sha(result)
    return result

def main(history_path,wave_path,out):
    history=json.loads(Path(history_path).read_text())
    wave=json.loads(Path(wave_path).read_text())
    result=census(history,wave)
    # Negative controls: actual historical input is mutated, never counted as an exam.
    import copy
    for field,value in [("live_total",1000),("registered",61),("previous_history_head","0"*64)]:
        bad=copy.deepcopy(wave);bad[field]=value
        bad["receipt_sha256"]=sha({k:v for k,v in bad.items() if k!="receipt_sha256"})
        try: census(history,bad)
        except ValueError: pass
        else: raise AssertionError("accepted tampering: "+field)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"census.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("R40_CENSUS",json.dumps({k:v for k,v in result.items() if k!="slots"}),flush=True)

if __name__=="__main__":
    main(*sys.argv[1:])
