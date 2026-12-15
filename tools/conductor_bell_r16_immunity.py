"""BELL R1.6: immutable measured experience, bounded exact retrieval, no patch authority."""
import argparse, collections, json, pathlib, re
from janus_model.extensions import temporal_address as nimb
from tools.beacon_external_receiver import check as beacon_check

HISTORY_RUN=48429279857
REGEN_RUN=48432807518
REGEN_SHA="700e188c32f08e08c0d6a671875466b6d40dbf0c6e9f0b362898abdc7187d809"
FAMILY="collection_membership_mutation_during_iteration"

def req(ok,reason):
    if not ok: raise ValueError(reason)
def read(path):
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<2000000,"FILE_BOUND")
    return json.loads(path.read_bytes())
def build(history, regen):
    req(nimb.verified(history) and history["schema"]=="janus.monkey.recovery_utility.intake.v1","HISTORY_SEAL")
    beacon_check(regen)
    req(regen["sha256"]==REGEN_SHA and regen["schema"]=="janus.bell.r15.adaptive_regeneration.v1","REGEN_SEAL")
    req(regen["monkey"]["history_sha256"]==history["sha256"] and regen["monkey"]["replay_exact"] is True,"REGEN_BINDING")
    req(regen["production_modified"] is False and regen["authority_delta"]==regen["dispatch_count"]==regen["paid_calls"]==0,"REGEN_AUTHORITY")
    req(regen["agape"]["advisory"]["phase"]=="HOLD" and regen["agape"]["advisory"]["execution_permitted"] is False,"AGAPE_NEGATIVE")
    pairs=history["pairs"]; aggregates=history["aggregate_trials"]; summary=history["summary"]
    req(len(pairs)==128 and len(aggregates)==18 and len({x["sha256"] for x in pairs})==128,"HISTORICAL_COUNT")
    req(all(nimb.verified(x) and x["defect_family"]==FAMILY and x["fresh_training_eligible"] is False and x["effect"]==int(x["after"])-int(x["before"]) for x in pairs),"PAIR_INTEGRITY")
    req(all(nimb.verified(x) and x["scope"]=="AGGREGATE_ONLY_NOT_INDIVIDUAL_LABELS" for x in aggregates),"AGGREGATES")
    req(sum(x["trial"]["losses"]>0 for x in aggregates)==6,"NEGATIVE_HISTORY")
    req(summary["new_training_rows"]==0 and summary["production_admission"] is False and summary["scientific_admission"] is False,"HISTORICAL_SCOPE")
    groups=collections.defaultdict(list)
    for x in pairs:
        groups[(x["defect_family"],x["target"],nimb.canonical(x["features"]).decode())].append(x)
    index=[]
    for (family,target,features),rows in sorted(groups.items()):
        pos=sum(x["effect"]>0 for x in rows);neg=sum(x["effect"]<0 for x in rows)
        index.append({"family":family,"target":target,"features":json.loads(features),
            "positive":pos,"neutral":sum(x["effect"]==0 for x in rows),"negative":neg,
            "all_rollback_exact":all(x["rollback_exact"] is True for x in rows),
            "evidence_ids":sorted(x["sha256"] for x in rows),"scope":"HISTORICAL_EXPOSED",
            "utility_status":"HOLD_COST_AND_DOWNSTREAM_NOT_MEASURED","production_admission":False})
    ledger=nimb.Ledger(history["nimb_journal"])
    req(ledger.tip==summary["nimb_tip"],"NIMB_PARENT")
    parent=ledger.events[-1]["id"]
    ledger.append("ADVANCE","bell-r16-immune-memory",{"parents":[parent],"checkpoint_sha256":nimb.digest(index),
        "evidence_sha256":regen["sha256"],"outcome":"OBSERVED"})
    req(nimb.Ledger(ledger.events).tip==ledger.tip,"NIMB_REPLAY")
    return nimb.seal({"schema":"janus.bell.r16.immune_memory.v1","source_runs":[HISTORY_RUN,REGEN_RUN],
      "history_sha256":history["sha256"],"regeneration_sha256":regen["sha256"],"pairs":pairs,
      "negative_aggregate_history":aggregates,"index":index,"nimb":ledger.document(),
      "agape_incident_advisory":regen["agape"]["advisory"],
      "unknown_incident":regen["monkey"]["new_incident_family"],"authority_delta":0,
      "training_admitted":False,"production_admitted":False,"paid_calls":0,"gs_delta":0})
def retrieve(memory,family,target,features):
    req(nimb.verified(memory) and memory["schema"]=="janus.bell.r16.immune_memory.v1","MEMORY_SEAL")
    req(nimb.Ledger(memory["nimb"]["events"]).tip==memory["nimb"]["tip"],"NIMB_TIP")
    matches=[x for x in memory["index"] if (x["family"],x["target"],x["features"])==(family,target,features)]
    req(len(matches)<=1,"INDEX_DUPLICATE")
    m=matches[0] if matches else None
    candidate=bool(m and m["positive"]>0 and m["negative"]==0 and m["all_rollback_exact"])
    return {"status":"HISTORICAL_CANDIDATE_REQUIRES_NEW_EXAM" if candidate else "HOLD_NO_EXACT_POSITIVE_EVIDENCE",
       "matched":m,"agape_utility":"HOLD_COST_AND_DOWNSTREAM_NOT_MEASURED",
       "patch_authorized":False,"training_admitted":False,"authority_delta":0}
def verify(memory,history,regen):
    req(memory==build(history,regen),"EXACT_MEMORY_REBUILD")
    idx=memory["index"]
    pos=next(x for x in idx if x["positive"]>0 and x["negative"]==0 and x["all_rollback_exact"])
    match=retrieve(memory,pos["family"],pos["target"],pos["features"])
    unknown=retrieve(memory,memory["unknown_incident"],"janus-research-spine.yml",{})
    req(match["status"]=="HISTORICAL_CANDIDATE_REQUIRES_NEW_EXAM" and not match["patch_authorized"],"KNOWN_RETRIEVAL")
    req(unknown["status"]=="HOLD_NO_EXACT_POSITIVE_EVIDENCE" and unknown["matched"] is None,"OOD_REJECTION")
    # No utility score fabricated: cost and downstream usefulness are unmeasured.
    return nimb.seal({"schema":"janus.bell.r16.readback.v1","memory_sha256":memory["sha256"],
       "groups":len(idx),"historical_pairs":len(memory["pairs"]),"regression_trials":sum(x["trial"]["losses"]>0 for x in memory["negative_aggregate_history"]),
       "known_query":match,"actual_transport_incident_query":unknown,"production_admitted":False,"paid_calls":0,"gs_delta":0})
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["build","verify"]);p.add_argument("--history",type=pathlib.Path,required=True);p.add_argument("--regen",type=pathlib.Path,required=True);p.add_argument("--memory",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args()
    history=read(a.history);regen=read(a.regen)
    if a.mode=="build":
        result=build(history,regen);a.memory.parent.mkdir(parents=True,exist_ok=True)
        a.memory.write_bytes(nimb.canonical(result)+b"\n")
    else:
        result=verify(read(a.memory),history,regen)
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_bytes(nimb.canonical(result)+b"\n")
        print("BELL_R16_IMMUNITY",json.dumps(result,sort_keys=True))
if __name__=="__main__": main()
