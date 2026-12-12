"""Operational becoming, not a physical theory. Reuse original temporal_address Ledger."""
import json,math
from pathlib import Path
from janus_model.extensions import temporal_address as t

def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(p.read_bytes())

def build(history,curiosity,prior=None):
    need(bool(history),"NO_OBSERVED_STATES")
    ledger=t.Ledger()
    origin=ledger.append("GENESIS","becoming/origin",{"parents":[],"checkpoint_sha256":history[0]["parent"],"evidence_sha256":t.digest({"first_observed_parent":history[0]["parent"],"first_receipt":history[0]["receipt_sha256"]}),"outcome":"OBSERVED"})
    # This is the inherited feedback chain, not a global order of all events.
    head=origin["id"];checkpoint=history[0]["parent"];seen=set()
    movement=[];observed_candidate_distance=0.;actual_checkpoint_changes=0
    pairs={c["run"]:c for c in curiosity}
    need(len(pairs)==len(curiosity),"DUPLICATE_PAIR")
    for e in history:
        key=e["run"]+"/"+e["attempt"]
        need(key not in seen and e["parent"]==checkpoint,"LINEAGE_GAP_OR_REPLAY")
        seen.add(key)
        path=Path("janus_model/receipts/training-"+e["run"]+".json")
        receipt=read(path)
        need(t.digest(receipt)==e["receipt_sha256"] and receipt["parent_checkpoint_sha256"]==checkpoint and receipt["status"]==e["candidate_status"],"RECEIPT")
        need(e["candidate_status"] in ("PROMOTED","REJECTED"),"OUTCOME")
        delta=[receipt["candidate_eval_loss"]/receipt["incumbent_eval_loss"]-1,receipt["candidate_anchor_eval_loss"]/receipt["incumbent_anchor_eval_loss"]-1]
        need(delta==e["relative_losses"] and all(math.isfinite(x) and x>-1 for x in delta),"LOSS")
        # Candidate excursion is not realized intellectual time. No common skill
        # battery exists, so actual capability distance and gain remain unknown.
        excursion=sum(abs(math.log1p(x)) for x in delta)
        observed_candidate_distance+=excursion
        next_cp=receipt["candidate_checkpoint_sha256"] if e["candidate_status"]=="PROMOTED" else checkpoint
        t.sha(next_cp)
        actual_checkpoint_changes+=int(next_cp!=checkpoint)
        rec=ledger.append("ADVANCE","becoming/"+key,{"parents":[head],"checkpoint_sha256":next_cp,"evidence_sha256":t.digest(e),"outcome":"SUCCESS" if e["candidate_status"]=="PROMOTED" else "FAILURE"})
        row={"run":e["run"],"attempt":e["attempt"],"logical_epoch":rec["value"]["epoch"],"state_id":rec["id"],"feedback_sha256":t.digest(e),"checkpoint_before":checkpoint,"checkpoint_after":next_cp,"checkpoint_changed":next_cp!=checkpoint,"candidate_excursion_log_loss_l1":excursion,"capability_distance":None,"confirmed_gain":None,"active_training_seconds":e["operation_seconds"],"candidate_steps":e["steps"],"method_pair":None}
        c=pairs.get(e["run"])
        if c:
            need(c["seal"]==t.digest({k:v for k,v in c.items() if k!="seal"}) and e.get("causal_curiosity_seal")==c["seal"],"PAIR_SEAL")
            if c["status"]=="MATCHED_LOCAL_METHOD_PAIR":
                need(c["question_causal_label_eligible"] is False and c["delta_utility_per_question_second"] is None and c["baseline"]["receipt_sha256"]==e["receipt_sha256"],"METHOD_SCOPE")
                need(c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["paired_updates"]==48,"METHOD_PAIR")
                gain=c["alternative"]["utility"]-c["baseline"]["utility"]
                need(gain==c["delta_candidate_utility"] and type(c["extra_candidate_wall_ns"]) is int and c["extra_candidate_wall_ns"]>0,"METHOD_COST")
                row["method_pair"]={"seal":c["seal"],"candidate_utility_delta":gain,"extra_candidate_wall_ns":c["extra_candidate_wall_ns"],"alternative_gate_pass":c["alternative"]["gate_pass"],"additional_steps":24,"acquired_capability":None,"ccv":None}
        movement.append(row);head=rec["id"];checkpoint=next_cp
    journal=ledger.document()
    if prior:
        need(t.verified(prior),"PREVIOUS_BECOMING_SEAL")
        old=prior["logical_journal"]
        need(t.verified(old) and journal["events"][:len(old["events"])]==old["events"] and movement[:len(prior["observations"])]==prior["observations"],"BECOMING_PREFIX")
    local=[x["method_pair"] for x in movement if x["method_pair"]]
    return t.seal({"schema":"janus.becoming.native.r310.v1","logical_journal":journal,"observations":movement,"summary":{"inherited_transitions":len(history),"observed_checkpoint_changes":actual_checkpoint_changes,"candidate_excursion_sum_log_loss_l1":observed_candidate_distance,"candidate_updates":sum(e["steps"] for e in history),"active_training_seconds":sum(e["operation_seconds"] for e in history),"local_method_pairs":len(local),"extra_candidate_updates":sum(x["additional_steps"] for x in local),"alternative_gate_passes":sum(x["alternative_gate_pass"] for x in local),"extra_candidate_wall_ns":sum(x["extra_candidate_wall_ns"] for x in local),"tau_intellectual":None,"confirmed_capability_gain":None,"possible_state_space_measure":None},"scope":"inherited native feedback chain only; candidate excursions not realized capabilities; no physical or consciousness claim; no global clock ordering","authority":False,"gs_delta":0})
