"""R65D: bounded native candidate dose challenge after exhausted negative R65C.
Existing MAAT and promotion gates remain unchanged. No force_train, no external AI.
"""
import hashlib,json,math,os,subprocess,sys
from pathlib import Path
from janus_model.extensions import temporal_address as t
ROOT=Path("janus_model/state/r65d-native-homeostasis")
RUN=Path("runtime/temporal-allocation-r32")
R3=Path("demiurge/conductor/state/R3_ANTI_DOMINANCE/f0a04b1bad845e4883eeae598bb3f8de1f2d2b3a6b300e99a1ef314f7a5f62a5/result.json")
R3_SEAL="359282568676cb52d9eea3804b5fc0cb0f193903d46dd43b794ab235c2474bd6"
PARENT=Path("janus_model/checkpoints/promoted.pt")
STATE=Path("janus_model/state/JANUS_MODEL_STATE.json")
LR=.0000075
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def checked(p):
    v=read(p);need(t.verified(v),"R65D_SEAL");return v
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("xb") as f:f.write(t.canonical(v)+b"\n")
def scope():
    return os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
def propose(p,parent):
    if not scope() or not parent or p.get("phylogenesis_route",{}).get("status")!="HOLD_DESCENDANT_METHOD_EVIDENCE":return None
    if p.get("run")!=os.environ["GITHUB_RUN_ID"] or p.get("attempt")!="1" or p.get("parent")!=parent:return None
    need(hashfile(PARENT)==parent==read(STATE)["checkpoint_sha256"],"R65D_PARENT")
    corpus=read(Path("runtime/corpus/corpus_manifest.json"))
    need(corpus["source_digest"]==p["corpus"] and corpus["anchor_is_training_source"] is False,"R65D_CORPUS")
    # Anti-dominance informs the research priority only; scout outcomes are not
    # labels for the native model and never grant permission to promote.
    r3=checked(R3);need(r3["sha256"]==R3_SEAL and r3["new_agent_updates"]==192 and r3["screen"]=="FAIL" and r3["authority"] is False,"R65D_R3")
    pairs=[];positive=[]
    for f in sorted(Path("janus_model/state/r65c-protected-exploration").glob("*/result.json")):
        v=checked(f)
        if v["parent"]!=parent:continue
        plan=checked(f.parent/"plan.json")
        need(v["plan_sha256"]==plan["sha256"] and v["identity"]==plan["identity"] and plan["parent"]==parent and v["gradient_updates"]==48 and v["authority"] is False and v["production_promotion"] is False,"R65D_PAIR")
        need(v["learning_rates"]=={"REFERENCE":.00003,"FEEDBACK":.000015},"R65D_DOSES")
        a,b=v["arms"]["REFERENCE"],v["arms"]["FEEDBACK"]
        need(a["batch_sha256"]==b["batch_sha256"] and all(math.isfinite(x) for row in (a,b) for x in row["relative_losses"]),"R65D_MEASURED")
        if a["gate_pass"] or not b["relative_losses"][1]<a["relative_losses"][1]:return None
        if b["gate_pass"]:
            positive.append((v,plan))
        for label,row in v["arms"].items():
            rec=read(f.parent/(label+".training.json"))
            need(t.digest(rec)==row["receipt_sha256"] and rec["parent_checkpoint_sha256"]==parent and rec["steps"]==24 and rec["promotion_gate"]["promote"] is row["gate_pass"],"R65D_NATIVE_RECEIPT")
            need(rec["source_digest"]==plan["corpus"] and rec["evaluation_contract_sha256"]==corpus["evaluation_contract_sha256"],"R65D_SOURCE_CONTRACT")
            delta=[rec["candidate_eval_loss"]/rec["incumbent_eval_loss"]-1,rec["candidate_anchor_eval_loss"]/rec["incumbent_anchor_eval_loss"]-1]
            need(delta==row["relative_losses"],"R65D_RELATIVE_LOSSES")
            if row["gate_pass"]:
                gate=rec["promotion_gate"];cr=rec["continuity"]["receipt"]
                need(label=="FEEDBACK" and gate["adaptive_nonregression"] is True and gate["anchor_nonregression"] is True and gate["meaningful_improvement"] is True and rec["status"]=="PROMOTED" and rec["continuity"]["resumed_from_step"]==12 and cr["step"]==cr["target"]==24,"R65F_POSITIVE_RESUMED_WITNESS")
        pairs.append(v)
    if len(pairs)!=3:return None
    pairs.sort(key=lambda x:int(x["run"]))
    need([v["previous_result_sha256"] for v in pairs]==[None,pairs[0]["sha256"],pairs[1]["sha256"]],"R65D_CHAIN")
    root=ROOT/parent;previous=None;reason="LOWER_DOSE_AFTER_MEASURED_ANCHOR_REGRESSION";neutral=None
    # R65F: a single verified positive research arm warrants one conservative
    # native dose on a different corpus, not promotion of research tensors.
    # A positive research witness changes admission of slot 1 only. Once
    # slot 1 has a measured rejection, use the existing R65E second-dose
    # decision, rather than making the positive-witness branch a permanent HOLD.
    if positive and (len(positive)!=1 or positive[0][0]["sha256"]!=pairs[-1]["sha256"]):return None
    if (root/"slot-2/reservation.json").exists():return None
    if positive and not (root/"slot-1/reservation.json").exists():
        witness,plan=positive[0]
        if plan["corpus"]==p["corpus"]:return None
        reason="R65F_POSITIVE_RESUMED_RESEARCH_FRESH_CORPUS"
        slot=1;steps=12
    elif (root/"slot-1/reservation.json").exists():
        res=checked(root/"slot-1/reservation.json");out=root/"slot-1/outcome.json"
        if not out.exists() or (root/"slot-2/reservation.json").exists():return None
        previous=checked(out)
        if positive:
            need(res.get("positive_research_witness")==positive[0][0]["sha256"]
                 and res["reason"]=="R65F_POSITIVE_RESUMED_RESEARCH_FRESH_CORPUS"
                 and res["corpus"]!=positive[0][1]["corpus"],"R65F_PRIOR_WITNESS_BIND")
        need(previous["reservation"]==res["sha256"] and previous["parent"]==parent==res["parent"] and previous["run"]==res["run"] and previous["corpus"]==res["corpus"] and previous["gradient_updates"]==res["steps"]==12 and res["slot"]==1 and res["lr"]==LR and res["authority"] is False and previous["authority"] is False,"R65E_PRIOR_BINDING")
        need(str(previous["run"]).isdigit() and int(previous["run"])<int(p["run"]),"R65E_CHRONOLOGY")
        if previous["status"]!="REJECTED":return None
        rec=read(Path("janus_model/receipts")/("training-"+previous["run"]+".json"))
        need(t.digest(rec)==previous["receipt_sha256"] and rec["parent_checkpoint_sha256"]==parent and rec["source_digest"]==previous["corpus"] and rec["steps"]==12 and rec["status"]=="REJECTED","R65E_NATIVE_RECEIPT")
        gate=rec["promotion_gate"]
        delta=[rec["candidate_eval_loss"]/rec["incumbent_eval_loss"]-1,rec["candidate_anchor_eval_loss"]/rec["incumbent_anchor_eval_loss"]-1]
        need(delta==previous["relative_losses"] and all(math.isfinite(x) for x in delta) and gate["promote"] is False and gate["nonregression_noise_fraction"]==previous["anchor_limit"] and rec["evaluation_contract_sha256"]==corpus["evaluation_contract_sha256"],"R65E_MEASURED")
        if previous["relative_losses"][1]>previous["anchor_limit"] and previous["corpus"]!=p["corpus"]:
            if positive and positive[0][1]["corpus"]==p["corpus"]:return None
            steps=6
            if positive:reason="R65F_REJECTED_POSITIVE_WITNESS_LOWER_DOSE"
        elif gate["reason"]=="CANDIDATE_NO_MEANINGFUL_VERIFIED_GAIN" and gate["adaptive_nonregression"] is True and gate["anchor_nonregression"] is True and gate["meaningful_improvement"] is False and all(-gate["minimum_meaningful_improvement_fraction"]<x<0 for x in delta):
            # One conservative dose increase, not admission of neutral weights.
            # The existing native source retry gate still applies. Repeated
            # corpus is a dose challenge, never an unseen-data replication.
            steps=24;reason="R65E_NEUTRAL_ZONE_DOSE_CHALLENGE"
            neutral={"source_run":previous["run"],"source_receipt":previous["receipt_sha256"],"relative_losses":delta,"meaningful_threshold":gate["minimum_meaningful_improvement_fraction"],"same_source_digest":previous["corpus"]==p["corpus"],"parent_strategy":"RESTART_FROM_UNCHANGED_PROMOTED_PARENT","scope":"bounded new seed and dose; not continuation of rejected tensors or independent replication"}
        else:return None
        slot=2
    else:slot=1;steps=12
    return t.seal({"schema":"janus.native.homeostasis.r65d.reservation.v1","run":p["run"],"attempt":"1","parent":parent,"corpus":p["corpus"],"native_plan_sha256":t.digest(p),"r3a":r3["sha256"],"r65c_pairs":[v["sha256"] for v in pairs],"previous":previous["sha256"] if previous else None,"slot":slot,"steps":steps,"lr":LR,"reason":reason,"neutral_zone":neutral,"positive_research_witness":positive[0][0]["sha256"] if positive else None,"authority":False,"promotion_authority":False})
def reserve():
    a=checked(RUN/"method-admission.json");v=a["homeostasis"]
    need(scope() and t.verified(v) and v["run"]==os.environ["GITHUB_RUN_ID"] and a["allow_training"] is True and a["forced"] is False and a["plan_sha256"]==v["native_plan_sha256"],"R65D_ADMISSION")
    path=ROOT/v["parent"]/("slot-"+str(v["slot"]))/"reservation.json"
    write(path,v)
    print(path)
def execution():
    a=checked(RUN/"method-admission.json");v=a["homeostasis"]
    need(t.verified(v) and v["run"]==os.environ["GITHUB_RUN_ID"] and v["steps"] in (6,12,24) and v["lr"]==LR and (v["steps"]!=24 or (v["slot"]==2 and v["reason"]=="R65E_NEUTRAL_ZONE_DOSE_CHALLENGE" and v.get("neutral_zone") is not None)),"R65D_EXECUTION")
    path=ROOT/v["parent"]/("slot-"+str(v["slot"]))/"reservation.json"
    need(checked(path)==v,"R65D_RESERVATION")
    need(subprocess.check_output(["git","show","origin/main:"+str(path)],timeout=30)==path.read_bytes(),"R65D_REMOTE_RESERVATION")
    print(v["steps"],v["lr"])
def outcome():
    a=checked(RUN/"method-admission.json");v=a.get("homeostasis")
    if not v:return
    need(t.verified(v),"R65D_HOMEOSTASIS")
    path=ROOT/v["parent"]/("slot-"+str(v["slot"]))
    need(checked(path/"reservation.json")==v,"R65D_RESERVED")
    rec=read(Path("runtime/training-receipt.json"));e=read(RUN/"execution.json")
    need(rec["parent_checkpoint_sha256"]==v["parent"] and rec["source_digest"]==v["corpus"] and rec["steps"]==v["steps"]==e["steps"] and e["learning_rate"]==v["lr"] and e["decision_source"]=="R65D_BOUNDED_NATIVE_DOSE","R65D_RECEIPT")
    gate=rec["promotion_gate"];need(rec["status"] in ("PROMOTED","REJECTED") and gate["promote"]==(rec["status"]=="PROMOTED"),"R65D_GATE")
    delta=[rec["candidate_eval_loss"]/rec["incumbent_eval_loss"]-1,rec["candidate_anchor_eval_loss"]/rec["incumbent_anchor_eval_loss"]-1]
    need(all(math.isfinite(x) for x in delta),"R65D_FINITE")
    cr=rec["continuity"]["receipt"];need(cr["step"]==cr["target"]==v["steps"],"R65D_CONTINUITY")
    result=t.seal({"schema":"janus.native.homeostasis.r65d.outcome.v1","run":v["run"],"parent":v["parent"],"corpus":v["corpus"],"reservation":v["sha256"],"receipt_sha256":t.digest(rec),"gradient_updates":v["steps"],"method_reason":v["reason"],"minimum_meaningful_improvement_fraction":gate["minimum_meaningful_improvement_fraction"],"meaningful_improvement":gate["meaningful_improvement"],"adaptive_nonregression":gate["adaptive_nonregression"],"anchor_nonregression":gate["anchor_nonregression"],"status":rec["status"],"relative_losses":delta,"anchor_limit":gate["nonregression_noise_fraction"],"candidate_checkpoint_sha256":rec["candidate_checkpoint_sha256"],"authority":False,"gs_delta":0})
    write(path/"outcome.json",result);print(path/"outcome.json")
if __name__=="__main__":{"reserve":reserve,"execution":execution,"outcome":outcome}[sys.argv[1]]()
