"""Open-team shadow research on real G3/G4 coalition receipts.

GPL-inspired directed edge predictor and CIAO-inspired measured marginal gains.
Other-Play is not reproduced: leave-one-agent-out is only a head-level stress
test on already known agents. No logged propensities => no DR-OPE estimate.
"""
import math,os,time
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import atlas_coalition_set_r9 as sets

DEST=lane.STATE/"ATLAS_R9_COALITION_OPEN_R1"
need=sets.need
SCALE=sets.SCALE

def edge(row):
    need(len(row["team"])==2 and len(row["members"])==2,"OPEN_PAIR")
    a=[v for v in row["members"] if v[0]==1.]
    b=[v for v in row["members"] if v[0]==0.]
    need(len(a)==len(b)==1,"OPEN_ROLES")
    # No agent identity or outcome in the regressor. Directed receiver and donor
    # features, plus gain/risk contrasts, all from formation-time bids.
    a,b=a[0],b[0]
    return [1.,*a[1:],*b[1:],a[1]-b[1],a[2]-b[2]]

def donor(row):
    return next(a for a in row["team"] if a!=row["recipient"])

def run(parent_result):
    import torch
    target=DEST/(parent_result["sha256"]+".json")
    if target.is_file():
        r=lane.published(target);lane.verify(r)
        need(r["parent_g1_reference"]==parent_result["sha256"]
             and r["fit_result"]==sets.SOURCES[0][3]
             and r["eval_result"]==sets.SOURCES[1][3]
             and r["authority"] is False,"OPEN_PREVIOUS")
        return
    fit_plan=sets.source(0,"plan");fit_result=sets.source(0,"result")
    eval_plan=sets.source(1,"plan")
    need(eval_plan["parent"]==fit_result["sha256"],"OPEN_LINEAGE")
    train=sets.features(fit_plan);test=sets.features(eval_plan)
    train_y=sets.labels(train,fit_result)
    predictions=[];folds=[]
    # Fix all folds and predictions before reading the known G4 outcomes.
    for withheld in sets.AGENTS:
        fit_ids=[i for i,r in enumerate(train) if len(r["team"])==2
                 and withheld not in r["team"]]
        exam_ids=[i for i,r in enumerate(test) if len(r["team"])==2
                  and donor(r)==withheld]
        need(len(fit_ids)==len(exam_ids)==4,"OPEN_FOLD")
        x=torch.tensor([edge(train[i]) for i in fit_ids],dtype=torch.float64)
        y=torch.tensor([train_y[i]*SCALE for i in fit_ids],dtype=torch.float64)
        start=time.process_time_ns()
        # Fixed L2 regularization; no selection on G4.
        ridge=torch.eye(x.shape[1],dtype=x.dtype)*1.
        weight=torch.linalg.solve(x.T@x+ridge,x.T@y)
        cpu=max(1,time.process_time_ns()-start)
        need(bool(torch.isfinite(weight).all()),"OPEN_FINITE")
        for i in exam_ids:
            r=test[i];v=float(torch.tensor(edge(r),dtype=x.dtype)@weight)/SCALE
            need(math.isfinite(v),"OPEN_PREDICTION")
            predictions.append({"row":i,"withheld_donor":withheld,"recipient":r["recipient"],
                                "arm":r["arm"],"eligible":r["eligible"],"edge_prediction":v,
                                "affinity_prediction":r["affinity"],"zero_prediction":0.})
        folds.append({"withheld_agent":withheld,"fit_rows":fit_ids,"eval_rows":exam_ids,
                      "weights":weight.tolist(),"fit_cpu_ns":cpu,
                      "scope":"WITHHELD_FROM_THIS_REGRESSOR_ONLY"})
    need(len(predictions)==len({r["row"] for r in predictions})==12,"OPEN_COVERAGE")
    actual_result=sets.source(1,"result")
    actual=sets.labels(test,actual_result)
    for r in predictions:r["observed"]=actual[r["row"]]
    scores={}
    for method in ("edge","affinity","zero"):
        key=method+"_prediction"
        scores[method]={"mae":math.fsum(abs(r[key]-r["observed"]) for r in predictions)/len(predictions),
            "per_fold_mae":{a:math.fsum(abs(r[key]-r["observed"]) for r in predictions if r["withheld_donor"]==a)/4 for a in sets.AGENTS},
            "scope":"RETROSPECTIVE_GAIN_PREDICTION_NOT_POLICY_VALUE"}
    # Measured all-team and leave-member-out alternatives from the SAME
    # recipient, policy and two held documents. No imputed reward.
    index={(r["arm"],r["recipient"],tuple(r["team"])):i for i,r in enumerate(test)}
    marginal=[]
    for arm in sets.ARMS:
        full=tuple(sorted(sets.AGENTS))
        for removed in full:
            remain=tuple(a for a in full if a!=removed)
            by_recipient={}
            for recipient in remain:
                i=index[arm,recipient,full];j=index[arm,recipient,remain]
                by_recipient[recipient]=actual[i]-actual[j]
            marginal.append({"arm":arm,"removed_agent":removed,"remaining":list(remain),
                "gain_from_member_per_remaining_recipient":by_recipient,
                "sum_gain_for_remaining":math.fsum(by_recipient.values()),
                "removed_agent_own_full_team_gain":actual[index[arm,removed,full]],
                "scope":"MEASURED_HISTORICAL_COALITION_CONTRAST_NOT_CAUSAL_MARGINAL_OR_SHAPLEY"})
    # Existing formation plans contain deterministic selections, not a
    # randomized action journal with known logging probabilities. Never infer
    # probabilities from repeated choices or treat all counterfactual rows as
    # bandit logs.
    ope={"status":"HOLD_NO_VERIFIED_LOGGING_PROPENSITIES",
         "estimate":None,"eligible_logged_decisions":0,
         "required":["durably prepublished action distribution and target policy",
                     "actual sampled action and exact behavior probability",
                     "source-bound observed reward and disjoint reward-model fit",
                     "positive support for every target action and effective sample size"],
         "alternative":"DIRECT_MEASURED_HISTORICAL_CONTRAST_ONLY"}
    DEST.mkdir(parents=True,exist_ok=True)
    g1.save_json(target,{"schema":"janus.atlas.r9.coalition.open.r1",
        "run":os.environ["GITHUB_RUN_ID"],"parent_g1_reference":parent_result["sha256"],
        "fit_plan":fit_plan["sha256"],"fit_result":fit_result["sha256"],
        "eval_plan":eval_plan["sha256"],"eval_result":actual_result["sha256"],
        "folds":folds,"predictions":predictions,"scores":scores,"marginal":marginal,
        "other_play":{"status":"HOLD_REAL_UNSEEN_PARTNER",
            "diagnostic":"Leave-agent-out from small fitted head; shared upstream history already exists; no actual new independent partner interaction"},
        "ope":ope,"research_closed_form_fits":len(folds),"gradient_updates_new":0,
        "scope":"HISTORICAL_OPEN_TEAM_DIAGNOSTIC_ONLY__NO_NEW_TEAM_ASSIGNMENT_OR_DEPLOYMENT",
        "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
    print("ATLAS_COALITION_OPEN COMPLETE",flush=True)
