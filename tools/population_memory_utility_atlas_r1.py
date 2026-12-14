"""Atlas MemRL-inspired value-aware retrieval: real R7.5A retrospective replay.
No external packages, model loading, optimizer, or promotion.
"""
import json,math,os,time
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified,digest
PARENT="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
SOURCE=Path("janus_model/state/population-r75")/PARENT
PROTOCOL=Path("protocol/ATLAS_MEMRL_MEMORY_UTILITY_R1.json")
DEST=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_MEMRL_R1")
AGENTS=("SCOUT_GENESIS_17","SCOUT_HRAIN_02")
FIT=57501
TEST=57502
ALPHA=.1
K=3
def need(ok,msg):
    if not ok:raise ValueError(msg)
def number(x):
    return type(x) in (int,float) and math.isfinite(x)
def q_update(old,reward,alpha=ALPHA):
    need(number(old) and number(reward) and 0<alpha<=1,"VALUE_INPUT")
    return (1-alpha)*old+alpha*max(-1.,min(1.,reward))
def select(relevance,values,k=K):
    # The selection function cannot access evaluation outcomes.
    need(0<k<=len(relevance) and set(relevance)==set(values)
         and all(number(x) for x in list(relevance.values())+list(values.values())),"SELECTION_INPUT")
    shortlist=sorted(relevance,key=lambda h:(-relevance[h],h))[:k]
    return shortlist[0],min(shortlist,key=lambda h:(-values[h],-relevance[h],h)),shortlist
def checked(path):
    q=json.loads(path.read_bytes());need(verified(q) and q["authority"] is False,"SOURCE_SEAL");return q
def labels(group,source_ids):
    out={}
    for v in group["labels"]:
        h=v["source_sha256"]
        need(h in source_ids and h not in out and type(v["doc"]) is int and 0<=v["doc"]<6
             and source_ids[v["doc"]]==h and all(number(v[k]) for k in ("gradient_cosine","common_held_gain","protected_risk","relative_training_cost","value_without_screening")),"LABEL_BIND")
        out[h]=v
    need(set(out)==set(source_ids),"LABEL_COVERAGE");return out
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    spec=json.loads(PROTOCOL.read_bytes())
    need(spec["source_result"]=="eb3ecb26a13f709b77f934e247a8898f73c2a65e828f7462778cf707290c5596"
         and spec["fit_seed"]==FIT and spec["evaluate_seed"]==TEST and spec["pool_size"]==K
         and spec["alpha"]==ALPHA and spec["gamma"]==0 and spec["authority"] is False,"PROTOCOL")
    r=checked(SOURCE/"result.json");p=checked(SOURCE/"plan.json")
    need(r["sha256"]==spec["source_result"] and p["sha256"]==r["plan_sha256"]==spec["source_plan"]
         and r["run"]==p["run"]==spec["source_run"] and r["parent"]==p["parent"]==PARENT
         and r["gradient_updates"]==224 and r["document_effect_labels"]==24
         and r["production_promotion"] is False and r["independent_ego"] is False,"R75_BIND")
    ids=[v["source_sha256"] for v in p["sources"]]
    need(len(ids)==len(set(ids))==6 and set(r["groups"])=={f"{a}:{s}" for a in AGENTS for s in (FIT,TEST)},"SOURCE_GROUPS")
    decisions={};feedback={};seen=set()
    cpu=time.process_time_ns()
    # First learn and select for all agents; no evaluation label used in selection.
    for a in AGENTS:
        train=r["groups"][f"{a}:{FIT}"];other=r["groups"][f"{a}:{TEST}"]
        need(train["agent"]==other["agent"]==a and train["seed"]==FIT and other["seed"]==TEST,"GROUP_BIND")
        fit=labels(train,ids);values={}
        for h in ids:
            receipt=digest({"source":r["sha256"],"agent":a,"seed":FIT,"document":h})
            need(receipt not in seen,"DUPLICATE_FEEDBACK");seen.add(receipt)
            reward=fit[h]["value_without_screening"];values[h]=q_update(0.,reward)
            feedback[receipt]={"agent":a,"source_sha256":h,"old_q":0.,"reward":reward,"new_q":values[h],"source":r["sha256"]}
        # Only the existing pre-intervention probe from the frozen PLAN is exposed.
        probe=p["probes"][f"{a}:{TEST}"]["documents"]
        need(len(probe)==6 and {v["doc"] for v in probe}==set(range(6)),"PROBE")
        relevance={ids[v["doc"]]:v["cosine"] for v in probe}
        base,chosen,shortlist=select(relevance,values)
        decisions[a]={"similarity_baseline":base,"value_aware":chosen,"shortlist":shortlist,"q":values,"relevance":relevance}
    elapsed=max(1,time.process_time_ns()-cpu)
    decision_receipt=seal({"schema":"janus.atlas.memrl.shadow_decisions.v1","source":r["sha256"],
                           "protocol_sha256":digest(spec),"fit_seed":FIT,"eval_seed":TEST,
                           "decisions":decisions,"feedback":feedback,"selector_cpu_ns":elapsed,"authority":False})
    DEST.mkdir(parents=True,exist_ok=True)
    run=os.environ["GITHUB_RUN_ID"]
    with (DEST/(run+"-decision.json")).open("x",encoding="utf8") as f:json.dump(decision_receipt,f,sort_keys=True,allow_nan=False)
    scores={}
    for a,d in decisions.items():
        group=r["groups"][f"{a}:{TEST}"];actual=labels(group,ids)
        control=group["rows"][0]["train_cpu_seconds"]
        need(number(control) and control>0 and len(group["rows"])==7,"COST_CONTROL")
        arms={}
        for arm,which in (("similarity","similarity_baseline"),("value_aware","value_aware")):
            h=d[which];v=actual[h];row=group["rows"][v["doc"]+1]
            need(row["document"]==v["doc"] and row["gradient_updates"]==8 and number(row["train_cpu_seconds"]) and row["train_cpu_seconds"]>0
                 and number(v["full_ranking_cpu_seconds"]) and v["full_ranking_cpu_seconds"]>=0,"ACTUAL_ARM")
            total=(row["train_cpu_seconds"]+v["full_ranking_cpu_seconds"])/control
            arms[arm]={"source_sha256":h,"common_held_gain":v["common_held_gain"],"protected_risk":v["protected_risk"],
                "local_gate":v["local_gate"],"value_without_screening":v["value_without_screening"],
                "value_with_screening":v["common_held_gain"]/(total+1e-6)-v["protected_risk"],
                "historical_train_cpu_seconds":row["train_cpu_seconds"]}
        scores[a]={"arms":arms,"changed_selection":d["similarity_baseline"]!=d["value_aware"],
                   "value_delta":arms["value_aware"]["value_with_screening"]-arms["similarity"]["value_with_screening"],
                   "gain_delta":arms["value_aware"]["common_held_gain"]-arms["similarity"]["common_held_gain"]}
    report=seal({"schema":"janus.atlas.memrl.shadow_replay.v1","source":r["sha256"],
          "decision":decision_receipt["sha256"],"source_run":r["run"],"run":run,"scores":scores,
          "fit_feedback_count":len(feedback),"matched_eval_groups":len(scores),
          "changed_selections":sum(v["changed_selection"] for v in scores.values()),
          "mean_value_delta":sum(v["value_delta"] for v in scores.values())/len(scores),
          "mean_gain_delta":sum(v["gain_delta"] for v in scores.values())/len(scores),
          "selector_cpu_ns":elapsed,"status":"RETROSPECTIVE_SHADOW_MEASURED__PROSPECTIVE_HOLD",
          "independent_exam":False,"production_promotion":False,"authority":False,
          "gradient_updates_new":0,"gs_delta":0})
    with (DEST/(run+"-result.json")).open("x",encoding="utf8") as f:json.dump(report,f,sort_keys=True,allow_nan=False)
    print("ATLAS_MEMRL_REPLAY",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
