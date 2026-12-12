"""Read-only R1 dominance sense, verified historical R7 receipts, no allocation."""
import json, math, os, re
from pathlib import Path
from janus_model.extensions.temporal_address import seal, verified

ROOT = Path("janus_model/state/population-r7")
DEST = Path("demiurge/conductor/state/R1_ANTI_DOMINANCE")
def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def concentration(values):
    need(all(type(x) in (int,float) and math.isfinite(x) and x >= 0 for x in values.values()), "R1_NUMERIC")
    total = sum(values.values())
    if not total:
        return {"status":"UNKNOWN_ZERO_TOTAL","total":0,"shares":None,"hhi":None,"effective_n":None,"entropy":None}
    shares = {a:x/total for a,x in values.items()}
    hhi = sum(p*p for p in shares.values())
    entropy = -sum(p*math.log(p) for p in shares.values() if p)
    return {"status":"OBSERVED","total":total,"shares":shares,"hhi":hhi,"effective_n":1/hhi,
            "entropy":entropy/math.log(len(shares)) if len(shares)>1 else None}

def read(path):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4_000_000,"R1_FILE")
    row = json.loads(path.read_bytes())
    need(verified(row) and row.get("authority") is False,"R1_SEAL")
    return row

def observe():
    row = read(ROOT/"head.json")
    head = row["sha256"]
    seen, windows = set(), []
    totals = {}
    while True:
        need(len(windows)<3 and row["sha256"] not in seen,"R1_HISTORY")
        seen.add(row["sha256"])
        agents = row["agents"]
        need(set(agents)=={"SCOUT_GENESIS_17","SCOUT_HRAIN_02"},"R1_POPULATION")
        channels = {k:{a:v[k] for a,v in agents.items()} for k in ("cpu_seconds","gradient_updates","requests","accepted")}
        need(sum(channels["gradient_updates"].values())==row["gradient_updates"],"R1_UPDATES")
        for k, values in channels.items():
            concentration(values)
            sums=totals.setdefault(k,{a:0 for a in agents})
            for a,v in values.items(): sums[a]+=v
        windows.append({"cycle":row["cycle"],"source_run":row["run"],"source_seal":row["sha256"],
                        "metrics":{k:concentration(v) for k,v in channels.items()},
                        "local_gate_pass":sum(v["local_gate"] is True for v in agents.values())})
        prev=row["previous"]
        if not prev: break
        need(re.fullmatch(r"cycles/[1-3]-[0-9]+/result.json",prev["path"]) is not None,"R1_LINK_PATH")
        nxt=read(ROOT/prev["path"])
        need(nxt["sha256"]==prev["sha256"] and nxt["cycle"]==row["cycle"]-1,"R1_LINK")
        row=nxt
    need(row["cycle"]==1,"R1_HISTORY_START")
    return {"status":"OBSERVED_HISTORICAL_R7","population_head":head,"observed_agents":2,
            "windows":list(reversed(windows)),"aggregate":{k:concentration(v) for k,v in totals.items()},
            "unknown":{"ram_per_agent":None,"allocation_entitlement":None,"strategy_diversity":None,
                       "critical_independence":None,"decision_influence":None,"current_resident_population":None},
            "limitations":["CPU is measured training-loop use, not granted quota",
                           "requests are outgoing peer demand, not control of other agents",
                           "zero accepted transfers is not evidence of independent criticism",
                           "reobserving sealed R7 history is not a new training sample"]}

def main():
    run=os.environ["GITHUB_RUN_ID"]
    attempt=os.environ["GITHUB_RUN_ATTEMPT"]
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main"
         and run.isdecimal() and attempt.isdecimal(),"R1_SCOPE")
    # Missing or invalid evidence must never become zero-valued observations.
    try:
        data=observe()
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        data={"status":"HOLD_EVIDENCE","reason":type(exc).__name__+":"+str(exc)[:160],"aggregate":None}
    record=seal({"schema":"janus.anti_dominance.r1.observation.v1","observer_run":run,"attempt":attempt,
                 "source_commit":os.environ["GITHUB_SHA"],"observation":data,"authority":False,
                 "production_promotion":False,"new_gradient_updates":0,"provider_calls":0,"gs_delta":0})
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/(run+"-"+attempt+".json")
    with path.open("x") as handle:
        json.dump(record,handle,sort_keys=True,indent=2,allow_nan=False)
        handle.write("\n")
    print("ANTI_DOMINANCE_R1",json.dumps(record,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
