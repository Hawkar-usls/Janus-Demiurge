"""JGPT V16.7.1-derived bounded retrospective native-memory exam.

Only the authoritative rolling state and its original receipt files.
No pseudo-labels, external provider, optimizer or production weight mutation.
This is a historical backtest, NOT independent prospective evidence.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st
import subprocess

HEX = re.compile(r"[0-9a-f]{64}")
HORIZONS = (1, 3, 6)
RIDGES = (0.01, 0.1, 1.0, 10.0)
LAG = 4
MIN = 48

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def finite(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def read_rows(root):
    state_raw = (root / "janus_model/state/JANUS_MODEL_STATE.json").read_bytes()
    state = json.loads(state_raw)
    require(state.get("schema") == "janus.model.state.v1", "STATE_SCHEMA")
    parent = state.get("checkpoint_sha256")
    require(isinstance(parent, str) and HEX.fullmatch(parent), "PARENT")
    rows, scope, seen = [], None, set()
    # Walk backward, retaining only the contiguous compatible suffix.
    stop = None
    for h in reversed(state.get("history", [])[-64:]):
        rid = str(h.get("run_id", ""))
        require(re.fullmatch(r"[0-9]+", rid) and rid not in seen, "RUN_ID")
        seen.add(rid)
        p = root / "janus_model/receipts" / ("training-" + rid + ".json")
        raw = p.read_bytes()
        require(0 < len(raw) <= 2_000_000, "RECEIPT_SIZE")
        d = json.loads(raw)
        a, b = d.get("incumbent_anchor_eval_loss"), d.get("candidate_anchor_eval_loss")
        anchor, contract = d.get("anchor_sha256"), d.get("evaluation_contract_sha256")
        key = (d.get("parent_checkpoint_sha256"), anchor, contract, d.get("steps"), d.get("config"))
        if (d.get("schema") != "janus.model.training_receipt.v2"
            or d.get("parent_checkpoint_sha256") != parent
            or not all(isinstance(v, str) and HEX.fullmatch(v) for v in (anchor, contract))
            or not finite(a) or not finite(b)
            or d.get("status") not in ("REJECTED", "PROMOTED")
            or (scope is not None and key != scope)):
            stop = {"run_id": rid, "reason": "INCOMPATIBLE_SUFFIX_BOUNDARY"}
            break
        require(d.get("source_commit") == h.get("source_commit") and
                d.get("source_digest") == h.get("source_digest") and
                d.get("status") == h.get("status") and
                a == h.get("incumbent_anchor_eval_loss") and
                b == h.get("candidate_anchor_eval_loss"), "STATE_RECEIPT_MISMATCH")
        scope = key
        rows.append({"run_id": rid, "receipt_sha256": sha(raw),
                     "anchor_delta": b-a, "status": d["status"]})
    rows.reverse()
    require(all(int(a["run_id"]) < int(b["run_id"]) for a,b in zip(rows, rows[1:])),
            "STATE_ORDER_NOT_MONOTONE")
    return rows, scope, sha(state_raw), stop

def pairs(v, horizon, start, end, stride=1):
    # At index i, only values strictly before i are inputs.
    return [(i, st.mean(v[i-LAG:i]), st.mean(v[i:i+horizon]))
            for i in range(max(LAG, start), end-horizon+1, stride)]

def fit(data, ridge):
    x = [r[1] for r in data]; y = [r[2] for r in data]
    mx, my = st.mean(x), st.mean(y)
    scale = st.pstdev(x)
    if scale <= 1e-12:
        return mx, 1.0, my, 0.0
    z = [(a-mx)/scale for a in x]
    coef = sum(a*(b-my) for a,b in zip(z,y))/(sum(a*a for a in z)+ridge)
    return mx, scale, my, coef

def predict(f, x):
    mx, scale, my, coef = f
    return my + coef*(x-mx)/scale

def errors(v, data, f):
    out = []
    for i,x,y in data:
        preds = {"ridge": predict(f,x), "last": v[i-1], "rolling_mean": x,
                 "expanding_mean": st.mean(v[:i])}
        out.append({"start_index": i, "actual": y, "predictions": preds})
    mae = {k: st.mean(abs(r["predictions"][k]-r["actual"]) for r in out)
           for k in out[0]["predictions"]} if out else {}
    return mae,out

def examine(v, horizon):
    n = len(v); train_end = n//2; dev_end = 3*n//4
    train = pairs(v,horizon,0,train_end)
    dev = pairs(v,horizon,train_end,dev_end,horizon)
    test = pairs(v,horizon,dev_end,n,horizon)
    if len(train)<12 or len(dev)<2 or len(test)<2:
        return {"horizon":horizon,"status":"HOLD_SAMPLE_COUNT"}
    # Tune only on development; test targets disjoint within each horizon.
    scores = [(errors(v,dev,fit(train,r))[0]["ridge"],r) for r in RIDGES]
    ridge = min(scores)[1]
    final = fit(pairs(v,horizon,0,dev_end),ridge)
    mae, observations = errors(v,test,final)
    return {"horizon":horizon,"status":"RETROSPECTIVE_ONLY",
            "train_pairs":len(train),"development_pairs":len(dev),"test_pairs":len(test),
            "train_end":train_end,"development_end":dev_end,"ridge":ridge,
            "development_mae": [{"ridge":r,"mae":e} for e,r in scores],
            "test_mae":mae,"test_rows":observations,
            "beats_all_baselines":mae["ridge"]<min(v for k,v in mae.items() if k!="ridge")}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    root=Path.cwd()
    rows,scope,state_sha,stop=read_rows(root)
    result={"schema":"janus.tachyon.native_memory.r44.v1",
            "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "state_sha256":state_sha,"scope":scope,"boundary":stop,
            "rows":rows,"row_count":len(rows),
            "status":"RETROSPECTIVE_EXAM" if len(rows)>=MIN else "HOLD_COMPATIBLE_HISTORY",
            "horizons":[examine([r["anchor_delta"] for r in rows],h) for h in HORIZONS] if len(rows)>=MIN else [],
            "chronology":"PERSISTED_STATE_ORDER_NOT_INDEPENDENT_SERVER_TIMESTAMPS",
            "target":"FUTURE_MEAN_FROZEN_ANCHOR_DELTA",
            "claim_ceiling":"NO_PROSPECTIVE_OR_CAUSAL_METHOD_UTILITY_CLAIM",
            "training_label_admitted":False,"production_authority":False,"authority_delta":0,"gs_delta":0}
    target=Path(a.out);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("TACHYON_NATIVE_MEMORY_R44",json.dumps({**{k:v for k,v in result.items() if k not in ("rows","horizons")},"horizons":[{k:v for k,v in h.items() if k!="test_rows"} for h in result["horizons"]]},sort_keys=True,allow_nan=False))
if __name__=="__main__":
    main()
