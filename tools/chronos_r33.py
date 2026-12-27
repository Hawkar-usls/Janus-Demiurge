"""Locked, out-of-sample archival transfer test. No training on holdout days."""
import datetime as dt
import hashlib
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from tools import chronos_gravity_r32 as base, chronos_inversions as inv
from tools.chronos_inversions import require, seal, verified

ROOT = "https://raw.githubusercontent.com/GanAHE/GNSSAMS/d9dc4b584a676ed3f4f0c32d627e737d72b6962f/"
DAYS = [["workspace/GNSS/igs20772.sp3","42fff58acce8616953b62bc519e2c2261b89c961","2019-10-29","IGS14"],["workspace/GNSS/igs20775.sp3","8a0bb511f6e17df56ffe12f8a301f15ff4151f1d","2019-11-01","IGS14"],["workspace/GNSS/igs21126.sp3","693603b2cbc7fdbdaf703e144034ac64e3587250","2020-07-04","IGb14"]]


def evaluate(item, adviser, gate, model, policy):
    path, blob, date, frame = item
    with urlopen(ROOT+path, timeout=40) as response:
        raw = response.read(500000)
    require(hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()==blob)
    data,source=base.parse_final(raw,dt.datetime.fromisoformat(date),frame,ROOT+path)
    source.update(url=ROOT+path,blob=blob,date=date,frame=frame)
    rows=base.prepare(data,date,adviser,gate)
    base.rank(rows,model)
    # Construct from measured offsets alone, including no future target field.
    history={s:{k:v[1] for k,v in track.items()} for s,track in data.items()}
    events=[]
    for r in rows:
        t,s=r["epoch"],r["sat"]
        peers=[]
        forecasts={"self":r["predicted_ns"]["local"]}
        for e in r["graph"]["links"]:
            other=e["sat"]
            forecasts[other]=e["prediction"]
            prefix={name:{k:v for k,v in history[name].items() if k<=t} for name in (s,other)}
            d=inv.describe(prefix,s,other,t)
            peers.append(dict(gain=e["gain"],sat=other,inversion=d))
        pick=inv.decide(peers,policy,model["threshold"])
        require(pick["reference"]==(r["best"] if r["gain"]>model["threshold"] else "self"))
        pred={k:forecasts[v] for k,v in pick.items()}
        pred["linear"]=r["predicted_ns"]["linear"]
        events.append(dict(sat=s,t=t,pick=pick,pred=pred,peers=peers))
    frozen=seal(dict(events=events))["sha256"]
    for event,r in zip(events,rows):
        event["actual"]=history[event["sat"]][event["t"]+1]
        require(event["actual"]==r["target_ns"])
    desc=[e["inversion"] for x in events for e in x["peers"] if e["inversion"]]
    require(desc and len(events)==len({(x["sat"],x["t"]) for x in events}))
    summary=dict(source=source,n=len(events),forecast_digest=frozen,
                 mae_ns=scores(events),supported=len(desc),
                 reversals={k:sum(d[k] for d in desc) for k in ("flip","turn","polarity")})
    return summary,events


def scores(rows):
    return {k:mean(abs(x["pred"][k]-x["actual"]) for x in rows) for k in (*inv.KEYS,"linear")}


def main():
    base.torch.set_num_threads(1)
    parent=json.loads(Path("gravity-r32/trust32.json").read_bytes())
    require(verified(parent) and parent["sha256"]=="f3a08aecb832cd4738cb76025500e84a8dd18a52e6e27739114b0eb144bb89e1")
    policy=inv.fit(inv.annotated([r for r in parent["frames"] if r["date"]=="2025-05-25"]))
    require({str(k):v for k,v in policy.items()}==json.loads(Path("gravity-r32/inversions.json").read_bytes())["summary"]["policy"])
    adviser=json.loads(Path("r3/tachyon.json").read_bytes())
    require(seal(adviser)["sha256"]=="64fe5bc0c1eef57e4aa222aa6909e183a72ba9c0018cb26f644b84447e6e735c")
    gate=base.frozen_gate()
    days,events=[],[]
    for item in DAYS:
        day,rows=evaluate(item,adviser,gate,parent["model"],policy)
        days.append(day)
        events.append(rows)
    require(len({d["source"]["sha256"] for d in days})==len(days)==3)
    summary=dict(schema="chronos.r33",status="SHADOW_HOLD",authority=False,
                 limits="Archival cross-period transfer, overlapping windows and common IGS reference. No causal or thermodynamic inference.",
                 parent=parent["sha256"],days=days,mae_ns=scores(sum(events,[])))
    out=Path("gravity-r32/r33.json")
    out.write_text(json.dumps(seal(dict(summary=summary,events=events)),separators=(",",":"),allow_nan=False))
    audit=json.loads(out.read_bytes())
    require(verified(audit))
    for day,rows in zip(days,audit["events"]):
        require(scores(rows)==day["mae_ns"])
        for x in rows:
            del x["actual"]
        require(seal(dict(events=rows))["sha256"]==day["forecast_digest"])
    print("R33_RESULT",json.dumps(summary))
    print("R33_SHA",hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
