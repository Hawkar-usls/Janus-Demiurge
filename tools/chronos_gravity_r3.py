"""Distributed GPS clock observation. Missing sites remain unknown. No propagation of invented labels."""
import datetime as dt
import json
import math
import statistics as st
from pathlib import Path

from tools import chronos_gravity_r2 as base
from tools import essence_v36_juxtapose_exact as jux
from tools import essence_v40_physarum_bridge as phys
from tools import tachyon_clock_blind_r1 as tach
from janus_model.extensions.temporal_address import seal, verified

OUT = Path("gravity-r3")
ROOT = "https://raw.githubusercontent.com/tomojitakasu/RTKLIB/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/util/data/"
APRIL = ["f1f82f077c89c03a70b73b9e19b2988c0e79c897", "ddf3ae6f7fe74ababdc0b85e8f5dc933c5ec95bb"]
check = base.require
MODE = jux.search_mode(0., 0)


def local(track, t):
    if not all(k in track for k in range(t-4, t+1)):
        return None
    c = [track[k][1] for k in range(t-4,t+1)]
    d = [b-a for a,b in zip(c,c[1:])]
    return track[t][0], d[-1]-d[-2], [abs(d[-1]), abs(d[-1]-d[-2]), st.pstdev(d)]


def neighborhood(series, sat, t, adviser):
    # Full COLD comparison over actual contemporaneous sites. No future availability filter.
    check(MODE == "COLD_JUXTAPOSE_FULL")
    sites = {s:v for s,track in series.items() if (v:=local(track,t)) is not None}
    origin = sites[sat][0]
    others = [(math.dist(origin,v[0]),s) for s,v in sites.items() if s != sat]
    nearest = sorted(others)[:6]
    if not nearest:
        return None
    names = [sat]+[s for _,s in nearest]
    # Grounded Physarum conductance network. Each peer is grounded through
    # a resistance proportional to its predicted clock innovation magnitude.
    n = len(names)
    lap = [[0.]*n for _ in names]
    risk = [tach.predict(adviser, sites[s][2]) for s in names]
    scale = st.median(risk)
    ground = [0.]+[scale/r for r in risk[1:]]
    for i,s in enumerate(names):
        lap[i][i] += ground[i]
        for j in range(i):
            distance = math.dist(sites[s][0],sites[names[j]][0])
            check(distance>0)
            g = 1e7/distance
            lap[i][j] = lap[j][i] = -g
            lap[i][i] += g
            lap[j][j] += g
    pressure = phys.solve_linear(lap, [1.]+[0.]*(n-1))
    weights = [p*g for p,g in zip(pressure,ground)]
    check(min(weights)>=0 and abs(sum(weights)-1)<1e-8)
    links = [dict(sat=s, distance_m=distance, weight=weights[i],
                  xyz_m=sites[s][0], risk_ns=risk[i], innovation_ns=sites[s][1])
             for i,(distance,s) in enumerate(nearest,1)]
    return dict(links=links, compared=len(others), risk_ns=risk[0],
                signal_ns=sum(e["weight"]*e["innovation_ns"] for e in links),
                uniform_ns=st.mean(e["innovation_ns"] for e in links))


def dataset(series, date, adviser):
    result = []
    rows = base.examples(series)
    for r in rows:
        t,s = r["epoch"],r["sat"]
        graph = neighborhood(series,s,t,adviser)
        if graph is None:
            continue
        if t in (4,48,94) and s=="G02":
            prefix = {k:{i:v for i,v in tr.items() if i<=t} for k,tr in series.items()}
            check(graph == neighborhood(prefix,s,t,adviser))
        check(r["target_ns"] == series[s][t+1][1])
        r.update(date=date, graph=graph)
        result.append(r)
    check(result)
    return result, len(rows)-len(result)


def features(r, arm):
    h = r["history"]
    if arm=="clock":
        return h
    if arm=="orbit":
        return base.features(r,True)
    if arm=="local":
        return h+[r["potential"],r["eccentricity_ns"],r["history"][-1]-r["history"][-2]]
    return h+[r["potential"],r["eccentricity_ns"],r["graph"][arm+"_ns"]]


def main():
    OUT.mkdir(exist_ok=True)
    base.torch.set_num_threads(1)
    first,src1 = base.read(1)
    second,src2 = base.read(2)
    calibration = [dict(x=local(first[r["sat"]],r["epoch"])[2],
                   label=1+abs(r["target_ns"]-r["offset_ns"]-r["history"][-1]))
                   for r in base.examples(first)]
    adviser = tach.fit(calibration,"x")
    (OUT/"tachyon.json").write_text(json.dumps(adviser, allow_nan=False))
    train,skip = dataset(second,"2010-07-02",adviser)
    sources = [src1,src2]
    test = []
    missing = [skip]
    for day,blob in enumerate(APRIL,1):
        date = dt.datetime(2011,4,day)
        series,source = base.read_product(ROOT+f"igs1629{day+4}.sp3",blob,date)
        block,skip = dataset(series,date.date().isoformat(),adviser)
        test.extend(block)
        sources.append(source)
        missing.append(skip)
    arms = ["clock","orbit","local","uniform","signal"]
    checkpoints = {}
    for arm in arms:
        # R2 training uses the same seed, batch indices, model and optimizer.
        # Only feature tokens differ. No test label enters tokenization or fitting.
        records = [{k:v for k,v in row.items() if k!="target_ns"} for row in test]
        checkpoints[arm] = base.fit(train,records,True,feature_fn=lambda r,_:features(r,arm),
                                    output=OUT/(arm+".pt"))
        for r,p in zip(test,records):
            r.setdefault("predicted_ns",{"linear":p["linear"]})[arm]=p["orbit"]
    def score(rows):
        return dict(n=len(rows),mae_ns={a:st.mean(abs(r["predicted_ns"][a]-r["target_ns"])
                     for r in rows) for a in ["linear"]+arms})
    daily = {d:score([r for r in test if r["date"]==d]) for d in sorted({r["date"] for r in test})}
    summary = dict(schema="janus.chronos.gravity.r3",mode=MODE,sources=sources,
        calibration_n=len(calibration),train_n=len(train),missing_neighbors=missing,
        daily=daily,pooled=score(test),checkpoints=checkpoints,adviser=seal(adviser)["sha256"],
        authority=False,status="SHADOW_HOLD",units="IGST bias ns, GPS epochs 900 s, IGS05 metres",
        limits="Postprocessed final products, overlapping windows. Not live telemetry, proper time or proof of gravity.",
        risk_definition="predicted 1 ns plus absolute next linear error in ns",
        temporal_split="July 1 adviser; July 2 neural; April 1-2 2011 held out")
    print("SUMMARY",json.dumps(summary,allow_nan=False))
    record=seal(dict(summary=summary,observations=test))
    path=OUT/"receipt.json"
    path.write_text(json.dumps(record,allow_nan=False,separators=(",",":")))
    check(verified(json.loads(path.read_text())))
    print("PAYLOAD",record["sha256"])
    for r in test:
        if r["sat"]=="G02" and r["epoch"] in (4,24,48,72,94):
            print("FRAME",json.dumps(r,allow_nan=False))


if __name__=="__main__":
    main()
