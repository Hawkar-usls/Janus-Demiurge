"""Causal IGST clock-offset forecasts. SP3 products are processed estimates, not raw proper time."""
import datetime as dt
import hashlib
import json
import math
import statistics
import urllib.request
from pathlib import Path

import torch
from janus_model.model import JanusModelConfig, JanusTinyTransformer
from janus_model.extensions.temporal_address import seal, verified

ROOT = "https://raw.githubusercontent.com/tomojitakasu/RTKLIB/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/test/data/sp3/"
BLOBS = {1:"7ab532493ba763351e1f75b76300270b0b6afc89", 2:"82c07caa2ca2d8675e7fc60d4c556a2b73604bf1"}
OUT = Path("gravity-r2")
MU, C, OMEGA = 3.986004418e14, 299792458, 7.292115e-5


def require(ok):
    if not ok:
        raise ValueError("IGS input or audit failed")


def read(day):
    return read_product(ROOT+f"igs1590{day+3}.sp3", BLOBS[day], dt.datetime(2010,7,day))


def read_product(url, blob, midnight):
    with urllib.request.urlopen(url, timeout=40) as f:
        raw = f.read(500000)
    require(hashlib.sha1(b"blob %d\0" % len(raw)+raw).hexdigest() == blob)
    lines = raw.decode("ascii").splitlines()
    require("IGS05" in lines[0] and "GPS" in lines[12] and "IGST" in lines[20])
    series, epochs, skipped = {}, [], 0
    for l in lines:
        if l.startswith("* "):
            stamp = dt.datetime(*[int(float(v)) for v in l[1:].split()])
            require(stamp == midnight+dt.timedelta(seconds=900*len(epochs)))
            epochs.append(stamp)
        elif l.startswith("PG"):
            xyz = [float(l[j:j+14])*1000 for j in (4,18,32)]
            clock = float(l[46:60])
            if (abs(clock) >= 999999 or not 2e7 < math.hypot(*xyz) < 3e7 or
                    any(l[j:j+1].strip() for j in (74,75,78,79))):
                skipped += 1
                continue
            require(math.isfinite(clock))
            sat = l[1:4]
            t = len(epochs)-1
            track = series.setdefault(sat,{})
            require(t >= 0 and t not in track)
            track[t] = (xyz, clock*1000)
    require(len(epochs)==96)
    return series, dict(source=url, sha256=hashlib.sha256(raw).hexdigest(),
                        epochs=len(epochs), rejected=skipped, sites=sum(map(len,series.values())))


def examples(series):
    rows = []
    for sat, track in sorted(series.items()):
        for t in sorted(track):
            if not all(j in track for j in range(t-4,t+2)):
                continue
            points = [track[j] for j in range(t-4,t+1)]
            clocks = [c for _,c in points]
            diffs = [b-a for a,b in zip(clocks,clocks[1:])]
            xyz = points[-1][0]
            # Backward derivative only. Never use target position to estimate velocity.
            v = [sum(k*p[0][i] for k,p in zip([3,-16,36,-48,25],points))/10800
                 for i in range(3)]
            v[0] -= OMEGA*xyz[1]
            v[1] += OMEGA*xyz[0]
            phi = -MU/math.hypot(*xyz)
            kinetic = -.5*sum(a*a for a in v)
            rel = -2*sum(a*b for a,b in zip(xyz,v))/C**2*1e9
            rows.append(dict(sat=sat, epoch=t, xyz_m=xyz, velocity_m_s=v, potential=phi,
                             kinetic=kinetic, weak_field_term=(phi+kinetic)/C**2,
                             eccentricity_ns=rel, history=diffs, offset_ns=clocks[-1],
                             target_ns=track[t+1][1]))
    require(len(rows)>0)
    return rows


def features(r, full):
    return r["history"] + ([r["potential"],r["kinetic"],r["eccentricity_ns"]] if full else [])


def fit(train, test, full, *, feature_fn=features, output=None):
    torch.manual_seed(26)
    cfg = JanusModelConfig(vocab_size=256, context_length=7, d_model=24, n_heads=4, n_layers=1, dropout=0.)
    net = JanusTinyTransformer(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    a = torch.tensor([feature_fn(r,full) for r in train], dtype=torch.float64)
    cuts = torch.quantile(a, torch.arange(1,32,dtype=a.dtype)/32, dim=0)
    def tokens(rows):
        x = torch.tensor([feature_fn(r,full) for r in rows], dtype=a.dtype)
        return (x[:,None,:] > cuts).sum(1)+32*torch.arange(x.shape[1])
    def baseline(r):
        return r["offset_ns"] + r["history"][-1]
    x = tokens(train)
    y = torch.tensor([r["target_ns"]-baseline(r) for r in train])
    for _ in range(80):
        idx = torch.randint(len(x),(128,))
        loss = torch.nn.functional.smooth_l1_loss(net(x[idx])[0][:,-1,0],y[idx])
        require(torch.isfinite(loss).item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    name = "orbit" if full else "clock"
    path = output or OUT/(name+".pt")
    torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), cfg=cfg.to_dict(),
                    cuts=cuts, rng=torch.get_rng_state(), steps=80),path)
    net.eval()
    with torch.no_grad():
        estimates = net(tokens(test))[0][:,-1,0].tolist()
    for r,e in zip(test,estimates):
        r["linear"] = baseline(r)
        r[name] = baseline(r)+e
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    a,src1 = read(1)
    b,src2 = read(2)
    train,test = examples(a),examples(b)
    print("INPUT",src1,src2,len(train),len(test),flush=True)
    # Independent check of continuity and labels against original SP3 rows.
    for r in test:
        s,t = r["sat"],r["epoch"]
        require(r["target_ns"] == b[s][t+1][1] and len(r["history"]) == 4)
    weights = [fit(train,test,f) for f in (False,True)]
    scores = {k:statistics.mean(abs(r[k]-r["target_ns"]) for r in test)
              for k in ("linear","clock","orbit")}
    print("MAE_NS",scores,"WEIGHTS",weights)
    record = seal(dict(schema="chronos.gravity.r2", status="SHADOW_HOLD", authority=False,
        target="next 900 s IGST offset (ns), no relativity added", frame="IGS05, GPS time",
        sources=[src1,src2], train_n=len(train), test_n=len(test), mae_ns=scores,
        weights=weights, test=test))
    path=OUT/"receipt.json"
    path.write_text(json.dumps(record,allow_nan=False))
    require(verified(json.loads(path.read_text())))
    print("PAYLOAD", record["sha256"])


if __name__=="__main__":
    main()
