"""R3.1 — retrospective trust routing over immutable real IGS observations."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, pstdev

import torch
from janus_model import logical_cortex as cortex
from janus_model.extensions.temporal_address import seal, verified
from tools.essence_v36_juxtapose_exact import search_mode

PARENT = "28b492f9c43adc45ebffe1b9c5b797861b511353b3eeff0f8783457e4ce36e76"
OUT = Path("gravity-r31")
LABELS = ("local", "signal")
MODE = search_mode(0., 0)
POLICY = dict(mode="hybrid", temperature=1., alpha=.45, matched=45, margin=.48)


def check(ok):
    if not ok:
        raise ValueError("R31_EVIDENCE_HOLD")


def evidence(row):
    # Explicit allowlist. Do not pass future outcomes to either expert.
    p, g = row["predicted_ns"], row["graph"]
    check(MODE == "COLD_JUXTAPOSE_FULL" and len(g["links"]) == 6)
    check(len(set(e["sat"] for e in g["links"]) | {row["sat"]}) == 7)
    check(abs(sum(e["weight"] for e in g["links"])-1)<1e-8)
    h = row["history"]
    drift = [h[i+1]-h[i] for i in range(3)]
    a,b = [p[k]-p["linear"] for k in LABELS]
    own,peer = drift[-1],g["signal_ns"]
    spread = pstdev(e["innovation_ns"] for e in g["links"])
    disagreement = b-a
    features = [*drift,abs(own),pstdev(h),peer,spread,g["risk_ns"],
                a,b,abs(a),abs(b),disagreement,abs(disagreement),
                disagreement*own,disagreement*peer,row["potential"],row["eccentricity_ns"]]
    check(all(map(math.isfinite,features)))
    return features


def group(x,cuts):
    # Compare disagreement, local shock and neighbor dispersion with training medians.
    return "".join(str(int(abs(x[i])>v)) for i,v in zip((12,3,6),cuts))


def advantage(row):
    return (abs(row["predicted_ns"]["local"]-row["target_ns"]) -
            abs(row["predicted_ns"]["signal"]-row["target_ns"]))


def fit(train):
    x = [evidence(r) for r in train]
    cuts = [median(abs(v[i]) for v in x) for i in (12,3,6)]
    y = [advantage(r) for r in train]
    buckets = defaultdict(list)
    for v,delta in zip(x,y):
        buckets[group(v,cuts)].append(delta)
    # Signed expected absolute-error savings, shrunk towards training mean.
    stats = {k:dict(n=len(a),gain=(sum(a)+20*mean(y))/(len(a)+20)) for k,a in buckets.items()}
    scale = max(mean(abs(a) for a in y),1e-9)
    torch.manual_seed(31)
    torch.set_num_threads(1)
    z = torch.tensor(x,dtype=torch.float64)
    mu,sd = z.mean(0),z.std(0).clamp_min(1e-10)
    z = ((z-mu)/sd).clamp(-5,5).float()
    net = torch.nn.Sequential(torch.nn.Linear(z.shape[1],12),torch.nn.Tanh(),torch.nn.Linear(12,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.008)
    truth = torch.tensor(y)/scale
    for _ in range(80):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(z).flatten(),truth)
        check(torch.isfinite(loss).item())
        loss.backward()
        opt.step()
    net.eval()
    path = OUT/"router.pt"
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    steps=80,cuts=cuts,stats=stats,mu=mu,sd=sd,scale=scale,policy=POLICY),path)

    @torch.no_grad()
    def decide(v):
        key = group(v,cuts)
        info = stats.get(key,dict(n=0,gain=0.))
        rule = info["gain"]/scale
        label = "signal" if rule>0 else "local"
        logic = dict(scores=[-rule,rule],label=label,margin=2*abs(rule),matched=info["n"])
        def neural():
            inp = ((torch.tensor(v,dtype=torch.float64)-mu)/sd).clamp(-5,5).float()
            m = net(inp).item()
            check(math.isfinite(m))
            return cortex.softmax([-m,m],1.)
        choice = cortex.choose(logic,neural,POLICY,labels=LABELS)
        check(choice["label"] in LABELS)
        return dict(**choice,context=key,support=info["n"],context_gain_ns=info["gain"],
                    neural_gain_ns=None if not choice["neural_calls"] else
                    scale*net(((torch.tensor(v,dtype=torch.float64)-mu)/sd).clamp(-5,5).float()).item())
    return decide,dict(cuts=cuts,contexts=stats,scale_ns=scale,checkpoint=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    OUT.mkdir(exist_ok=True)
    parent = json.loads(Path("r3/receipt.json").read_text())
    check(verified(parent) and parent["sha256"]==PARENT)
    rows = sorted(parent["observations"],key=lambda r:(r["date"],r["epoch"],r["sat"]))
    check(len({(r["date"],r["sat"],r["epoch"]) for r in rows})==len(rows)==5439)
    train = [r for r in rows if r["date"]=="2011-04-01"]
    test = [r for r in rows if r["date"]=="2011-04-02"]
    check(len(train)==2735 and len(test)==2704 and max(r["epoch"] for r in train)<95)
    decide,learned = fit(train)
    # Freeze every decision before scoring any test outcome.
    decisions = [decide(evidence(r)) for r in test]
    digest = seal(dict(decisions=decisions))["sha256"]
    frames = []
    for r,d in zip(test,decisions):
        preds = {k:r["predicted_ns"][k] for k in ("linear","local","signal")}
        preds["router"] = preds[d["label"]]
        errors = {k:abs(p-r["target_ns"]) for k,p in preds.items()}
        frames.append(dict(sat=r["sat"],epoch=r["epoch"],observed_ns=r["target_ns"],
                           forecast_ns=preds,errors_ns=errors,decision=d,
                           links=r["graph"]["links"],xyz_m=r["xyz_m"]))
    scores = {k:mean(r["errors_ns"][k] for r in frames) for k in frames[0]["errors_ns"]}
    expected = parent["summary"]["daily"]["2011-04-02"]["mae_ns"]
    for k in ("linear","local","signal"):
        check(abs(scores[k]-expected[k])<1e-10)
    switched = [r for r in frames if r["decision"]["label"]=="signal"]
    wins = sum(r["errors_ns"]["router"]<r["errors_ns"]["local"] for r in switched)
    summary = dict(schema="janus.chronos.gravity.r31",parent=PARENT,mode=MODE,
        train="2011-04-01",test="2011-04-02",train_n=len(train),test_n=len(test),
        selection_counts=dict(Counter(d["label"] for d in decisions)),
        paths=dict(Counter(d["method"] for d in decisions)),switch_wins=wins,
        switch_losses=sum(r["errors_ns"]["router"]>r["errors_ns"]["local"] for r in switched),
        mae_ns=scores,learned=learned,policy=POLICY,decision_sha256=digest,
        status="SHADOW_HOLD",authority=False,limits="Retrospective R3 days, overlapping windows, no prospective MAAT")
    receipt = seal(dict(summary=summary,frames=frames))
    path = OUT/"route.json"
    path.write_text(json.dumps(receipt,allow_nan=False,separators=(",",":")))
    check(verified(json.loads(path.read_text())))
    print("R31_SUMMARY",json.dumps(summary))
    print("R31_HASH",receipt["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
    for label in LABELS:
        for r in [f for f in frames if f["decision"]["label"]==label][:4]:
            print("R31_FRAME",json.dumps(r))


if __name__=="__main__":
    main()
