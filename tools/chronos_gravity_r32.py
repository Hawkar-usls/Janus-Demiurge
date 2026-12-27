"""Learn which real GPS peer to consult. No future peer availability, no clock synthesis."""
import datetime as dt
import hashlib
import json
import math
import statistics as st
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from janus_model import logical_cortex as cortex
from janus_model.model import JanusModelConfig, JanusTinyTransformer
from tools import chronos_gravity_r2 as base, chronos_gravity_r3 as graph
from tools import chronos_gravity_r31 as trust

OUT = Path("gravity-r32")
MANIFEST = Path("research/chronos/igs-r32.json")
check = base.require
NAMES = ["distance", "potential_gap", "relative_speed", "drift_gap", "peer_risk",
         "conductance", "local_risk", "peer_shock", "shock_gap", "forecast_gap",
         "local_correction", "peer_correction", "shock_alignment", "own_shock"]
DIGEST = {"local":"21cbf4757cb1a85ff545285791dfcc0ab3c27f9603e7d59fb0a8b97660f7b5b6",
          "signal":"94650f64bdcd9910c31bbc89186acc68be48fd62385d04e82bea355c8c283a7e",
          "router":"2aa43836fef897f3d56c75483bbd23252d20a95b84571ef70d909d2be0760b9c"}


def load(name):
    path = Path("r31" if name=="router" else "r3")/(name+".pt")
    check(hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST[name])
    return torch.load(path,map_location="cpu",weights_only=True)


def product(man,item):
    check(man["repository"]=="SGL-UT/gnsstk-data" and man["frame"]=="IGb20")
    midnight=dt.datetime.fromisoformat(item["date"])
    check(midnight>dt.datetime(2011,4,2) and item["file"]==midnight.strftime("IGS0OPSFIN_%Y%j0000_01D_15M_ORB.SP3"))
    url="https://raw.githubusercontent.com/"+man["repository"]+"/"+man["revision"]+"/"+item["file"]
    with urllib.request.urlopen(url, timeout=35) as f:
        raw=f.read(500000)
    check(hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()==item["blob"])
    return parse_final(raw,midnight,man["frame"],url)


def parse_final(raw,midnight,frame,url):
    lines=raw.decode("ascii").splitlines()
    check(frame in lines[0] and "FINAL ORBIT" in lines[18] and "IGST" in lines[20] and "GPS" in lines[12])
    data,t,skip={},-1,0
    for line in lines:
        if line.startswith("* "):
            t+=1
            check(dt.datetime(*[int(float(x)) for x in line[1:].split()])==midnight+dt.timedelta(seconds=900*t))
        elif line.startswith("PG"):
            xyz=[1000*float(line[k:k+14]) for k in (4,18,32)]
            bias=float(line[46:60])
            if abs(bias)>=999999 or not 2e7<math.hypot(*xyz)<3e7 or line[74:80].strip():
                skip+=1
                continue
            track=data.setdefault(line[1:4],{})
            check(t>=0 and t not in track and math.isfinite(bias))
            track[t]=(xyz,bias*1000)
    check(t==95)
    return data,dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),skipped=skip,sites=sum(map(len,data.values())))


@torch.no_grad()
def baseline(rows,name):
    state=load(name)
    model=JanusTinyTransformer(JanusModelConfig(**state["cfg"]))
    model.load_state_dict(state["model"])
    model.eval()
    values=[]
    for r in rows:
        f=graph.features(r,name)
        values.append(f)
        if name=="signal":
            values.extend(f[:-1]+[e["innovation_ns"]] for e in r["graph"]["links"])
    x=torch.tensor(values,dtype=torch.float64)
    ids=(x[:,None,:]>state["cuts"]).sum(1)+32*torch.arange(7)
    it=iter(torch.cat([model(z)[0][:,-1,0] for z in ids.split(1024)]).tolist())
    for r in rows:
        p=r.setdefault("predicted_ns",{})
        p["linear"]=r["offset_ns"]+r["history"][-1]
        p[name]=p["linear"]+next(it)
        if name=="signal":
            for e in r["graph"]["links"]:
                e["prediction"]=p["linear"]+next(it)


def frozen_gate():
    q=load("router")
    net=torch.nn.Sequential(torch.nn.Linear(18,12),torch.nn.Tanh(),torch.nn.Linear(12,1))
    net.load_state_dict(q["model"])
    net.eval()
    @torch.no_grad()
    def decide(r):
        v=trust.evidence(r)
        info=q["stats"][trust.group(v,q["cuts"])]
        gain=info["gain"]/q["scale"]
        logic=dict(scores=[-gain,gain],label="signal" if gain>0 else "local",
                   margin=2*abs(gain),matched=info["n"])
        def neural():
            x=((torch.tensor(v,dtype=torch.float64)-q["mu"])/q["sd"]).clamp(-5,5)
            a=net(x.float()).item()
            return cortex.softmax([-a,a],1.)
        return cortex.choose(logic,neural,trust.POLICY,labels=trust.LABELS)["label"]
    return decide


def inputs(r,e,track):
    t=r["epoch"]
    # Five past and current positions only. No use of peer t+1, including its availability.
    pos=[track[j][0] for j in range(t-4,t+1)]
    v=[sum(k*p[i] for k,p in zip([3,-16,36,-48,25],pos))/10800 for i in range(3)]
    v[0]-=base.OMEGA*pos[-1][1]
    v[1]+=base.OMEGA*pos[-1][0]
    h=r["history"]
    own=h[-1]-h[-2]
    shock=e["innovation_ns"]
    p=r["predicted_ns"]
    return [e["distance_m"],abs(-base.MU/math.hypot(*pos[-1])-r["potential"]),
            math.dist(v,r["velocity_m_s"]),abs(track[t][1]-track[t-1][1]-h[-1]),
            e["risk_ns"],e["weight"],r["graph"]["risk_ns"],abs(shock),abs(own-shock),
            abs(p["local"]-e["prediction"]),abs(p["linear"]-p["local"]),
            abs(p["linear"]-e["prediction"]),shock*own,abs(own)]


def prepare(data,date,adviser,gate):
    rows,missing=graph.dataset(data,date,adviser)
    check(not missing)
    baseline(rows,"local")
    baseline(rows,"signal")
    for r in rows:
        check(len(r["graph"]["links"])==6)
        p=r["predicted_ns"]
        p["r31"]=p[gate(r)]
        for e in r["graph"]["links"]:
            e["x"]=inputs(r,e,data[e["sat"]])
    return rows


def train(rows):
    # Ridge regression of observed reduction in absolute clock error (ns).
    pairs=[(e["x"],abs(r["predicted_ns"]["local"]-r["target_ns"])-abs(e["prediction"]-r["target_ns"]))
           for r in rows for e in r["graph"]["links"]]
    x=torch.tensor([p[0] for p in pairs],dtype=torch.float64)
    y=torch.tensor([p[1] for p in pairs],dtype=torch.float64)
    mu,sd=x.mean(0),x.std(0).clamp_min(1e-10)
    z=((x-mu)/sd).clamp(-4,4)
    w=torch.linalg.solve(z.T@z+100*torch.eye(len(NAMES)),z.T@(y-y.mean()))
    return dict(mu=mu.tolist(),sd=sd.tolist(),weights=w.tolist(),intercept=y.mean().item(),
                features=NAMES,pairs=len(pairs),clip=4,penalty=100)


def rank(rows,model):
    for r in rows:
        for e in r["graph"]["links"]:
            e["contributions"]=[w*min(4,max(-4,(a-b)/s)) for a,b,s,w in
                                zip(e["x"],model["mu"],model["sd"],model["weights"])]
            e["gain"]=model["intercept"]+sum(e["contributions"])
        best=max(r["graph"]["links"],key=lambda e:e["gain"])
        r["best"]=best["sat"]
        r["gain"]=best["gain"]
        r["predicted_ns"]["best"]=best["prediction"]


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    adviser=json.loads(Path("r3/tachyon.json").read_text())
    check(base.seal(adviser)["sha256"]=="64fe5bc0c1eef57e4aa222aa6909e183a72ba9c0018cb26f644b84447e6e735c")
    gate=frozen_gate()
    old=json.loads(Path("r3/receipt.json").read_text())
    check(base.verified(old) and old["sha256"]==trust.PARENT)
    index={(r["date"],r["sat"],r["epoch"]):r for r in old["observations"]}
    batches=[]
    for day,blob in enumerate(graph.APRIL,1):
        stamp=dt.datetime(2011,4,day)
        data,_=base.read_product(graph.ROOT+f"igs1629{day+4}.sp3",blob,stamp)
        rows=prepare(data,stamp.date().isoformat(),adviser,gate)
        for r in rows:
            ref=index[(r["date"],r["sat"],r["epoch"])]
            check(all(abs(ref["predicted_ns"][k]-r["predicted_ns"][k])<1e-5 for k in ("local","signal")))
        batches.append(rows)
    train_rows,cal=batches
    check((len(train_rows),len(cal))==(2735,2704))
    model=train(train_rows)
    rank(cal,model)
    def cost(t):
        return st.mean(abs(r["predicted_ns"]["best" if r["gain"]>t else "local"]-r["target_ns"]) for r in cal)
    costs=[(t,cost(t)) for t in (0.,.005,.01,.02,.05,.1,1e6)]
    threshold=min(costs,key=lambda x:(x[1],-x[0]))[0]
    model.update(threshold=threshold,validation=costs)
    print("FROZEN",json.dumps(model),flush=True)
    man=json.loads(MANIFEST.read_text())
    check(len({i["date"] for i in man["days"]})==len(man["days"])==2)
    sources,all_rows=[],[]
    for item in man["days"]:
        data,src=product(man,item)
        sources.append(src)
        rows=prepare(data,item["date"],adviser,gate)
        rank(rows,model)
        for r in rows:
            p=r["predicted_ns"]
            r["chosen"]=r["best"] if r["gain"]>threshold else "self"
            p["router"]=p["local"] if r["chosen"]=="self" else p["best"]
        all_rows.extend(rows)
    def score(rows):
        return dict(n=len(rows),choices=dict(Counter(r["chosen"] for r in rows)),
                    mae_ns={k:st.mean(abs(r["predicted_ns"][k]-r["target_ns"]) for r in rows)
                            for k in ("linear","local","signal","r31","best","router")})
    summary=dict(schema="chronos.gravity.r32",status="SHADOW_HOLD",authority=False,manifest=man,
                 sources=sources,pooled=score(all_rows),mode=graph.MODE,
                 daily={d:score([r for r in all_rows if r["date"]==d]) for d in sorted({r["date"] for r in all_rows})})
    print("SCORE32",json.dumps(summary))
    record=base.seal(dict(summary=summary,model=model,frames=all_rows))
    path=OUT/"trust32.json"
    path.write_text(json.dumps(record,allow_nan=False,separators=(",",":")))
    check(base.verified(json.loads(path.read_text())))
    print("HASH32",record["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
    # Compact, losslessly keyed decision ledger; full attribution in artifact.
    for i,r in enumerate(all_rows):
        p=r["predicted_ns"]
        links=r["graph"]["links"]
        best=next(e for e in links if e["sat"]==r["best"])
        contributions=best["contributions"]
        why=sorted(range(len(NAMES)),key=lambda j:-abs(contributions[j]))[:2]
        print("ROW32",json.dumps([int(r["date"][-2:]),r["sat"],r["epoch"],r["chosen"],r["best"],
              r["gain"],r["target_ns"],p["local"],p["best"],p["r31"],*why],separators=(",",":")))
        if r["sat"]=="G02" and r["epoch"] in (4,24,48,72,94):
            print("VIEW32",json.dumps(r,separators=(",",":")))


if __name__=="__main__":
    main()
