"""Bounded R3 retrospective trial on real WISDM WATCH streams only.
PRISM R4 d19e2fa9 (partition, acquisition and timestamp windows adapted to 2 s);
R1 4de812b7 (graph intersection); R2 9990af41 (conflict retention).
UCI WISDM, G. Weiss, 2019, DOI 10.24432/C5HK59, CC BY 4.0.
Participant disjoint within this trial. People may overlap historical phone work.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import torch
from janus_model.algorithmic.rashomon import resolve
from janus_model.extensions.temporal_address import canonical, digest, seal, verified, Ledger
from janus_model.extensions.complementarity import QuantumObserver
from janus_model.checkpoint_admission import preflight, PROMOTED
from janus_model.train_registry import load_checkpoint
from janus_model.model import ByteTokenizer
from restored.memory_graph_query import related_subgraph
from restored.synapse_graph_integrity import analyze
from tools.native_observer_stopping_r2 import CHECKPOINT

ROOT = Path("runtime/revision")
ARCHIVE = "1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695"
NS = 2_000_000_000
CODES = "ABCDEF"
ROLES = ("reference", "calibration", "router", "gate", "test")
VALID_CODES = {bytes([c]) for c in b"ABCDEFGHIJKLMOPQRS"}
URL="https://archive.ics.uci.edu/ml/machine-learning-databases/00507/wisdm-dataset.zip"
FALLBACK="https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"

def need(ok, what):
    if not ok:
        raise ValueError(what)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(name, **data):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / (name+".json")).open("xb") as f:
        f.write(canonical(seal(data))+b"\n")


def read(name):
    x = json.loads((ROOT / (name+".json")).read_bytes())
    need(verified(x), "SEAL_"+name)
    return x


def partition():
    ids=sorted(range(1600,1651),key=lambda s:hashlib.sha256(f"PRISM-R4-WISDM-20261228:{s}".encode()).hexdigest())
    return dict(zip(ROLES,[ids[:17],ids[17:25],ids[25:33],ids[33:41],ids[41:]]))
def fetch():
    for url in (URL,FALLBACK):
        try:
            with urlopen(Request(url,headers={"User-Agent":"JANUS-OBSERVER-R3-public-research"}),timeout=180) as response:
                need(response.geturl().startswith("https://archive.ics.uci.edu/"),"ORIGIN")
                raw=response.read(380_000_001)
            need(0<len(raw)<=380_000_000,"ARCHIVE_BOUND")
            return raw,url
        except OSError:
            if url==FALLBACK:raise
def parse_sensor(data,subject):
    bins=defaultdict(dict);bad=duplicates=valid=0;conflicts=set();last=None;steps=[]
    lines=data.splitlines()
    for line in lines:
        f=line.strip().rstrip(b";").split(b",")
        try:
            if len(f)!=6 or int(f[0])!=subject or f[1] not in VALID_CODES:raise ValueError()
            t=int(f[2]);x=tuple(float(v) for v in f[3:]);y=f[1].decode()
            if t<=0 or not all(math.isfinite(v) for v in x):raise ValueError()
        except (ValueError,OverflowError):
            bad+=1;continue
        k=t//NS;prior=bins[k].get(t)
        if prior is not None:
            duplicates+=1
            if prior!=(x,y):conflicts.add(k)
            continue
        bins[k][t]=(x,y);valid+=1
        if last is not None and 0<t-last<NS:steps.append(t-last)
        last=t
    need(len(steps)>100 and 10_000_000<=float(np.median(steps))<=200_000_000,"TIMESTAMP_NS_NOT_VERIFIED")
    out={}
    for k,b in bins.items():
        if k in conflicts or len(b)<15 or max(b)-min(b)<1_000_000_000:continue
        seq=[b[t] for t in sorted(b)]
        a=np.asarray([x for x,y in seq],dtype=np.float64)
        # Per-axis mean (signed log), std, mean absolute value and RMS; 12 per view.
        mean=a.mean(0);x=np.stack([np.sign(mean)*np.log1p(np.abs(mean)),np.log1p(a.std(0)),np.log1p(np.abs(a).mean(0)),np.log1p(np.sqrt((a*a).mean(0)))],axis=1).reshape(12)/8
        need(np.isfinite(x).all(),"FEATURE_NUMERIC")
        out[k]=(x.tolist(),sorted({y for _,y in seq}),len(seq))
    return out,dict(physical_lines=len(lines),valid_unique_samples=valid,malformed_rows=bad,duplicate_timestamp_rows=duplicates,
        conflicting_bins=len(conflicts),all_bins=len(bins),usable_bins=len(out),median_positive_step_ns=float(np.median(steps)))

@lru_cache(None)
def prism(xs, ys):
    xs, ys = set(xs), set(ys)
    # A transient, immutable-by-contract snapshot containing only observed candidate edges.
    # Existing JANUS graph queries determine the candidates for each projection.
    graph = {"nodes": [{"id": n} for n in ["CASE","X","Y",*sorted(xs|ys)]],
             "edges": [{"source":"CASE", "target":v, "relation":"observed_projection"} for v in ("X","Y")]
                      + [{"source":v,"target":c,"relation":"within_calibrated_distance"}
                         for v,cs in (("X",xs),("Y",ys)) for c in sorted(cs)]}
    before = digest(graph)
    integrity = analyze(graph, core_id="CASE")
    need(integrity["status"] == "CLEAN" and not integrity["authority"]["mutates_graph"], "GRAPH_INTEGRITY")
    sets = []
    for view in ("X","Y"):
        result = related_subgraph(graph, view, depth=1)
        need(result["found"] and not result["authority"]["mutates_graph"], "GRAPH_QUERY")
        sets.append({n["id"] for n in result["nodes"] if n["id"] in set("0123456789")})
    need(sets == [xs,ys] and digest(graph) == before, "GRAPH_BINDING")
    reports = [{"value": c, "root": v, "verified": False}
               for v, group in (("ACC", xs), ("GYRO", ys)) for c in sorted(group)]
    conflict = resolve(reports)
    need(conflict["status"] == "HOLD" and conflict["reports"] == reports, "RASHOMON")
    return sets[0] & sets[1], before


def acquire():
    raw, url = fetch()
    need(sha(raw) == ARCHIVE, "WISDM_DIGEST")
    z = ZipFile(io.BytesIO(raw))
    del raw
    files = {}
    for n in z.namelist():
        m = re.search(r"(?:^|/)raw/watch/(accel|gyro)/data_(\d{4})_\1_watch\.txt$", n, re.I)
        if m:
            key = (int(m[2]), m[1].lower())
            need(key not in files and 0 < z.getinfo(n).file_size < 30_000_000, "WATCH_MEMBER")
            files[key] = n
    need(len(files) == 102, "WATCH_POPULATION_"+str(len(files)))
    rows, truth, source, seen = [], {}, {}, set()
    for role, people in partition().items():
        for s in people:
            views = []
            for v in ("accel", "gyro"):
                name = files[s,v]
                data = z.read(name)
                bins, info = parse_sensor(data,s)
                source[name] = dict(sha256=sha(data), **info)
                views.append(bins)
            acc, gyro = views
            print("WATCH_BINS", s,len(acc),len(gyro),len(set(acc)&set(gyro)),flush=True)
            for k in sorted(set(acc) & set(gyro)):
                if k % 5 or not all(k+i in acc and k+i in gyro for i in range(5)):
                    continue
                x = [acc[j][0]+gyro[j][0] for j in range(k,k+5)]
                ids = [digest(v) for v in x]
                if len(set(ids)) < 5 or seen.intersection(ids):
                    continue
                seen.update(ids)
                labels = {y for j in range(k,k+5) for b in views for y in b[j][1]}
                # Do not filter evaluation inputs by future labels.
                y = next(iter(labels)) if len(labels) == 1 else "?"
                key = digest([s,k,ids])
                truth[key] = CODES.find(y)
                rows.append(dict(key=key, subject=s, role=role, t=k*NS, x=x, ids=ids))
    z.close()
    for role, people in partition().items():
        need({r["subject"] for r in rows if r["role"]==role} == set(people), "SUBJECT_"+role)
    save("source", url=url, archive_sha256=ARCHIVE, members=source, roles=partition(),
         citation="Weiss, UCI WISDM, doi:10.24432/C5HK59 CC BY 4.0", device="watch",
         projection=digest(rows), labels=digest(truth), episodes=len(rows))
    save("inputs", rows=rows)
    save("development", labels={r["key"]:truth[r["key"]] for r in rows if r["role"]!="test"})
    save("answers", labels=truth)
    print("WATCH", Counter(r["role"] for r in rows), flush=True)

def nearest(x, ref, labels):
    """Class support from 15 real reference windows in a single projection."""
    mu, sd = x[ref].mean(0), x[ref].std(0).clip(min=1e-6)
    x = ((x-mu)/sd).astype(np.float32)
    a = x[ref]
    a2 = (a*a).sum(1)
    votes = []
    for j in range(0,len(x),128):
        b = x[j:j+128]
        d = a2[None,:] - 2*(b @ a.T)
        ix = np.argpartition(d,14,axis=1)[:,:15]
        votes.append(np.eye(6)[labels[ix]].mean(1))
    return np.concatenate(votes)


def project():
    torch.set_num_threads(2)
    model = load_checkpoint(PROMOTED, expected_sha256=CHECKPOINT)[0].eval()
    rows = read("inputs")["rows"]
    need(digest(rows) == read("source")["projection"], "PROJECTION_DRIFT")
    dev = read("development")["labels"]
    ref = np.repeat([r["role"] == "reference" and dev[r["key"]] >= 0 for r in rows], 5)
    y = np.repeat([dev.get(r["key"],-1) for r in rows],5)[ref]
    need(all((y==i).sum()>=100 for i in range(6)), "CLASS_SUPPORT")
    x = np.array([v for r in rows for v in r["x"]])
    # Fixed-length byte encoding of current measurements, calibrated from references.
    # No subject, label, time, future window or padding enters the transformer.
    center = x[ref].mean(0)
    scale = x[ref].std(0).clip(min=1e-6)
    data = np.clip(np.rint(128 + 24*(x-center)/scale),0,255).astype(np.int64)
    feats = []
    with torch.inference_mode():
        for j in range(0,len(data),128):
            ids = torch.from_numpy(data[j:j+128])
            bos = torch.full((len(ids),1), ByteTokenizer.BOS, dtype=torch.long)
            logits, _ = model(torch.cat([bos,ids],1))
            feats.append(logits[:,1:,:].mean(1).numpy())
    raw = np.concatenate(feats)
    need(np.isfinite(raw).all() and preflight(PROMOTED)==CHECKPOINT, "NATIVE")
    av, gv, nv = [nearest(v,ref,y) for v in (x[:,:12],x[:,12:],raw)]
    for i, row in enumerate(rows):
        del row["x"]
        points = []
        for j in range(5*i,5*i+5):
            a, g = av[j], gv[j]
            sets = [tuple(str(k) for k in np.where(v>=.20)[0]) for v in (a,g)]
            inter, graph = prism(*sets)
            # Keep all six scores; a conflict never deletes either view.
            joint = (a+g)/2
            if inter:
                joint += np.array([.25 if str(k) in inter else 0 for k in range(6)])
                joint /= joint.sum()
            points.append(dict(prism=joint.tolist(), native=nv[j].tolist(),
                               acc=sets[0], gyro=sets[1], graph=graph))
        row["points"] = points
    save("views", rows=rows, checkpoint=CHECKPOINT, native_windows=len(raw),
         reference_sha256=digest(y.tolist()), scale=digest([center.tolist(),scale.tolist()]))


def play(row, params, weight, *, locked=False, trace=False):
    observer = QuantumObserver()
    choices, history = [], []
    active = None
    if trace:
        ledger, parents = Ledger(), []
    for i, p in enumerate(row["points"]):
        t = row["t"] + NS*i
        votes = tuple((1-weight)*a+weight*b for a,b in zip(p["prism"],p["native"]))
        event = observer.revise(t,row["ids"][i],votes,params)
        if active is None or not locked:
            active = event["choice"]
        choices.append(active)
        if trace:
            entry = dict(epoch_ns=t, input_sha256=row["ids"][i], views=p, **event)
            state = ledger.append("ADVANCE" if parents else "GENESIS",str(t),
                    dict(checkpoint_sha256=CHECKPOINT, parents=parents,
                         evidence_sha256=digest(entry), outcome="OBSERVED"))
            parents = [state["id"]]
            history.append(dict(**entry, temporal_id=state["id"]))
    return choices, history


def score(path,y):
    return sum(0 if v is None else (1 if v==y else -2) for v in path)/len(path)


def macro(pairs):
    by = defaultdict(list)
    for subject,value in pairs:
        by[subject].append(value)
    return sum(sum(v)/len(v) for v in by.values())/len(by)


def cases(rows, dev, role):
    result = [(r,dev[r["key"]]) for r in rows if r["role"]==role and dev[r["key"]]>=0]
    need({r["subject"] for r,_ in result}==set(partition()[role]), "ELIGIBLE_"+role)
    return result


def learn():
    data = read("views")
    rows, dev = data["rows"], read("development")["labels"]
    # Fit separately for a fair PRISM-only ablation. No test feedback.
    def fit(weight):
        cal = cases(rows,dev,"calibration")
        router = cases(rows,dev,"router")
        def quality(params, cohort):
            return macro((r["subject"],score(play(r,params,weight)[0],y)) for r,y in cohort)
        start = max((.40,.50,.60,.70,.80), key=lambda t:
                    (quality((t,t,0,0,NS),cal), t))
        options = [(start,start*frac,d,v,NS) for frac in (.55,.85,1.)
                   for d in (0.,.35,.65) for v in (0.,.05)]
        return max(options, key=lambda params:quality(params,router))
    params, simple = fit(.25), fit(0)
    validation = cases(rows,dev,"gate")
    def utility(par,weight,lock=False):
        return macro((r["subject"],score(play(r,par,weight,locked=lock)[0],y))
                     for r,y in validation)
    gate = dict(native=utility(params,.25),locked=utility(params,.25,True),
                prism=utility(simple,0))
    save("policy", checkpoint=CHECKPOINT, combined=params, prism=simple,
         gate=gate, views_sha256=data["sha256"], scope="SHADOW_ONLY",
         rule="correct +1, wrong -2, unresolved 0 per observation; participant macro mean",
         training_authorized=False, promotion_allowed=False)


def predict():
    d, rule = read("views"), read("policy")
    need(rule["views_sha256"]==d["sha256"],"VIEWS_DRIFT")
    results = []
    for row in d["rows"]:
        if row["role"]!="test":
            continue
        params = rule["combined"]
        path, trace = play(row,params,.25,trace=True)
        locked = play(row,params,.25,locked=True)[0]
        prism_only = play(row,rule["prism"],0)[0]
        memoryless = play(row,(params[0],params[0],0,0,NS),.25)[0]
        results.append(dict(key=row["key"],subject=row["subject"],trace=trace,
                       paths=dict(revisable=path,locked=locked,prism=prism_only,
                                  no_history=memoryless)))
    save("predictions", rows=results, policy_sha256=rule["sha256"])

def grade():
    truth = read("answers")["labels"]
    source, rule, pred = read("source"), read("policy"), read("predictions")
    need(source["labels"]==digest(truth) and pred["policy_sha256"]==rule["sha256"],"PIN")
    views = read("views")
    trial = {r["key"]:r for r in views["rows"] if r["role"]=="test"}
    need(len(pred["rows"])==len(trial) and {r["key"] for r in pred["rows"]}==set(trial),"CENSUS")
    # Real timestamp replay, duplicate and out-of-order negative controls.
    first = next(iter(trial.values()))
    events = first["points"]
    a = QuantumObserver()
    p = rule["combined"]
    a.revise(first["t"],first["ids"][0],tuple(events[0]["prism"]),p)
    for stamp,idx in ((0,1),(NS,0),(2*NS,2)):
        try:
            a.revise(first["t"]+stamp,first["ids"][idx],tuple(events[idx]["prism"]),p)
        except ValueError as exc:
            need(str(exc)=="R3_CLOCK_REPLAY_OR_DRIFT","WRONG_HOLD")
        else:
            raise ValueError("BAD_TIME_ACCEPTED")
    labels, transitions = Counter(), Counter()
    metrics = defaultdict(Counter)
    people = defaultdict(lambda: defaultdict(list))
    examples = {}
    def count(tag,r):
        transitions[tag]+=1
        examples.setdefault(tag,{"key":r["key"],"subject":r["subject"],
                                  "path":r["paths"]["revisable"],"truth":truth[r["key"]]})
    for r in pred["rows"]:
        src = trial[r["key"]]
        path, trace = play(src,p,.25,trace=True)
        need(digest(trace)==digest(r["trace"]) and path==r["paths"]["revisable"]
             and src["subject"]==r["subject"],"TRACE")
        y = truth[r["key"]]
        if y<0:
            continue
        labels[CODES[y]]+=1
        for arm,seq in r["paths"].items():
            people[arm][r["subject"]].append(score(seq,y))
            stats = metrics[arm]
            stats["correct" if seq[-1]==y else "wave" if seq[-1] is None else "wrong"]+=1
        old = r["paths"]["locked"][-1]
        if old is None:
            continue
        if any(step["revoked"] for step in trace):
            count("episodes_reopened",r)
            count("reopened_correct" if old==y else "reopened_wrong",r)
            if old!=y and path[-1]==y:
                count("wrong_to_correct",r)
            if old==y and path[-1] not in (None,y):
                count("correct_to_wrong",r)
            if path[-1] is None:
                count("correct_to_wave" if old==y else "wrong_to_wave",r)
            if old==path[-1]:
                count("same_after_reopening",r)
    need(len(labels)==6 and set(people["revisable"])==set(partition()["test"]),"TEST_SUPPORT")
    per = {arm:{s:sum(v)/len(v) for s,v in group.items()} for arm,group in people.items()}
    wins = {}
    for arm,values in per.items():
        metrics[arm]["macro_score"]=sum(values.values())/len(values)
        if arm!="revisable":
            wins[arm]=sum(per["revisable"][s]>v for s,v in values.items())
    gate = rule["gate"]
    passed = (gate["native"]>max(0,gate["locked"],gate["prism"]) and
              metrics["revisable"]["macro_score"]>max(0,*(metrics[k]["macro_score"] for k in wins))
              and min(wins.values())>len(partition()["test"])/2 and
              transitions["wrong_to_correct"]>transitions["correct_to_wrong"])
    need(preflight(PROMOTED)==CHECKPOINT,"WEIGHT_DRIFT")
    report = dict(schema="janus.observer.prism.chronos.v3", run=os.environ["GITHUB_RUN_ID"],
         tested=os.environ["GITHUB_SHA"], source_sha256=source["sha256"], checkpoint=CHECKPOINT,
         native_windows=views["native_windows"],policy_sha256=rule["sha256"],
         predictions_sha256=pred["sha256"],predicted=len(trial),eligible=sum(labels.values()),
         scope="5 consecutive two-second watch views, uniform A-F labels only at grading; zero-based choices",
         labels=labels, metrics=dict(metrics), per_subject=per, wins=wins,
         transitions=transitions, examples=examples, negatives="PASS", replay="PASS",
         status="SHADOW_ADVANTAGE" if passed else "HOLD_NO_ROBUST_ADVANTAGE",
         training_authorized=False, promotion_allowed=False, gradient_updates=0)
    save("report", **report)
    print("OBSERVER_R3", json.dumps(report,sort_keys=True))


if __name__ == "__main__":
    {"acquire":acquire,"project":project,"learn":learn,"predict":predict,"grade":grade}[sys.argv[1]]()
