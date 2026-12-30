"""OBSERVER R4. Real DSADS episodes, no interpolation or label feedback from test.
B. Barshan & K. Altun (2010), UCI Daily and Sports Activities, CC BY 4.0.
DOI 10.24432/C5C59F. A01-A06, 25 Hz, right-arm acceleration and gyro.
Times are elapsed ns from segment start, not fabricated wall clock times.
"""
from collections import Counter
from io import BytesIO
import json
import os
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from tools import observer_r3_prism_chronos as r3
from tools.observer_r3_prism_chronos import (
    CHECKPOINT, QuantumObserver, digest, macro, need, read, save, score, sha,
)

NS = 1_000_000_000
BASE = (.60, .33, .35, .05, NS)
ROLES = {"reference": [1, 2], "fit": [3, 4], "gate": [5], "test": [6, 7, 8]}
URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
BLOCK = int(os.getenv("R4_BLOCK", "1"))
need(BLOCK in (1, 2, 3), "BLOCK")


def acquire():
    with urlopen(URL, timeout=180) as response:
        need(response.geturl().startswith("https://archive.ics.uci.edu/"), "ORIGIN")
        raw = response.read(220_000_001)
    need(0 < len(raw) <= 220_000_000, "SIZE")
    archive = sha(raw)
    print("DSADS_SHA256", archive)
    need(archive == "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e", "ARCHIVE_DRIFT")
    z = ZipFile(BytesIO(raw))
    if "data.zip" in z.namelist():
        need(z.getinfo("data.zip").file_size <= 220_000_000, "NESTED")
        z = ZipFile(BytesIO(z.read("data.zip")))
    names = z.namelist()
    need(len(names) == len(set(names)), "DUPLICATE_MEMBER")
    rows, dev, answers, seen = [], {}, {}, set()
    end = BLOCK * 20
    # Quarantine every episode that shares a complete sensor window, including
    # repeated tails and historical exam windows. No replacement or imputation.
    occurrences = Counter()
    for role, subjects in ROLES.items():
        # Expanding development only. Never learn from past exam participants.
        start = end - 19 if role == "test" else 1
        for subject in subjects:
            for a in range(1, 7):
                for s in range(1, end + 1):
                    name = f"data/a{a:02d}/p{subject}/s{s:02d}.txt"
                    need(z.getinfo(name).file_size < 150000, "MEMBER_SIZE")
                    data = z.read(name)
                    key = sha(data)
                    need(key not in seen, "DUPLICATE_EPISODE")
                    seen.add(key)
                    values = np.loadtxt(BytesIO(data), delimiter=",")
                    need(values.shape == (125, 45) and np.isfinite(values).all(), "RAW")
                    x, ids = [], []
                    for sample in values[:, 9:15].reshape(5, 25, 6):
                        ids.append(sha(sample.astype("<f8").tobytes()))
                        m = sample.mean(0)
                        feats = np.stack([np.sign(m)*np.log1p(abs(m)), np.log1p(sample.std(0)),
                                          np.log1p(abs(sample).mean(0)),
                                          np.log1p(np.sqrt((sample**2).mean(0)))], axis=1)
                        x.append((feats.ravel()/8).tolist())
                    occurrences.update(ids)
                    if s < start:
                        continue
                    rows.append(dict(key=key, role=role, subject=subject, x=x, ids=ids))
                    (answers if role == "test" else dev)[key] = a - 1
    rows.sort(key=lambda r: r["key"])
    need(len(answers) == 360 and not set(dev).intersection(answers), "SPLIT")
    excluded = Counter()
    clean = []
    for r in rows:
        if any(occurrences[k] != 1 for k in r["ids"]):
            excluded[r["role"]] += 1
            (answers if r["role"] == "test" else dev).pop(r["key"])
        else:
            clean.append(r)
    rows = clean
    need(all(sum(r["subject"] == s for r in rows) >= 60 for s in range(1,9)), "LOW_SUPPORT")
    save("inputs", rows=rows)
    save("source", url=URL, doi="10.24432/C5C59F", archive_sha256=archive,
         roles=ROLES, quarantined=dict(excluded), block=BLOCK, test_segments=[end-19, end], development_segments=[1, end],
         projection=digest(rows), labels=digest(answers), development=digest(dev),
         prior=os.getenv("R4_PREVIOUS"), clock="elapsed ns at end of 25 samples")
    save("development", labels=dev)
    save("answers", labels=answers)


def play(row, rule=None, trace=False):
    # Reuse the native R3 clock, vote memory, entropy and freeze threshold.
    obs = QuantumObserver()
    active = rival = None
    count = age = 0
    path, history = [], []
    for i, point in enumerate(row["points"]):
        now = NS*(i+1)
        votes = tuple(.75*a+.25*b for a,b in zip(point["prism"], point["native"]))
        event = obs.revise(now, row["ids"][i], votes, BASE)
        scores = event["scores"]
        last = active
        leader = scores.index(max(scores))
        unique = scores.count(max(scores)) == 1
        if rule is None:
            active = event["choice"]
        elif active is None:
            if unique and scores[leader] >= BASE[0]+BASE[3]*event["leader_entropy_bits"]:
                active = leader
        elif not unique or leader != active or scores[active] < BASE[1]:
            age += 1
            target = leader if unique and leader != active else None
            count = (count+1 if target == rival else 1) if target is not None else 0
            rival = target
            corroborated = (str(target) in point["acc"] and str(target) in point["gyro"])
            # Single strong refutation needs both views. A stale choice expires
            # even under alternating rivals. Never swap particles in one step.
            if (age >= rule["expiry"] or count >= rule["repeat"] or
                    (corroborated and scores[leader]-scores[active] >= rule["margin"])):
                active = None
        else:
            age = count = 0
            rival = None
        need(last is None or active in (None, last), "DIRECT_SWAP")
        path.append(active)
        if trace:
            history.append(dict(elapsed_ns=now, input_sha256=row["ids"][i], scores=scores,
                                choice=active, rival=rival, consecutive=count, age=age,
                                revoked=last is not None and active is None, views=point))
        if active is None:
            age = count = 0
            rival = None
    return path, history


def metrics(rows, labels, arm):
    counts = Counter()
    pairs = []
    for row in rows:
        path = row["paths"][arm]
        y = labels[row["key"]]
        pairs.append((row["subject"], score(path, y)))
        first = next((c for c in path if c is not None), None)
        if first is None:
            counts["never_fixed"] += 1
            continue
        counts["initial_correct" if first == y else "initial_wrong"] += 1
        if first == y:
            counts["retained" if path[-1] == y else "lost_wave" if path[-1] is None else "spoiled"] += 1
        else:
            counts["corrected" if path[-1] == y else "withdrawn" if path[-1] is None else "still_wrong"] += 1
        counts["reopened"] += int(any(a is not None and b is None for a,b in zip(path,path[1:])))
    return dict(macro_score=macro(pairs), **counts)


def learn():
    d, dev = read("views"), read("development")["labels"]
    need(digest(dev) == read("source")["development"] and d["checkpoint"] == CHECKPOINT, "DEV")
    fit = [r for r in d["rows"] if r["role"] == "fit"]
    gate = [r for r in d["rows"] if r["role"] == "gate"]
    def evaluate(rows, rule):
        return metrics([dict(key=r["key"], subject=r["subject"],
                             paths={"trial": play(r, rule)[0]}) for r in rows], dev, "trial")
    options = [dict(repeat=n, expiry=e, margin=m)
               for n,e in [(2,2), (2,3), (3,3)] for m in (0., .15, .35, 1.01)]
    prior = None
    if BLOCK > 1:
        from tools.observer_r4_cycle import checked
        inherited = checked("previous/policy.json")
        need(inherited["sha256"] == read("source")["prior"] and
             inherited["block"] == BLOCK-1 and inherited["rule"] in options, "PRIOR")
        prior = inherited["rule"]
        # Preserve the previous rule on tied utility. Fit uses development only.
        options.remove(prior)
        options.insert(0, prior)
    trials = [evaluate(fit, rule) for rule in options]
    # Final correction and preservation both matter alongside all intermediate costs.
    def quality(i):
        t = trials[i]
        return t["macro_score"] + (t.get("corrected", 0)+t.get("retained", 0))/len(fit)
    best = options[max(range(len(options)), key=quality)]
    save("policy", baseline=BASE, rule=best, inherited=prior, trials=list(zip(options, trials)),
         gate=dict(r3=evaluate(gate, None), r4=evaluate(gate, best)),
         checkpoint=CHECKPOINT, views_sha256=d["sha256"], block=BLOCK,
         source_sha256=read("source")["sha256"], training_authorized=False, promotion_allowed=False)


def forecast():
    d, policy = read("views"), read("policy")
    need(policy["views_sha256"] == d["sha256"] and
         policy["source_sha256"] == read("source")["sha256"], "BINDING")
    rows = []
    for r in d["rows"]:
        if r["role"] != "test":
            continue
        path, trace = play(r, policy["rule"], True)
        old = play(r)[0]
        locked = []
        for c in old:
            locked.append(locked[-1] if locked and locked[-1] is not None else c)
        delay = play(r, dict(repeat=2, expiry=2, margin=1.01))[0]
        paths = dict(r3=old, r4=path, locked=locked, delay=delay)
        if policy["inherited"]:
            paths["prior"] = play(r, policy["inherited"])[0]
        rows.append(dict(key=r["key"], subject=r["subject"], trace=trace, paths=paths))
    return rows


def predict():
    need(not (r3.ROOT/"answers.json").exists(), "TEST_LABELS_PRESENT")
    save("predictions", rows=forecast(), policy_sha256=read("policy")["sha256"])


def grade():
    source, policy, pred = read("source"), read("policy"), read("predictions")
    labels, rows = read("answers")["labels"], pred["rows"]
    need(pred["policy_sha256"] == policy["sha256"] and digest(labels) == source["labels"]
         and set(labels) == {r["key"] for r in rows} and len(rows) + source["quarantined"].get("test",0) == 360, "LABEL_BINDING")
    need(digest(forecast()) == digest(rows), "REPLAY")
    # Negative controls use the real first observation, never generated sensor data.
    item = rows[0]["trace"][0]
    for time, key in [(NS, rows[0]["trace"][1]["input_sha256"]), (2*NS, item["input_sha256"])]:
        obs = QuantumObserver()
        obs.revise(NS, item["input_sha256"], tuple(item["scores"]), BASE)
        try:
            obs.revise(time, key, tuple(item["scores"]), BASE)
        except ValueError as exc:
            need(str(exc) == "R3_CLOCK_REPLAY_OR_DRIFT", "NEGATIVE_REASON")
        else:
            raise ValueError("CLOCK_ACCEPTED_REPLAY")
    result = {a: metrics(rows, labels, a) for a in rows[0]["paths"]}
    per = {str(s): {a: metrics([r for r in rows if r["subject"] == s], labels, a)
                    for a in result} for s in ROLES["test"]}
    def better(pair):
        a,b = pair["r4"],pair["r3"]
        return (a["macro_score"] > b["macro_score"] and a.get("corrected",0) >= max(1,b.get("corrected",0))
                and a.get("retained",0) > b.get("retained",0) and a.get("spoiled",0) <= b.get("spoiled",0))
    passed = (better(policy["gate"]) and better(result) and
              all(result["r4"]["macro_score"] >= result[a]["macro_score"] for a in result if a != "r4"))
    save("report", run=os.environ["GITHUB_RUN_ID"], tested=os.environ["GITHUB_SHA"],
         block=BLOCK, source_sha256=source["sha256"], checkpoint=CHECKPOINT,
         policy_sha256=policy["sha256"], predictions_sha256=pred["sha256"],
         native_windows=read("views")["native_windows"], predicted=len(rows),
         metrics=result, per_subject=per, replay="PASS", negatives="PASS",
         scope="stable segment labels; contradiction proxy, not physical noise identification",
         status="SHADOW_ADVANTAGE" if passed else "HOLD_NO_ROBUST_ADVANTAGE",
         training_authorized=False, promotion_allowed=False, gradient_updates=0)
    print("OBSERVER_R4", json.dumps(read("report"), sort_keys=True))


if __name__ == "__main__":
    {"acquire":acquire, "project":r3.project, "learn":learn, "predict":predict, "grade":grade}[sys.argv[1]]()
