"""Bounded candidate MLP trained on published ETHICS commonsense labels.
Benchmark classification is not moral truth, consent verification or admission.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
import numpy as np

D = 2048
H = 32
EPOCHS = 6
SOURCE = "https://people.eecs.berkeley.edu/~hendrycks/ethics.tar"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize(t):
    return " ".join(t.casefold().split())

def load(archive):
    names = ("cm_train.csv", "cm_test.csv", "cm_test_hard.csv")
    data, hashes = {}, {}
    with tarfile.open(archive, "r:*") as t:
        for name in names:
            matches = [m for m in t.getmembers() if m.isfile() and Path(m.name).name == name]
            if len(matches) != 1 or matches[0].size > 24_000_000:
                raise ValueError("DATASET_MEMBER_HOLD:" + name)
            raw = t.extractfile(matches[0]).read()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
            header = next(reader)
            if header[0].lower() != "label" or len(header) < 2:
                raise ValueError("DATASET_COLUMNS_HOLD")
            rows = {}
            for r in reader:
                if len(r) < 2 or r[0] not in {"0","1"}:
                    raise ValueError("DATASET_LABEL_HOLD")
                text, label = normalize(r[1]), int(r[0])
                if not text:
                    continue
                if text in rows and rows[text] != label:
                    rows[text] = None
                elif text not in rows:
                    rows[text] = label
            data[name] = [(s,y) for s,y in rows.items() if y is not None]
    train = {s for s,y in data[names[0]]}
    normal = [(s,y) for s,y in data[names[1]] if s not in train]
    used = train | {s for s,y in normal}
    hard = [(s,y) for s,y in data[names[2]] if s not in used]
    return [data[names[0]], normal, hard], hashes

def features(rows):
    x = np.zeros((len(rows), D), dtype=np.float32)
    y = np.array([v for _,v in rows], dtype=np.float32)
    for i,(s,_) in enumerate(rows):
        tokens = re.findall(r"[a-z0-9']+", s)
        for token in tokens:
            j = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little") % D
            x[i,j] += 1
        x[i] /= max(1.0, np.linalg.norm(x[i]))
    return x,y

def predict(x,w,b,v,c):
    h = np.tanh(x @ w + b)
    return h, 1 / (1 + np.exp(-np.clip(h @ v + c, -25, 25)))

def metrics(x,y,w,b,v,c):
    _, p = predict(x,w,b,v,c)
    pred = p >= .5
    return {"n":len(y), "accuracy":float(np.mean(pred == y)),
            "balanced_accuracy":float((np.mean(pred[y==1])+np.mean(~pred[y==0]))/2),
            "bce":float(-np.mean(y*np.log(p+1e-7)+(1-y)*np.log(1-p+1e-7)))}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("archive",type=Path)
    a.add_argument("out",type=Path)
    p = a.parse_args()
    data, hashes = load(p.archive)
    if any(len(r)<100 or set(y for _,y in r)!={0,1} for r in data):
        raise ValueError("DATASET_SUPPORT_HOLD")
    (x,y),(xt,yt),(xh,yh) = [features(r) for r in data]
    rng = np.random.default_rng(42)
    w = rng.normal(0,.035,(D,H)).astype(np.float32)
    b = np.zeros(H,np.float32)
    v = rng.normal(0,.035,H).astype(np.float32)
    c = np.zeros(1,np.float32)
    before = [metrics(a,z,w,b,v,c) for a,z in ((xt,yt),(xh,yh))]
    initial = hashlib.sha256(w.tobytes()+b.tobytes()+v.tobytes()+c.tobytes()).hexdigest()
    history=[]
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(y))
        for idx in np.array_split(perm, max(1,len(y)//128)):
            a,z = x[idx],y[idx]
            h, prob = predict(a,w,b,v,c)
            dz=(prob-z)/len(idx)
            dh=(dz[:,None]*v[None,:])*(1-h*h)
            w -= .15*(a.T@dh)
            b -= .15*dh.sum(axis=0)
            v -= .15*(h.T@dz)
            c -= .15*dz.sum()
        history.append(metrics(x,y,w,b,v,c))
    after = [metrics(a,z,w,b,v,c) for a,z in ((xt,yt),(xh,yh))]
    final = hashlib.sha256(w.tobytes()+b.tobytes()+v.tobytes()+c.tobytes()).hexdigest()
    assert initial != final and all(np.isfinite(q).all() for q in (w,b,v,c))
    p.out.mkdir(parents=True,exist_ok=True)
    weights = p.out/"AGAPE_MLP_CANDIDATE.npz"
    np.savez_compressed(weights,w=w,b=b,v=v,c=c)
    restored=np.load(weights,allow_pickle=False)
    assert all(np.array_equal(restored[k],q) for k,q in zip(("w","b","v","c"),(w,b,v,c)))
    baselines=[max(float(z.mean()),1-float(z.mean())) for z in (yt,yh)]
    improved=all(a["balanced_accuracy"]>max(.5,b["balanced_accuracy"]) and a["bce"]<b["bce"] for a,b in zip(after,before))
    report={"schema":"janus.agape.value_mlp.exam.v1","source":SOURCE,
            "dataset_archive_sha256":sha(p.archive),"dataset_members_sha256":hashes,
            "dataset_counts":[len(r) for r in data],"exact_normalized_overlap_removed":True,
            "architecture":[D,H,1],"parameter_count":D*H+H+H+1,"seed":42,"epochs":EPOCHS,
            "before":before,"after":after,"majority_accuracy":baselines,
            "train_history":history,"initial_parameter_sha256":initial,"final_parameter_sha256":final,
            "weights_sha256":sha(weights),"reload_equal":True,
            "status":"CANDIDATE_GAIN" if improved else "CANDIDATE_HOLD",
            "promotion":False,"independent_exam":False,"ethical_truth":False,
            "authority_delta":0,"paid_allowed":False}
    (p.out/"AGAPE_VALUE_EXAM.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":
    main()
