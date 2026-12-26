"""Research only. Experimental structures are site estimates, never clock trajectories."""
import hashlib
import json
import math
import urllib.request
from pathlib import Path
from statistics import mean

import torch
from hrain_graph_engine import HrainGraphEngine
from janus_model.model import JanusModelConfig, JanusTinyTransformer
from janus_model.extensions.temporal_address import seal, verified
from tools.tachyon_clock_blind_r1 import fit, predict
from tools.chronos_relativity_r1 import check

OUT = Path("atom-navigation")
OUT.mkdir(exist_ok=True)


def structure(code, graph):
    url = "https://files.rcsb.org/download/" + code + ".pdb"
    with urllib.request.urlopen(url, timeout=30) as response:
        raw = response.read(2_000_001)
    lines = raw.decode("ascii").splitlines()
    check(len(raw) <= 2_000_000 and lines[0][62:66] == code)
    check(any(l.startswith("EXPDTA") and "X-RAY DIFFRACTION" in l for l in lines))
    digest = hashlib.sha256(raw).hexdigest()
    (OUT / (code+".pdb")).write_bytes(raw)
    root = graph.add_node("frame", dict(pdb=code, source=url, sha256=digest))
    atoms = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        xyz = [float(line[i:i+8]) for i in (30, 38, 46)]
        check(all(map(math.isfinite, xyz)))
        site = dict(key=code+":"+line[6:11].strip(), frame=code, xyz_angstrom=xyz,
                    element=line[76:78].strip(), residue=line[17:20].strip(),
                    location=line[21:27].strip(), alt=line[16].strip(),
                    occupancy=float(line[54:60]), proper_seconds=None, epoch=None,
                    status="HOLD_NO_WORLDLINE", center_distance_m=None)
        graph.add_edge(root, graph.add_node("site", site))
        atoms.append(site)
    check(len(atoms) == len(set(a["key"] for a in atoms)) > 10)
    print(code, digest, len(atoms), flush=True)
    return atoms


def geometry(atoms):
    # Oxygen only, no residue or serial features. Exclude alternate conformers.
    sites = [a for a in atoms if not a["alt"] and a["occupancy"] > 0]
    x, y, ids = [], [], []
    for a in sites:
        if a["element"] != "O":
            continue
        ds = sorted(math.dist(a["xyz_angstrom"], b["xyz_angstrom"])
                    for b in sites if b is not a and b["element"] not in ("H", "D"))
        x.append([min(255, round(d*20)) for d in ds[:8]])
        y.append(int(a["residue"] == "HOH"))
        ids.append(a["key"])
    check(set(y) == {0, 1})
    return torch.tensor(x), torch.tensor(y), ids


def learn(train, test):
    torch.manual_seed(26)
    torch.set_num_threads(1)
    x, y, _ = geometry(train)
    config = JanusModelConfig(vocab_size=256, context_length=8, d_model=32,
                              n_heads=4, n_layers=1, dropout=0.)
    model = JanusTinyTransformer(config)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    for _ in range(60):
        loss = torch.nn.functional.cross_entropy(model(x)[0][:, -1, :2], y)
        check(torch.isfinite(loss).item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    checkpoint = OUT / "research-only.pt"
    torch.save(dict(config=config.to_dict(), model=model.state_dict(), optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(), steps=60), checkpoint)
    model.eval()
    z, labels, keys = geometry(test)
    with torch.no_grad():
        p = model(z)[0][:, -1, :2].softmax(-1)[:, 1]
    base = y.float().mean()
    # Strong geometry-only threshold selected on training data alone.
    threshold = min(range(256), key=lambda t: ((x[:,0] > t).long() != y).sum().item())
    simple = (z[:,0] > threshold).float()
    def brier(v):
        return ((v-labels)**2).mean().item()
    result = dict(task="HOH oxygen from 8 heavy-neighbor distances, spatial not temporal",
                  train="1UBQ", test="1IEE", train_n=len(y), test_n=len(labels),
                  positives=labels.sum().item(), brier=brier(p), prior=brier(base),
                  threshold=threshold, nearest_brier=brier(simple), steps=60,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    print("JANUS", result)
    result["predictions"] = list(zip(keys, p.tolist(), labels.tolist()))
    return result


def timing():
    receipt = json.loads(Path("chronos-relativity-r1.json").read_text())
    check(verified(receipt))
    results = []
    for lane in receipt["lanes"]:
        series = {s["id"]: s for s in lane["samples"]}
        rows = []
        for p in lane["pairs"]:
            prev = [series[i]["seconds"] for i in p["prior"]]
            target = series[p["target"]]
            rows.append(dict(features=[prev[-1], mean(prev), min(prev), max(prev)],
                             label=target["seconds"], start=target["created"], end=target["end"],
                             median=p["errors"]["MEDIAN"]))
        rows.sort(key=lambda x: x["start"])
        if len(rows) < 12:
            continue
        test = rows[len(rows)*3//4:]
        train = [r for r in rows if r["end"] < test[0]["start"]]
        if len(train) < 6:
            continue
        m = fit(train, "features")
        results.append(dict(lane=lane["lane"], train=len(train), test=len(test),
                            mae=mean(abs(predict(m,r["features"])-r["label"]) for r in test),
                            median=mean(r["median"] for r in test)))
    print("TACHYON", results)
    return dict(parent=receipt["sha256"], lanes=results)


def main():
    graph = HrainGraphEngine()
    train = structure("1UBQ", graph)
    test = structure("1IEE", graph)
    check(len(graph.edges) == len(train)+len(test))
    record = seal(dict(nodes=graph.nodes, edges=graph.edges, model=learn(train, test),
                       timing=timing(), production_authority=False, status="SHADOW_HOLD"))
    path = OUT / "hrain.json"
    path.write_text(json.dumps(record, allow_nan=False))
    check(verified(json.loads(path.read_text())))
    print("HRAIN", len(graph.nodes), len(graph.edges), record["sha256"])
    template = Path(__file__).with_suffix(".html").read_text()
    (OUT / "index.html").write_text(template.replace("/*DATA*/", json.dumps(record).replace("<",r"\u003c")))


if __name__ == "__main__":
    main()
