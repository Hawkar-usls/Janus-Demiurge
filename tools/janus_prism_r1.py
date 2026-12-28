"""PRISM R1: EYE R4 compatibility sets on real UCI pen traces.
Observation only. No Native checkpoint, synthetic observations or model updates.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from janus_model.extensions.temporal_address import seal, verified, digest
from restored.memory_graph_query import related_subgraph
from restored.synapse_graph_integrity import analyze

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/"
ZIP = "https://archive.ics.uci.edu/static/public/81/pen%2Bbased%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip"
SCHEMA = "janus.prism.uci_pendigits.r1"
N = {"tra": 7494, "tes": 3498}
VIEWS = {"X": list(range(0, 16, 2)), "Y": list(range(1, 16, 2)), "XY": list(range(16))}
ARMS = ("X", "Y", "PRISM", "UNION", "DUPLICATE_X", "XY", "XY_NEAREST")
AUTH = {"authority": False, "training_authorized": False, "training_admitted": False,
        "promotion_authority": False, "gradient_updates": 0, "native_model_invocations": 0,
        "sealed_exam_access": False, "synthetic_observations": 0, "maat": "HOLD", "survive": "NOT_RUN"}

def need(ok, what):
    if not ok:
        raise ValueError(what)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def write(path, obj):
    raw = (json.dumps(seal(obj), sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    return json.loads(raw)

def read(path):
    obj = json.loads(path.read_bytes())
    need(verified(obj), "RECEIPT_DIGEST")
    return obj

def context():
    return dict(code_sha256=sha(Path(__file__).read_bytes()), checkout_sha=os.environ["JANUS_EXPERIMENT_SHA"],
                run_id=os.environ["GITHUB_RUN_ID"], run_attempt=os.environ["GITHUB_RUN_ATTEMPT"], **AUTH)

def get(url, bound):
    with urlopen(Request(url, headers={"User-Agent": "JANUS-PRISM-R1-public-research"}), timeout=35) as r:
        need(r.geturl().startswith("https://archive.ics.uci.edu/"), "SOURCE_ORIGIN")
        raw = r.read(bound + 1)
    need(0 < len(raw) <= bound, "SOURCE_BOUND")
    return raw

def acquire(split):
    name = "pendigits." + split
    try:
        raw = get(BASE + name, 1_000_000)
        url = BASE + name
    except OSError:
        archive = get(ZIP, 3_000_000)
        with ZipFile(io.BytesIO(archive)) as z:
            need(name in z.namelist() and z.getinfo(name).file_size <= 1_000_000, "ZIP_MEMBER")
            raw = z.read(name)
        url = ZIP + "#" + name
    rows = []
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        a = [int(x.strip()) for x in line.split(",")]
        need(len(a) == 17 and all(0 <= x <= 100 for x in a[:16]) and 0 <= a[-1] <= 9, "UCI_RECORD")
        rows.append(a)
    need(len(rows) == N[split] and len({a[-1] for a in rows}) == 10, "UCI_POPULATION")
    return rows, dict(source=url, member=name, bytes=len(raw), sha256=sha(raw), rows=len(rows),
                      feature_sha256=digest([a[:16] for a in rows]))

def prepare(out):
    train, tm = acquire("tra")
    test, em = acquire("tes")
    # The prediction job receives only X/Y coordinates, never the test class.
    return write(out / "input.json", dict(schema=SCHEMA+".input", **context(),
        sources=[tm, em], reference_rows=train, test_features=[a[:16] for a in test],
        test_labels_exported=False, attribution="Alpaydin & Alimoglu (1996), UCI, DOI 10.24432/C5MG6K, CC BY 4.0",
        independence="UCI official split by writers: 30 reference, 14 held-out; not independent sensor modalities or MAAT."))

def view_distances(ref, data, cols):
    import numpy as np
    A = np.asarray(ref, dtype=np.int32)[:, cols]
    B = np.asarray(data, dtype=np.int32)[:, cols]
    label = np.asarray(ref, dtype=np.int32)[:, 16]
    result = np.empty((len(B),10), dtype=np.int32)
    for c in range(10):
        a = A[label == c]
        need(len(a) >= 100, "REFERENCE_CLASS_SUPPORT")
        a2 = (a*a).sum(1, dtype=np.int32)
        for start in range(0, len(B), 256):
            b = B[start:start+256]
            dis = (b*b).sum(1,dtype=np.int32)[:,None] + a2[None,:] - 2*(b@a.T)
            need(bool((dis >= 0).all()), "DISTANCE")
            result[start:start+len(b),c] = dis.min(axis=1)
    return result

def choose_set(dist, threshold):
    return {str(c) for c in range(10) if int(dist[c]) <= threshold[c]}

def evidence_graph(xs, ys):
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
    return sets[0] & sets[1], before

def predict(inp, out):
    import numpy as np
    p = read(inp)
    need(p["schema"]==SCHEMA+".input" and p["test_labels_exported"] is False and
         all(p[k]==v for k,v in context().items()), "INPUT_IDENTITY")
    ref, test = p["reference_rows"], p["test_features"]
    need(len(ref)==N["tra"] and len(test)==N["tes"] and
         all(len(x)==16 for x in test) and p["sources"][1]["feature_sha256"]==digest(test),
         "INPUT_PROJECTION")
    # Split reference vectors by deterministic hash, keeping exact duplicate
    # coordinates together. No test labels, no threshold adjustment on test.
    fit, cal = [], []
    for row in ref:
        (cal if int(digest(row[:16])[:8],16)%5==0 else fit).append(row)
    need(not {tuple(x[:16]) for x in fit}&{tuple(x[:16]) for x in cal},"FIT_CAL_OVERLAP")
    ref_coords = {tuple(x[:16]) for x in ref}
    eligible = [i for i,x in enumerate(test) if tuple(x) not in ref_coords]
    excluded = sorted(set(range(len(test)))-set(eligible))
    need(len(eligible)>=3000, "TEST_DUPLICATE_SUPPORT")
    data = [test[i] for i in eligible]
    thresholds, predictions = {}, {}
    for v, cols in VIEWS.items():
        cd = view_distances(fit, [r[:16] for r in cal], cols)
        t = []
        for c in range(10):
            e = sorted(int(cd[i,c]) for i,r in enumerate(cal) if r[-1]==c)
            need(len(e)>=50, "CALIBRATION_CLASS_SUPPORT")
            t.append(e[math.ceil(.975*len(e))-1])
        thresholds[v] = t
        predictions[v] = view_distances(fit,data,cols)
    rows = []
    for j,i in enumerate(eligible):
        xs,ys,full = [choose_set(predictions[v][j],thresholds[v]) for v in ("X","Y","XY")]
        intersect, graph_sha = evidence_graph(xs,ys)
        arms = dict(X=sorted(xs),Y=sorted(ys),PRISM=sorted(intersect),UNION=sorted(xs|ys),
                    DUPLICATE_X=sorted(xs&xs),XY=sorted(full),
                    XY_NEAREST=[str(int(np.argmin(predictions["XY"][j])))])
        need(arms["DUPLICATE_X"]==arms["X"],"DUPLICATE_VIEW_CONTROL")
        rows.append(dict(index=i, arms=arms, graph_sha256=graph_sha))
    return write(out / "predictions.json",dict(schema=SCHEMA+".predictions",**context(),
        input_sha256=p["sha256"], sources=p["sources"], fit_rows=len(fit), calibration_rows=len(cal),
        excluded_exact_reference_overlap=excluded, test_rows=len(rows), thresholds_squared=thresholds,
        reference_calibration_split="hash(coords) mod 5 == 0 calibration; otherwise reference; keep duplicates grouped",
        class_threshold="nearest-rank 97.5% of within-class minimum squared distances; fixed before test",
        graph_query="restored.memory_graph_query.related_subgraph", graph_integrity="restored.synapse_graph_integrity.analyze",
        test_labels_available_to_prediction_job=False, rows=rows))

def grade(pred, out):
    p = read(pred)
    need(p["schema"]==SCHEMA+".predictions" and all(p[k]==v for k,v in context().items()) and
         p["test_labels_available_to_prediction_job"] is False,"PREDICTION_IDENTITY")
    test, meta = acquire("tes")
    need(all(meta[k]==p["sources"][1][k] for k in ("sha256","feature_sha256","rows")),"TEST_SOURCE_REPLAY")
    indices = [r["index"] for r in p["rows"]]
    need(sorted(indices+p["excluded_exact_reference_overlap"])==list(range(len(test))) and
         len(indices)==len(set(indices)) and len(indices)==p["test_rows"],"EVALUATION_POPULATION")
    n=len(indices)
    scores={}
    for arm in ARMS:
        sets=[r["arms"][arm] for r in p["rows"]]
        truth=[str(test[i][-1]) for i in indices]
        need(all(len(a)==len(set(a)) and set(a)<=set("0123456789") for a in sets),"CANDIDATE_SET")
        hits=sum(y in a for y,a in zip(truth,sets))
        singleton=sum(len(a)==1 for a in sets)
        correct=sum(len(a)==1 and y in a for y,a in zip(truth,sets))
        scores[arm]=dict(n=n,truth_retained=hits,truth_retention=hits/n,mean_candidates=sum(map(len,sets))/n,
            empty=sum(not a for a in sets),ambiguous=sum(len(a)>1 for a in sets),
            singleton=singleton,correct_singleton=correct,wrong_singleton=singleton-correct,
            singleton_coverage=singleton/n, singleton_accuracy=correct/singleton if singleton else None)
    for r in p["rows"]:
        a={k:set(v) for k,v in r["arms"].items()}
        need(a["PRISM"]==a["X"]&a["Y"] and a["UNION"]==a["X"]|a["Y"] and a["DUPLICATE_X"]==a["X"],
             "PROJECTION_CONTROL")
    prism=scores["PRISM"]
    single=[scores[k] for k in ("X","Y")]
    best_retention=max(a["truth_retention"] for a in single)
    primary=dict(reduces_ambiguity=prism["mean_candidates"]<min(a["mean_candidates"] for a in single),
                 more_correct_singletons=prism["correct_singleton"]>max(a["correct_singleton"] for a in single),
                 lost_truth_le_2pp=prism["truth_retention"]>=best_retention-.02)
    result=write(out/"result.json",dict(schema=SCHEMA+".result",**context(),
        status="REAL_WRITER_HELDOUT_DIAGNOSTIC_REVIEW_HOLD", source=p["sources"], prediction_sha256=p["sha256"],
        raw_prediction_file_sha256=sha(pred.read_bytes()), reference_rows=N["tra"], heldout_rows=N["tes"],
        evaluated=n, fit_rows=p["fit_rows"], calibration_rows=p["calibration_rows"],
        excluded_exact_reference_overlap=len(p["excluded_exact_reference_overlap"]),
        heldout_unique_vectors=len({tuple(test[i][:16]) for i in indices}),
        thresholds_squared=p["thresholds_squared"], metrics=scores, primary_checks=primary,
        preregistered_diagnostic_success=all(primary.values()),
        meaning="Each unique candidate is conditional on the reference set and distance rule, not causal truth.",
        independence="Official writer-disjoint test; axes of the same tablet recording are NOT independent evidence lineages. Public corpus prior exposure by Native unknown; no Native invocation.",
        limitations="No per-writer identifiers in benchmark rows; no writer-level significance or formal coverage guarantee. No claim of improvement over full XY baseline or Native.",
        eye_r4_independence="HOLD_SHARED_ACQUISITION_LINEAGE",
        calibration_rule="fixed 97.5% nearest-rank per view/class; no test tuning", **{"test_labels_exported":False}))
    print("PRISM_RESULT "+json.dumps(result,sort_keys=True,separators=(",",":")),flush=True)
    return result

def main():
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("prepare","predict","grade"))
    a.add_argument("--input",type=Path)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    if args.stage=="prepare": prepare(args.out)
    elif args.stage=="predict": predict(args.input,args.out)
    else: grade(args.input,args.out)

if __name__=="__main__":
    main()
