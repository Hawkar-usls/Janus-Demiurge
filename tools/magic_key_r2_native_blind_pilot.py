"""Read-only R2 pilot: seal real external excerpts, frozen native scoring, independent label readback.
No training, promotion, Quantum/AURA claim, MAAT or Ocean authority.
"""
import argparse
import base64
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
import secrets
import time
import urllib.request

ROOT = Path("runtime/magic-key-r2-native-pilot")
EXPECTED = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
CUTOFF = "2026-12-23T22:56:21Z"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())

def read(path):
    return json.loads(path.read_bytes())

def fetch(url):
    if not url.startswith("https://raw.githubusercontent.com/"):
        raise ValueError("EXTERNAL_SOURCE_HOST_HOLD")
    with urllib.request.urlopen(url, timeout=25) as resp:
        if not resp.geturl().startswith("https://raw.githubusercontent.com/"):
            raise ValueError("EXTERNAL_SOURCE_REDIRECT_HOLD")
        raw = resp.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("EXTERNAL_SOURCE_SIZE_HOLD")
    return raw

def orient(payload, key):
    if key not in (0, 1):
        raise ValueError("INVALID_KEY")
    return payload if key == 0 else payload[::-1]

def prepare(args):
    manifest_raw = fetch(args.manifest_url)
    if sha(manifest_raw) != args.manifest_sha:
        raise ValueError("FROZEN_MANIFEST_DIGEST_HOLD")
    m = json.loads(manifest_raw)
    rows = m["sources"]
    if len(rows) != 12 or m["checkpoint_binding"]["checkpoint_sha256"] != EXPECTED:
        raise ValueError("FROZEN_MANIFEST_BINDING_HOLD")
    rng = secrets.SystemRandom()
    keys = [0] * 6 + [1] * 6
    rng.shuffle(keys)
    cases, labels = [], []
    for source, key in zip(rows, keys):
        if source["published"] <= CUTOFF or not source["patch_added_line_exact_match"]:
            raise ValueError("SOURCE_CUTOFF_OR_PATCH_HOLD")
        raw = fetch("https://raw.githubusercontent.com/" + source["repo"] + "/" +
                    source["commit"] + "/" + source["path"])
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if blob != source["blob"]:
            raise ValueError("SOURCE_GIT_BLOB_HOLD")
        data = raw.splitlines()[source["line"] - 1]
        if (sha(data) != source["excerpt_sha256"] or len(data) != source["bytes"] or
                len(data) < 64 or not all(32 <= b <= 126 for b in data) or data == data[::-1]):
            raise ValueError("SOURCE_EXCERPT_OR_REVERSIBILITY_HOLD")
        coded = orient(data, key)
        if orient(coded, key) != data:
            raise ValueError("ROUNDTRIP_HOLD")
        ident = secrets.token_hex(16)
        cases.append({"id":ident, "payload":base64.b64encode(coded).decode("ascii")})
        labels.append({"id":ident,"key":key,"original_sha256":sha(data),"source":source})
    rng.shuffle(cases)
    rng.shuffle(labels)
    write(ROOT / "visible/input.json", {"cases":cases})
    input_sha = sha((ROOT / "visible/input.json").read_bytes())
    write(ROOT / "sealed/labels.json", {"nonce":secrets.token_hex(32),"input_sha256":input_sha,
          "manifest_sha256":args.manifest_sha,"labels":labels})
    write(ROOT / "visible/commitment.json", {"input_sha256":input_sha,
          "labels_sha256":sha((ROOT / "sealed/labels.json").read_bytes()),"count":len(cases)})
    print("SOURCE_FREEZE_AND_LABEL_COMMITMENT_COMPLETE", input_sha)

def endpoint_score(data):
    # Fixed superficial baseline; trailing punctuation and leading uppercase.
    return int(data[-1:] in (b".", b"!", b"?")) + int(65 <= data[0] <= 90)

def select(args):
    import torch
    from janus_model.checkpoint_admission import preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    # Fail if plaintext label artifact is present. The selector job has no
    # label download and runs without inherited environment or network.
    if (ROOT / "sealed").exists():
        raise RuntimeError("LABEL_BOUNDARY_HOLD")
    before = preflight(args.checkpoint, expected_sha256=EXPECTED)
    torch.set_num_threads(1)
    model, _ = load_checkpoint(args.checkpoint, expected_sha256=EXPECTED)
    model.eval()
    span = model.config.context_length
    input_bytes = (ROOT / "visible/input.json").read_bytes()
    commitment = read(ROOT / "visible/commitment.json")
    if sha(input_bytes) != commitment["input_sha256"]:
        raise ValueError("INPUT_DIGEST_HOLD")
    cases = json.loads(input_bytes)["cases"]
    def nll(data):
        tokens = [ByteTokenizer.BOS] + list(data)
        total = 0.0
        count = 0
        # Contiguous nonoverlapping causal windows, identical for both
        # orientations. BOS occurs only at candidate start.
        with torch.inference_mode():
            for i in range(0, len(data), span):
                x = torch.tensor([tokens[i:i+span]],dtype=torch.long)
                y = torch.tensor([tokens[i+1:i+span+1]],dtype=torch.long)
                x = x[:, :y.shape[1]]
                _, loss = model(x,y)
                if loss is None or not math.isfinite(loss.item()):
                    raise RuntimeError("NONFINITE_NATIVE_SCORE_HOLD")
                total += loss.item() * y.numel()
                count += y.numel()
        if count != len(data):
            raise RuntimeError("TOKEN_BUDGET_HOLD")
        return total / count
    predictions = []
    for case in cases:
        if set(case) != {"id","payload"}:
            raise ValueError("UNEXPECTED_SELECTOR_FIELD_HOLD")
        data = base64.b64decode(case["payload"],validate=True)
        start = time.perf_counter_ns()
        losses = [nll(orient(data,k)) for k in (0,1)]
        elapsed = time.perf_counter_ns() - start
        pred = None if abs(losses[0]-losses[1]) <= 1e-12 else int(losses[1] < losses[0])
        endpoints = [endpoint_score(orient(data,k)) for k in (0,1)]
        predictions.append({"id":case["id"],"native_key":pred,"nll":losses,
             "endpoint_key":int(endpoints[1]>endpoints[0]),
             "tokens_per_candidate":len(data),"elapsed_ns":elapsed})
    after = preflight(args.checkpoint, expected_sha256=EXPECTED)
    if before != after:
        raise RuntimeError("CHECKPOINT_MUTATION_HOLD")
    write(ROOT / "predictions/predictions.json",{"schema":"JANUS/R2_NATIVE_BLIND_PILOT_PREDICTIONS/v1",
          "checkpoint_sha256":before,"input_sha256":sha(input_bytes),
          "labels_commitment_sha256":commitment["labels_sha256"],
          "context_length":span,"torch_version":str(torch.__version__),"python_version":sys.version.split()[0],"native_training":False,"predictions":predictions})
    print("NATIVE_PREDICTIONS_FROZEN",sha((ROOT / "predictions/predictions.json").read_bytes()))

def score(_args):
    cp = read(ROOT / "visible/commitment.json")
    label_bytes = (ROOT / "sealed/labels.json").read_bytes()
    input_bytes = (ROOT / "visible/input.json").read_bytes()
    prediction_bytes = (ROOT / "predictions/predictions.json").read_bytes()
    labels = json.loads(label_bytes)
    predictions = json.loads(prediction_bytes)
    if not (sha(label_bytes) == cp["labels_sha256"] == predictions["labels_commitment_sha256"]
            and sha(input_bytes) == cp["input_sha256"] == labels["input_sha256"] == predictions["input_sha256"]
            and predictions["checkpoint_sha256"] == EXPECTED):
        raise RuntimeError("COMMITMENT_READBACK_HOLD")
    cases = {x["id"]:x for x in json.loads(input_bytes)["cases"]}
    keys = {x["id"]:x for x in labels["labels"]}
    preds = {x["id"]:x for x in predictions["predictions"]}
    if not (len(cases)==len(keys)==len(preds)==12 and set(cases)==set(keys)==set(preds)
            and sum(x["key"] for x in keys.values())==6):
        raise RuntimeError("CASE_COVERAGE_OR_BALANCE_HOLD")
    results = []
    for ident, case in cases.items():
        data = base64.b64decode(case["payload"],validate=True)
        l, p = keys[ident], preds[ident]
        def good(k):
            return k is not None and sha(orient(data,k))==l["original_sha256"]
        if not good(l["key"]):
            raise RuntimeError("ORACLE_ROUNDTRIP_HOLD")
        results.append({"id":ident,"source_family":l["source"]["repo"],
            "true_key":l["key"],"native_key":p["native_key"],"native_correct":good(p["native_key"]),
            "endpoint_correct":good(p["endpoint_key"]),"fixed_identity_correct":good(0),
            "native_abstention":p["native_key"] is None,"nll":p["nll"],
            "tokens_per_candidate":p["tokens_per_candidate"],"elapsed_ns":p["elapsed_ns"]})
    total = len(results)
    n = sum(x["native_correct"] for x in results)
    matches = 0
    possibilities = 0
    for ones in itertools.combinations(range(total),6):
        one = set(ones)
        count = sum(x["native_key"] == int(i in one) for i,x in enumerate(results))
        matches += int(count >= n)
        possibilities += 1
    out = {"schema":"JANUS/MAGIC_KEY/R2_NATIVE_BLIND_PILOT_READBACK/v1",
           "status":"PILOT_MEASURED_FULL_R2_HOLD","checkpoint_sha256":EXPECTED,
           "manifest_sha256":labels["manifest_sha256"],"torch_version":predictions["torch_version"],"python_version":predictions["python_version"],"input_sha256":sha(input_bytes),
           "sealed_labels_sha256":sha(label_bytes),"predictions_sha256":sha(prediction_bytes),
           "n":total,"native_correct":n,"native_abstentions":sum(x["native_abstention"] for x in results),
           "fixed_identity_correct":sum(x["fixed_identity_correct"] for x in results),
           "endpoint_correct":sum(x["endpoint_correct"] for x in results),
           "balanced_random_expected_correct":total/2,"known_key_roundtrip_correct":total,
           "exact_balanced_randomization_p":matches/possibilities,"randomization_denominator":possibilities,
           "results":results,"aura":"NOT_RUN","chronos":"NOT_RUN","delayed_retention":"NOT_RUN",
           "full_independent_exam":"HOLD","native_training":False,"promotion":False,
           "ocean":"HOLD","maat":"UNCHANGED","survive":"UNCHANGED"}
    write(ROOT / "receipt/receipt.json",out)
    print("PILOT_READBACK",json.dumps({k:v for k,v in out.items() if k!="results"},sort_keys=True))

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest="mode",required=True)
    prep=modes.add_parser("prepare")
    prep.add_argument("--manifest-url",required=True)
    prep.add_argument("--manifest-sha",required=True)
    sel=modes.add_parser("select")
    sel.add_argument("--checkpoint",type=Path,required=True)
    modes.add_parser("score")
    args=parser.parse_args()
    {"prepare":prepare,"select":select,"score":score}[args.mode](args)

if __name__=="__main__":
    main()
