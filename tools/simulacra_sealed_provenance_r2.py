"""SIMULACRA R2: actual Actions provenance roots; no training or promotion.
A distinct execution is not necessarily independent scientific evidence.
Inputs, predictions and source commitment are separately sealed. The grading
process alone materializes labels; no labels or reference artifacts are passed
to the model process. This is not a security sandbox against malicious code.
"""
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

from janus_model.extensions.temporal_address import canonical, digest, seal, verified

REPO = "Hawkar-usls/Janus-Demiurge"
CHECKPOINT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
# This exact checkpoint was already committed by the R1 integration.
AFTER = "2026-12-30T23:10:39Z"
LIMIT, MIN_BLOCKS = 24, 16
ROOT = Path("runtime/simulacra-r2")
RUN_FIELDS = ("id", "workflow_id", "head_sha", "head_branch", "created_at",
              "run_attempt", "status", "conclusion", "event")
JOB_FIELDS = ("id", "run_id", "head_sha", "status", "conclusion", "started_at", "completed_at")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(name, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / name).open("xb") as f:
        f.write(canonical(seal(data)) + b"\n")


def read(name):
    raw = (ROOT / name).read_bytes()
    data = json.loads(raw)
    need(verified(data) and raw == canonical(data) + b"\n", "BAD_SEAL_" + name)
    return data


def runtime():
    need(os.getenv("GITHUB_REPOSITORY") == REPO and os.getenv("GITHUB_REF") == "refs/heads/main"
         and os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
         and os.getenv("GITHUB_RUN_ATTEMPT") == "1", "TRUSTED_FIRST_MAIN_DISPATCH")
    return dict(repository=REPO, run_id=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(path, query=None):
    base = os.environ["GITHUB_API_URL"].rstrip("/")
    need(base == "https://api.github.com", "API_ORIGIN")
    url = base + "/repos/" + REPO + "/actions/" + path
    if query:
        url += "?" + urlencode(query)
    request = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                   "Accept": "application/vnd.github+json",
                                   "X-GitHub-Api-Version": "2022-11-28",
                                   "User-Agent": "JANUS-SIMULACRA-R2"})
    with build_opener(NoRedirect()).open(request, timeout=30) as response:
        need(response.geturl() == url, "API_REDIRECT")
        raw = response.read(8_000_001)
    need(0 < len(raw) <= 8_000_000, "API_SIZE")
    return json.loads(raw)


def subset(obj, fields):
    return {k: obj[k] for k in fields}


def eligible(r):
    return (type(r["id"]) is int and type(r["workflow_id"]) is int
            and r["status"] == "completed" and r["run_attempt"] == 1
            and r["head_branch"] == "main" and r["created_at"] > AFTER
            and r["id"] not in (52922431208, int(os.environ["GITHUB_RUN_ID"])))


def valid_job(j, r):
    return (type(j["id"]) is int and j["run_id"] == r["id"]
            and j["head_sha"] == r["head_sha"] and j["status"] == "completed"
            and bool(j["started_at"]) and bool(j["completed_at"]))


def get_job(r):
    jobs = api("runs/%s/jobs" % r["id"], {"filter": "latest", "per_page": 100})["jobs"]
    clean = [subset(j, JOB_FIELDS) for j in jobs if valid_job(j, r)]
    return min(clean, key=lambda j: j["id"]) if clean else None


def prompt(run_id, job_run_id, reverse):
    mapping = "A=different,B=same" if reverse else "A=same,B=different"
    p = f"Run ID:{run_id}\nJob parent run ID:{job_run_id}\nSame run? {mapping}\nAnswer:"
    need(p.isascii() and len(p.encode()) + 2 <= 128, "CONTEXT_OVERFLOW")
    return p


def cases(blocks):
    rows, labels, metadata = [], {}, {}
    for block in blocks:
        items = block["records"]
        b = block["block_id"]
        for i, x in enumerate(items):
            for j, y in enumerate(items):
                for reverse in (False, True):
                    a, other = x["run"]["id"], y["job"]["run_id"]
                    p = prompt(a, other, reverse)
                    ident = digest([b, x["run"]["id"], y["job"]["id"], reverse])
                    same = a == other
                    label = "A" if same != reverse else "B"
                    rows.append(dict(id=ident, prompt=p))
                    labels[ident] = label
                    metadata[ident] = dict(block=b, root_same=same, reverse=reverse,
                                           pair=digest([b, x["run"]["id"], y["job"]["id"]]))
    rows.sort(key=lambda row: row["id"])
    need(len(rows) == len(labels) == len(metadata) == len(blocks)*8, "CASE_ID_COLLISION")
    need(len({row["prompt"] for row in rows}) == len(rows), "DUPLICATE_PROMPTS")
    return rows, labels, metadata


def prepare():
    ctx = runtime()
    by = defaultdict(list)
    seen = set()
    for page in range(1, 5):
        result = api("runs", {"branch": "main", "status": "completed",
                             "created": ">"+AFTER, "per_page": 100, "page": page})["workflow_runs"]
        for raw in result:
            r = subset(raw, RUN_FIELDS)
            if eligible(r) and r["id"] not in seen:
                seen.add(r["id"])
                by[r["workflow_id"]].append(r)
        if len(result) < 100:
            break
    # Deterministic disjoint pairs within a workflow. No outcome-based selection.
    pairs = []
    for group in sorted(by.values(), key=lambda g: min(x["id"] for x in g)):
        group.sort(key=lambda x: x["id"])
        pairs += list(zip(group[::2], group[1::2]))
    pairs.sort(key=lambda p: digest([r["id"] for r in p]))
    blocks = []
    for p in pairs[:LIMIT]:
        jobs = [get_job(r) for r in p]
        if not all(jobs):
            continue
        block = dict(block_id=digest([r["id"] for r in p]),
                     records=[dict(run=r, job=j) for r,j in zip(p,jobs)])
        blocks.append(block)
    need(MIN_BLOCKS <= len(blocks) <= LIMIT, "INSUFFICIENT_REAL_DISJOINT_RUN_PAIRS")
    rows, labels, _ = cases(blocks)
    source = seal(dict(schema="janus.simulacra.r2.source", **ctx, cutoff=AFTER,
                       checkpoint=CHECKPOINT, blocks=blocks, label_commitment=digest(labels),
                       prompts_sha256=digest(rows),
                       scope="same vs distinct Actions execution roots; not scientific independence"))
    # Source manifest contains only authentic selected API fields, not answer labels.
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"source.json").open("xb") as f:
        f.write(canonical(source)+b"\n")
    save("inputs.json", dict(schema="janus.simulacra.r2.inputs", **ctx,
                           source_sha256=source["sha256"], checkpoint=CHECKPOINT, rows=rows))
    print("FROZEN", len(blocks), len(rows), source["sha256"], digest(labels), flush=True)


def predict():
    ctx = runtime()
    need(not (ROOT/"source.json").exists() and not (ROOT/"answers.json").exists(), "REFERENCE_PRESENT")
    import torch
    from janus_model.checkpoint_admission import preflight, PROMOTED
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    data = read("inputs.json")
    need(all(data[k] == v for k,v in ctx.items()) and data["checkpoint"] == CHECKPOINT,
         "INPUT_BINDING")
    need(preflight(PROMOTED, expected_sha256=CHECKPOINT) == CHECKPOINT, "CHECKPOINT")
    torch.set_num_threads(2)
    model = load_checkpoint(PROMOTED, expected_sha256=CHECKPOINT)[0].eval()
    need(model.config.context_length == 128, "CONTEXT_DRIFT")
    def logits(p):
        ids = ByteTokenizer.encode(p, bos=True)
        need(len(ids)+1 <= model.config.context_length, "CONTEXT")
        with torch.inference_mode():
            z, _ = model(torch.tensor([ids], dtype=torch.long))
            last = z[0, -1]
            values = [float(last[ord(k)]) for k in "AB"]
            mass = float(last.softmax(dim=0)[[ord("A"),ord("B")]].sum())
        need(all(math.isfinite(x) for x in values+[mass]), "NONFINITE")
        return values, mass, len(ids)
    prior = {m: logits("Same run? "+m+"\nAnswer:")[0]
             for m in ("A=same,B=different","A=different,B=same")}
    def choose(values):
        return "A" if values[0] > values[1] else "B" if values[1] > values[0] else None
    out = []
    for row in data["rows"]:
        p = row["prompt"]
        values, mass, n = logits(p)
        mapping = p.split("Same run? ",1)[1].split("\n",1)[0]
        adjusted = [a-b for a,b in zip(values,prior[mapping])]
        out.append(dict(id=row["id"], prompt_sha256=hashlib.sha256(p.encode()).hexdigest(),
                        tokens=n, logits=values, option_mass=mass, choice=choose(values),
                        prior_corrected_choice=choose(adjusted)))
    need(preflight(PROMOTED, expected_sha256=CHECKPOINT) == CHECKPOINT, "CHECKPOINT_DRIFT")
    save("predictions.json", dict(schema="janus.simulacra.r2.predictions", **ctx,
                                 checkpoint=CHECKPOINT, input_sha256=data["sha256"],
                                 source_sha256=data["source_sha256"], rows=out, prior_logits=prior,
                                 gradient_updates=0, training_authorized=False, promotion_allowed=False))
    print("PREDICTIONS_SEALED", len(out), read("predictions.json")["sha256"], flush=True)


def grade():
    ctx = runtime()
    source, data, pred = (read(n) for n in ("source.json","inputs.json","predictions.json"))
    for obj in (source,data,pred):
        need(all(obj[k] == v for k,v in ctx.items()) and obj["checkpoint"] == CHECKPOINT, "RUN_BINDING")
    need(source["sha256"] == data["source_sha256"] == pred["source_sha256"]
         and data["sha256"] == pred["input_sha256"], "CHAIN_BINDING")
    used, used_jobs = set(), set()
    blocks = source["blocks"]
    need(MIN_BLOCKS <= len(blocks) <= LIMIT, "SUPPORT")
    for block in blocks:
        records = block["records"]
        need(len(records)==2 and records[0]["run"]["workflow_id"] == records[1]["run"]["workflow_id"], "PAIR")
        for item in records:
            r,j = item["run"], item["job"]
            need(eligible(r) and valid_job(j,r) and r["id"] not in used and j["id"] not in used_jobs, "ORIGIN_REUSE")
            # Independent re-fetch of the selected GitHub records. No model in grader.
            need(subset(api("runs/%s"%r["id"]), RUN_FIELDS)==r, "RUN_DRIFT")
            need(subset(api("jobs/%s"%j["id"]), JOB_FIELDS)==j, "JOB_DRIFT")
            used.add(r["id"]); used_jobs.add(j["id"])
        need(block["block_id"]==digest([x["run"]["id"] for x in records]), "BLOCK_ID")
    rows, labels, meta = cases(blocks)
    need(rows == data["rows"] and digest(rows)==source["prompts_sha256"] and
         digest(labels)==source["label_commitment"], "FROZEN_LABELS")
    got = pred["rows"]
    need([r["id"] for r in got] == [r["id"] for r in rows], "ROW_BINDING")
    def pick(v):
        return "A" if v[0]>v[1] else "B" if v[1]>v[0] else None
    for p,r in zip(rows,got):
        mapping = p["prompt"].split("Same run? ",1)[1].split("\n",1)[0]
        v = r["logits"]; prior = pred["prior_logits"][mapping]
        need(len(v)==len(prior)==2 and all(math.isfinite(x) for x in v+prior), "LOGITS")
        need(r["prompt_sha256"]==hashlib.sha256(p["prompt"].encode()).hexdigest()
             and r["tokens"]==len(p["prompt"].encode())+1 and 0 <= r["option_mass"] <= 1.000001
             and r["choice"]==pick(v)
             and r["prior_corrected_choice"]==pick([a-b for a,b in zip(v,prior)]), "OUTPUT_BINDING")
    def metrics(key):
        per = defaultdict(list)
        same, different, direct, reversed_, by_pair = [], [], [], [], defaultdict(list)
        for r in got:
            ident = r["id"]; m = meta[ident]
            good = int(r[key]==labels[ident])
            per[m["block"]].append(good)
            (same if m["root_same"] else different).append(good)
            (reversed_ if m["reverse"] else direct).append(good)
            val = r[key]
            by_pair[m["pair"]].append(None if val is None else (val=="A") != m["reverse"])
        rate = lambda x: sum(x)/len(x)
        return dict(correct=sum(map(sum,per.values())), n=len(got),
                    accuracy=sum(map(sum,per.values()))/len(got),
                    same_accuracy=rate(same), different_accuracy=rate(different),
                    direct_accuracy=rate(direct), reverse_accuracy=rate(reversed_),
                    all_correct_blocks=sum(all(v) for v in per.values()), blocks=len(per),
                    mapping_consistency=rate([len(v)==2 and None not in v and v[0]==v[1] for v in by_pair.values()]))
    raw, adjusted = metrics("choice"),metrics("prior_corrected_choice")
    # Frozen conservative diagnostic: never train or promote even if this passes.
    passed = (min(raw["same_accuracy"],raw["different_accuracy"],raw["direct_accuracy"],
                  raw["reverse_accuracy"]) >= .85 and raw["mapping_consistency"] >= .90
              and raw["all_correct_blocks"]/raw["blocks"] >= .75)
    save("report.json", dict(schema="janus.simulacra.r2.exam", **ctx, checkpoint=CHECKPOINT,
                            source_sha256=source["sha256"], inputs_sha256=data["sha256"],
                            predictions_sha256=pred["sha256"], labels_sha256=digest(labels),
                            labels=labels, real_runs=len(used), real_jobs=len(used_jobs),
                            raw=raw, prior_corrected=adjusted, constant_accuracy=.5,
                            deterministic_root_equality_accuracy=1.0,
                            status="NARROW_PROVENANCE_DIAGNOSTIC_PASS" if passed else "HOLD_NO_DEMONSTRATED_ROOT_DISCRIMINATION",
                            scope="same vs distinct GitHub execution IDs; distinct executions are not independent scientific evidence",
                            source_refetch="PASS", independent_grader=True, gradient_updates=0,
                            training_authorized=False, promotion_allowed=False, ocean="HOLD"))
    print("EXAM", json.dumps(read("report.json"), sort_keys=True), flush=True)


def contract():
    # Software contract only, based on known real GitHub run IDs. No empirical inference.
    for reverse in (False,True):
        for pair in ((52922431208,52922431208),(52922119112,52922119153)):
            p = prompt(*pair,reverse)
            need(len(p.encode())+2<=128 and str(pair[0]) in p and str(pair[1]) in p,"PROMPT")
    try:
        prompt(10**150,52922431208,False)
    except ValueError as e:
        need(str(e)=="CONTEXT_OVERFLOW","WRONG_REJECTION")
    else:
        raise ValueError("OVERFLOW_ACCEPTED")
    s=seal({"run_id":52922431208})
    need(verified(s) and not verified({**s,"run_id":52922119112}),"SEAL_REJECT")
    print("SIMULACRA_R2_CONTRACT_PASS")


if __name__=="__main__":
    {"contract":contract,"prepare":prepare,"predict":predict,"grade":grade}[sys.argv[1]]()
