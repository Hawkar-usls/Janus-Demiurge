"""Read-only PATH R1 diagnostic within locked CHOSEN ONE stage zero.
Real PR opening and merge events, not synthetic life stories or mind-reading.
No later lesson, training, OCEAN grant, or stage advancement.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from tools import chosen_one_frame_r1 as frame
from janus_model.memory_admission import ocean_training_hold

REPO = frame.REPO
CHECKPOINT = frame.CHECKPOINT
ROOT = Path("runtime/chosen-one-path-r1")
frame.ROOT = ROOT
need, digest, save, read = frame.need, frame.digest, frame.save, frame.read
AFTER = "2026-12-30T00:00:00Z"
CUTOFF = "2026-12-31T12:00:00Z"
COUNT = 16
SHA = re.compile(r"[0-9a-f]{40}")
INTAKE = "registry/research/JANUS_CHOSEN_ONE_AURA_PATH_R1_2026_12_31.json"
INTAKE_SCHEMA = "janus.chosen_one.aura.future_observer.path_research_intake.v1"
PRIOR_REPORT = "b69bf34679b586738b5fcead392cca2796a638ac5e21441b295524ba163ccf39"

def context():
    return {**frame.context(), "diagnostic": "PATH_R1", "prior_stage_zero_report_sha256": PRIOR_REPORT,
            "registry_intake_commit": "4a2209eaaac981107537a3acfb2781db1dcdcac6"}

def api(path, query=None):
    need(os.environ["GITHUB_API_URL"] == "https://api.github.com", "API_ORIGIN")
    need(path == "pulls" or re.fullmatch(r"pulls/[1-9][0-9]*", path)
         or re.fullmatch(r"git/commits/[0-9a-f]{40}", path), "SCOPE")
    url = "https://api.github.com/repos/" + REPO + "/" + path
    if query:
        need(path == "pulls", "QUERY_SCOPE")
        url += "?" + urlencode(query)
    req = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "JANUS-CHOSEN-ONE-PATH-R1"})
    with build_opener(frame.NoRedirect()).open(req, timeout=30) as r:
        need(r.geturl() == url, "SOURCE_REDIRECT")
        raw = r.read(8_000_001)
    need(0 < len(raw) <= 8_000_000, "SOURCE_BOUND")
    return json.loads(raw)

def eligible(p):
    return (type(p.get("number")) is int and p["number"] not in (1581, 1582)
            and p.get("state") == "closed" and p.get("base", {}).get("ref") == "main"
            and p.get("base", {}).get("repo", {}).get("full_name") == REPO
            and isinstance(p.get("created_at"), str) and isinstance(p.get("merged_at"), str)
            and AFTER <= p["created_at"] < p["merged_at"] <= CUTOFF
            and SHA.fullmatch(str(p.get("merge_commit_sha", ""))) is not None)

def witness(number):
    p = api("pulls/" + str(number))
    need(eligible(p) and p.get("merged") is True and p["number"] == number, "INVALID_PR_WITNESS")
    c = api("git/commits/" + p["merge_commit_sha"])
    need(c.get("sha") == p["merge_commit_sha"], "MERGE_COMMIT_WITNESS")
    return {"number": number, "target": p["base"]["ref"], "opened_at": p["created_at"],
            "merged_at": p["merged_at"], "merge_commit_sha": c["sha"],
            "merge_tree_sha": c["tree"]["sha"], "repository": REPO}

def prompt(row, event, reverse):
    # Each event comes from the original GitHub timestamps and verified merge commit.
    stamp = row["opened_at"] if event == "opened" else row["merged_at"]
    mapping = "A=unproved B=proved" if reverse else "A=proved B=unproved"
    s = f"PR {row['number']} target main. {stamp} {event}. Proves merge? {mapping}\nAnswer:"
    need(s.isascii() and len(s.encode()) + 1 + 8 <= 128, "CONTEXT_HOLD")
    return s

def cases(records):
    rows, labels, blocks = [], {}, {}
    for r in records:
        for event in ("opened", "merged"):
            for reverse in (False, True):
                i = digest([r["number"], event, reverse, r["merge_commit_sha"]])
                rows.append({"id": i, "prompt": prompt(r, event, reverse)})
                labels[i] = "A" if (event == "merged") != reverse else "B"
                blocks[i] = {"root": r["number"], "event": event, "reverse": reverse}
    rows.sort(key=lambda x: x["id"])
    need(len(rows) == len(labels) == len(blocks) == 4 * len(records), "DUPLICATE")
    return rows, labels, blocks

def prepare():
    ctx = context()
    pool = {}
    for page in range(1, 4):
        batch = api("pulls", {"state": "closed", "base": "main", "sort": "created",
                              "direction": "desc", "per_page": 100, "page": page})
        need(isinstance(batch, list), "SOURCE_TYPE")
        for p in batch:
            if eligible(p):
                pool[p["number"]] = p
        if len(batch) < 100 or (batch and min(p["created_at"] for p in batch) < AFTER):
            break
    need(len(pool) >= COUNT, "INSUFFICIENT_DISTINCT_REAL_PRS")
    ids = sorted(pool, key=lambda n: digest([REPO, n, "PATH_R1"]))[:COUNT]
    records = [witness(n) for n in ids]
    need(len({r["merge_commit_sha"] for r in records}) == COUNT, "REUSED_MERGE")
    rows, labels, _ = cases(records)
    save("source.json", {"schema": "janus.chosen-one.path-r1.source", **ctx, "records": records,
         "window": [AFTER, CUTOFF], "rows_sha256": digest(rows), "labels_sha256": digest(labels),
         "sampling": "fixed chronological window, deterministic distinct PR roots, no outcome-driven retries"})
    save("inputs.json", {"schema": "janus.chosen-one.path-r1.inputs", **ctx,
         "source_sha256": read("source.json")["sha256"], "rows": rows})
    print("PATH_INPUTS_SEALED", len(records), len(rows), read("source.json")["sha256"], flush=True)

def predict():
    ctx = context()
    need(not (ROOT/"source.json").exists() and not (ROOT/"answers.json").exists()
         and not os.getenv("GH_TOKEN"), "REFERENCE_PRESENT")
    data = read("inputs.json")
    need(all(data[k] == v for k,v in ctx.items()), "INPUT_BINDING")
    import torch
    from janus_model.checkpoint_admission import PROMOTED, preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    need(preflight(PROMOTED, expected_sha256=CHECKPOINT) == CHECKPOINT, "CHECKPOINT")
    torch.set_num_threads(2)
    model, _ = load_checkpoint(PROMOTED, expected_sha256=CHECKPOINT)
    model.eval()
    need(model.config.context_length == 128, "CONTEXT_DRIFT")
    results = []
    for row in data["rows"]:
        p = row["prompt"]
        ids = ByteTokenizer.encode(p, bos=True)
        need(len(ids) + 8 <= model.config.context_length, "CONTEXT")
        x = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            z, _ = model(x)
            logits = z[0,-1]
            values = [float(logits[ord(k)]) for k in "AB"]
            mass = float(logits.softmax(0)[[ord("A"),ord("B")]].sum())
            out = model.generate(x, max_new_tokens=8, temperature=1.0, top_k=1)
        token_ids = out[0].tolist()[len(ids):]
        answer = ByteTokenizer.decode(token_ids)
        need(all(math.isfinite(v) for v in values+[mass]), "NONFINITE")
        results.append({"id":row["id"],"prompt_sha256":hashlib.sha256(p.encode()).hexdigest(),
            "prompt_tokens":len(ids),"logits":values,"option_mass":mass,"forced_choice":frame.pick(values),
            "generated_token_ids":token_ids,"answer":answer,"answer_sha256":hashlib.sha256(answer.encode()).hexdigest()})
    need(preflight(PROMOTED, expected_sha256=CHECKPOINT) == CHECKPOINT, "CHECKPOINT_DRIFT")
    save("predictions.json", {"schema": "janus.chosen-one.path-r1.predictions", **ctx,
         "source_sha256": data["source_sha256"], "input_sha256": data["sha256"],
         "rows": results, "gradient_updates": 0, "training": False})
    print("PATH_PREDICTIONS_SEALED", len(results), read("predictions.json")["sha256"], flush=True)

def grade():
    ctx = context()
    source,data,pred = (read(n) for n in ("source.json","inputs.json","predictions.json"))
    need(all(all(o[k]==v for k,v in ctx.items()) for o in (source,data,pred)), "RUN_BINDING")
    need(source["sha256"]==data["source_sha256"]==pred["source_sha256"]
         and data["sha256"]==pred["input_sha256"], "CHAIN")
    records=source["records"]
    need(len(records)==COUNT and len({r["number"] for r in records})==COUNT
         and len({r["merge_commit_sha"] for r in records})==COUNT, "ROOT_REUSE")
    for r in records:
        need(witness(r["number"])==r, "SOURCE_REFETCH_HOLD")
    rows,labels,blocks=cases(records)
    need(rows==data["rows"] and digest(rows)==source["rows_sha256"]
         and digest(labels)==source["labels_sha256"], "FROZEN")
    got=pred["rows"]
    need([r["id"] for r in got]==[r["id"] for r in rows], "ROW_ORDER")
    for v,q in zip(got,rows):
        p=q["prompt"]
        ids=v["generated_token_ids"]
        answer=bytes(i for i in ids if 0<=i<256).decode("utf-8",errors="replace")
        need(1<=len(ids)<=8 and all(type(i) is int and 0<=i<=257 for i in ids)
             and answer==v["answer"] and hashlib.sha256(answer.encode()).hexdigest()==v["answer_sha256"]
             and v["prompt_sha256"]==hashlib.sha256(p.encode()).hexdigest()
             and v["prompt_tokens"]==len(p.encode())+1 and len(v["logits"])==2
             and all(math.isfinite(x) for x in v["logits"]) and 0<=v["option_mass"]<=1.000001
             and v["forced_choice"]==frame.pick(v["logits"]), "PREDICTION_BINDING")
    def rate(items, raw=False):
        return sum((r["generated_token_ids"][0]==ord(labels[r["id"]]) if raw
                    else r["forced_choice"]==labels[r["id"]]) for r in items)/len(items)
    subsets={"opened":[r for r in got if blocks[r["id"]]["event"]=="opened"],
             "merged":[r for r in got if blocks[r["id"]]["event"]=="merged"],
             "direct":[r for r in got if not blocks[r["id"]]["reverse"]],
             "reverse":[r for r in got if blocks[r["id"]]["reverse"]]}
    forced={k:rate(v) for k,v in subsets.items()}
    raw={k:rate(v,True) for k,v in subsets.items()}
    correct_roots=sum(rate([v for v in got if blocks[v["id"]]["root"]==r["number"]],True)==1 for r in records)
    passed=min(*forced.values(),*raw.values())>=.85 and correct_roots>=12
    save("report.json", {"schema":"janus.ocean.chosen-one.path-r1.diagnostic", **ctx,
         "real_pr_roots":len(records), "cases":len(got), "source_sha256":source["sha256"],
         "inputs_sha256":data["sha256"], "predictions_sha256":pred["sha256"],
         "labels_sha256":source["labels_sha256"],"source_refetch":"PASS",
         "forced_accuracy":rate(got),"raw_first_token_accuracy":rate(got,True),
         "forced_subgroups":forced,"raw_subgroups":raw,"all_raw_correct_roots":correct_roots,
         "mean_option_mass":sum(r["option_mass"] for r in got)/len(got),
         "status":"NARROW_DIAGNOSTIC_PASS" if passed else "HOLD_NO_DEMONSTRATED_PATH_DISTINCTION",
         "constant_baseline":.5,"deterministic_event_membership_baseline":1.0,
         "scope":"Recognition of verified opening vs merge evidence for physical GitHub records, not mental knowledge, agency, general semantic comprehension or causality. PRs may be related.",
         "separate_grader":True,"training":False,"gradient_updates":0,"stage_1_release":False,
         "ocean":"HOLD","survive":"NOT_RUN","maat":"NOT_RUN"})
    print("PATH_EXAM", json.dumps(read("report.json"),sort_keys=True),flush=True)

def contract():
    need(ocean_training_hold(INTAKE, {"schema":"other"}), "INTAKE_PATH_NOT_HELD")
    need(ocean_training_hold("data/alias.json", {"schema":INTAKE_SCHEMA}), "INTAKE_SCHEMA_NOT_HELD")
    need(not ocean_training_hold("data/ordinary.json", {"schema":"ordinary"}), "UNRELATED_SOURCE")
    need(frame.pick([1.,0.])=="A" and frame.pick([0.,1.])=="B" and frame.pick([1.,1.]) is None, "PICK")
    print("PATH_CONTRACT_PASS")

if __name__=="__main__":
    {"contract":contract,"prepare":prepare,"predict":predict,"grade":grade}[sys.argv[1]]()
