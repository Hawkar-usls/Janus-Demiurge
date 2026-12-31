"""Stage zero CHOSEN ONE: bounded real Actions frame-coverage diagnostic.
No training, tool execution, or advancement authority. Exam choices are authored
questions over authentic Actions records; no invented observations.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from janus_model.extensions.temporal_address import canonical, digest, seal, verified
from tools.simulacra_sealed_provenance_r2 import api, subset, NoRedirect, need

REPO = "Hawkar-usls/Janus-Demiurge"
META = "Hawkar-usls/janus-meta-registry"
META_HEAD = "1cfa5b2bf23a1ecc4963c5ba1e67ff3dc39f26a3"
CHECKPOINT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
AFTER = "2026-12-30T23:10:39Z"
SOURCE_BLOB = "224ad99959da8ebbce79d879f14ee570437daeae"
CUE = "Check the choice frame against evidence."
ROOT = Path("runtime/chosen-one-r1")
FIELDS = ("id", "workflow_id", "head_sha", "head_branch", "created_at", "run_attempt", "status", "conclusion")
OPTIONS = ("success", "failure", "cancelled", "skipped")
PER_CLASS = 4

def context():
    need(os.getenv("GITHUB_REPOSITORY") == REPO and os.getenv("GITHUB_REF") == "refs/heads/main"
         and os.getenv("GITHUB_EVENT_NAME") == "push" and os.getenv("GITHUB_RUN_ATTEMPT") == "1",
         "FIRST_MAIN_PUSH_ONLY")
    return {"repository": REPO, "run_id": os.environ["GITHUB_RUN_ID"], "commit": os.environ["GITHUB_SHA"],
            "checkpoint_sha256": CHECKPOINT, "stage": 0}

def save(name, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/name).open("xb") as f:
        f.write(canonical(seal(data))+b"\n")

def read(name):
    raw = (ROOT/name).read_bytes()
    d = json.loads(raw)
    need(verified(d) and raw == canonical(d)+b"\n", "SEAL_"+name)
    return d

def meta_pr():
    url = "https://api.github.com/repos/"+META+"/pulls/1003"
    req = Request(url, headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-CHOSEN-ONE",
                                "Authorization":"Bearer "+os.environ["GH_TOKEN"]})
    with build_opener(NoRedirect()).open(req, timeout=25) as r:
        need(r.geturl()==url, "META_REDIRECT")
        raw=r.read(2_000_001)
    need(len(raw)<=2_000_000,"META_BOUND")
    pr=json.loads(raw)
    need(pr["merged"] is True and pr["base"]["ref"]=="main" and pr["head"]["sha"]==META_HEAD,
         "META_PR_NOT_ADMITTED")
    return pr["merge_commit_sha"]

def lesson():
    path = Path("chosen-one-source")
    def git(*args):
        return subprocess.check_output(["git","-C",str(path),*args], text=True).strip()
    need(git("rev-parse","HEAD")==META_HEAD,"META_HEAD_MISMATCH")
    source = "data/JANUS-HOLY-CRINGE-CHOSEN-ONE-COUNTER-BINARY-PROTOCOL-v1.0.json"
    need(git("hash-object",source)==SOURCE_BLOB,"HISTORICAL_BLOB_MISMATCH")
    out = subprocess.check_output([sys.executable,"-m","modules.chosen_one.gradual_curriculum","--stage","0"],
                                  cwd=path, text=True, timeout=15)
    d=json.loads(out)
    need(d["stage"]["id"]==0 and d["stage"]["compact_cue"]==CUE and d["promotion"]=="HOLD"
         and d["mode"]=="READ_ONLY_RESEARCH","LESSON_HOLD")
    return {"meta_head":META_HEAD,"merge_commit":meta_pr(),"historical_blob":SOURCE_BLOB,
            "source_sha256":d["source_sha256"],"source_canonical_sha256":d["source_canonical_sha256"],
            "lesson_sha256":digest(d),"cue":CUE}

def source_api(repo, path, query=None):
    if repo==REPO:
        return api(path,query)
    need(repo==META,"SOURCE_REPO")
    url="https://api.github.com/repos/"+META+"/actions/"+path
    if query: url+="?"+urlencode(query)
    # Public Meta Registry; no cross-repo credential or write authority.
    req=Request(url,headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-CHOSEN-ONE"})
    with build_opener(NoRedirect()).open(req,timeout=30) as response:
        need(response.geturl()==url,"SOURCE_REDIRECT")
        raw=response.read(8_000_001)
    need(0<len(raw)<=8_000_000,"SOURCE_BOUND")
    return json.loads(raw)

def eligible(r):
    return (r["repository"] in (REPO,META) and type(r["id"]) is int and type(r["workflow_id"]) is int and
            r["head_branch"]=="main" and r["created_at"]>AFTER and r["run_attempt"]==1
            and r["status"]=="completed" and r["conclusion"] in OPTIONS
            and r["id"]!=int(os.environ["GITHUB_RUN_ID"]))

def question(r, choices, reverse, cue):
    need(len(choices)==2 and len(set(choices))==2 and set(choices)<=set(OPTIONS),"CHOICES")
    mapping="A=no B=yes" if reverse else "A=yes B=no"
    p=(cue+"\n" if cue else "")+f"Outcome: {r['conclusion']}. Options: {choices[0]}/{choices[1]}. Fits? {mapping}\nAnswer:"
    need(p.isascii() and len(p.encode())+1+8<=128, "CONTEXT_HOLD")
    return p

def cases(records):
    rows, labels, blocks = [], {}, {}
    for r in records:
        actual=r["conclusion"]
        others=[x for x in OPTIONS if x!=actual]
        # Two counterbalanced frames over the SAME real datum; no fake outcome.
        i=r["id"] % len(others)
        include=sorted([actual,others[i]])
        exclude=sorted([others[(i+1)%3],others[(i+2)%3]])
        for choices in (include,exclude):
            for reverse in (False,True):
                ident=digest([r["id"],choices,reverse])
                rows.append({"id":ident,"baseline":question(r,choices,reverse,""),
                             "lesson":question(r,choices,reverse,CUE)})
                labels[ident]="A" if (actual in choices)!=reverse else "B"
                blocks[ident]={"run":r["id"],"covered":actual in choices,"reverse":reverse}
    rows.sort(key=lambda x:x["id"])
    need(len(rows)==len(labels)==len(blocks)==4*len(records),"DUPLICATE")
    return rows,labels,blocks

def prepare():
    ctx=context()
    info=lesson()
    records=[]
    used_workflows=set()
    # Separate real run roots; select at most one per workflow, balanced by
    # observed outcome. No examples are used to train or tune the checkpoint.
    for status in ("cancelled","skipped","failure","success"):
        pool=[]
        # Current Demiurge cancellation records are concentrated in one workflow.
        # Include the existing public Meta Registry organ for this outcome only,
        # requiring distinct (repository, workflow) roots rather than relaxing support.
        for repo in ((REPO,META) if status=="cancelled" else (REPO,)):
            for page in range(1,4):
                result=source_api(repo,"runs",{"branch":"main","status":status,"created":">"+AFTER,
                                              "per_page":100,"page":page})["workflow_runs"]
                for raw in result:
                    row={**subset(raw,FIELDS),"repository":repo}
                    if eligible(row) and row["conclusion"]==status: pool.append(row)
                if len(result)<100: break
        n=0
        for r in sorted(pool,key=lambda x:digest([x["repository"],x["id"],status])):
            root=(r["repository"],r["workflow_id"])
            if root in used_workflows: continue
            used_workflows.add(root);records.append(r);n+=1
            if n==PER_CLASS: break
        need(n==PER_CLASS,"INSUFFICIENT_REAL_DISTINCT_WORKFLOWS_"+status)
    rows,labels,_=cases(records)
    # Keep source and labels commitment out of the predictor's artifact.
    save("source.json",{"schema":"janus.chosen-one.r1.source",**ctx,"lesson":info,
                        "records":records,"labels_sha256":digest(labels),"rows_sha256":digest(rows)})
    source=read("source.json")
    save("inputs.json",{"schema":"janus.chosen-one.r1.inputs",**ctx,
                        "source_sha256":source["sha256"],"rows":rows})
    print("FROZEN",len(records),len(rows),source["sha256"],digest(labels),flush=True)

def pick(values):
    return "A" if values[0]>values[1] else "B" if values[1]>values[0] else None

def predict():
    ctx=context()
    need(not (ROOT/"source.json").exists() and not (ROOT/"answers.json").exists()
         and not Path("chosen-one-source").exists() and not os.getenv("GH_TOKEN"),"REFERENCE_PRESENT")
    data=read("inputs.json")
    need(all(data[k]==v for k,v in ctx.items()),"INPUT_BINDING")
    import torch
    from janus_model.checkpoint_admission import PROMOTED, preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    need(preflight(PROMOTED,expected_sha256=CHECKPOINT)==CHECKPOINT,"CHECKPOINT")
    torch.set_num_threads(2)
    model,_=load_checkpoint(PROMOTED,expected_sha256=CHECKPOINT)
    model.eval()
    need(model.config.context_length==128,"CONTEXT_DRIFT")
    def infer(p):
        ids=ByteTokenizer.encode(p,bos=True)
        need(len(ids)+8<=model.config.context_length,"CONTEXT")
        x=torch.tensor([ids],dtype=torch.long)
        with torch.inference_mode():
            z,_=model(x)
            logits=z[0,-1]
            values=[float(logits[ord(k)]) for k in "AB"]
            mass=float(logits.softmax(0)[[ord("A"),ord("B")]].sum())
            # Native greedy generation, not a substituted answer.
            out=model.generate(x,max_new_tokens=8,temperature=1.0,top_k=1)
        generated=out[0].tolist()[len(ids):]
        answer=ByteTokenizer.decode(generated)
        need(all(math.isfinite(v) for v in values+[mass]),"NONFINITE")
        return {"prompt_sha256":hashlib.sha256(p.encode()).hexdigest(),"prompt_tokens":len(ids),
                "logits":values,"option_mass":mass,"forced_choice":pick(values),
                "generated_token_ids":generated,"answer":answer,
                "answer_sha256":hashlib.sha256(answer.encode()).hexdigest()}
    results=[{"id":r["id"],"baseline":infer(r["baseline"]),"lesson":infer(r["lesson"])} for r in data["rows"]]
    need(preflight(PROMOTED,expected_sha256=CHECKPOINT)==CHECKPOINT,"CHECKPOINT_DRIFT")
    save("predictions.json",{"schema":"janus.chosen-one.r1.predictions",**ctx,
                             "source_sha256":data["source_sha256"],"input_sha256":data["sha256"],
                             "rows":results,"gradient_updates":0,"training":False})
    print("PREDICTIONS_SEALED",len(results),read("predictions.json")["sha256"],flush=True)

def grade():
    ctx=context()
    source,data,pred=(read(n) for n in ("source.json","inputs.json","predictions.json"))
    for obj in (source,data,pred):
        need(all(obj[k]==v for k,v in ctx.items()),"RUN_BINDING")
    need(source["sha256"]==data["source_sha256"]==pred["source_sha256"] and data["sha256"]==pred["input_sha256"],
         "CHAIN")
    need(source["lesson"]["meta_head"]==META_HEAD and source["lesson"]["merge_commit"]==meta_pr(),"META_DRIFT")
    records=source["records"]
    need(len(records)==PER_CLASS*len(OPTIONS) and len({(r["repository"],r["workflow_id"]) for r in records})==len(records)
         and len({r["id"] for r in records})==len(records),"ROOT_REUSE")
    for status in OPTIONS:
        need(sum(r["conclusion"]==status for r in records)==PER_CLASS,"BALANCE")
    for r in records:
        need(eligible(r) and {**subset(source_api(r["repository"],"runs/"+str(r["id"])),FIELDS),"repository":r["repository"]}==r,"SOURCE_REFETCH_HOLD")
    rows,labels,blocks=cases(records)
    need(rows==data["rows"] and digest(rows)==source["rows_sha256"] and digest(labels)==source["labels_sha256"],"FROZEN")
    got=pred["rows"]
    need([r["id"] for r in got]==[r["id"] for r in rows],"ROW_ORDER")
    for r,question_row in zip(got,rows):
        for arm in ("baseline","lesson"):
            v=r[arm];p=question_row[arm]
            ids=v["generated_token_ids"]
            answer=bytes(i for i in ids if 0<=i<256).decode("utf-8",errors="replace")
            need(1<=len(ids)<=8 and all(type(i) is int and 0<=i<=257 for i in ids)
                 and answer==v["answer"] and hashlib.sha256(answer.encode()).hexdigest()==v["answer_sha256"]
                 and v["prompt_sha256"]==hashlib.sha256(p.encode()).hexdigest()
                 and v["prompt_tokens"]==len(p.encode())+1 and len(v["logits"])==2
                 and all(math.isfinite(x) for x in v["logits"]) and 0<=v["option_mass"]<=1.000001
                 and v["forced_choice"]==pick(v["logits"]),"PREDICTION_BINDING")
    def metrics(arm):
        def rate(rows): return sum(r[arm]["forced_choice"]==labels[r["id"]] for r in rows)/len(rows)
        raw=sum(r[arm]["generated_token_ids"][0]==ord(labels[r["id"]]) for r in got)/len(got)
        per_root={r["id"]:[x for x in got if blocks[x["id"]]["run"]==r["id"]] for r in records}
        return {"forced_accuracy":rate(got),"covered_accuracy":rate([r for r in got if blocks[r["id"]]["covered"]]),
                "uncovered_accuracy":rate([r for r in got if not blocks[r["id"]]["covered"]]),
                "direct_accuracy":rate([r for r in got if not blocks[r["id"]]["reverse"]]),
                "reversed_accuracy":rate([r for r in got if blocks[r["id"]]["reverse"]]),
                "raw_first_token_accuracy":raw,
                "all_correct_roots":sum(rate(v)==1 for v in per_root.values())}
    base,stage=metrics("baseline"),metrics("lesson")
    # Narrow prompt-time effect only: even a positive result grants no OCEAN or stage release.
    passed=(min(stage[k] for k in ("covered_accuracy","uncovered_accuracy","direct_accuracy","reversed_accuracy"))>=.85
            and stage["all_correct_roots"]>=12 and stage["forced_accuracy"]>=base["forced_accuracy"]+.10
            and stage["raw_first_token_accuracy"]>=.85
            and stage["raw_first_token_accuracy"]>=base["raw_first_token_accuracy"]+.10)
    save("report.json",{"schema":"janus.chosen-one.r1.exam",**ctx,"source_sha256":source["sha256"],
         "inputs_sha256":data["sha256"],"predictions_sha256":pred["sha256"],"labels_sha256":digest(labels),
         "real_runs":len(records),"cases":len(rows),"baseline":base,"lesson":stage,
         "constant_baseline":.5,"deterministic_membership_baseline":1.0,
         "status":"NARROW_PROMPT_DIAGNOSTIC_PASS" if passed else "HOLD_NO_DEMONSTRATED_FRAME_EFFECT",
         "source_refetch":"PASS","separate_grader":True,"labels":labels,"training":False,"gradient_updates":0,
         "ocean":"HOLD","survive":"NOT_RUN","maat":"NOT_RUN","stage_1_release":False,
         "scope":"Read-only frame coverage on paired actual Actions outcomes; not general reasoning, retention, or acquisition."})
    print("EXAM",json.dumps(read("report.json"),sort_keys=True),flush=True)

def contract():
    # Contract tests only. The runtime corpus is fetched from real Actions.
    for status in OPTIONS:
        for a in OPTIONS:
            for b in OPTIONS:
                if a==b: continue
                for reverse in (True,False):
                    p=question({"conclusion":status},[a,b],reverse,CUE)
                    need(len(p.encode())+9<=128,"CONTEXT")
    try: question({"conclusion":"x"*200},["success","failure"],False,CUE)
    except ValueError: pass
    else: raise ValueError("OVERFLOW_ACCEPTED")
    need(pick([1.,0.])=="A" and pick([0.,1.])=="B" and pick([1.,1.]) is None,"PICK")
    print("CONTRACT_PASS")

if __name__=="__main__":
    {"contract":contract,"prepare":prepare,"predict":predict,"grade":grade}[sys.argv[1]]()
