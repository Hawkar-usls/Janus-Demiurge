"""Native source-bound knowledge assimilation; shadow candidate only.
Uses original JANUS checkpoint, model, tokenizer and frozen-anchor evaluator.
All facts are values read from immutable public registry documents.
"""
import argparse, hashlib, json, os, random, re, subprocess, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model.model import ByteTokenizer as T
from janus_model.train_registry import load_checkpoint,save_checkpoint,eval_loss,tokens
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE
from janus_model.corpus import load_eye_exclusions,scrub
from tools.beacon_external_receiver import seal,check
PIN="1800e8c9d35b13a6cf5be18156ddc0cd58e46ec8"
PROJ="6c9259c43d89569b11351bf8579a3775025fa2f0"
HRAIN="e4ae91372babf8206b2dfed07ff8f1d85d2626d4"
PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
STEPS=120
OUT=Path("assimilation")
# Training questions are representations of real fields, not generated facts.
# Target and matched control use disjoint source fields.
SPECS=[
 ("pipeline","ROWAN PIPELINE 42969641041","data/rowan/health/receipts/ROWAN-PIPELINE-42969641041-3fa4fad5124cd4ee.json",
 [("p1","ROWAN pipeline completed mutants?",["completed_mutants"]),("p2","ROWAN pipeline pilot status?",["pilot_status"]),("p3","ROWAN pipeline coordination status?",["coordination_status"]),("p4","ROWAN latest completed source run?",["latest_completed_source_run"])],
 [("b1","ROWAN pipeline severity?",["severity"]),("b2","ROWAN pipeline archive status?",["archive_status"]),("b3","ROWAN pipeline workflow failure status?",["workflow_failure_status"]),("b4","ROWAN pipeline wetlab independent validation?",["science_gates","wetlab_independent_validation"])]),
 ("provider","ROWAN S2 42969641041","data/rowan/receipts/ROWAN-S2-42969641041-1790c5f868ccadf1.json",
 [(f"r{i+1}",f"ROWAN BBC1 quantile {q} mutation?",["cases",i,"mutation"]) for i,q in enumerate((5,15,30,45))],
 [(f"b{i+5}",f"ROWAN BBC1 quantile {q} mutation?",["cases",i+4,"mutation"]) for i,q in enumerate((60,75,90,98))]),
 ("ocean","COUSTEAU SOUTHERN ARGO 90 TWO STAGE","data/JANUS-COUSTEAU-SOUTHERN-ARGO-90-TWO-STAGE-YEAR-SELECTOR-2026-11-09-v1.0.json",
 [(f"o{i+1}",f"COUSTEAU ARGO cohort size {y}?",["result","cohorts",str(y)]) for i,y in enumerate((2022,2023,2024))]+[("o4","COUSTEAU ARGO salinity selected model?",["result","variables","psal_psu","selected_without_using_2024"])],
 [("b9","COUSTEAU ARGO artifact status?",["status"]),("b10","COUSTEAU ARGO result schema?",["result","schema"]),("b11","COUSTEAU ARGO salinity calibration levels?",["result","variables","psal_psu","n_calibration_pressure_levels"]),("b12","COUSTEAU ARGO salinity holdout levels?",["result","variables","psal_psu","n_holdout_pressure_levels"])])]
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,x):p.write_bytes(canon(x)+b"\n")
def head(p):return subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],text=True).strip()
def prompt(q):return "Q:"+q+"\nJANUS:"
def scalar(v):
    if type(v) not in (str,int):raise ValueError("SCALAR")
    s=str(v)
    if not s or len(s.encode())>85 or scrub(s)!=s or "\n" in s:raise ValueError("BOUNDED_SCALAR")
    return s
def pointer(obj,keys):
    for k in keys:obj=obj[k]
    return scalar(obj)
def acquire(registry,projection,hrain):
    assert head(registry)==PIN and head(projection)==PROJ and head(hrain)==HRAIN
    sys.path.insert(0,str((hrain/"tools").resolve()))
    import hrain_conversation_context as h
    assert Path(h.__file__).resolve()==(hrain/"tools/hrain_conversation_context.py").resolve()
    p=json.loads((projection/"assets/hrain-registry-index.json").read_bytes());h.validate_projection(p)
    assert p["sourceCommit"]==PIN
    prefix,exact=load_eye_exclusions(registry)
    target=[];control=[];sources=[];excluded=[]
    for family,q,path,ts,cs in SPECS:
        hits=h.select_nodes(p,q,limit=3);match=next((r for r in hits if r["path"]==path),None)
        if match is None:excluded.append({"family":family,"reason":"RETRIEVAL_MISS"});continue
        file=registry/path
        assert file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(registry.resolve()) and file.stat().st_size<=8192
        raw=file.read_bytes();digest=sha(raw)
        assert digest==match["source_sha256"]
        if path in exact or any(path.startswith(x) for x in prefix) or int(digest[:8],16)%10==0:
            excluded.append({"family":family,"reason":"ORIGINAL_EYE_OR_HASH_HOLDOUT"});continue
        d=json.loads(raw)
        for specs,rows in ((ts,target),(cs,control)):
            for ident,question,ptr in specs:rows.append((ident,prompt(question),pointer(d,ptr)))
        sources.append({"family":family,"path":path,"sha256":digest,"rank":match["attention_rank"],"target_ids":[x[0] for x in ts]})
    assert len(target)==len(control)>=4 and len({x[0] for x in target+control})==2*len(target)
    return target,control,sources,excluded
def init():
    torch.set_num_threads(1);torch.manual_seed(3614)
    torch.use_deterministic_algorithms(True)
    m,_=load_checkpoint(PROMOTED,PARENT)
    return m
def tensorhash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def batch(rows,idx,ctx):
    xs=[];ys=[]
    for i in idx:
        _,q,a=rows[i];p=T.encode(q,bos=True);ans=T.encode(a,eos=True);seq=p+ans
        assert len(seq)<=ctx+1
        xs.append(seq[:-1]);ys.append([-100]*(len(p)-1)+ans)
    n=max(map(len,xs))
    return torch.tensor([x+[T.EOS]*(n-len(x)) for x in xs]),torch.tensor([y+[-100]*(n-len(y)) for y in ys])
def train(registry,projection,hrain):
    OUT.mkdir(exist_ok=False)
    target,control,sources,excluded=acquire(registry,projection,hrain)
    parent=init();parent_tensor=tensorhash(parent)
    plan=seal({"schema":"janus.native.semantic_assimilation.plan.v1","run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"parent":PARENT,"parent_tensor":parent_tensor,"sources":sources,"excluded":excluded,"target_count":len(target),"control_count":len(control),"steps_per_arm":STEPS,"seed":3614,"source_representations_sha256":sha(canon(target)),"control_representations_sha256":sha(canon(control)),"anchor_sha256":sha256_file(DEFAULT_ANCHOR),"source_truth_authority":False})
    write(OUT/"plan.json",plan)
    arms={}
    for name,rows in (("B",control),("C",target)):
        model=init();assert tensorhash(model)==parent_tensor
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False,fused=False)
        rng=random.Random(3614);losses=[];model.train()
        for step in range(STEPS):
            x,y=batch(rows,[rng.randrange(len(rows)) for _ in range(4)],model.config.context_length)
            opt.zero_grad(set_to_none=True);z,_=model(x)
            loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.reshape(-1),ignore_index=-100)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            losses.append(float(loss))
        digest=tensorhash(model);assert digest!=parent_tensor
        p=OUT/f"{name}.pt";save_checkpoint(p,model,{"kind":"SOURCE_ASSIMILATION_SHADOW","parent":PARENT,"plan":plan["sha256"],"arm":name})
        arms[name]={"file_sha256":sha256_file(p),"tensor_sha256":digest,"updates":STEPS,"first_loss":losses[0],"last_loss":losses[-1]}
    assert sha256_file(PROMOTED)==PARENT
    report=seal({"schema":"janus.native.semantic_assimilation.train.v1","plan_sha256":plan["sha256"],"arms":arms,"production_authority":False,"external_model_calls":0})
    write(OUT/"train.json",report);print(json.dumps(report,sort_keys=True))
@torch.no_grad()
def assess(model,cases):
    model.eval();rows=[]
    for row in cases:
        q=prompt(row["query"]);ans=row["answer"]
        p=T.encode(q,bos=True);a=T.encode(ans,eos=True);assert len(p+a)<=model.config.context_length+1
        z,_=model(torch.tensor([p+a[:-1]]));nll=float(F.cross_entropy(z[0,len(p)-1:],torch.tensor(a)))
        generated=[]
        for _ in range(min(86,model.config.context_length-len(p))):
            z,_=model(torch.tensor([p+generated]));v=int(z[0,-1].argmax())
            if v==T.EOS:break
            generated.append(v)
        rows.append({"id":row["id"],"kind":row["kind"],"correct":T.decode(generated).strip()==ans,"nll":nll,"generated_sha256":sha(T.decode(generated).encode())})
    return rows
def exam(fixture):
    # Fresh job: only model, receipts, questions and reference labels, no dump.
    assert not any(Path(p).exists() for p in ("source","projection","hrain","runtime/meta-registry"))
    def block(event,args):
        if event.startswith("socket."):raise RuntimeError("NETWORK_DISABLED_FOR_EXAM")
    sys.addaudithook(block)
    plan0=json.loads((OUT/"plan.json").read_bytes());p=check(plan0);t=check(json.loads((OUT/"train.json").read_bytes()))
    assert t["plan_sha256"]==plan0["sha256"] and p["run"]==os.environ["GITHUB_RUN_ID"] and p["commit"]==os.environ["GITHUB_SHA"] and p["parent"]==PARENT
    assert p["anchor_sha256"]==sha256_file(DEFAULT_ANCHOR)
    families={s["family"] for s in p["sources"]}
    cases=[x for x in json.loads(fixture.read_bytes()) if x["family"] in families]
    assert len(cases)==p["target_count"]*2 and len({x["id"] for x in cases})==len(cases)
    scores={};anchor={}
    for name in ("A","B","C"):
        if name=="A":m=init();assert tensorhash(m)==p["parent_tensor"]
        else:
            f=OUT/f"{name}.pt";m,_=load_checkpoint(f,t["arms"][name]["file_sha256"])
            assert tensorhash(m)==t["arms"][name]["tensor_sha256"]
        scores[name]=assess(m,cases)
        anchor[name]=eval_loss(m,tokens(DEFAULT_ANCHOR),EVAL_BATCHES,EVAL_BATCH_SIZE,1366)
    assert sha256_file(PROMOTED)==PARENT
    counts={k:{kind:sum(r["correct"] for r in v if r["kind"]==kind) for kind in ("replay","paraphrase")} for k,v in scores.items()}
    retention=anchor["C"]<=anchor["A"]*1.0005
    gain=counts["C"]["paraphrase"]-max(counts["A"]["paraphrase"],counts["B"]["paraphrase"])
    report=seal({"schema":"janus.native.semantic_assimilation.exam.v1","plan_sha256":plan0["sha256"],"counts":counts,"n_per_kind":p["target_count"],"anchor_losses":anchor,"anchor_nonregression":retention,"incremental_paraphrase_correct":gain,"details":scores,"source_checkout_absent":True,"network_blocked_python":True,"authored_questions_real_facts":True,"independent_holdout":False,"full_native_promotion_gate_executed":False,"production_authority":False,"status":"CANDIDATE_HOLD_INDEPENDENT_EXAM" if gain>0 and retention else "REJECT_OR_HOLD","gs_delta":0,"external_model_calls":0})
    write(OUT/"exam.json",report);print(json.dumps(report,sort_keys=True))
def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["train","exam"]);ap.add_argument("--registry",type=Path,default=Path("source"));ap.add_argument("--projection",type=Path,default=Path("projection"));ap.add_argument("--hrain",type=Path,default=Path("hrain"));ap.add_argument("--fixture",type=Path,default=Path("tests/fixtures/semantic-assimilation-r36b14.json"));a=ap.parse_args(argv)
    if a.mode=="train":train(a.registry,a.projection,a.hrain)
    else:exam(a.fixture)
if __name__=="__main__":main()
