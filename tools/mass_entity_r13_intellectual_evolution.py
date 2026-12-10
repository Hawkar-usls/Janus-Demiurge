"""R1.3 matched native plasticity experiment, not a GS or functional skill exam.
Train and select on development data; separate runner opens final holdout.
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import parametrize
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.train_registry import load_checkpoint, save_checkpoint, batch_from, eval_loss, promotion_gate, sha256_file
from janus_model.model import ByteTokenizer
from janus_model.eval_contract import DEFAULT_ANCHOR
from janus_model.extensions.native_continuity import configure, atomic
from janus_model.corpus import scrub

IDS=("SCOUT_AURA_ORACLE_01","SCOUT_ECHO_PYRAMID_14","SCOUT_COSMOS_04","SCOUT_SCOBY_11")
ARMS=("norm","lora","full")
PACKS=("AURA_ORACLE","DEMI_HEAD","FAST_CAT_SHAITAN","TOPA")
STEPS=48
RANK=4
BATCH=4
LR=0.0001
ARCHIVE_SHA="1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054"
def req(x,m):
    if not x:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,x):atomic(p,canon(x)+b"\n")
def load(p):return json.loads(p.read_text())
def t(raw):return torch.tensor(list(raw),dtype=torch.long)
def tensorhash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b"\0")
        h.update(bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()
class LoRA(nn.Module):
    def __init__(self,w):
        super().__init__();self.a=nn.Parameter(torch.empty(RANK,w.shape[1]));self.b=nn.Parameter(torch.zeros(w.shape[0],RANK))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,w):return w+self.b@self.a
def attach(model,arm):
    for p in model.parameters():p.requires_grad_(arm=="full")
    attached=[]
    if arm=="norm":
        for p in model.norm.parameters():p.requires_grad_(True)
    if arm=="lora":
        for layer in model.blocks.layers:
            for linear in (layer.linear1,layer.linear2):
                parametrize.register_parametrization(linear,"weight",LoRA(linear.weight))
                attached.append(linear)
    return attached
def finish(model,attached):
    for layer in attached:parametrize.remove_parametrizations(layer,"weight",leave_parametrized=True)
def source_data(corpus,out):
    m=load(corpus/"corpus_manifest.json")
    req(m["eye_exclusions_enforced"] and not m["anchor_is_training_source"] and m["keymaster_contributor_count"]==8,"CORPUS")
    hold=(corpus/"holdout.txt").read_bytes(); train=(corpus/"registry_train.txt").read_bytes()
    # Byte-disjoint contiguous intervals, no cross-boundary windows. No claim of document-level novelty.
    cut=len(hold)//2;req(cut>4096 and len(train)>4096,"SOURCE_SIZE")
    out.mkdir(parents=True,exist_ok=True)
    (out/"dev.bin").write_bytes(hold[:cut]);(out/"test.bin").write_bytes(hold[cut:])
    (out/"replay.bin").write_bytes(train)
    packs={}
    for p in PACKS:
        r=next(x for x in m["keymaster_contributors"] if x["id"]==p)
        raw=(corpus.parent/"keymaster"/"packs"/(p+".txt")).read_bytes()
        req(sha(raw)==r["training_pack_sha256"] and len(raw)>20000,"PACK_HASH")
        a=len(raw)*8//10;b=len(raw)*9//10
        for n,bytes_ in (("train",raw[:a]),("dev",raw[a:b]),("test",raw[b:])):
            (out/(p+"-"+n+".bin")).write_bytes(bytes_)
        packs[p]={"source":r,"split_offsets":[0,a,b,len(raw)]}
    return {"corpus_source_sha":m["source_commit"],"corpus_source_digest":m["source_digest"],"packs":packs,
            "split_rule":"disjoint byte intervals of real source material; not independently novel documents"}
def parent(aid,archive,manifest):
    v=manifest["entries"][aid]
    p=archive/v["path"] if v["native_gate"] else PROMOTED
    h=v["sha256"] if v["native_gate"] else manifest["parent_checkpoint_sha256"]
    m,_=load_checkpoint(p,expected_sha256=h);m.eval()
    if v["native_gate"]:req(tensorhash(m)==v["tensor_sha256"],"PARENT_TENSOR")
    return m,h
def evaluate(m,g,d,seed):
    return {"general":eval_loss(m,g,24,8,seed),"domain":eval_loss(m,d,24,8,seed+1)}
def eligible(before,after):
    return after["general"]<=before["general"]*1.0005 and after["domain"]<=before["domain"]*.9995
def train(a):
    configure();start=time.monotonic()
    out=a.out;out.mkdir(parents=True,exist_ok=True);data=out/"data"
    provenance=source_data(a.corpus,data)
    archive=a.archive;manifest=load(archive/"manifest.json")
    req(manifest["manifest_sha256"]==ARCHIVE_SHA and sha(canon({k:v for k,v in manifest.items() if k!="manifest_sha256"}))==ARCHIVE_SHA,"ARCHIVE")
    req(preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"INCUMBENT")
    prior=load(a.previous/"report.json")
    priorfiles=load(a.previous/"archive-manifest.json")
    old=[]
    for path in sorted((a.previous/"adapters").glob("*.json")):
        req(sha256_file(path)==priorfiles["adapters/"+path.name],"OLD_ADAPTER_HASH")
        old.append(load(path))
    req(len(old)==256 and prior["native_gate_pass"]==0,"PREVIOUS")
    from collections import Counter
    diagnostic={"n":len(old),"reasons":dict(Counter(r["native_gate"]["reason"] for r in old)),
        "adaptive_improved":sum(r["adaptive_after"]<r["adaptive_before"] for r in old),
        "anchor_improved":sum(r["anchor_after"]<r["anchor_before"] for r in old),
        "both_nonregressing":sum(r["native_gate"]["adaptive_nonregression"] and r["native_gate"]["anchor_nonregression"] for r in old)}
    # Forecast is a frozen hypothesis, not a trained TACHYON model.
    contract={"schema":"janus.mass_entity.r13.contract.v1","ids":IDS,"arms":ARMS,"steps":STEPS,"batch":BATCH,"lr":LR,"rank":RANK,
        "forecast":{"norm":"lower expected improvement","lora":"preferred hypothesis","full":"retention risk","calibrated":False},
        "selection":"development general loss <= 1.0005*parent and domain loss <= .9995*parent; lowest domain loss; otherwise incumbent",
        "final_gate":"same native promotion_gate on general final half and frozen anchor, plus domain loss improvement >= .0005; no alternate selection",
        "provenance":provenance,"diagnostic":diagnostic,
        "data_sha256":{p.name:sha256_file(p) for p in sorted(data.glob("*.bin"))},"production_admitted":False}
    write(out/"contract.json",contract)
    print("R13_DIAGNOSTIC "+json.dumps(diagnostic),flush=True)
    general=t((data/"dev.bin").read_bytes());replay=t((data/"replay.bin").read_bytes())
    rows=[];chosen={}
    for i,(aid,pack) in enumerate(zip(IDS,PACKS)):
        base,ph=parent(aid,archive,manifest);bh=tensorhash(base);domain=t((data/(pack+"-dev.bin")).read_bytes())
        stream=t((data/(pack+"-train.bin")).read_bytes());seed=13000+i
        before=evaluate(base,general,domain,seed+10)
        allrows=[]
        for arm in ARMS:
            req(time.monotonic()-start<900,"TIME_GUARD")
            model=copy.deepcopy(base);torch.manual_seed(seed);attached=attach(model,arm)
            # Check zero-initialized LoRA preserves initial forward output.
            x,y=batch_from(stream,1,model.config.context_length,torch.Generator().manual_seed(seed))
            model.eval()
            with torch.no_grad():req(torch.allclose(base(x)[0],model(x)[0],atol=1e-6,rtol=1e-5),"INITIAL_PARITY")
            model.train();params=[p for p in model.parameters() if p.requires_grad];np=sum(p.numel() for p in params)
            opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.0);g=torch.Generator().manual_seed(seed)
            torch.manual_seed(seed+1);losses=[];tick=time.monotonic()
            for step in range(STEPS):
                src=stream if step%2==0 else replay
                x,y=batch_from(src,BATCH,model.config.context_length,g)
                opt.zero_grad(set_to_none=True);_,loss=model(x,y);req(bool(torch.isfinite(loss)),"LOSS")
                loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(params,1.0));req(math.isfinite(gn) and gn>0,"GRAD")
                opt.step();losses.append(float(loss.detach()))
            model.eval();adapter=None
            if arm=="lora":
                adapter={k:p.detach().tolist() for k,p in model.named_parameters() if p.requires_grad}
                req(len(adapter)==8,"LORA_TENSORS")
                write(out/"lora"/(aid+".json"),{"parent_sha":ph,"rank":RANK,"parameters":adapter,"adapter_sha256":sha(canon(adapter))})
            finish(model,attached)
            after=evaluate(model,general,domain,seed+10);h=tensorhash(model);req(h!=bh and tensorhash(base)==bh,"UPDATE")
            p=out/"weights"/(aid+"-"+arm+".pt")
            save_checkpoint(p,model,{"resident_id":aid,"parent_sha":ph,"arm":arm,"candidate_only":True})
            row={"id":aid,"pack":pack,"arm":arm,"parent_sha":ph,"parent_tensor_sha256":bh,
                 "candidate_tensor_sha256":h,"checkpoint_sha256":sha256_file(p),"trainable":np,"steps":STEPS,"tokens":STEPS*BATCH*model.config.context_length,
                 "seconds":time.monotonic()-tick,"before":before,"after":after,"losses":losses,"dev_eligible":eligible(before,after)}
            rows.append(row);allrows.append(row)
            print("R13_TRAIN "+json.dumps({k:v for k,v in row.items() if k!="losses"}),flush=True)
        passing=[r for r in allrows if r["dev_eligible"]]
        chosen[aid]=min(passing,key=lambda r:(r["after"]["domain"],r["arm"]))["arm"] if passing else "incumbent"
    summary={"contract_sha256":sha256_file(out/"contract.json"),"rows":rows,"selected":chosen,
        "parent_unchanged":preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"gs_measured":False,
        "run_id":os.environ["GITHUB_RUN_ID"],"control_sha":os.environ["GITHUB_SHA"],"final_evaluation_performed":False}
    req(summary["parent_unchanged"],"PARENT")
    write(out/"selection.json",summary)
    print("R13_SELECTION "+json.dumps(chosen),flush=True)
def exam(a):
    configure();src=a.input;out=a.out;out.mkdir(parents=True,exist_ok=True)
    c=load(src/"contract.json");s=load(src/"selection.json");manifest=load(a.archive/"manifest.json")
    req(s["contract_sha256"]==sha256_file(src/"contract.json") and s["run_id"]==os.environ["GITHUB_RUN_ID"] and not s["final_evaluation_performed"],"SELECTION_SEAL")
    req(c["ids"]==list(IDS) and c["arms"]==list(ARMS) and c["steps"]==STEPS,"FROZEN_CONTRACT")
    for name,h in c["data_sha256"].items():req(sha256_file(src/"data"/name)==h,"DATA_HASH")
    from janus_model.train_registry import tokens
    anchor=tokens(DEFAULT_ANCHOR);general=t((src/"data/test.bin").read_bytes())
    rows=[];winners={}
    for i,(aid,pack) in enumerate(zip(IDS,PACKS)):
        base,ph=parent(aid,a.archive,manifest);domain=t((src/"data"/(pack+"-test.bin")).read_bytes());seed=14000+i
        before=evaluate(base,general,domain,seed);anchor_base=eval_loss(base,anchor,24,8,1366)
        selected=s["selected"][aid]
        orig=[r for r in s["rows"] if r["id"]==aid]
        passing=[r for r in orig if eligible(r["before"],r["after"])]
        req(selected==(min(passing,key=lambda r:(r["after"]["domain"],r["arm"]))["arm"] if passing else "incumbent"),"SELECTION_RULE")
        winners[aid]="incumbent"
        for r in orig:
            arm=r["arm"];p=src/"weights"/(aid+"-"+arm+".pt")
            m,_=load_checkpoint(p,expected_sha256=r["checkpoint_sha256"]);req(tensorhash(m)==r["candidate_tensor_sha256"] and ph==r["parent_sha"],"WEIGHT_BINDING")
            after=evaluate(m,general,domain,seed);anchor_after=eval_loss(m,anchor,24,8,1366)
            gate=promotion_gate(candidate_loss=after["general"],incumbent_loss=before["general"],candidate_anchor_loss=anchor_after,incumbent_anchor_loss=anchor_base)
            final=gate["promote"] and after["domain"]<=before["domain"]*.9995
            accepted=final and arm==selected
            if accepted:winners[aid]=arm
            rows.append({"id":aid,"arm":arm,"selected_before_exam":arm==selected,"before":before,"after":after,
              "anchor_before":anchor_base,"anchor_after":anchor_after,"native_gate":gate,"final_domain_gain":after["domain"]<=before["domain"]*.9995,
              "final_gate_pass":final,"research_selected_pass":accepted,"checkpoint_sha256":r["checkpoint_sha256"],"trainable":r["trainable"],"tokens":r["tokens"],"seconds":r["seconds"]})
    result={"schema":"janus.mass_entity.r13.result.v1","status":"MATCHED_PLASTICITY_EXAM_MEASURED__GS_HOLD","run_id":s["run_id"],
       "control_sha":s["control_sha"],"contract_sha256":s["contract_sha256"],"selection_sha256":sha256_file(src/"selection.json"),
       "diagnostic":c["diagnostic"],"rows":rows,"selected":s["selected"],"retained":winners,"candidate_count":len(rows),
       "selected_pass_count":sum(x!="incumbent" for x in winners.values()),"production_admitted":False,
       "gs_measured":False,"independent_custody":False,"provider_calls":0}
    # Original critic can record unauthenticated observations, never award score.
    sys.path.insert(0,str(a.ego.resolve()/"research/ego"));from critic import review
    result["ego_shadow"]=review(s["control_sha"],{"CONTINUAL_LEARNING":{"verdict":"PASS" if result["selected_pass_count"] else "FAIL","receipt_sha256":sha(canon(result)),"change_sha":s["control_sha"]}})
    write(out/"report.json",result)
    print("R13_FINAL "+json.dumps(result),flush=True)
def main():
    req(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","RUNNER")
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    x=sub.add_parser("train")
    for n in ("corpus","archive","previous","out"):x.add_argument("--"+n,type=Path,required=True)
    x=sub.add_parser("exam")
    for n in ("input","archive","ego","out"):x.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();(train if a.mode=="train" else exam)(a)
if __name__=="__main__":main()
