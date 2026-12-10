"""Protected rank sweep; same real data, same 2-gradient budget, separate final runner.
Research-only. No production admission or GS. R1.3 source/parent helpers retained.
"""
import argparse,copy,hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import parametrize
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.train_registry import load_checkpoint,batch_from,eval_loss,promotion_gate,sha256_file,tokens
from janus_model.eval_contract import DEFAULT_ANCHOR
from janus_model.extensions.native_continuity import configure,atomic
IDS=("SCOUT_AURA_ORACLE_01","SCOUT_ECHO_PYRAMID_14","SCOUT_COSMOS_04","SCOUT_SCOBY_11")
PACKS=("AURA_ORACLE","DEMI_HEAD","FAST_CAT_SHAITAN","TOPA")
ARMS=tuple(f"r{r}-{mode}" for r in (4,8,16) for mode in ("control","protected"))
STEPS=96
BATCH=4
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

class LoRA(nn.Module):
    def __init__(self,w,rank):
        super().__init__();self.a=nn.Parameter(torch.empty(rank,w.shape[1]));self.b=nn.Parameter(torch.zeros(w.shape[0],rank))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,w):return w+self.b@self.a
def attach(model,rank):
    for p in model.parameters():p.requires_grad_(False)
    for layer in model.blocks.layers:
        for linear in (layer.linear1,layer.linear2):parametrize.register_parametrization(linear,"weight",LoRA(linear.weight,rank))
    return {k:p for k,p in model.named_parameters() if p.requires_grad}
def merge(model):
    for layer in model.blocks.layers:
        for linear in (layer.linear1,layer.linear2):parametrize.remove_parametrizations(linear,"weight",leave_parametrized=True)
def dot(a,b):return sum((x*y).sum() for x,y in zip(a,b))
def forecast():
    return {"kind":"predeclared directional hypotheses from prior failures, not trained predictor",
            "protected_lower_anchor_regression":True,"rank16_higher_domain_gain_than_rank4":True,"calibrated":False}
def prior_receipt(a):
    # Reuse original GRAF transport primitives without bypassing receiver scope of its full packet workflow.
    import importlib.util
    spec=importlib.util.spec_from_file_location("original_graf_transport",a.graf.resolve()/"tools/nimb_distributed_cache_r2.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    get,gitblob=module.get,module.gitblob
    url="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/2ffc1864fd6dabee465d3d9952dbb3fcfcf45c56/data/JANUS-MASS-ENTITY-R13-INTELLECTUAL-EVOLUTION-RESULT-48504673004.json"
    raw=get(url,1024*1024);req(gitblob(raw)=="04c3830f0ad4b9250207dfbe6b36a1394b533c20","GRAF_PRIOR_BLOB")
    obj=json.loads(raw);req(obj["report"]["selected_pass_count"]==0,"PRIOR_STATUS")
    return {"source_url":url,"git_blob":gitblob(raw),"sha256":sha(raw),"prior_summary":obj["derived"],"original_transport_primitives":True}
def peer_batches(base,stream,seed):
    # Select actual high-loss training examples from a peer source; not heldout or model-generated.
    gen=torch.Generator().manual_seed(seed);candidates=[]
    with torch.no_grad():
        base.eval()
        for i in range(8):
            x,y=batch_from(stream,BATCH,base.config.context_length,gen)
            _,loss=base(x,y)
            candidates.append((float(loss),i,x,y))
    chosen=sorted(candidates,key=lambda row:(-row[0],row[1]))[:2]
    return [(r[2],r[3]) for r in chosen],[{"index":r[1],"loss":r[0],"sha256":sha(bytes(r[2].reshape(-1).tolist())+bytes(r[3].reshape(-1).tolist()))} for r in chosen]
def train(a):
    configure();start=time.monotonic();out=a.out;out.mkdir(parents=True,exist_ok=True);data=out/"data"
    provenance=source_data(a.corpus,data)
    archive=a.archive;manifest=load(archive/"manifest.json")
    req(manifest["manifest_sha256"]==ARCHIVE_SHA and sha(canon({k:v for k,v in manifest.items() if k!="manifest_sha256"}))==ARCHIVE_SHA,"ARCHIVE")
    req(preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"INCUMBENT")
    prev=prior_receipt(a)
    sys.path.insert(0,str(a.swarm.resolve()/"tools"))
    from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
    swarm=KenshiSpiralSwarmRuntime()
    for aid,pack in zip(IDS,PACKS):swarm.register_agent(aid,"PLASTICITY_CANDIDATE",lineage_id="JANUS:"+aid,local_state={"pack":pack,"production_admitted":False})
    contract={"schema":"janus.mass_entity.r14.contract.v1","ids":IDS,"arms":ARMS,"steps":STEPS,"batch":BATCH,
      "forecast":forecast(),"prior":prev,"provenance":provenance,"gradient_evaluations_per_step":2,
      "lr_policy":"AdamW lr .001 initial, adapt every 8 steps from training-only observed conflict fraction: multiply .85 if >.5 else 1.10, bounded .0003 to .003",
      "protected_rule":"project task gradient against replay gradient if negative dot; add .5 replay; then project actual AdamW displacement if positive replay dot; control same replay and adaptive lr without either projection",
      "peer_rule":"every 4th domain step uses one of two high-loss actual peer training batches, selected by parent from eight fixed draws; identical across arms",
      "selection":"development general nonregression and domain meaningful gain; lowest domain loss, else incumbent",
      "final_gate":"original native promotion_gate, domain gain >=.0005, no lost exact protected completions, >=1 new exact domain completion; no alternate selection",
      "functional_probe":"exact greedy 4-byte continuation of actual heldout UTF8 ASCII excerpts, not semantic task or GS; fixed seeds and identical bank per resident",
      "data_sha256":{p.name:sha256_file(p) for p in sorted(data.glob("*.bin"))},"production_admitted":False}
    write(out/"contract.json",contract)
    general=t((data/"dev.bin").read_bytes());replay=t((data/"replay.bin").read_bytes())
    rows=[];selected={};handoffs={}
    for i,(aid,pack) in enumerate(zip(IDS,PACKS)):
        base,ph=parent(aid,archive,manifest);bh=tensorhash(base)
        stream=t((data/(pack+"-train.bin")).read_bytes());domain=t((data/(pack+"-dev.bin")).read_bytes());seed=14100+i
        peer_i=(i+1)%len(IDS);peer_pack=PACKS[peer_i]
        peer_file=data/(peer_pack+"-train.bin");peer,examples=peer_batches(base,t(peer_file.read_bytes()),seed+99)
        event=swarm.handoff(IDS[peer_i],[aid],{"kind":"TRAINING_EXAMPLES","source_pack":peer_pack,"source_sha256":sha256_file(peer_file),"examples":examples})
        handoffs[aid]={"event_id":event.event_id,"peer_id":IDS[peer_i],"examples":examples,"source_sha256":sha256_file(peer_file)}
        before=evaluate(base,general,domain,seed+10);allrows=[]
        for arm in ARMS:
            req(time.monotonic()-start<900,"TIME_GUARD")
            rank=int(arm.split("-")[0][1:]);protected=arm.endswith("-protected")
            model=copy.deepcopy(base);torch.manual_seed(seed);params=attach(model,rank);ps=list(params.values())
            req(len(ps)==8 and sum(p.numel() for p in ps)==rank*2560,"LORA_SIZE")
            x,y=batch_from(stream,1,model.config.context_length,torch.Generator().manual_seed(seed))
            model.eval()
            with torch.no_grad():req(torch.allclose(base(x)[0],model(x)[0],atol=1e-6,rtol=1e-5),"INITIAL_PARITY")
            # Compare training gradients under identical deterministic dropout seeds.
            model.train();opt=torch.optim.AdamW(ps,lr=.001,weight_decay=0.0);g=torch.Generator().manual_seed(seed)
            torch.manual_seed(seed+1);lr=.001;conflicts=projections=update_projections=0;block=0;trace=[];tick=time.monotonic()
            for step in range(STEPS):
                local=batch_from(stream,BATCH,model.config.context_length,g)
                x,y=peer[(step//4)%2] if step%4==3 else local
                rx,ry=batch_from(replay,BATCH,model.config.context_length,g)
                _,dl=model(x,y);gd=list(torch.autograd.grad(dl,ps))
                _,rl=model(rx,ry);gr=list(torch.autograd.grad(rl,ps))
                req(bool(torch.isfinite(dl)) and bool(torch.isfinite(rl)) and all(bool(torch.isfinite(v).all()) for v in gd+gr),"FINITE")
                ip=float(dot(gd,gr));rr=float(dot(gr,gr))
                if ip<0:conflicts+=1;block+=1
                if protected and ip<0 and rr>1e-20:
                    gd=[u-ip/rr*v for u,v in zip(gd,gr)];projections+=1
                    req(float(dot(gd,gr))>=-1e-6*max(1.,abs(ip)),"GRAD_PROJECT")
                old=[p.detach().clone() for p in ps];opt.zero_grad(set_to_none=True)
                for p,u,v in zip(ps,gd,gr):p.grad=(u+.5*v).detach()
                norm=float(torch.nn.utils.clip_grad_norm_(ps,1.0));req(math.isfinite(norm) and norm>0,"GRAD")
                opt.step()
                with torch.no_grad():
                    delta=[p-oldp for p,oldp in zip(ps,old)];d=float(dot(delta,gr))
                    if protected and d>0 and rr>1e-20:
                        for p,v in zip(ps,gr):p.sub_(d/rr*v)
                        update_projections+=1
                    post=float(dot([p-oldp for p,oldp in zip(ps,old)],gr))
                    if protected:req(post<=1e-6*max(1.,abs(d)),"UPDATE_PROJECT")
                trace.append({"step":step+1,"domain":float(dl.detach()),"replay":float(rl.detach()),"lr":lr,
                    "gradient_dot":ip,"update_dot_before":d,"update_dot_after":post,"peer":step%4==3})
                if (step+1)%8==0:
                    lr=min(.003,max(.0003,lr*(.85 if block>4 else 1.10)))
                    opt.param_groups[0]["lr"]=lr;block=0
            model.eval();adapter={k:p.detach().tolist() for k,p in params.items()}
            p=out/"adapters"/(aid+"-"+arm+".json")
            write(p,{"rank":rank,"parent_sha":ph,"adapter":adapter,"adapter_sha256":sha(canon(adapter))})
            merge(model);after=evaluate(model,general,domain,seed+10);h=tensorhash(model)
            req(h!=bh and tensorhash(base)==bh,"UPDATE")
            row={"id":aid,"pack":pack,"arm":arm,"rank":rank,"parent_sha":ph,"parent_tensor_sha256":bh,"candidate_tensor_sha256":h,
                "adapter_file_sha256":sha256_file(p),"trainable":rank*2560,"steps":STEPS,"gradient_evaluations":STEPS*2,
                "tokens":STEPS*2*BATCH*model.config.context_length,"seconds":time.monotonic()-tick,
                "before":before,"after":after,"dev_eligible":eligible(before,after),"conflicts":conflicts,
                "gradient_projections":projections,"update_projections":update_projections,"trace":trace}
            rows.append(row);allrows.append(row)
            print("R14_TRAIN "+json.dumps({k:v for k,v in row.items() if k!="trace"}),flush=True)
        passing=[r for r in allrows if r["dev_eligible"]]
        selected[aid]=min(passing,key=lambda r:(r["after"]["domain"],r["arm"]))["arm"] if passing else "incumbent"
        swarm.commit_turn(aid,{"selected":selected[aid],"production_admitted":False},trigger_event_ids=[event.event_id],promoted=False,outcome="RESEARCH_SELECTION_HELD")
    swarm.validate();swarm.save(out/"swarm.json")
    summary={"contract_sha256":sha256_file(out/"contract.json"),"rows":rows,"selected":selected,"handoffs":handoffs,
        "parent_unchanged":preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"gs_measured":False,
        "run_id":os.environ["GITHUB_RUN_ID"],"control_sha":os.environ["GITHUB_SHA"],"final_evaluation_performed":False}
    req(summary["parent_unchanged"],"PARENT");write(out/"selection.json",summary)
    print("R14_SELECTION "+json.dumps(selected),flush=True)
def bank(raw,seed,n=32):
    # Genuine heldout exact text continuations: 64 ASCII bytes context, 4 expected bytes.
    rng=random.Random(seed);rows=[];seen=set()
    for _ in range(50000):
        pos=rng.randrange(0,len(raw)-68);chunk=raw[pos:pos+68]
        if chunk in seen or not all(32<=b<=126 or b==10 for b in chunk):continue
        seen.add(chunk);rows.append({"offset":pos,"prompt":chunk[:64].decode("ascii"),"answer":chunk[64:].decode("ascii")})
        if len(rows)==n:break
    req(len(rows)==n,"PROBE_BANK");return rows
@torch.no_grad()
def probe(m,rows):
    m.eval();x=torch.tensor([list(r["prompt"].encode("ascii")) for r in rows],dtype=torch.long)
    generated=[]
    for _ in range(4):
        logits,_=m(x);v=logits[:,-1,:].argmax(-1);generated.append(v);x=torch.cat([x,v[:,None]],1)
    pred=torch.stack(generated,1).tolist()
    return [{**r,"actual_tokens":p,"correct":p==list(r["answer"].encode("ascii"))} for r,p in zip(rows,pred)]
def reconstruct(base,p,row):
    obj=load(p);req(sha256_file(p)==row["adapter_file_sha256"] and obj["parent_sha"]==row["parent_sha"] and obj["rank"]==row["rank"] and sha(canon(obj["adapter"]))==obj["adapter_sha256"],"ADAPTER_BINDING")
    model=copy.deepcopy(base);params=attach(model,obj["rank"])
    req(set(params)==set(obj["adapter"]),"ADAPTER_KEYS")
    with torch.no_grad():
        for k,v in params.items():
            value=torch.tensor(obj["adapter"][k],dtype=v.dtype);req(value.shape==v.shape and bool(torch.isfinite(value).all()),"ADAPTER_SHAPE");v.copy_(value)
    merge(model);req(tensorhash(model)==row["candidate_tensor_sha256"],"TENSOR_RECONSTRUCTION")
    return model
def exam(a):
    configure();src=a.input;out=a.out;out.mkdir(parents=True,exist_ok=True)
    c=load(src/"contract.json");s=load(src/"selection.json");manifest=load(a.archive/"manifest.json")
    req(s["contract_sha256"]==sha256_file(src/"contract.json") and s["run_id"]==os.environ["GITHUB_RUN_ID"] and not s["final_evaluation_performed"],"SELECTION_SEAL")
    req(c["ids"]==list(IDS) and c["arms"]==list(ARMS) and c["steps"]==STEPS,"FROZEN_CONTRACT")
    for name,h in c["data_sha256"].items():req(sha256_file(src/"data"/name)==h,"DATA_HASH")
    anchor=tokens(DEFAULT_ANCHOR);general_raw=(src/"data/test.bin").read_bytes();general=t(general_raw);protected_bank=bank(general_raw,14901)
    rows=[];winners={};probes={}
    for i,(aid,pack) in enumerate(zip(IDS,PACKS)):
        base,ph=parent(aid,a.archive,manifest);domain_raw=(src/"data"/(pack+"-test.bin")).read_bytes();domain=t(domain_raw);seed=15000+i
        domain_bank=bank(domain_raw,14910+i)
        bp=probe(base,protected_bank);bd=probe(base,domain_bank)
        before=evaluate(base,general,domain,seed);anchor_base=eval_loss(base,anchor,24,8,1366)
        selected=s["selected"][aid];orig=[r for r in s["rows"] if r["id"]==aid];passing=[r for r in orig if eligible(r["before"],r["after"])]
        req(len(orig)==6 and selected==(min(passing,key=lambda r:(r["after"]["domain"],r["arm"]))["arm"] if passing else "incumbent"),"SELECTION_RULE")
        winners[aid]="incumbent";probes[aid]={"baseline":{"protected":bp,"domain":bd},"arms":{}}
        for r in orig:
            arm=r["arm"];req(ph==r["parent_sha"],"PARENT_BINDING")
            m=reconstruct(base,src/"adapters"/(aid+"-"+arm+".json"),r)
            after=evaluate(m,general,domain,seed);anchor_after=eval_loss(m,anchor,24,8,1366)
            gate=promotion_gate(candidate_loss=after["general"],incumbent_loss=before["general"],candidate_anchor_loss=anchor_after,incumbent_anchor_loss=anchor_base)
            p=probe(m,protected_bank);d=probe(m,domain_bank)
            lost=sum(x["correct"] and not y["correct"] for x,y in zip(bp,p))
            domain_lost=sum(x["correct"] and not y["correct"] for x,y in zip(bd,d))
            gained=sum(not x["correct"] and y["correct"] for x,y in zip(bd,d))
            functional=lost==0 and domain_lost==0 and gained>=1
            loss_gate=gate["promote"] and after["domain"]<=before["domain"]*.9995
            final=loss_gate and functional;accepted=final and arm==selected
            if accepted:winners[aid]=arm
            probes[aid]["arms"][arm]={"protected":p,"domain":d}
            rows.append({"id":aid,"arm":arm,"rank":r["rank"],"selected_before_exam":arm==selected,"before":before,"after":after,
                "anchor_before":anchor_base,"anchor_after":anchor_after,"native_gate":gate,"loss_gate":loss_gate,
                "functional_probe_pass":functional,"protected_lost":lost,"domain_lost":domain_lost,"domain_new_exact":gained,
                "protected_before":sum(x["correct"] for x in bp),"protected_after":sum(x["correct"] for x in p),
                "domain_before":sum(x["correct"] for x in bd),"domain_after":sum(x["correct"] for x in d),
                "final_gate_pass":final,"research_selected_pass":accepted,"adapter_file_sha256":r["adapter_file_sha256"],
                "candidate_tensor_sha256":r["candidate_tensor_sha256"],"gradient_projections":r["gradient_projections"],
                "update_projections":r["update_projections"],"conflicts":r["conflicts"],"trainable":r["trainable"],"tokens":r["tokens"],"seconds":r["seconds"]})
    write(out/"probes.json",probes)
    pairs=[]
    for aid in IDS:
        for rank in (4,8,16):
            c,p=[r for r in rows if r["id"]==aid and r["rank"]==rank]
            req(c["arm"].endswith("-control") and p["arm"].endswith("-protected"),"PAIR")
            pairs.append({"id":aid,"rank":rank,"protected_better_anchor":p["anchor_after"]<c["anchor_after"],"protected_better_domain":p["after"]["domain"]<c["after"]["domain"]})
    result={"schema":"janus.mass_entity.r14.result.v1","status":"PROTECTED_PLASTICITY_MEASURED__GS_HOLD","run_id":s["run_id"],
        "control_sha":s["control_sha"],"contract_sha256":s["contract_sha256"],"selection_sha256":sha256_file(src/"selection.json"),
        "probe_sha256":sha256_file(out/"probes.json"),"rows":rows,"selected":s["selected"],"retained":winners,
        "candidate_count":len(rows),"selected_pass_count":sum(x!="incumbent" for x in winners.values()),"pairs":pairs,
        "rank16_better_domain_pairs":sum(next(r for r in rows if r["id"]==aid and r["arm"]==f"r16-{mode}")["after"]["domain"]<next(r for r in rows if r["id"]==aid and r["arm"]==f"r4-{mode}")["after"]["domain"] for aid in IDS for mode in ("control","protected")),
        "production_admitted":False,"gs_measured":False,"independent_custody":False,"provider_calls":0}
    req(len(rows)==24 and preflight(PROMOTED)==manifest["parent_checkpoint_sha256"],"FINAL_INVARIANT")
    sys.path.insert(0,str(a.ego.resolve()/"research/ego"));from critic import review
    result["ego_shadow"]=review(s["control_sha"],{"CONTINUAL_LEARNING":{"verdict":"PASS" if result["selected_pass_count"] else "FAIL","receipt_sha256":sha(canon(result)),"change_sha":s["control_sha"]}})
    write(out/"report.json",result)
    print("R14_FINAL "+json.dumps(result),flush=True)
def main():
    req(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","RUNNER")
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    x=sub.add_parser("train")
    for n in ("corpus","archive","graf","swarm","out"):x.add_argument("--"+n,type=Path,required=True)
    x=sub.add_parser("exam")
    for n in ("input","archive","ego","out"):x.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();(train if a.mode=="train" else exam)(a)
if __name__=="__main__":main()
