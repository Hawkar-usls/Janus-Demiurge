"""Bounded matched Janus hash Crystal experiment on original G66. No mining.
One external observation; AIFC-inspired preregistration, not an independent-
future certificate. Three equally grown candidates, common transactional
updates, independent held-out exam. No production writes.
"""
import copy,hashlib,json,math,os,random,re,socket,sys,time,urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
from tools import registry_assimilation_r1 as r1, registry_assimilation_continuation_r2 as r2
from tools import registry_assimilation_matched_r3 as r3
from tools import native_causal_gradient_r60 as gradient
from tools.survive_pareto_r6c import protect_replay_conflicts
from tools.native_selective_plasticity_r65g import actual_step_transaction
from janus_model import train_registry as n
from janus_model.model import parameter_count
from janus_model.extensions import native_portable as p,native_continuity as c,generation67_proof as g67

OUT=Path("runtime/hash-crystal-r1")
PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_MATCHED_R1.json")
LEDGER=Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R3/ledger.json")
ARMS=("CONTROL","POOL_HASH","STRUCTURED_I0_LAPIS_FUNDAMENTUM")
NEED=r1.need
RISK=.0005
FIT_RISK=.0001
LR=1.5e-6
STEPS=8
SHA=r1.sha
WRITE=r1.write

def read(path):
    return json.loads(path.read_bytes())
def sealed(path):
    obj=read(path);NEED(p.verify(obj),"SEALED_OBJECT");return obj
def save(path,obj):
    NEED(not path.exists(),"IMMUTABLE_OUT")
    WRITE(path,p.seal(obj))
def scope():
    r2.scope()
    NEED(os.environ.get("GITHUB_RUN_ATTEMPT")=="1","FIRST_ATTEMPT")
def protocol():
    obj=read(PROTOCOL)
    NEED(obj["parent_checkpoint_sha256"]==r2.PARENT and obj["registry_commit"]==r2.REGISTRY_COMMIT
         and obj["arms"]==list(ARMS) and obj["design"]["proposals"]==STEPS,"PROTOCOL")
    return obj
def freeze():
    scope();v=protocol();ledger=sealed(LEDGER)
    NEED(ledger["production_authority"] is False,"LEDGER_SCOPE")
    rows,_=r2.inventory()
    fresh,fit,held,facts=r2.plan_next(dict(sorted(rows.items())),ledger["documents"],set())
    split=r2.source_plan(fresh,fit,held,facts)
    save(OUT/"plan.json",{"schema":"janus.hash.crystal.r1.plan","protocol_sha256":c.filehash(PROTOCOL),
        "parent":r2.PARENT,"prior_ledger":ledger["sha256"],"split":split,"architecture":v["architecture"],
        "design":v["design"],"source":v["source"],"initialization":v["initialization"],
        "run":os.environ["GITHUB_RUN_ID"],"code":os.environ["GITHUB_SHA"],"authority":False})
    print("HASH_CRYSTAL_PLAN_FROZEN",sealed(OUT/"plan.json")["sha256"],flush=True)
def validate_plan():
    q=sealed(OUT/"plan.json")
    NEED(q["protocol_sha256"]==c.filehash(PROTOCOL) and q["parent"]==r2.PARENT and q["run"]==os.environ["GITHUB_RUN_ID"] and q["code"]==os.environ["GITHUB_SHA"] and q["authority"] is False and p.verify(q["split"]),"PLAN_BIND")
    return q
def hexbytes(v,length=None):
    NEED(isinstance(v,str) and len(v)%2==0 and len(v)<=131072 and re.fullmatch(r"[0-9a-fA-F]+",v),"HEX")
    if length is not None:NEED(len(v)==2*length,"HEX_SIZE")
    return bytes.fromhex(v)
def direct():
    # Single publicly documented Stratum connection. Never authorize a wallet,
    # never submit, never perform nonce search or keep a persistent connection.
    with socket.create_connection(("pool.nerdminers.org",3333),timeout=8) as sock:
        sock.sendall(b'{"id":1,"method":"mining.subscribe","params":["JANUS-ReadOnly-R1"]}\n')
        deadline=time.monotonic()+20;buf=b"";count=0
        while time.monotonic()<deadline and count<24:
            sock.settimeout(max(.1,min(5,deadline-time.monotonic())))
            try:part=sock.recv(8192)
            except socket.timeout:continue
            if not part:break
            buf+=part;NEED(len(buf)<=256*1024,"STRATUM_BOUND")
            while b"\n" in buf:
                line,buf=buf.split(b"\n",1);count+=1
                if count>24:raise ValueError("STRATUM_COUNT")
                obj=json.loads(line)
                if not isinstance(obj,dict) or obj.get("method")!="mining.notify":continue
                j=obj.get("params");NEED(isinstance(j,list) and len(j)==9 and isinstance(j[0],str) and len(j[0])<=256 and isinstance(j[4],list) and len(j[4])<=128,"NOTIFY_SCHEMA")
                prev=hexbytes(j[1],32)
                ctx={"job_id_digest":SHA(j[0].encode()),"coinbase1_digest":SHA(hexbytes(j[2])) if j[2] else SHA(b""),
                     "coinbase2_digest":SHA(hexbytes(j[3])) if j[3] else SHA(b""),
                     "merkle_digest":SHA(b"".join(hexbytes(a,32) for a in j[4])),
                     "version":hexbytes(j[5],4).hex(),"nbits":hexbytes(j[6],4).hex(),
                     "ntime":hexbytes(j[7],4).hex(),"clean":j[8]}
                NEED(type(j[8]) is bool,"CLEAN")
                return {"transport":"DIRECT_NERDMINER_STRATUM_NOTIFY","source_hash":prev.hex(),"source_hash_kind":"STRATUM_PREVHASH_WIRE_BYTES",
                        "source_context":ctx,"raw_message_sha256":SHA(line),"pool":"pool.nerdminers.org","direct_pool":True}
    raise ValueError("NO_UNAUTHENTICATED_NOTIFY")
def get(url,limit):
    req=urllib.request.Request(url,headers={"User-Agent":"JANUS-read-only-research/1.0"})
    with urllib.request.urlopen(req,timeout=15) as response:
        raw=response.read(limit+1)
    NEED(0<len(raw)<=limit,"HTTP_BOUND");return raw
def fallback():
    raw=get("https://mempool.space/api/v1/blocks",2_000_000)
    obj=json.loads(raw);NEED(isinstance(obj,list) and 0<len(obj)<=20,"BLOCK_LIST")
    row=next(x for x in obj if isinstance(x,dict) and isinstance(x.get("extras",{}).get("pool",{}).get("slug"),str)
             and x["extras"]["pool"]["slug"] not in ("unknown","") and isinstance(x.get("id"),str) and re.fullmatch("[0-9a-f]{64}",x["id"]))
    h=row["id"];header=hexbytes(get("https://mempool.space/api/block/"+h+"/header",512).decode().strip(),80)
    NEED(hashlib.sha256(hashlib.sha256(header).digest()).digest()[::-1].hex()==h,"HEADER_HASH")
    pool=row["extras"]["pool"]["slug"]
    NEED(re.fullmatch("[A-Za-z0-9_-]{1,80}",pool) is not None and type(row["height"]) is int,"POOL_ATTRIBUTION")
    return {"transport":"PUBLIC_BLOCKCHAIN_API_RELAY","source_hash":h,"source_hash_kind":"VERIFIED_DISPLAY_BLOCK_HASH",
            "source_context":{"header_hex":header.hex(),"height":row["height"],"pool_slug":pool},
            "raw_message_sha256":SHA(raw),"pool":pool,"direct_pool":False}
def observe():
    scope();q=validate_plan();err=None
    try:obj=direct()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        err=type(exc).__name__+":"+str(exc)[:128]
        try:obj=fallback()
        except (OSError,ValueError,KeyError,TypeError,StopIteration) as other:
            save(OUT/"event.json",{"schema":"janus.hash.crystal.r1.event","plan":q["sha256"],"status":"HOLD_NO_REAL_SOURCE",
                "direct_failure":err,"fallback_failure":type(other).__name__,"authority":False})
            print("HASH_CRYSTAL_HOLD_NO_REAL_SOURCE",flush=True);return
    save(OUT/"event.json",{"schema":"janus.hash.crystal.r1.event","plan":q["sha256"],"status":"OBSERVED",
        **obj,"direct_failure":err,"observed_after_plan_freeze":True,"independent_future_grade":False,
        "mining_authorize":False,"mining_submit":False,"nonce_search":False,"authority":False})
    print("HASH_CRYSTAL_SOURCE",obj["transport"],obj["source_hash"],flush=True)
def inputs(q):
    rows,_=r2.inventory()
    def resolve(k):
        ans=[]
        for v in q["split"][k]:
            row=rows[v["sha256"]]
            NEED(row["path"]==v["path"] and len(row["raw"])==v["bytes"],"SOURCE_BIND")
            ans.append(row)
        return ans
    fresh,fit,held,facts=(resolve(k) for k in ("fresh","replay_fit","protected_held","semantic_held"))
    NEED(len(fresh)==STEPS and len(fit)==12 and len(held)==len(facts)==8 and not ({z["sha256"] for z in fresh+fit}&{z["sha256"] for z in held+facts}),"SPLIT")
    return fresh,fit,held,facts
def recover_parent():
    gplan=g67.load_protocol()
    NEED(gplan["baseline"]["checkpoint_sha256"]==r2.PARENT,"PARENT")
    return r1.restore_parent(gplan)
def seed_tensor(arm,event,name,tensor):
    if arm=="CONTROL":material=b"671319"
    elif arm=="POOL_HASH":material=bytes.fromhex(event["source_hash"])
    else:material=bytes.fromhex(event["source_hash"])+hashlib.sha256(p.canonical(event["source_context"])).digest()
    d=hashlib.sha256(b"JANUS-CRYSTAL-R1\x00"+arm.encode()+b"\x00"+material+b"\x00"+name.encode()).digest()
    gen=torch.Generator().manual_seed(int.from_bytes(d[:8],"big")&((1<<63)-1))
    tensor.copy_(torch.randn(tensor.shape,generator=gen,dtype=tensor.dtype)*.02)
    return d.hex()
@torch.no_grad()
def init_arm(arm,event,parent,opt,probe,cfg):
    child,optimizer,mig=r3.migrate(parent,opt,probe,cfg)
    initialized={};prior=parent.state_dict()
    for name,v in child.named_parameters():
        if name.endswith("linear1.weight"):
            extra=v[prior[name].shape[0]:]
            NEED(extra.numel()>0,"EXPANSION")
            initialized[name]={"seed":seed_tensor(arm,event,name,extra),"parameters":extra.numel(),
                "tensor_sha256":SHA(bytes(extra.detach().contiguous().view(torch.uint8).flatten().tolist()))}
    NEED(sum(z["parameters"] for z in initialized.values())==32768 and parameter_count(child)==528384,"PARAMETER_PARITY")
    for name,value in prior.items():
        NEED(torch.equal(value,child.state_dict()[name][tuple(slice(0,k) for k in value.shape)]),"INHERITED_PREFIX")
    child.eval();parent.eval()
    a,_=parent(probe);b,_=child(probe)
    NEED(torch.allclose(a,b,rtol=1e-5,atol=1e-5),"PREFIX_LOGITS")
    return child,optimizer,{"migration":mig,"initialized":initialized,"prefix_logit_max_delta":float((a-b).abs().max())}
def initial_match(children,opts,migration):
    NEED(len({p.digest(p.canonical(migration[a]["initialized"])) for a in ARMS})==len(ARMS),"DISTINCT_INITIALIZATION")
    return {}

def proposed_lr(arm,i,hist,exposure):
    # Preserve historical R2C schedule unless the protocol supplies a different policy.
    return LR*(0.8 if arm=="ARTMONEY_SURVIVE" and i>=4 else 1.0)

def independent_initial_check(q,event,result,parent,old_opt,g,fit):
    return {}

def independent_comparison(result,outcomes,initial_check):
    return {}

def dovod_sha_curriculum(fresh,event):
    """DOVOD-SHA inspired bounded curriculum over REAL source-bound facts.

    SHA is a deterministic schedule seed, not an alleged prediction target or
    evidence of new knowledge. The identical order is shared by every arm.
    No heldout answers, artificial hashes, or additional training examples.
    """
    NEED(event["status"]=="OBSERVED" and len(fresh)==STEPS,"DOVOD_REAL_SOURCE_BIND")
    seed=bytes.fromhex(event["source_hash"])
    ranked=[]
    for row in fresh:
        fact=row["fact"]
        NEED(isinstance(fact,(list,tuple)) and len(fact)==2,"DOVOD_FACT_PAIR")
        difficulty=len(fact[0])+len(fact[1])
        tie=hashlib.sha256(b"JANUS-DOVOD-SHA-R1\\x00"+seed+bytes.fromhex(row["sha256"])).hexdigest()
        ranked.append((difficulty,tie,row))
    ranked.sort(key=lambda x:(x[0],x[1]))
    return [x[2] for x in ranked]

def proposal_rows(fresh,exposure,event):
    return iter(dovod_sha_curriculum(fresh,event))

def proposal_slot(i,row,exposure):
    return i

def proposal_limit():
    return STEPS

def validate_exposure(exposure):
    NEED(len(exposure)==STEPS,"EXPOSURE_LENGTH")

def transaction_metadata(q,event,i,slot,row,bh,snapshots,children,opts,results,joint,exposure):
    return {}

def train():
    scope();q=validate_plan();event=sealed(OUT/"event.json")
    NEED(event["plan"]==q["sha256"] and event["authority"] is False,"EVENT_BIND")
    if event["status"]!="OBSERVED":
        save(OUT/"result.json",{"schema":"janus.hash.crystal.r1.train","status":"HOLD_NO_REAL_SOURCE","plan":q["sha256"],"event":event["sha256"],"authority":False,"accepted_updates_per_arm":0});return
    fresh,fit,_,_=inputs(q)
    parent,old_opt,g=recover_parent();old=parent.config.context_length
    fit_batches=[r2.at(z,0,old) for z in fit]
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    children={};opts={};migration={};hist={a:[] for a in ARMS};trace={a:[] for a in ARMS}
    for arm in ARMS:children[arm],opts[arm],migration[arm]=init_arm(arm,event,parent,old_opt,fit_batches[0][0],cfg)
    initial_receipt=initial_match(children,opts,migration)
    fit0={a:r2.losses(children[a],fit_batches) for a in ARMS};prev=copy.deepcopy(fit0)
    accepted=0;exposure=[]
    for i,row in enumerate(proposal_rows(fresh,exposure,event),1):
        NEED(i<=proposal_limit(),"PROPOSAL_BUDGET")
        slot=proposal_slot(i,row,exposure)
        NEED(type(slot) is int and 1<=slot<=STEPS,"PROPOSAL_SLOT")
        x,y,raw=r2.at(row,0,256);sx,sy,sem=r1.fact_pair(row)
        rx,ry,rmeta=fit_batches[(slot-1)%len(fit_batches)]
        bh=SHA(p.canonical([c.batch_digest(x,y),c.batch_digest(sx,sy),c.batch_digest(rx,ry)]))
        snapshots={a:(copy.deepcopy(children[a].state_dict()),copy.deepcopy(opts[a].state_dict())) for a in ARMS}
        rng=g.get_state().clone();results={}
        for arm in ARMS:
            model,opt=children[arm],opts[arm];g.set_state(rng);random.seed(671319+slot);torch.manual_seed(671319+slot)
            rate=proposed_lr(arm,i,hist,exposure)
            NEED(math.isfinite(rate) and 0<rate<=LR*2,"PROPOSAL_LR_BOUND")
            opt.param_groups[0]["lr"]=rate
            before=r2.losses(model,[(x,y,raw),(sx,sy,sem)])
            refs=r3.replay_refs(model,fit_batches); loss_box={}
            def propose():
                model.train();logits,rawloss=model(x,y);_,semloss=model(sx,sy)
                with torch.no_grad():teacher,_=parent(rx)
                student,replayloss=model(rx,ry)
                kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
                loss=.45*rawloss+.20*semloss+.25*replayloss+.10*kl
                loss_box["value"]=float(n.maat_guarded_step(model,opt,logits,loss,i))
            def measure():return {"fit":r2.losses(model,fit_batches),"current":r2.losses(model,[(x,y,raw),(sx,sy,sem)])}
            def accept(m):return all(z<=min(a*(1+FIT_RISK),b*(1+FIT_RISK)) for a,b,z in zip(fit0[arm],prev[arm],m["fit"])) and sum(m["fit"])<=sum(prev[arm]) and sum(m["current"])<sum(before)
            results[arm]=actual_step_transaction(model,opt,g,propose,
                lambda prior:protect_replay_conflicts(model,prior,refs,gradient),measure,accept)
            hist[arm].append({"lr":rate,"fit_accepted":results[arm]["accepted"],"fit":results[arm]["fit"],"loss":loss_box["value"],"protection":results[arm]["protection"]})
        joint=all(results[a]["accepted"] for a in ARMS)
        if joint:
            accepted+=1
            for arm in ARMS:
                prev[arm]=results[arm]["fit"]["fit"]
                trace[arm].append({"step":accepted,"batch_sha256":bh,"loss_hex":hist[arm][-1]["loss"].hex()})
        else:
            for arm in ARMS:children[arm].load_state_dict(snapshots[arm][0],strict=True);opts[arm].load_state_dict(snapshots[arm][1])
            g.set_state(rng)
        NEED(all(v["step"].item()==24+accepted for opt in opts.values() for v in opt.state.values()),"EQUAL_ADAMW_STEPS")
        exposure.append({"proposal":i,"batch_sha256":bh,"fresh":raw,"replay":rmeta,"semantic":sem,"joint_accepted":joint,
            "individual_fit":{a:results[a]["accepted"] for a in ARMS},
            **transaction_metadata(q,event,i,slot,row,bh,snapshots,children,opts,results,joint,exposure)})
        print("HASH_CRYSTAL_MATCHED_STEP",i,joint,flush=True)
    validate_exposure(exposure)
    candidates={}
    for arm in ARMS:
        root=OUT/arm;root.mkdir(parents=True,exist_ok=False)
        n.save_checkpoint(root/"candidate.pt",children[arm],{"scope":"HASH_CRYSTAL_R1_RESEARCH_ONLY","parent_checkpoint_sha256":r2.PARENT,"arm":arm,"plan":q["sha256"],"production_authority":False})
        cont=None
        if accepted:
            ident={"parent":r2.PARENT,"plan":q["sha256"],"arm":arm,"train":SHA(p.canonical(exposure)),
                "config":children[arm].config.to_dict(),"steps":accepted,"optimizer_step_offset":24,"lr":opts[arm].param_groups[0]["lr"],"runtime":c.fingerprint(),"research_only":True}
            cont=c.save(root/"continuity",ident,children[arm],opts[arm],g,trace[arm])
        candidates[arm]={"checkpoint_sha256":c.filehash(root/"candidate.pt"),"continuity":cont,"migration":migration[arm],"accepted":accepted,"fit_history":hist[arm]}
    NEED(c.filehash(g67.load_protocol()["baseline"]["checkpoint_path"])==r2.PARENT,"PARENT_IMMUTABLE")
    save(OUT/"result.json",{"schema":"janus.hash.crystal.r1.train","status":"FROZEN_EQUAL_UPDATE_CANDIDATES__EXAM_HOLD",
        "plan":q["sha256"],"event":event["sha256"],"accepted_updates_per_arm":accepted,"proposals_per_arm":len(exposure),
        "dovod_sha_curriculum":{"schema":"janus.dovod.sha.curriculum.r1","seed_source":"verified_observed_sha256","difficulty":"real_fact_character_length_ascending","identical_for_all_arms":True,"synthetic_training_data":False,"independent_exam_used_for_selection":False,"ordered_source_sha256":[z["sha256"] for z in dovod_sha_curriculum(fresh,event)]},
        "parameter_count_per_arm":528384,"initialization_receipt":initial_receipt,"exposure":exposure,"arms":candidates,"authority":False,"production_promotion":False})
    print("HASH_CRYSTAL_TRAIN_FROZEN",accepted,flush=True)
@torch.no_grad()
def greedy(model,x,y):
    seq=x[0,:int((y[0]==-100).sum())+1].tolist()
    target=y[0][y[0]!=-100].tolist()
    generated=[]
    for _ in target:
        t=torch.tensor(seq[-model.config.context_length:],dtype=torch.long)[None,:]
        logits,_=model(t);v=int(logits[0,-1].argmax());seq.append(v);generated.append(v)
    return generated==target
def exam():
    scope();q=validate_plan();event=sealed(OUT/"event.json");result=sealed(OUT/"result.json")
    NEED(result["plan"]==q["sha256"] and result["event"]==event["sha256"] and result["authority"] is False,"RESULT_BIND")
    if result["status"]=="HOLD_NO_REAL_SOURCE":
        save(OUT/"exam.json",{"schema":"janus.hash.crystal.r1.exam","status":"HOLD_NO_REAL_SOURCE","result":result["sha256"],"authority":False});return
    NEED(result["status"]=="FROZEN_EQUAL_UPDATE_CANDIDATES__EXAM_HOLD" and set(result["arms"])==set(ARMS),"RESULT")
    a=result["accepted_updates_per_arm"]
    NEED(type(a) is int and 0<=a<=proposal_limit() and a==sum(v["joint_accepted"] for v in result["exposure"]) and result["proposals_per_arm"]==len(result["exposure"]),"EXPOSURE")
    validate_exposure(result["exposure"])
    fresh,fit,held,facts=inputs(q)
    parent,old_opt,g=recover_parent();old=parent.config.context_length
    initial_check=independent_initial_check(q,event,result,parent,old_opt,g,fit)
    held_batch=[r2.at(z,0,old) for z in held];fact_batch=[r1.fact_pair(z) for z in facts]
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor=[n.batch_from(stream,8,old,ag) for _ in range(24)]
    before=r1.measure(parent,held_batch,fact_batch,anchor)
    base_free=[greedy(parent,x,y) for x,y,_ in fact_batch]
    outcomes={}
    for arm in ARMS:
        row=result["arms"][arm]
        NEED(row["accepted"]==a,"MATCHED_STEPS")
        model,_=n.load_checkpoint(OUT/arm/"candidate.pt",expected_sha256=row["checkpoint_sha256"])
        NEED(parameter_count(model)==528384 and model.config.context_length==256 and model.config.ff_mult==5,"CONFIG")
        model.eval();end=r1.measure(model,held_batch,fact_batch,anchor)
        free=[greedy(model,x,y) for x,y,_ in fact_batch]
        regress={k:end["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
        ad=end["anchor_nll"]/before["anchor_nll"]-1
        gain=1-end["semantic_nll"]/before["semantic_nll"]
        retain=all(v<=RISK for v in regress.values()) and ad<=RISK and all(not b["exact_teacher_forced"] or z["exact_teacher_forced"] for b,z in zip(before["semantic_rows"],end["semantic_rows"])) and all(not b or z for b,z in zip(base_free,free))
        outcomes[arm]={"retention_pass":retain,"semantic_nll_gain":gain,"protected_regressions":regress,"anchor_regression":ad,
                        "free_exact":sum(free),"base_free_exact":sum(base_free),"candidate_final":end,
                        "local_independent_screen_pass":bool(a and retain and gain>=RISK),
                        "functional_acquisition_pass":bool(a and retain and gain>=RISK and sum(free)>sum(base_free))}
    differences={arm:outcomes[arm]["semantic_nll_gain"]-outcomes["CONTROL"]["semantic_nll_gain"] for arm in ARMS if arm!="CONTROL"}
    save(OUT/"exam.json",{"schema":"janus.hash.crystal.r1.exam","status":"MATCHED_MULTIARM_MEASURED__GENERALIZATION_HOLD" if a else "HOLD_ZERO_JOINT_UPDATES",
        "result":result["sha256"],"source_transport":event["transport"],"direct_pool":event["direct_pool"],"accepted_updates_per_arm":a,
        "arms":outcomes,"difference_vs_control":differences,"paired_comparison":independent_comparison(result,outcomes,initial_check),"independent_runner":True,"formal_maat_five_axis_pass":False,
        "independent_future_grade":False,"authority":False,"promotion_count_delta":0})
    print("HASH_CRYSTAL_EXAM",json.dumps({k:{z:v[z] for z in ("retention_pass","semantic_nll_gain","anchor_regression","free_exact","functional_acquisition_pass")} for k,v in outcomes.items()},sort_keys=True),flush=True)
if __name__=="__main__":
    {"freeze":freeze,"observe":observe,"train":train,"exam":exam}[sys.argv[1]]()
