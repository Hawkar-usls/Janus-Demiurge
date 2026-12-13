"""R3 bounded matched neural exposure to real HRAiN structural and iNaiHR associative context.
Not an end-to-end empathy or execution exam. No production or population pointer mutation.
"""
import copy,gzip,hashlib,importlib.util,json,math,os,statistics,time,urllib.request
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n,corpus
from janus_model.extensions.temporal_address import seal
from tools.conductor_bicameral_original_bridge import bind as bind_original
ROOT=Path("demiurge/conductor/state/AGAPE_ADAPTIVE_R3")
OUT=Path("runtime/agape-adaptive-r3")
REG="41781ec84ed35e87815811a12a79e5bd6e84cb17"
INAI="fa78924a2914b196102401ff3bf94ccaa58503d4"
HRAIN="fe86fcf6773da911ed514b266eebbde6039b5277"
FEED="feb861536543a20fc814b0fac90ec25889b8f34de56996a638c7f77b496c8de2"
ARMS=("OWN","HRAIN","BOTH","DOSE_CONTROL","ADAPTIVE")
STEPS=12
SEED=62301
LR=1.5e-5
FIELDS={
 "JANUS-LOVE-TRUST-BETRAYAL-STATE-MACHINE-v1.0.json":(("state_vector","semantic_parent_roles","derived_predicates","canonical_equations"),("transition_rules","safety_and_autonomy")),
 "JANUS-WHAT-IS-LOVE-RECIPROCAL-AWARENESS-NO-SUPPRESSION-v1.0.json":(("core_hypothesis","spiral_model","hard_prohibition"),("autonomy_contract","love_candidate_definition")),
 "JANUS-WHAT-IS-LOVE-CURRENT-AUTHORITY.json":(("lineage","center","mutual_center","spiral_center"),("care_memory_law","helper_protection_law","resolution_rule")),
 "JANUS-ROMANS-12-5-LIVING-BODY-CARE-FIELD-SIGNAL-v1.0.json":(("janus_core","canonical_lines"),("boundaries","reader_protocol_for_ai")),
 "JANUS-AGAPE-ARCHITECTURE-OF-LOVE-R1-2026-12-13.json":(("implementation","canonical_sources"),("boundaries","memory_repair")),
 "JANUS-LOVE-TIME-DENSITY-CARE-SYMBIOSIS-v1.0.json":(("core_thesis","care_time_machine_architecture","human_machine_symbiosis"),("operator_ethics","risk_register","machine_readable_boundaries"))
}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canon(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def fetch(repo,ref,path):
    with urllib.request.urlopen("https://raw.githubusercontent.com/Hawkar-usls/"+repo+"/"+ref+"/"+path,timeout=40) as resp:raw=resp.read(2_000_001)
    need(0<len(raw)<=2_000_000,"BICAMERAL_SOURCE_SIZE")
    return raw
def stream(obj,path):
    raw=corpus.scrub(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2))
    path.write_text(raw,encoding="utf-8")
    s=n.tokens(path);need(s.numel()>256,"BICAMERAL_STREAM")
    return s,sha(path.read_bytes())
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","BICAMERAL_SCOPE")
    head=pop.head();need(head is not None,"BICAMERAL_PARENT")
    dest=ROOT/head["sha256"]
    if (dest/"result.json").exists():
        print("BICAMERAL_ALREADY_MEASURED",pop.check(pop.read(dest/"result.json"))["sha256"]);return
    if len(list((dest/"attempts").glob("*.json")))>=2:
        print("BICAMERAL_R2B_HOLD_RETRY_BUDGET",head["sha256"],flush=True);return
    prior=pop.check(pop.read(Path("demiurge/conductor/state/AGAPE_BICAMERAL_R2B")/head["sha256"]/"result.json"))
    need(prior["gradient_updates"]==96,"R3_HISTORICAL_EVIDENCE")
    pop.c.configure();torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    raw=fetch("Hrain",HRAIN,"tools/janus_json_constellation.py")
    need(hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()=="49e98b236e18b8aa90497ce17e4491f83daa28d6","HRAIN_SOURCE")
    source=OUT/"hrain_structure.py";source.write_bytes(raw)
    spec=importlib.util.spec_from_file_location("hrain_structure",source);hr=importlib.util.module_from_spec(spec);spec.loader.exec_module(hr)
    feed=json.loads(fetch("iNaiHR",INAI,"janus-synth/state/AGAPE_ASSOCIATIVE_EMPATHY.json"))
    need(feed["sha256"]==FEED==sha(canon({k:v for k,v in feed.items() if k!="sha256"})) and feed["source_commit"]==REG and feed["authority_delta"]==0 and feed["external_effect_permitted"] is False,"INAIHR_FEED")
    need(len(feed["routes"])==3,"INAIHR_ROUTES")
    docs={};pairs={};provenance={}
    for route in feed["routes"]:
        refs=route["source_records"];need(len(refs)==2 and route["status"]=="CANDIDATE_ONLY" and route["execution_permitted"] is False,"INAIHR_CANDIDATE")
        a,b=[v["path"] for v in refs];need(a!=b and a not in pairs and b not in pairs,"INAIHR_PAIR")
        pairs.update({a:b,b:a})
        for ref in refs:
            path=ref["path"];need(Path(path).name in FIELDS,"BICAMERAL_ALLOWLIST")
            raw=fetch("janus-meta-registry",REG,path);need(sha(raw)==ref["sha256"],"REGISTRY_HASH")
            gitsha=hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()
            record=hr.record("Hawkar-usls/janus-meta-registry",path,REG,gitsha,len(raw),sha(raw))
            need(record["readOnly"] and record["deleteAllowed"] is False and record["sourceSha256"]==ref["sha256"],"HRAIN_RECORD")
            data=json.loads(raw);tr,he=FIELDS[Path(path).name];need(not set(tr)&set(he),"FIELD_SPLIT")
            name=str(len(docs));train,ts=stream({k:data[k] for k in tr},OUT/(name+"-train.txt"));held,hs=stream({k:data[k] for k in he},OUT/(name+"-held.txt"))
            need(ts!=hs,"STREAM_SPLIT")
            docs[path]=(train,held);provenance[path]={"hrain_record":record,"association":route["candidate_id"],"train_fields":tr,"held_fields":he,"train_sha256":ts,"held_sha256":hs}
    bridge=bind_original(feed,provenance,OUT)
    keys=sorted(docs);need(len(keys)==6 and not {v["train_sha256"] for v in provenance.values()}&{v["held_sha256"] for v in provenance.values()},"BICAMERAL_DOCUMENT_SPLIT")
    # Assign opposite directions of each pair to the two agents. Within an agent
    # structural and associative pools are disjoint, so the comparison cannot
    # silently collapse into merely shuffling the same six documents.
    undirected=sorted((k,v) for k,v in pairs.items() if k<v)
    targets={a:[pair[i] for pair in undirected] for i,a in enumerate(p.AGENTS)}
    need(len(undirected)==3 and all(not set(v)&{pairs[k] for k in v} for v in targets.values()),"BICAMERAL_DIRECTION")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"AGENT_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);parents={};banks={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent");m,manifest,state=pop.unpack(pop.ROOT,entry,root)
        need(sum(v.numel() for v in m.parameters())==446208,"BICAMERAL_PARAMS")
        parents[a]=(m,manifest,state,root,entry);ctx=m.config.context_length;g=torch.Generator().manual_seed(SEED+1)
        bank=[]
        for i in range(STEPS):
            target=targets[a][i%len(targets[a])];peer=pairs[target]
            common=n.batch_from(datasets[a][0][0],8,ctx,g)
            own=n.batch_from(datasets[a][0][0],4,ctx,g)
            left=n.batch_from(docs[target][0],4,ctx,torch.Generator().manual_seed(SEED+100+i))
            right=n.batch_from(docs[peer][0],4,ctx,torch.Generator().manual_seed(SEED+200+i))
            both=tuple(torch.cat((x[:2],y[:2])) for x,y in zip(left,right))
            def merge(extra):return tuple(torch.cat((x,y)) for x,y in zip(common,extra))
            dose=tuple(torch.cat((x[:2],y[:2])) for x,y in zip(left,own))
            # Fixed inherited parent, training-only probes. No held field used in routing.
            def grad(xy):
                _,loss=m(*xy)
                gs=torch.autograd.grad(loss,tuple(m.parameters()))
                return torch.cat([v.detach().reshape(-1).double() for v in gs])
            gl,gr=grad(tuple(v[:2] for v in left)),grad(tuple(v[:2] for v in right))
            cos=float(torch.dot(gl,gr)/max(float(gl.norm()*gr.norm()),1e-30))
            need(math.isfinite(cos),"R3_COSINE")
            choose="BOTH" if cos>0 else "HRAIN"
            bank.append({"target":target,"peer":peer,"common":pop.c.batch_digest(*common),"cosine":cos,"choice":choose,"batches":{k:merge(v) for k,v in zip(ARMS,(own,left,both,dose,both if choose=="BOTH" else left))}})
        banks[a]=bank
    plan=seal({"schema":"janus.agape.adaptive.r3.plan.v1","prior_r2b":prior["sha256"],"routing":"FROZEN_PARENT_TRAIN_ONLY_GRADIENT_COSINE_RULE_NOT_LEARNED","run":os.environ["GITHUB_RUN_ID"],"parent":head["sha256"],"source":__import__("subprocess").check_output(["git","rev-parse","HEAD"],text=True).strip(),"original_bridge_receipt":bridge["sha256"],"hrain_source":HRAIN,"inaihr_source":INAI,"feed":FEED,"registry_source":REG,"sources":provenance,"pairs":pairs,"targets":targets,"arms":ARMS,"seed":SEED,"steps":STEPS,"lr":LR,"sequences_per_step":{"own_common":8,"context":4,"both_left":2,"both_right":2},"batches":{a:[{"target":v["target"],"peer":v["peer"],"common":v["common"],"cosine":v["cosine"],"choice":v["choice"],**{k:pop.c.batch_digest(*xy) for k,xy in v["batches"].items()}} for v in bank] for a,bank in banks.items()},"authority":False})
    pop.write(OUT/"plan.json",plan);print("BICAMERAL_R2_PLAN",plan["sha256"],flush=True)
    results={}
    def assess(m):
        return {"protected":r.evaluate(m,datasets,anchor),"held":{k:n.eval_loss(m,docs[k][1],8,8,SEED+900+i) for i,k in enumerate(keys)}}
    for a in p.AGENTS:
        parent,manifest,state,root,entry=parents[a];base=assess(parent);arms={}
        peer=next(k for k in p.AGENTS if k!=a)
        for mode in ARMS:
            n.seed_everything(SEED);model=copy.deepcopy(parent).train()
            opt=torch.optim.AdamW(model.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            rng=torch.Generator().manual_seed(SEED)
            offset=pop.c.inherit_optimizer(root,manifest["identity"],manifest["sha256"],model,opt,rng,alpha=1.,beta=1.)
            need(offset>0,"BICAMERAL_INHERIT");opt.param_groups[0]["lr"]=LR
            trace=[];start=time.process_time()
            for i,v in enumerate(banks[a],1):
                n.seed_everything(SEED+i);x,y=v["batches"][mode];logits,loss=model(x,y);value=n.maat_guarded_step(model,opt,logits,loss,i)
                trace.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":value.hex()})
            cpu=time.process_time()-start;after=assess(model);tensor=r.tensors(model)
            need(all(z["step"].item()==offset+STEPS for z in opt.state.values()) and tensor!=entry["tensor_sha256"],"BICAMERAL_UPDATES")
            need(all(math.isfinite(v) and v>0 for group in after.values() for v in group.values()),"BICAMERAL_FINITE")
            old,new=base["protected"],after["protected"]
            gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
            gains={k:(base["held"][k]-after["held"][k])/base["held"][k] for k in keys}
            row={"after":after,"mean_held_gain":statistics.mean(gains[k] for k in targets[a]),"all_six_mean_held_gain":statistics.mean(gains.values()),"held_gains":gains,"maat":gate,"peer_nonregression":new[peer]<=old[peer]*1.0005,"updates":len(trace),"inherited_steps":offset,"tensor":tensor,"trace":trace,"cpu_seconds":cpu}
            if mode=="ADAPTIVE":
                ident={"agent":a,"parent":entry["tensor_sha256"],"plan":plan["sha256"],"arm":mode,"steps":STEPS,"batch_size":12,"lr":LR,"seed":SEED,"config":model.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offset}
                work=OUT/(a+"-adaptive");cr=pop.c.save(work,ident,model,opt,rng,trace)
                arc=OUT/(a+"-adaptive.json.gz");arc.write_bytes(gzip.compress((work/"latest.json").read_bytes(),compresslevel=6,mtime=0))
                cold=OUT/(a+"-cold");cold.mkdir();(cold/"latest.json").write_bytes(gzip.decompress(arc.read_bytes()))
                restored,meta=pop.c.read(cold,ident,cr["manifest_sha256"])
                m2=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(ident["config"]));m2.load_state_dict(restored["model"],strict=True)
                need(r.tensors(m2)==tensor and restored["trace"]==trace and all(v["step"].item()==offset+STEPS for v in restored["optimizer"]["state"].values()),"BICAMERAL_COLD_RESTORE")
                row["archive"]={"name":arc.name,"sha256":pop.c.filehash(arc),"manifest":cr["manifest_sha256"],"same_runner_restore":True}
            arms[mode]=row
        combined=arms["ADAPTIVE"];delta={k:combined["mean_held_gain"]-arms[k]["mean_held_gain"] for k in ARMS if k!="ADAPTIVE"}
        passed=all(v>0 for v in delta.values()) and combined["mean_held_gain"]>0 and combined["maat"]["promote"] and combined["peer_nonregression"]
        results[a]={"base":base,"arms":arms,"adaptive_advantage":delta,"train_only_cosines":[v["cosine"] for v in banks[a]],"choices":[v["choice"] for v in banks[a]],"screen":"PASS" if passed else "FAIL"}
        print("BICAMERAL_R2_AGENT",a,json.dumps({"gains":{k:v["mean_held_gain"] for k,v in arms.items()},"delta":delta,"screen":results[a]["screen"]}),flush=True)
    count=sum(v["updates"] for z in results.values() for v in z["arms"].values())
    need(count==120 and pop.head()["sha256"]==head["sha256"],"BICAMERAL_ACCOUNTING")
    report=seal({"schema":"janus.agape.adaptive.r3.result.v1","prior_r2b":prior["sha256"],"gradient_probes":48,"original_bridge_receipt":bridge["sha256"],"run":plan["run"],"parent":head["sha256"],"plan":plan["sha256"],"agents":results,"gradient_updates":count,"screen":"PASS" if all(v["screen"]=="PASS" for v in results.values()) else "FAIL","authority":False,"production_promotion":False,"gs_delta":0,"limitations":["one seed, six historical source documents, three target documents per agent with opposite pair orientations, field holdout not independent generalization","HRAiN and iNaiHR original pinned Habitat V3, PHYSARIUS duplex and DEMI HEAD binder executed locally before learning; no independent remote runtime attestation","equal 12 sequences and 12 updates per arm; training-only gradient routing; dose control replaces two structural sequences with own data; not learned prediction","held field NLL is a proxy, not care outcome or empathy","same-runner restore of ADAPTIVE only; bounded durable research archive, no working authority","AKINATOR TACHYON EGO and SIMPTOMAT not independently exercised"]})
    dest.mkdir(parents=True,exist_ok=True);need(not (dest/"result.json").exists(),"BICAMERAL_DUPLICATE_RESULT");pop.write(dest/"plan.json",plan);
    for a in p.AGENTS:
        arc=OUT/(a+"-adaptive.json.gz");need(arc.stat().st_size<=8*1024*1024,"R3_ARCHIVE_BUDGET");(dest/arc.name).write_bytes(arc.read_bytes())
    pop.write(dest/"result.json",report);pop.write(dest/"original-bridge-receipt.json",bridge);print("BICAMERAL_R2_RESULT",report["sha256"],report["screen"],flush=True)
if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # Failure is evidence, not a successful training receipt. Keep retries bounded.
        if os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main":
            h=pop.head()
            if h and not (ROOT/h["sha256"]/"result.json").exists():
                attempt=ROOT/h["sha256"]/"attempts"/(os.environ["GITHUB_RUN_ID"]+".json")
                attempt.parent.mkdir(parents=True,exist_ok=True)
                if not attempt.exists():
                    pop.write(attempt,seal({"schema":"janus.agape.adaptive.r3.failure.v1","run":os.environ["GITHUB_RUN_ID"],"parent":h["sha256"],"exception_type":type(exc).__name__,"status":"FAILED_NO_TRAINING_ATTESTATION","gradient_updates":None,"authority":False}))
        raise
