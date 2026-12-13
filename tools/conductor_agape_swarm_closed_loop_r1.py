"""Bounded native demand/response witness on inherited G2 research agents.
No optimizer update, publication of donor logits, or production admission.
Remote repository transport and local agent response are separate proofs.
"""
import json,math,os
from pathlib import Path
import torch
from tools import conductor_candidate_continuity_r12 as custody
from tools import conductor_nimb_swarm_peer_exchange_r1 as transport
from tools import nimb_swarm_r2c_successor as pieces
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions import native_portable as codec
from janus_model.extensions.temporal_address import seal,verified,digest

PROTOCOL="https://github.com/Hawkar-usls/janus-meta-registry/blob/9715fa6111dfb0a371383f9a853298960f4d45a6/data/JANUS-AGAPE-SWARM-CLOSED-LOOP-R1-PROTOCOL-2026-12-13.json"
G2=Path("demiurge/conductor/state/ORGANIC_CANDIDATE_R12/c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b/6b8d02589f51b23901722a67de899619734f3bea15eeeae14073435300b53644/2")
G2_SEAL="cd15094f2f0866a967a7ce1acec0c537a76d76f642edf988d13a41dbb8eadf36"
POLICY=Path("janus_model/state/population-r7/cycles/3-49013162574/plan.json")
POLICY_SEAL="d02620d0392c0bf87702f2b9606ad601679d76ed2562cb82588b9e1a84cc9744"
OUT=Path("demiurge/conductor/state/AGAPE_SWARM_CLOSED_LOOP_R1")
WORK=Path("runtime/agape-swarm-closed-loop-r1")
CHUNK=pieces.CHUNK
MAX=8*1024*1024

def need(x,msg):
    if not x:raise ValueError(msg)

def read(path):
    obj=json.loads(path.read_bytes())
    need(verified(obj) and obj["authority"] is False,"SEAL")
    return obj

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as h:
        json.dump(obj,h,sort_keys=True,allow_nan=False);h.write("\n")

def relay(teacher,request):
    # Reuse NIMB 2+1 piece codec; only local ephemeral stores in this phase.
    need(teacher.dtype==torch.float32 and torch.isfinite(teacher).all().item(),"DONOR_LOGITS")
    tree,raw=codec.pack(teacher.detach().cpu().contiguous())
    need(0<len(raw)<=MAX,"PAYLOAD_BOUND")
    object_id=codec.digest(codec.canonical(tree)+raw)
    receiver={}
    restored=bytearray()
    stripes=[]
    for offset in range(0,len(raw),2*CHUNK):
        a=raw[offset:offset+CHUNK].ljust(CHUNK,b"\0")
        b=raw[offset+CHUNK:offset+2*CHUNK].ljust(CHUNK,b"\0")
        parity=pieces.xor(a,b)
        hashes=[pieces.sha(x) for x in (a,b,parity)]
        # Transfer only roles 0 and 2 across the adapter boundary.
        for role,part in ((0,a),(2,parity)):
            received=bytes(bytearray(part))
            need(pieces.sha(received)==hashes[role],"PIECE_HASH")
            receiver[hashes[role]]=received
        missing=pieces.xor(receiver[hashes[0]],receiver[hashes[2]])
        need(pieces.sha(missing)==hashes[1],"PARITY")
        receiver[hashes[1]]=missing
        restored.extend(receiver[hashes[0]]);restored.extend(receiver[hashes[1]])
        stripes.append(hashes)
    payload=bytes(restored[:len(raw)])
    need(codec.digest(codec.canonical(tree)+payload)==object_id,"OBJECT_HASH")
    result=codec.unpack(tree,payload)
    need(torch.equal(teacher,result),"EXACT_TENSOR")
    again=b"".join(receiver[s[i]] for s in stripes for i in (0,1))[:len(raw)]
    need(again==payload,"CACHE_REPLAY")
    response=seal({"schema":"janus.agape.swarm.response.v1","demand":request["sha256"],
                   "recipient":request["recipient"],"donor":request["donor"],
                   "batch_sha256":request["batch_sha256"],"donor_tensor":request["donor_tensor"],
                   "object_sha256":object_id,"tree_sha256":codec.digest(codec.canonical(tree)),
                   "bytes":len(raw),"shape":list(teacher.shape),"stripes":stripes,
                   "verified_piece_reads":2*len(stripes),"cache_replay_piece_reads":0,
                   "transport":"LOCAL_EPHEMERAL_ADAPTER","remote_agent_delivery":False,
                   "authority":False})
    return result,response

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    terminal=OUT/"pilot.json"
    if terminal.exists():
        old=read(terminal);need(old["protocol"]==PROTOCOL and old["g2"]==G2_SEAL,"TERMINAL_BIND")
        print("AGAPE_SWARM_R1 frozen cohort already observed",old["status"]);return
    if not (transport.OUT/"pilot.json").exists():
        print("AGAPE_SWARM_R1 HOLD_REMOTE_TRANSPORT_PREREQUISITE");return
    remote=read(transport.OUT/"pilot.json");transport.check_terminal(remote)
    run=os.environ["GITHUB_RUN_ID"];attempt=os.environ["GITHUB_RUN_ATTEMPT"]
    journal=OUT/"attempts"/(run+"-"+attempt)
    report={"schema":"janus.agape.swarm.closed_loop.r1.result","protocol":PROTOCOL,"run":run,"attempt":attempt,
            "g2":G2_SEAL,"remote_transport":remote["sha256"],"probes":[],"feedback":[],
            "authority":False,"gradient_updates_new":0,"gs_delta":0,"full_learning_loop":False}
    started=False
    try:
        source=read(G2/"result.json");plan=read(G2/"plan.json");policy=read(POLICY)
        need(source["sha256"]==G2_SEAL and source["plan"]==plan["sha256"]
             and source["generation"]==2 and policy["sha256"]==POLICY_SEAL
             and set(source["agents"])==set(p.AGENTS),"PARENT_BIND")
        pop.c.configure();WORK.mkdir(parents=True,exist_ok=False);p.OUT=WORK
        models={};states={};datasets={}
        for agent in p.AGENTS:
            v=source["agents"][agent]
            need(v["optimizer_steps"]==72 and v["research_continuation_eligible"] is True,"PARENT_GATE")
            model,m,s,offset=custody.restore(G2,v["archive"],agent,v["tensor"],WORK/(agent+"-parent"),v["parent_tensor"],source["plan"])
            need(offset==72,"OFFSET")
            models[agent]=model;states[agent]=s
            datasets[agent]=p.build(agent)
            need(datasets[agent][1]==plan["corpora"][agent],"CORPUS_BIND")
        started=True
        for agent in p.AGENTS:
            donor=next(a for a in p.AGENTS if a!=agent);cfg=policy["agents"][agent]
            model=models[agent];peer=models[donor]
            gen=torch.Generator();gen.set_state(states[agent]["batch_rng"])
            queries=0
            for ordinal in (1,2):
                x,y=n.batch_from(datasets[agent][0][0],12,model.config.context_length,gen)
                logits,loss=model(x,y);deficit=float(loss.detach())
                need(math.isfinite(deficit),"DEFICIT")
                demand=(cfg["registry_operation"]=="ALIGNED_PEER" and cfg["mode"]!="SURVIVE"
                        and queries<cfg["peer_query_budget"] and deficit>cfg["threshold"])
                batch=pop.c.batch_digest(x,y)
                report["probes"].append({"agent":agent,"ordinal":ordinal,"deficit":deficit,
                  "threshold":cfg["threshold"],"batch_sha256":batch,"demand":demand,
                  "operation":cfg["registry_operation"]})
                if not demand:continue
                queries+=1
                request=seal({"schema":"janus.agape.swarm.want.v1","g2":G2_SEAL,"policy":POLICY_SEAL,
                              "recipient":agent,"donor":donor,"recipient_tensor":source["agents"][agent]["tensor"],
                              "donor_tensor":source["agents"][donor]["tensor"],"batch_sha256":batch,
                              "ordinal":ordinal,"deficit":deficit,"threshold":cfg["threshold"],
                              "request_origin":"INHERITED_R7_DEFICIT_RULE","authority":False})
                write(journal/(request["sha256"]+"-want.json"),request)
                with torch.no_grad():
                    teacher=peer(x)[0]
                received,response=relay(teacher,request)
                write(journal/(request["sha256"]+"-response.json"),response)
                need(response["demand"]==request["sha256"] and response["batch_sha256"]==batch,"RESPONSE_BIND")
                with torch.no_grad():
                    gain=pop.sym.old.tokenloss(logits.detach(),y)-pop.sym.old.tokenloss(received,y)
                    mask=gain>.1
                mean_gain=float(gain.mean());dot=None;cosine=None;coeff=0.
                if mask.any():
                    kl=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits,dim=-1),
                        torch.nn.functional.softmax(received,dim=-1),reduction="none").sum(-1)[mask].mean()
                    params=tuple(model.parameters())
                    u=torch.autograd.grad(loss,params,retain_graph=True)
                    w=torch.autograd.grad(kl,params)
                    dot=sum(float((s.detach().double()*t.detach().double()).sum()) for s,t in zip(u,w))
                    un=sum(float(s.detach().double().square().sum()) for s in u)**.5
                    wn=sum(float(s.detach().double().square().sum()) for s in w)**.5
                    cosine=dot/max(un*wn,1e-30)
                    if dot>0 and mean_gain>0:coeff=min(.25,.1*un/max(wn,1e-30))
                need(all(math.isfinite(z) for z in (mean_gain,coeff,dot,cosine) if z is not None),"SCREEN_FINITE")
                feedback=seal({"schema":"janus.agape.swarm.feedback.v1","demand":request["sha256"],
                    "response":response["sha256"],"recipient":agent,"donor":donor,
                    "batch_sha256":batch,"mean_token_gain":mean_gain,"mask_tokens":int(mask.sum()),
                    "gradient_dot":dot,"cosine":cosine,"proposed_coefficient":coeff,
                    "status":"ELIGIBLE_RESEARCH_HOLD" if coeff>0 else "REJECTED",
                    "applied_to_recipient_screen":True,"optimizer_step":False,"independent_utility":None,
                    "donor_feedback_consumed":False,"authorized_reseed":False,"authority":False})
                write(journal/(request["sha256"]+"-feedback.json"),feedback)
                report["feedback"].append(feedback)
        need(all(r.tensors(models[a])==source["agents"][a]["tensor"] for a in p.AGENTS),"PARENT_MUTATION")
        report["status"]="LOCAL_RESPONSE_FEEDBACK_RECORDED__LEARNING_LOOP_HOLD" if report["feedback"] else "HOLD_NO_DEMAND"
        report["unchanged_tensors"]=True
    except Exception as exc:
        report["status"]="HOLD_WITNESS_ERROR"
        report["error_class"]=type(exc).__name__
        report["error"]=str(exc)[:160]
    report["closure"]={"demand_count":sum(v["demand"] is True for v in report["probes"]),
                       "recipient_feedback_count":len(report["feedback"]),"independent_utility":None,
                       "hereditary_skill":None,"authorized_reseed":None,"donor_feedback_consumption":None}
    # Terminal only for a completed frozen observation; failure retains journal for diagnosis.
    dest=terminal if report["status"]!="HOLD_WITNESS_ERROR" else journal/"failure.json"
    write(dest,seal(report))
    print("AGAPE_SWARM_R1",report["status"],report["closure"],flush=True)

if __name__=="__main__":main()
