"""Original inherited AKINATOR on a real live allocation plan, not a fabricated task."""
import argparse,hashlib,json,math,sys,zipfile,time
from pathlib import Path
from types import SimpleNamespace
from tools.dormammu_akinator_r1e import digest_params,SYSTEM,ARCHIVE
from janus_model.extensions import nimb_akinator_custody as custody
from janus_model.extensions import temporal_address as t

def main(a):
    import torch
    source=Path(a.original).resolve();sys.path.insert(0,str(source/"tools"))
    import akinator_semantic_inquiry as original
    original.pin(source,"f88ea4356a2d6f5ca92c473990d0d3b8029a14d4")
    root=Path(a.archive);manifest=custody.verify(root);original.pin(root,ARCHIVE)
    assert custody.read(root/"manifest.json")==custody.canonical(manifest)+bytes([10])
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    plans=list(Path(a.evidence).rglob("temporal-allocation-r32/plan.json"))
    feedback=list(Path(a.evidence).rglob("temporal-allocation-r32/feedback.json"))
    ego=list(Path(a.evidence).rglob("temporal-allocation-r32/ego.json"))
    assert len(plans)==len(feedback)==len(ego)==1
    p=json.loads(plans[0].read_bytes());f=json.loads(feedback[0].read_bytes());e=json.loads(ego[0].read_bytes())
    def h(x):return hashlib.sha256(custody.canonical(x)).hexdigest()
    assert p["run"]==f["run"]==a.run and p["attempt"]==f["attempt"]==a.attempt and h(p)==f["plan_sha256"]
    assert e["results"]["CONTINUAL_LEARNING"]["receipt_sha256"]==h(f) and e["authority"] is False
    for row in manifest["generations"]:
        target=out/row["generation"];target.mkdir()
        with zipfile.ZipFile(root/(row["generation"]+".zip")) as z:
            for name in ("report.json","adapter/candidate/adapter_model.safetensors","adapter/candidate/adapter_config.json"):
                dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    tk,m,_,sha=original.load(SimpleNamespace(brain=a.brain,model=a.model,r14=str(out/"r14")),False)
    assert sha()==manifest["generations"][0]["historical_reported_training_hash"]
    m.load_adapter(str(out/"r15/adapter/candidate"),adapter_name="r15",is_trainable=False)
    assert digest_params(m,"r15")==manifest["generations"][1]["historical_reported_training_hash"]
    for param in m.parameters():param.requires_grad_(False)
    m.eval();m.set_adapter("r15")
    before=digest_params(m,"r15")
    # Only the frozen plan, not the actual outcome, is presented to the inquiry model.
    # This is a post-run inquiry for the next native cycle, not a pre-run exam.
    context=("JANUS native training allocation recommended "+p["recommended"]+
             ". The registry source is "+("unchanged" if p["same_source"] else "changed")+
             ". The candidate utility predictor has only "+str(p["rows"])+" historical observations. "
             "Which evidence should be requested next to determine whether the planned learning brings protected improvement per unit of compute time?")
    menu=[("EVAL","Compare adaptive and protected anchor evaluation losses and actual promotion status."),
          ("CLOCK","Inspect actual operation duration, including which intervals are unobserved."),
          ("CORPUS","Inspect source digest and which records were previously used.")]
    trials=[];start=time.monotonic_ns()
    for shift in range(3):
        choices=menu[shift:]+menu[:shift]
        prompt=context+"\n"+"\n".join(letter+". "+v for letter,(_,v) in zip("ABC",choices))+"\nAnswer only A, B, or C."
        ids=original.prefix(tk,SYSTEM,prompt,original.IDS[0]);assert ids.shape[1]<512
        suffixes=[tk(c,add_special_tokens=False,return_tensors="pt").input_ids for c in "ABC"];assert all(x.shape==(1,1) for x in suffixes)
        with torch.inference_mode():
            lp=m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].log_softmax(-1)
        scores={key:float(lp[x.item()]) for (key,_),x in zip(choices,suffixes)}
        assert all(math.isfinite(v) for v in scores.values())
        rank=sorted(scores,key=scores.get,reverse=True)
        trials.append({"order":[k for k,_ in choices],"scores":scores,"selected":rank[0] if scores[rank[0]]>scores[rank[1]] else None,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest()})
    assert digest_params(m,"r15")==before
    votes=[x["selected"] for x in trials]
    selected=votes[0] if votes[0] is not None and len(set(votes))==1 else None
    # Resolve only from already authenticated live feedback. No arbitrary commands.
    answers={"EVAL":{"status":f["candidate_status"],"relative_losses":f["relative_losses"]},
             "CLOCK":{"operation_seconds":f["operation_seconds"],"steps":f["steps"],"wall_duration":None},
             "CORPUS":{"source_digest":p["corpus"],"same_source":p["same_source"]}}
    result=t.seal({"schema":"janus.akinator.temporal_allocation.r32.live.v1","run":a.run,"attempt":a.attempt,"plan_sha256":h(p),"feedback_sha256":h(f),"ego_review_sha256":e["review_sha256"],"adapter_sha256":before,"archive_commit":ARCHIVE,"trials":trials,"selected":selected,"answer":answers.get(selected),"elapsed_ns":time.monotonic_ns()-start,"scope":"actual native cycle; original restored adapter; forced-choice after run, no prospective timing or independent capability attestation","authority":False,"gs_delta":0})
    (out/"inquiry.json").write_bytes(custody.canonical(result)+b"\n")
    print("R32_ORIGINAL_AKINATOR",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("original","brain","model","archive","evidence","out","run","attempt"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
