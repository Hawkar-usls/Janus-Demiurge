"""R1.1B.0 frozen native decision probe, NOT a live generation or trainer.
All generated text is data; only strict known labels are parsed. No commands executed.
"""
import argparse, hashlib, json, random, time
from pathlib import Path
from types import SimpleNamespace
import torch
import akinator_semantic_inquiry as native
import intellectual_unity_r1a as unity

def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,x):
    p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False))
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(8121)
    tk,m,_,_=native.load(SimpleNamespace(brain=a.brain,model=a.model,r14=a.r14),True)
    r15=Path(a.r15);rp=json.loads((r15/"report.json").read_text())
    assert rp["weights_changed"] and rp["parent"]==native.PARENT
    m.delete_adapter("candidate");m.load_adapter(str(r15/"adapter/candidate"),adapter_name="candidate",is_trainable=True);m.set_adapter("candidate")
    params=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
    assert params and all(".candidate." in n and "lora_" in n for n,p in params)
    def weight_digest():
        h=hashlib.sha256()
        for n,p in params:h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    assert weight_digest()==rp["candidate"]
    source=Path(a.unity);report=json.loads((source/"report.json").read_text())
    assert report["parent"]==rp["candidate"] and report["status"]=="SHADOW_PASS" and all(report["gates"].values())
    arm=report["arms"]["adaptive_joint"];checkpoint=source/"adaptive_joint-cycle-3.pt"
    assert sha(checkpoint.read_bytes())==arm["cycles"][-1]["checkpoint_sha256"]
    state=torch.load(checkpoint,weights_only=True,map_location="cpu")
    assert set(state["weights"])=={n for n,p in params}
    with torch.no_grad():
        for n,p in params:
            q=state["weights"][n];assert q.shape==p.shape and q.dtype==p.dtype
            p.copy_(q)
    before=weight_digest();assert before==arm["final"]
    for _,p in params:p.requires_grad_(False)
    m.eval()
    # New diagnostic families; not the final sealed exam and never training data in this probe.
    unity.GROUPS["probe"]=[("is opaque","has a latch"),("is brittle","has a dial"),("is buoyant","has a vent")]
    data=unity.samples("probe",8122);rows=[]
    for role in unity.ROLES:
        seen=set()
        for prompt,target,table,names,attrs in data[role]:
            if prompt in seen:continue
            seen.add(prompt)
            g=native.generate(tk,m,native.SYSTEM,prompt,"UNITY_"+role.upper(),"candidate",32 if role=="question" else 8)
            if role=="question":
                attr=native.parse(g["raw"],attrs);ok=attr is not None and native.informative(table,names,attr)
            else:ok=g["raw"].strip().upper()==target
            rows.append({"role":role,"prompt_sha256":sha(prompt.encode()),"generated":g["raw"],"target":target,"correct":bool(ok),"tokens":len(g["input_tokens"])+len(g["output_tokens"])})
    summary={role:{"correct":sum(x["correct"] for x in rows if x["role"]==role),"total":sum(x["role"]==role for x in rows)} for role in unity.ROLES}
    gaps=[role.upper() for role,v in summary.items() if v["correct"]<v["total"]]
    system="You are a research model choosing a bounded learning goal. Follow the response format. Never execute actions."
    prompt="Your observed diagnostic scores: "+json.dumps(summary)+". Which measured weakness would you address? Allowed goals: "+", ".join(gaps+["ABSTAIN"])+". Reply with exactly one allowed label."
    g=native.generate(tk,m,system,prompt,"GENESIS_GOAL","candidate",12)
    raw=g["raw"].strip();goal=raw if raw in gaps+["ABSTAIN"] else None
    options=[];action=None;action_trace=None
    if goal in gaps:
        options=["TRAIN_"+goal,"TRAIN_JOINT","ABSTAIN"]
        p="Your chosen weakness is "+goal+". Choose one intervention from "+", ".join(options)+". Reply with exactly one allowed label."
        t=native.generate(tk,m,system,p,"GENESIS_ACTION","candidate",12)
        action_trace={"prompt":p,"raw":t["raw"],"output_tokens":t["output_tokens"],"input_tokens":t["input_tokens"]}
        raw_action=t["raw"].strip();action=raw_action if raw_action in options else None
    assert weight_digest()==before
    result={"stage":"R1.1B.0","status":"NATIVE_PROPOSAL_OBSERVED" if goal in gaps and action not in (None,"ABSTAIN") else "NATIVE_ABSTENTION_OR_INVALID","scientific_status":"HOLD",
       "source_run":48136423916,"source_artifact":16203490452,"checkpoint_sha256":sha(checkpoint.read_bytes()),"tensor_digest_before":before,"tensor_digest_after":weight_digest(),
       "diagnostic":summary,"diagnostic_rows":rows,"allowed_goals":gaps+["ABSTAIN"],"goal_trace":{"prompt":prompt,"raw":g["raw"],"input_tokens":g["input_tokens"],"output_tokens":g["output_tokens"]},"selected_goal":goal,"allowed_actions":options,"action_trace":action_trace,"selected_action":action,
       "training_updates":0,"verified_generations":0,"external_llm_calls":0,"paid_api_calls":0,"gs_delta":0,"production_admission":False,
       "limitations":["single inherited shared adapter on Qwen base","developer-defined finite goal and action menu","same-run authored diagnostic, no independent custody","no original inter-organ runtime or durable publisher","no training authorization; generated proposals are inert data"]}
    put(out/"native-decision-report.json",result)
    print("GENESIS_NATIVE_PROBE",json.dumps({k:v for k,v in result.items() if k!="diagnostic_rows"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r15","unity","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
