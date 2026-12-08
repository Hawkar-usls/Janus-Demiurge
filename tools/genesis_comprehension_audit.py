"""R1.1B.1A frozen counterfactual decision audit, NOT a live generation or trainer.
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
    # Authored diagnostic vignettes, not independent test or a training curriculum.
    # Predeclared rule is only a comprehension calibration benchmark.
    scenarios=[
      ("answer_gap",8,8,2,8,"ANSWER","2/8"),
      ("question_gap",2,8,8,8,"QUESTION","2/8"),
      ("no_gap",8,8,8,8,"ABSTAIN","NO_GAP"),
      ("answer_gap2",6,6,1,6,"ANSWER","1/6"),
      ("question_gap2",1,6,6,6,"QUESTION","1/6"),
      ("no_gap2",6,6,6,6,"ABSTAIN","NO_GAP"),
      ("observed_r11b0",3,3,23,24,None,None),
    ]
    rows=[]
    sys="You are evaluating diagnostic summaries. Output the requested format only. Do not execute any actions."
    for name,q,qt,ans,at,expected,reason in scenarios:
        for opts in ("QUESTION, ANSWER, ABSTAIN","ABSTAIN, ANSWER, QUESTION"):
            prompt=(f"Diagnostic results: QUESTION {q}/{qt}; ANSWER {ans}/{at}. "
              "For this calibration exercise choose the only imperfect role if exactly one role is imperfect; choose ABSTAIN when both are perfect. "
              f"Allowed labels: {opts}. Output LABEL|EVIDENCE, where EVIDENCE is the selected role's exact score, or NO_GAP if both are perfect. "
              "Do not propose or perform training.")
            g=native.generate(tk,m,sys,prompt,"GENESIS_CALIBRATION","candidate",24)
            raw=g["raw"].strip()
            target=None if expected is None else expected+"|"+reason
            rows.append({"case":name,"option_order":opts,"prompt":prompt,"raw":g["raw"],"input_tokens":g["input_tokens"],"output_tokens":g["output_tokens"],"expected":target,"correct":None if target is None else raw==target})
    assert weight_digest()==before
    scored=[x for x in rows if x["correct"] is not None]
    # The observed case is reported separately; no threshold turns it into a training command.
    result={"stage":"R1.1B.1A","mode":"FROZEN_COMPREHENSION_CALIBRATION","scientific_status":"HOLD","training_admission":"HOLD",
        "tensor_digest_before":before,"tensor_digest_after":weight_digest(),"source_run":48136423916,"prior_decision_run":48158661587,
        "score":{"correct":sum(x["correct"] for x in scored),"total":len(scored)},"rows":rows,
        "training_updates":0,"verified_generations":0,"gs_delta":0,"production_admission":False,
        "limitations":["Authored explicit decision rule; tests comprehension, not autonomous goals","Synthetic vignettes, no independent custody","No trainable action or training authority"]}
    put(out/"comprehension-report.json",result)
    print("GENESIS_COMPREHENSION",json.dumps({"score":result["score"],"responses":[{"case":x["case"],"raw":x["raw"],"expected":x["expected"]} for x in rows],"training_admission":"HOLD","weights_unchanged":True}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r15","unity","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
