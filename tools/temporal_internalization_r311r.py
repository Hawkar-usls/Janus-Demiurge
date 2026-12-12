"""R3.11R: inspect original NIMB-restored models, no optimizer updates.
Historical source-bound tasks only; perturbations are diagnostic, not training rows.
"""
import json,math,os,re,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions import nimb_transduction_custody as custody
from janus_model.train_registry import load_checkpoint,sha256_file
from janus_model.model import ByteTokenizer
ROOT=Path("runtime/internalization-r311r")
ARMS=("PARENT","RULE","SHAM","CONTROL")
ARCHIVE="fb58e1a34efff491801c81841c2fcfa5dc726820"
def need(ok,why):
    if not ok:raise ValueError(why)
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def main():
    import sys,torch
    from torch.nn import functional as F
    root=Path(sys.argv[1]);torch.set_num_threads(2)
    restored=custody.verify(root)
    need(restored["prediction_reproduction"] is True,"RESTORE_PARITY")
    dest=root/custody.DEST
    p,o=custody.validate(dest)
    # The old split is frozen historical data, not a fresh blind examination.
    plan=t.seal({"schema":"janus.epistemic_internalization.r311r.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"archive_commit":ARCHIVE,"source_plan_sha256":p["sha256"],"source_observation_sha256":o["sha256"],"restore_sha256":restored["sha256"],"train_ids":[q["id"] for q in p["train"]],"test_ids":[q["id"] for q in p["test"]],"ridge_lambda":1.0,"feature_modes":["LAST_MEAN","LAST_DIFFERENCE","NUMBER_MEAN"],"mask_policy":"replace ASCII digits in the two numeric fields with spaces; matched-length text-letter mask in non-answer portion; no label on masked input","gradient_policy":"compare original paired CE and position-invariant semantic logistic gradients on original train tasks; no optimizer","authority":False,"gs_delta":0})
    write("plan.json",plan)
    print("R311R_FROZEN",plan["sha256"],flush=True)
    def parts(prompt):
        m=re.search(r"Loss ([0-9.eE+-]+), maximum ([0-9.eE+-]+)\.",prompt)
        need(m is not None,"NUMERIC_FIELDS")
        digits=[i for j in (1,2) for i in range(*m.span(j)) if prompt[i].isdigit()]
        # Match count, preserve answer mapping and byte positions.
        letters=[i for i in range(prompt.index("Within limit?")) if prompt[i].isascii() and prompt[i].isalpha() and i not in range(m.start(1),m.end(1)) and i not in range(m.start(2),m.end(2))]
        letters+= [i for i in range(prompt.index("Within limit?"),prompt.index("A=")) if prompt[i].isascii() and prompt[i].isalpha()]
        need(0<len(digits)<=len(letters),"MATCHED_MASK")
        return digits,letters[:len(digits)]
    def mask(prompt,idx):
        return "".join(" " if i in idx else c for i,c in enumerate(prompt))
    def forward(model,prompt,features=False):
        x=torch.tensor([ByteTokenizer.encode(prompt,bos=True)],dtype=torch.long)
        need(x.shape[1]<=model.config.context_length,"CONTEXT")
        saved=[]
        hook=model.norm.register_forward_hook(lambda mod,inp,out:saved.append(out)) if features else None
        try:logits,_=model(x)
        finally:
            if hook:hook.remove()
        diff=logits[0,-1,65]-logits[0,-1,66]
        if not features:return diff
        ids,_=parts(prompt);h=saved[0][0]
        return diff,h[-1].detach().double(),h[[i+1 for i in ids]].mean(0).detach().double()
    def score_rows(model,rows,perturb=False):
        ds=[];features={k:[] for k in plan["feature_modes"]};ms=[]
        with torch.inference_mode():
            for q in rows:
                a,b=[forward(model,x,True) for x in q["prompts"]]
                d0,d1=float(a[0]),float(b[0]);semantic=(d0-d1)/2;bias=(d0+d1)/2
                ds.append({"id":q["id"],"yes":q["expected_within_limit"],"semantic_yes_margin":semantic,"letter_bias":bias,"strict":(semantic if q["expected_within_limit"] else -semantic)>abs(bias)})
                for k,v in (("LAST_MEAN",(a[1]+b[1])/2),("LAST_DIFFERENCE",(a[1]-b[1])/2),("NUMBER_MEAN",(a[2]+b[2])/2)):features[k].append(v)
                if perturb:
                    vals={}
                    for name,j in (("NUMERIC_MASK",0),("TEXT_MASK",1)):
                        y=[float(forward(model,mask(x,parts(x)[j]))) for x in q["prompts"]]
                        vals[name]=abs((y[0]-y[1])/2-semantic)
                    ms.append({"id":q["id"],**vals})
        return ds,{k:torch.stack(v).clone() for k,v in features.items()},ms
    def ridge(x,y,z):
        # Fit on historical TRAIN only, no hyperparameter tuning or test labels.
        mean=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(1e-5)
        x=(x-mean)/scale;z=(z-mean)/scale
        x=x/math.sqrt(x.shape[1]);z=z/math.sqrt(z.shape[1])
        target=y-y.mean()
        w=torch.linalg.solve(x@x.T+torch.eye(len(x),dtype=x.dtype),target)
        return (z@x.T@w+y.mean()).tolist()
    def grad_diagnostic(model,rows):
        # Eval mode disables dropout. Gradients observed, never applied.
        model.eval();params=tuple(model.parameters());ce=[];sem=[];bias=[]
        for q in rows:
            d0,d1=[forward(model,x) for x in q["prompts"]]
            sign=1. if q["expected_within_limit"] else -1.
            ce.append((F.softplus(-sign*d0)+F.softplus(sign*d1))/2)
            sem.append(F.softplus(-sign*(d0-d1)/2))
            bias.append(((d0+d1)/2).square())
        objectives=[torch.stack(v).mean() for v in (ce,sem,bias)]
        grads=[]
        for i,v in enumerate(objectives):
            g=torch.autograd.grad(v,params,retain_graph=i<2,allow_unused=False)
            grads.append(torch.cat([x.detach().reshape(-1).double() for x in g]))
        def cosine(a,b):
            den=float(a.norm()*b.norm())
            return float(a.dot(b))/den if den>0 else None
        return {"losses":dict(zip(("original_ce","semantic_contrast","position_bias_squared"),map(lambda x:float(x.detach()),objectives))),"gradient_norms":[float(g.norm()) for g in grads],"ce_vs_semantic_cosine":cosine(grads[0],grads[1]),"ce_vs_position_cosine":cosine(grads[0],grads[2]),"semantic_vs_position_cosine":cosine(grads[1],grads[2]),"gradient_updates":0}
    def summarize(rows):
        return {"strict":sum(q["strict"] for q in rows),"semantic_correct":sum((q["semantic_yes_margin"]>0)==q["yes"] and q["semantic_yes_margin"]!=0 for q in rows),"mean_abs_letter_bias":sum(abs(q["letter_bias"]) for q in rows)/len(rows),"mean_abs_semantic_margin":sum(abs(q["semantic_yes_margin"]) for q in rows)/len(rows),"mean_letter_bias":sum(q["letter_bias"] for q in rows)/len(rows)}
    result={};start=time.monotonic_ns()
    for arm in ARMS:
        path=dest/("parent.pt" if arm=="PARENT" else arm.lower()+"-candidate.pt")
        expected=restored["restored"][arm]["sha256"]
        model,_=load_checkpoint(path,expected_sha256=expected);model.eval()
        train,xf,_=score_rows(model,p["train"])
        test,zf,masks=score_rows(model,p["test"],True)
        y=torch.tensor([1. if q["yes"] else -1. for q in train],dtype=torch.double)
        probes={}
        for k in plan["feature_modes"]:
            vals=ridge(xf[k],y,zf[k])
            probes[k]={"correct":sum((v>0)==q["yes"] and v!=0 for v,q in zip(vals,test)),"scores":vals,"scope":"fitted auxiliary ridge, not native ability"}
        result[arm]={"train_summary":summarize(train),"test_summary":summarize(test),"test_rows":test,"ridge_probes":probes,"mask_rows":masks,"mean_abs_semantic_shift":{k:sum(q[k] for q in masks)/len(masks) for k in ("NUMERIC_MASK","TEXT_MASK")},"gradient_diagnostic":grad_diagnostic(model,p["train"]),"sha256":expected}
        need(sha256_file(path)==expected,"CHECKPOINT_MUTATED")
        print("R311R_ARM",arm,json.dumps({k:v for k,v in result[arm].items() if k not in ("test_rows","mask_rows","ridge_probes")},sort_keys=True),flush=True)
    out=t.seal({"schema":"janus.epistemic_internalization.r311r.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"arms":result,"historical_train_tasks":len(p["train"]),"historical_test_tasks":len(p["test"]),"train_majority_test_correct":sum(not q["expected_within_limit"] for q in p["test"]),"gradient_updates":0,"elapsed_ns":time.monotonic_ns()-start,"confirmed_capability":None,"authority":False,"gs_delta":0,"scope":"historical diagnostic; ridge fit is auxiliary readout, not proof of native understanding; masking is out-of-distribution perturbation, not causal proof of attention; gradient similarity is local, not learning benefit"})
    write("observation.json",out)
    print("R311R_RESULT",json.dumps({"sha256":out["sha256"],"arms":{a:{"strict":r["test_summary"]["strict"],"semantic":r["test_summary"]["semantic_correct"],"probes":{k:v["correct"] for k,v in r["ridge_probes"].items()}} for a,r in result.items()},"gradient_updates":0},sort_keys=True),flush=True)
if __name__=="__main__":main()
