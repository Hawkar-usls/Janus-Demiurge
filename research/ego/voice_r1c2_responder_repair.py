"""R1C.2 responder-only contrastive relational repair; no oracle substitution."""
import hashlib,json,random,torch
from pathlib import Path

def repair(ak,tk,agent,source,props,out):
    # Preserve the entire responder and create a separate adapter on the same base.
    agent.load_adapter(str(Path(source)/"adapter/candidate"),adapter_name="repair",is_trainable=True)
    agent.set_adapter("repair")
    named=[(n,p) for n,p in agent.named_parameters() if p.requires_grad]
    assert named and all(".repair." in n and "lora_" in n for n,p in named)
    def digest():
        h=hashlib.sha256()
        for n,p in named:h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=digest()
    # Same question, opposite target truth; distractor can change independently.
    # Only offsets 1,2 used for training; historical 3,4 and fresh 6,7 excluded.
    rows=[]
    for i in range(len(props)):
        for off in (1,2):
            a,b=props[i][0],props[(i+off)%len(props)][0]
            for focus,other in ((a,b),(b,a)):
                for distractor in (False,True):
                    for truth in (False,True):
                        profile={focus:truth,other:distractor} if (i+off)%2 else {other:distractor,focus:truth}
                        rows.append((ak.SYSTEM,ak.ap(profile,ak.qtext(focus)),"YES" if truth else "NO",focus,other,truth,distractor))
    assert len(rows)==192 and sum(r[5] for r in rows)==96
    (out/"train_manifest.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    order=list(range(len(rows)));random.Random(91204).shuffle(order)
    # Preserve paired contrasts in each gradient update: identical question and
    # distractor, opposite fact. Different pair families from both exams.
    pairs=[(i,i+1) for i in range(0,len(rows),2)];random.Random(91204).shuffle(pairs)
    opt=torch.optim.AdamW([p for _,p in named],lr=4e-5)
    agent.train();agent.config.use_cache=False;journal=[]
    for step,inds in enumerate(pairs,1):
        opt.zero_grad(set_to_none=True);losses=[]
        for i in inds:
            system,prompt,target,*_=rows[i]
            x=ak.prefix(tk,system,prompt,ak.IDS[1])
            y=tk(target+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
            ids=torch.cat([x,y],1);labels=torch.cat([torch.full_like(x,-100),y],1)
            loss=agent(input_ids=ids,labels=labels,use_cache=False).loss
            assert torch.isfinite(loss);(loss/2).backward();losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_([p for _,p in named],1.,error_if_nonfinite=True)
        opt.step();journal.append({"step":step,"indices":inds,"loss":sum(losses)/2})
        if step%8==0:print("R1C2_TRAIN "+json.dumps(journal[-1]),flush=True)
    after=digest();assert before!=after
    agent.eval();agent.config.use_cache=True
    agent.save_pretrained(out/"quarantine_responder",selected_adapters=["repair"],safe_serialization=True)
    (out/"training.json").write_text(json.dumps({"before":before,"after":after,"updates":len(journal),"rows":len(rows),"journal":journal,"training_role":ak.IDS[1]},indent=2))
    return after
