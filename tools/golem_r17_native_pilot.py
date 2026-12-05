"""Actual CPU neural pilot on a frozen JANUS checkpoint. No API teachers."""
import copy,hashlib,json,random,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from tools.golem_r17_metabolism import *
def main(root,out):
    root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root))
    from janus_model.model import JanusTinyTransformer,JanusModelConfig,ByteTokenizer as T,parameter_count
    from janus_model.checkpoint_admission import preflight,checked_config
    checkpoint=root/"janus_model/checkpoints/promoted.pt"
    assert preflight(checkpoint,expected_sha256=PIN)==PIN
    torch.set_num_threads(2);torch.manual_seed(1717);torch.use_deterministic_algorithms(True)
    obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    base=JanusTinyTransformer(JanusModelConfig.from_dict(checked_config(obj["config"])))
    base.load_state_dict(obj["model_state"],strict=True);base.eval()
    assert parameter_count(base)==446208 and all(bool(p.isfinite().all()) for p in base.parameters())
    j,s,b=new_journal(out/"experience.sqlite")
    def rows(seed,lo,hi,n):
        rng=random.Random(seed); seen=set(); result=[]
        while len(result)<n:
            a,b=rng.randrange(lo,hi),rng.randrange(lo,hi)
            if seed==1718:a=2*(a//2)
            t=task("ru" if len(result)%2 else "en",a,b,"add" if len(result)%4<2 else "lookup")
            k=digest(t)
            if k not in seen:seen.add(k);result.append(t)
        return result
    train=rows(1717,1,35,48);exam=rows(1718,50,95,32)
    assert not {digest(t) for t in train}&{digest(t) for t in exam}
    curriculum=[exchange(j,b,t,oracle(t),oracle(t)) for t in train]
    assert all(curriculum)
    def batch(ts):
        xx=[];yy=[]
        for t in ts:
            pre=T.encode(t["prompt"],bos=True); seq=pre+T.encode(oracle(t)+"\n")
            assert len(seq)<=129
            xx.append(seq[:-1]);yy.append([-100]*(len(pre)-1)+seq[len(pre):])
        n=max(map(len,xx))
        return torch.tensor([x+[0]*(n-len(x)) for x in xx]),torch.tensor([y+[-100]*(n-len(y)) for y in yy])
    # Training-only replay prompts, never the frozen anchor or exam.
    replay=[T.encode(x,bos=True) for x in ("A verified note is a record.","A question can have an answer.","Memory keeps a prior state.","A result can be checked independently.")]
    @torch.no_grad()
    def anchor(m):
        raw=(root/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt").read_bytes()
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()=="63633267137d0130db3c3cde045f91fef895b38f"
        ids=[256]+list(raw); total=0.;count=0
        for i in range(0,len(ids)-1,128):
            seg=ids[i:i+129]; x=torch.tensor([seg[:-1]]);y=torch.tensor(seg[1:])
            z,_=m(x);total+=float(F.cross_entropy(z[0],y,reduction="sum"));count+=len(y)
        return total/count
    @torch.no_grad()
    def evaluate(m):
        m.eval();items={}; groups={"ru":0,"en":0};paired=0
        for t in exam:
            other=task(t["language"],t["a"]+1,t["b"],t["kind"])
            results=[]
            for q in (t,other):
                ids=T.encode(q["prompt"],bos=True);pred=[]
                for _ in range(5):
                    z,_=m(torch.tensor([ids+pred]));n=int(z[0,-1].argmax())
                    if n in (10,257):break
                    pred.append(n)
                answer=T.decode(pred).strip();ok=answer==oracle(q)
                items[digest(q)]=ok;results.append(ok)
            groups[t["language"]]+=int(results[0]);paired+=int(all(results))
        return {"items":items,"first_correct":groups,"paired_both":paired,"anchor_nll":anchor(m)}
    baseline=evaluate(base); results={}
    for name,selective,kl in (("full",False,False),("full_replay",False,True),("selective_replay",True,True)):
        m=copy.deepcopy(base);torch.manual_seed(1717);m.train()
        if selective:
            for k,p in m.named_parameters():p.requires_grad_(k.startswith("blocks.layers.1.") or k.startswith("norm."))
        params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=0.00015)
        rng=random.Random(1717); losses=[]
        for step in range(24):
            x,y=batch(rng.sample(train,8));z,_=m(x)
            loss=F.cross_entropy(z.reshape(-1,258),y.reshape(-1),ignore_index=-100)
            if kl:
                rx=torch.tensor([replay[step%len(replay)]])
                with torch.no_grad():teacher,_=base(rx)
                student,_=m(rx)
                loss=loss+F.kl_div(F.log_softmax(student[0],dim=-1),F.softmax(teacher[0],dim=-1),reduction="batchmean")
            assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
            if step in (0,23):losses.append(float(loss.detach()))
        assert all(bool(p.isfinite().all()) for p in m.parameters())
        score=evaluate(m);gate=retention(baseline,score)
        p=out/(name+".pt");torch.save({"config":m.config.to_dict(),"model_state":m.state_dict()},p)
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        child=j.fork(0,j.state({"checkpoint_sha256":sha}),b,name)
        j.record(child,"retention","SUCCESS" if gate["research_gate"] else "FAILURE",{"score":score,"gate":gate,"checkpoint_sha256":sha})
        before=j.memory();j.restore(child,s,"rollback-"+name);assert j.memory()==before
        results[name]={"score":score,"gate":gate,"weights_sha256":sha,"trainable_parameters":sum(p.numel() for p in params),"loss":losses}
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==PIN
    receipt={"status":"ACTUAL_CPU_SHADOW_TRAINING_NOT_ADMISSION","checkpoint":PIN,"curriculum_sha256":digest(curriculum),"exam_sha256":digest(exam),"steps_per_arm":24,"teacher_source":"DETERMINISTIC_FIXTURE_ONLY","train_rows":len(train),"exam_rows":len(exam),"baseline":baseline,"variants":results,"memory":j.memory(),"live_api_calls":0,"production_changed":False,"external_blind":False,"limitations":"same-run authored test; bilingual short numerical answers only; replay costs extra; journal reference tags all events SIMULATION even for actual recorded CPU outcomes"}
    receipt["receipt_sha256"]=digest(receipt)
    (out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    print("GOLEM_R17 "+json.dumps({"baseline":{k:v for k,v in baseline.items() if k!="items"},"arms":{k:{"gate":v["gate"],"score":{x:y for x,y in v["score"].items() if x!="items"},"weights_sha256":v["weights_sha256"]} for k,v in results.items()},"receipt_sha256":receipt["receipt_sha256"]},sort_keys=True))
if __name__=="__main__":main(*sys.argv[1:])
