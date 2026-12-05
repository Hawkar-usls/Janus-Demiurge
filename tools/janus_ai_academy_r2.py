"""AI Academy R2: executable curriculum prerequisite graph + first learned skill.
Course outlines are not certificates. Narrow engineering probes allow a practice,
not automatic course mastery. Original neural digit cell is trained from scratch;
composition over unseen longer integers is an explicitly bounded capability.
"""
import copy,hashlib,json,math,random,sys,time,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nimb_r2 import Journal
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.model import ByteTokenizer as T
INDEX="96e1136265a38c709cd5f63c09fb91f69a6ba164"
LEVELS={"L0":"7cf12c70aafbe8cce2ef1448f7613651ac46cea3","L1":"c956ca11ecde7810786f00d943c903a8d26b3678","L2":"eef0230b726e906bc4057aaadfec5b4ae02d4a82","L3":"aa67335b23ebcd0cc8f5402845f2cb98407c991d"}
def sha(d):return hashlib.sha256(json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def read_pin(p,blob):
    raw=Path(p).read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob
    return json.loads(raw)
def curriculum(root):
    root=Path(root);i=read_pin(root/"JANUS-AI-ACADEMY-INDEX.json",INDEX)
    courses={}
    for level,pin in LEVELS.items():
        d=read_pin(root/f"JANUS-AI-ACADEMY-{level}.json",pin)
        for c in d["courses"]:
            assert c["id"] not in courses;courses[c["id"]]={**c,"level":level}
    assert len(courses)==i["counts"]["courses"]==31
    seen=set();visiting=set()
    def visit(k):
        if k in visiting:raise ValueError("prerequisite cycle")
        if k in seen:return
        visiting.add(k)
        for p in courses[k]["prerequisites"]:visit(p)
        visiting.remove(k);seen.add(k)
    for k in courses:visit(k)
    return courses
def available(courses,passed,implemented):
    return [k for k in courses if k in implemented and k not in passed and set(courses[k]["prerequisites"])<=set(passed)]
def py_probe():
    # Narrow executable prerequisite probe, not an examination of the neural model.
    def parse(x):
        d=json.loads(x)
        if type(d) is not dict or set(d)!={"id","values"} or type(d["id"]) is not str or not d["id"] or type(d["values"]) is not list or any(type(v) is not int for v in d["values"]):raise ValueError("invalid typed record")
        return d
    rng=random.Random(510)
    n=0
    for k in range(32):
        d={"id":f"sample-{rng.randrange(100000)}","values":[rng.randrange(-100,100) for _ in range(k%9)]}
        assert parse(json.dumps(d))==d;n+=1
        for bad in ({**d,"values":[True]}, {**d,"id":0}, {**d,"extra":1}, {**d,"values":"2"}):
            try:parse(json.dumps(bad))
            except ValueError:n+=1
            else:raise AssertionError("bad input accepted")
    return {"passed":True,"checks":n,"scope":"authored Python lab; engineering prerequisite only"}
def numpy_probe():
    rng=np.random.default_rng(511);n=0
    for _ in range(32):
        b,i,o=map(int,rng.integers(1,12,3));x=rng.normal(size=(b,i));w=rng.normal(size=(i,o));bias=rng.normal(size=o)
        got=x@w+bias;ref=np.array([[sum(float(x[k,a])*float(w[a,z]) for a in range(i))+bias[z] for z in range(o)] for k in range(b)])
        assert np.allclose(got,ref,atol=1e-10,rtol=1e-10);n+=1
    return {"passed":True,"checks":n,"scope":"authored vectorized layer probe, not neural knowledge"}
def gradient_probe():
    rng=np.random.default_rng(512);n=0;maxerr=0
    for _ in range(12):
        x=rng.normal(size=(3,2));w=rng.normal(size=(2,4))*.2;v=rng.normal(size=(4,1))*.2;y=rng.normal(size=(3,1))
        def loss(w,v):return np.mean((np.tanh(x@w)@v-y)**2)
        h=np.tanh(x@w);d=2*(h@v-y)/len(x);gw=x.T@((d@v.T)*(1-h*h));gv=h.T@d
        for p,g in ((w,gw),(v,gv)):
            for ix in np.ndindex(p.shape):
                old=p[ix];p[ix]=old+1e-5;a=loss(w,v);p[ix]=old-1e-5;b=loss(w,v);p[ix]=old
                e=abs((a-b)/2e-5-g[ix]);maxerr=max(maxerr,e);assert e<1e-6;n+=1
    return {"passed":True,"checks":n,"max_abs_error":maxerr,"scope":"authored two-layer backprop probe, not neural understanding"}
class DigitCell(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(22,96),nn.Tanh(),nn.Linear(96,96),nn.Tanh(),nn.Linear(96,20))
    def forward(self,x):
        a,b,c=x.unbind(-1);z=torch.cat([F.one_hot(a,10),F.one_hot(b,10),F.one_hot(c,2)],-1).float();return self.net(z)
def compose(m,pairs):
    # Alignment and iteration are deterministic; the digit/carry transition is learned.
    a=[str(x)[::-1] for x,y in pairs];b=[str(y)[::-1] for x,y in pairs]
    widths=[max(len(x),len(y)) for x,y in zip(a,b)];carry=torch.zeros(len(pairs),dtype=torch.long);digits=[[] for _ in pairs]
    with torch.no_grad():
        for k in range(max(widths)):
            x=torch.tensor([[int(u[k]) if k<len(u) else 0,int(v[k]) if k<len(v) else 0,int(carry[i])] for i,(u,v) in enumerate(zip(a,b))])
            out=m(x).argmax(-1);nc=out//10
            for i in range(len(pairs)):
                if k<widths[i]:digits[i].append(str(int(out[i]%10)));carry[i]=nc[i]
        return [int((str(int(carry[i]))+"".join(reversed(digits[i]))).lstrip("0") or "0") for i in range(len(pairs))]
def make_pairs(seed,n,min_digits,max_digits):
    rng=random.Random(seed);s=set()
    while len(s)<n:
        d=rng.randrange(min_digits,max_digits+1);e=rng.randrange(1,d+1);s.add((rng.randrange(10**(d-1),10**d),rng.randrange(10**(e-1),10**e)))
    return sorted(s)
def metric(m,pairs):
    pred=compose(m,pairs);ok=[v==a+b for v,(a,b) in zip(pred,pairs)]
    return {"correct":sum(ok),"n":len(pairs),"predictions":pred}
def train_skill(out,j,b):
    torch.manual_seed(512);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    m=DigitCell();base=copy.deepcopy(m);x=torch.tensor([(a,b,c) for a in range(10) for b in range(10) for c in range(2)]);y=x.sum(-1)
    dev=make_pairs(513,256,2,3);exam=make_pairs(514,512,4,8)
    stress=sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    assert not set(dev)&set(exam) and not set(dev)&set(stress) and not set(exam)&set(stress)
    (out/"split_contract.json").write_text(json.dumps({"primitive_train_sha":sha(x.tolist()),"dev_sha":sha(dev),"exam_sha":sha(exam),"stress_sha":sha(stress),"scope":"all 200 digit transitions; novel whole-number sequences, disjoint lengths for dev and exam"},indent=2))
    opt=torch.optim.AdamW(m.parameters(),lr=.012);best=None;weights=None;hist=[];start=time.process_time()
    for step in range(1,601):
        m.train();loss=F.cross_entropy(m(x),y);assert bool(loss.isfinite());opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            m.eval();ds=metric(m,dev)["correct"];tr=int((m(x).argmax(-1)==y).sum());hist.append({"step":step,"dev_correct":ds,"primitive_correct":tr})
            key=(ds,tr)
            if best is None or key>best:best=key;weights=copy.deepcopy(m.state_dict());beststep=step
    m.load_state_dict(weights);m.eval()
    path=out/"learned_digit_cell.pt";torch.save({"schema":"janus.academy.digit_cell.v1","state":m.state_dict(),"selected_step":beststep},path)
    restored=DigitCell();restored.load_state_dict(torch.load(path,weights_only=True)["state"]);restored.eval();assert torch.equal(m(x),restored(x))
    forecast={"source":"dev proportion, not calibrated Tachyon","estimated_accuracy":best[0]/len(dev),"selected_step":beststep,"tachyon":None}
    (out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"forecast","DEFERRED",forecast)
    rows={}
    for k,pairs in (("unseen_long_integers",exam),("carry_chain",stress)):
        old=metric(base,pairs);new=metric(restored,pairs)
        rows[k]={"baseline":old,"trained":new,"symbolic_reference":{"correct":len(pairs),"n":len(pairs)},"lost":sum(a==x+y and z!=x+y for a,z,(x,y) in zip(old["predictions"],new["predictions"],pairs))}
    passed=all(r["trained"]["correct"]==r["trained"]["n"] and r["lost"]==0 for r in rows.values())
    res={"capability":"learned digit addition transition composed over unseen longer integers","parameters":sum(p.numel() for p in m.parameters()),"primitive_training_examples":len(x),"steps":600,"selected_step":beststep,"history":hist,"dev_n":len(dev),"dev_correct":best[0],"forecast":forecast,"rows":rows,"checkpoint_sha256":sha256_file(path),"cpu_seconds":time.process_time()-start,"reload_equal":True,"passed":passed,"scope":"all primitive transitions supervised, novel length composition only; digit alignment and recurrence authored, not free-text parsing or general arithmetic reasoning"}
    return res
def main(root,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);courses=curriculum(root);pin=preflight(PROMOTED)
    j=Journal(out/"experience.sqlite");state=j.state({"checkpoint":pin});b=j.fork(0,state)
    passed={};registry={k:{"course_status":"UNASSESSED","prerequisite_lab":"NOT_RUN","lessons":len(v["lessons"])} for k,v in courses.items()}
    probes={"PY_CS50P":py_probe,"NUMPY":numpy_probe,"3B1B_NN":gradient_probe}
    implemented=set(probes)|{"PYTORCH_BASICS"}
    transitions=[];skill=None
    while True:
        queue=available(courses,passed,implemented)
        if not queue:break
        k=queue[0];j.record(b,"select-"+k,"SUCCESS",{"course":k,"prerequisites":courses[k]["prerequisites"]})
        if k in probes:r=probes[k]()
        else:r=train_skill(out,j,b);skill=r
        registry[k]["prerequisite_lab"]="PASS" if r["passed"] else "FAIL"
        # Full courses need all lesson objectives and separately reviewed evidence.
        registry[k]["course_status"]="PRACTICAL_LAB_PASS__FULL_COURSE_UNASSESSED" if r["passed"] else "LAB_FAILED"
        transitions.append({"course":k,"result":r})
        j.record(b,"lab-"+k,"SUCCESS" if r["passed"] else "FAILURE",{"course":k,"passed":r["passed"],"scope":r["scope"]})
        if not r["passed"]:break
        passed[k]=True
    assert skill is not None and sha256_file(PROMOTED)==pin
    before=j.memory();j.restore(b,state,"rollback");assert j.memory()==before
    # A prerequisite probe can authorize only the bounded next practice.
    # Course completion remains unassessed; no Gear/production admission.
    report={"schema":"janus.ai_academy.r2","index_blob":INDEX,"level_blobs":LEVELS,"checkpoint":pin,"catalog_courses":len(courses),"catalog_lessons":sum(len(v["lessons"]) for v in courses.values()),"implemented_labs":len(implemented),"transitions":transitions,"registry":registry,"passed_practical_labs":sum(v["prerequisite_lab"]=="PASS" for v in registry.values()),"full_courses_completed":0,"learned_capability_pass":skill["passed"],"gear_credit":None,"production_changed":False,"limits":"Authored prerequisite engineering tests, not evidence that native language model studied lessons. Neural skill learned by a new specialist from scratch on exhaustive primitive transition labels; held-out whole-number sequences and carry stress authored, not independent blind. No natural language parser, new native speech or external ranking improvement. Planner executes a fixed implemented lab set, not autonomous course reading or synthesis. No production activation or Gear credit."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    summary=copy.deepcopy(report)
    for t in summary["transitions"]:
        if "rows" in t["result"]:
            for r in t["result"]["rows"].values():
                for k in ("baseline","trained"):r[k].pop("predictions",None)
    print("ACADEMY_R2 "+json.dumps(summary,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
