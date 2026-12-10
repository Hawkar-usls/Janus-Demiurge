"""Controlled real gradient updates on pinned JANUS parent; one teacher record.
Local/teacher labels are intentionally matched if equivalent. No new provider calls.
"""
import copy,hashlib,json,os,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from research.mcp_orchestrator.r2.train_worker import LanguageRoute,PARENT,make_batch,make_rows,encode,T
from tools.beacon_external_receiver import check,seal
from tools.key_intelligence_per_credit_r36b3 import assess
from nimb_r2 import Journal

OUT=Path("assimilation")
def write(p,d): p.write_text(json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
def canonical(d): return json.dumps(d,sort_keys=True,separators=(",",":"))
def td(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def result(xs):return {"sum":sum(xs),"product":__import__("math").prod(xs),"count_even":sum(x%2==0 for x in xs)}
def row(xs,expected,variant=False):
    prompt=("Q: Sum, product, even count of "+str(xs)+". JSON.\nA:" if variant else "Q: JSON sum, product, count_even for "+str(xs)+".\nA:")
    return {"prompt":prompt,"expected":canonical(expected),"group":"structure","lang":"en"}
def setup():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True);torch.manual_seed(3604)
    model,_=load_checkpoint(PROMOTED,PARENT)
    return LanguageRoute(model,"linear")
def source():
    b=json.loads(Path("evidence/beacon/key-r36a1-beacon.json").read_text())
    assert b["sha256"]=="82a811adefc745a547bb756ffb194c615b72c97d1afe009fe50892f8ef61649f"
    r=check(b)["candidate"]
    assert r["run_id"]=="48581164937" and r["correctness"]=="PASS" and r["ai_credits_billing_verified"] is None
    raw=r["safe_response"];assert hashlib.sha256(raw.encode()).hexdigest()==r["response_sha256"]
    import re
    m=re.fullmatch(r'\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*',raw,re.S)
    teacher=json.loads(m.group(1) if m else raw)
    assert teacher==result([3,7,4,2])
    return b,teacher
def train():
    OUT.mkdir(exist_ok=False);b,teacher=source()
    base=setup();parent=td(base.base);initial=td(base.adapter)
    assert sha256_file(PROMOTED)==PARENT
    pool=make_rows("train");replay=random.Random(3604).sample(pool,24)
    local=row([3,7,4,2],result([3,7,4,2]));external=row([3,7,4,2],teacher)
    assert local==external
    plan=seal({"schema":"janus.key.r36b4.train_plan","source_beacon_sha256":b["sha256"],"parent":PARENT,"parent_tensor_sha256":parent,"initial_adapter":initial,"teacher_examples":1,"local_examples":1,"teacher_local_canonical_equal":True,"prompt_rewritten_for_context":True,"steps_per_arm":48,"batch_size":4,"replay_count":24,"train_prompt_sha256":hashlib.sha256(local["prompt"].encode()).hexdigest(),"run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"]})
    write(OUT/"plan.json",plan)
    arms={}
    for name,example in (("B",local),("C",external)):
        model=setup();assert td(model.adapter)==initial and td(model.base)==parent
        opt=torch.optim.AdamW(model.adapter.parameters(),lr=.002,foreach=False,fused=False)
        model.train();rows=[example]+replay;rng=random.Random(3605);losses=[];start=time.process_time()
        for step in range(48):
            x,y=make_batch(rows,[0]+[rng.randrange(1,len(rows)) for _ in range(3)],True)
            opt.zero_grad(set_to_none=True);_,loss=model(x,y);assert torch.isfinite(loss)
            loss.backward();opt.step();losses.append(float(loss.detach()))
        digest=td(model.adapter);assert digest!=initial and td(model.base)==parent
        p=OUT/(name+".pt");torch.save(model.adapter.state_dict(),p)
        arms[name]={"tensor_sha256":digest,"file_sha256":sha256_file(p),"loss_first":losses[0],"loss_last":losses[-1],"loss_trace":losses,"optimizer_updates":48,"cpu_seconds":time.process_time()-start}
    assert arms["B"]["tensor_sha256"]==arms["C"]["tensor_sha256"] and arms["B"]["loss_trace"]==arms["C"]["loss_trace"]
    assert sha256_file(PROMOTED)==PARENT
    report=seal({"schema":"janus.key.r36b4.train","plan_sha256":plan["sha256"],"parent_tensor_sha256":parent,"arms":arms,"matched_supervision":True,"external_model_calls":0,"production_authority":False})
    write(OUT/"train.json",report);print(json.dumps(report,sort_keys=True))
@torch.no_grad()
def evaluate(m,rs):
    m.eval();out=[]
    for r in rs:
        p,a=encode(r);seq=torch.tensor([p+a]);z,_=m(seq[:,:-1])
        loss=float(F.cross_entropy(z[0,len(p)-1:],seq[0,len(p):]))
        gen=[]
        for _ in range(min(72,m.config.context_length-len(p))):
            z,_=m(torch.tensor([p+gen]));v=int(z[0,-1].argmax())
            if v in (T.EOS,10):break
            gen.append(v)
        raw=T.decode(gen).strip()
        if r["group"]=="structure":
            try: ok=json.loads(raw)==json.loads(r["expected"])
            except (ValueError,TypeError):ok=False
        else:ok=raw.casefold().rstrip(".").strip()==r["expected"].casefold()
        out.append({"correct":ok,"nll":loss,"response":raw})
    return out
def exam():
    b,teacher=source()
    plan0=json.loads((OUT/"plan.json").read_text());p=check(plan0);t0=json.loads((OUT/"train.json").read_text());t=check(t0)
    assert t["plan_sha256"]==plan0["sha256"] and p["run"]==os.environ["GITHUB_RUN_ID"] and p["commit"]==os.environ["GITHUB_SHA"] and p["source_beacon_sha256"]==b["sha256"]
    xs=[[1,2,3,4],[2,3,4,5],[1,3,5,7],[2,4,6,8],[3,4,5,6],[1,1,2,3],[4,4,5,5],[0,2,5,7],[2,6,1,3],[3,5,7,9],[6,2,4,1],[1,4,7,8]]
    assert [3,7,4,2] not in xs
    fresh=[row(x,result(x),True) for x in xs]
    old=make_rows("test")[::6][:12]
    seen={x["prompt"] for x in make_rows("train")}|{row([3,7,4,2],teacher)["prompt"]}
    assert not seen&{x["prompt"] for x in fresh+old}
    rs=fresh+old
    assert len(rs)==24
    model=setup();assert td(model.base)==p["parent_tensor_sha256"] and td(model.adapter)==p["initial_adapter"]
    scores={"A":evaluate(model,rs)}
    for name in ("B","C"):
        fp=OUT/(name+".pt")
        assert sha256_file(fp)==t["arms"][name]["file_sha256"]
        model.adapter.load_state_dict(torch.load(fp,map_location="cpu",weights_only=True),strict=True)
        assert td(model.adapter)==t["arms"][name]["tensor_sha256"]
        scores[name]=evaluate(model,rs)
    assert scores["B"]==scores["C"] and td(model.base)==p["parent_tensor_sha256"] and sha256_file(PROMOTED)==PARENT
    pairs=[{"id":str(i),"kind":"transfer" if i<len(fresh) else "retention","parent":scores["A"][i]["correct"],"local":scores["B"][i]["correct"],"teacher":scores["C"][i]["correct"]} for i in range(len(rs))]
    ipc=assess(pairs)
    assert ipc["measurements"]["incremental_gain_count"]==0 and ipc["verified_intelligence_per_credit"] is None
    j=Journal(OUT/"nimb.sqlite")
    parent=j.state({"parent":PARENT,"tensor":p["parent_tensor_sha256"]});root=j.fork(0,parent)
    child=j.state({"candidate":t["arms"]["C"]["tensor_sha256"],"file":t["arms"]["C"]["file_sha256"],"train_receipt":t0["sha256"],"admission":"HOLD"})
    fork=j.fork(0,child,root,nonce=p["run"]);rollback=j.restore(fork,parent,"rollback")
    assert Journal(OUT/"nimb.sqlite").state({"parent":PARENT,"tensor":p["parent_tensor_sha256"]})==parent
    report=seal({"schema":"janus.key.r36b4.exam","train_receipt":t0["sha256"],"pairs":pairs,"scores":{k:{"fresh_correct":sum(x["correct"] for x in v[:12]),"retained_correct":sum(x["correct"] for x in v[12:]),"mean_nll":sum(x["nll"] for x in v)/len(v)} for k,v in scores.items()},"ipc":ipc,"parent_unchanged":True,"teacher_local_equal_weights_and_outputs":True,"new_provider_calls":0,"billing_verified":False,"nimb":{"root":root,"candidate":fork,"rollback":rollback},"independent_snap":False,"production_authority":False,"gs_delta":0})
    write(OUT/"exam.json",report);print(json.dumps(report,sort_keys=True))
if __name__=="__main__":{"train":train,"exam":exam}[sys.argv[1]]()
