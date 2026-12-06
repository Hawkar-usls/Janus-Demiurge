"""R3.6: open extractive QA, answer-token training, protected gradient ablation.
No answer candidates or reference labels supplied to inference/compression.
R3.3/R3.5 sources are known development sources, not independent SNAP.
"""
import copy,hashlib,json,math,re,sys,unittest
from pathlib import Path
from tools.key_r35_balanced_plasticity import TRAIN,TRAIN_NEW,TEST,NEW_TEST,load_train,fetch_cases,g
from tools.key_r32_assimilation import toks,sentences,has,normalize
from tools.key_r34_protected_plasticity import history
ARMS=("protected_sum","gradient_immunity")
STEPS=180
LR=5e-5
ANSWER_LIMIT=40
# Query-only retrieval. The longer cues describe the relation, not its answer.
TRAIN_QUESTIONS=[
("2611.05612v2","Which system certifies reasoning?", "Lean"),
("2611.05612v2","What type of relational programs?", "imperative"),
("2611.05612v2","Which theorem prover checks verification conditions?", "Vampire"),
("2611.05612v2","What are program states?", "database instances"),
("2611.05612v2","What variables support inductive arguments?", "prophecy variables"),
("2611.05612v2","What invariants support inductive arguments?", "leveled invariants"),
("2611.05612v2","Measured speedup?", "unknown"),
("2611.05612v2","Measured memory?", "unknown"),
("2611.08461v1","What output does distillation transfer?", "predictions"),
("2611.08461v1","What internal information does distillation transfer?", "representations"),
("2611.08461v1","Which configuration is a classification axis?", "teacher-student configuration"),
("2611.08461v1","What overlaps support transfer mechanisms?", "state overlaps"),
("2611.08461v1","Which learning is a benchmarking priority?", "noise-aware learning"),
("2611.08461v1","What deployment uses quantum-derived supervision?", "classical deployment"),
("2611.08461v1","Measured accuracy gain?", "unknown"),
("2611.08461v1","Measured runtime?", "unknown")]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def clip(text,q,budget):
    # Query-only, no candidate options. Deterministic normalized contiguous span.
    qt=toks(q);best="";rank=(-1,-1)
    for sentence in sentences(text):
        words=sentence.split()
        for i in range(len(words)):
            window=[]
            for w in words[i:]:
                if len(" ".join(window+[w]).encode())>budget:break
                window.append(w)
            s=" ".join(window)
            score=(len(qt&toks(s)),len(s.encode()))
            if score>rank:rank=score;best=s
    return best
def make(ident,q,gold,arm,docs):
    # Preflight source identity and reference presence. Not a proof of semantics.
    if gold!="unknown" and not has(docs[ident],gold):raise ValueError("GOLD_NOT_IN_SOURCE:"+ident+":"+gold)
    actual=ident if arm=="matched" else next(k for k in sorted(docs) if k!=ident) if arm=="wrong_source" else None
    flag="M" if actual==ident else "W" if actual else "N"
    # Reserve exactly 40 bytes for generation; never truncate input/answer.
    fixed="S:"+flag+"\nE:\nQ:"+q+"\nA:"
    budget=min(64,128-1-ANSWER_LIMIT-len(fixed.encode()))
    if budget<12:raise ValueError("PROMPT_BUDGET")
    s=clip(docs[actual],q,budget) if actual else ""
    p="S:"+flag+"\nE:"+s+"\nQ:"+q+"\nA:"
    ref=gold if arm=="matched" else "unknown"
    return {"id":ident,"actual_id":actual,"q":q,"gold":ref,"arm":arm,"span":s,"prompt":p,
            "source_sha256":sha(docs[actual].encode()) if actual else None,
            "coverage":ref=="unknown" or has(s,ref)}
def norm_answer(s):return normalize(s.strip()).casefold()
def run(mem,registry):
    import torch
    import torch.nn.functional as F
    from janus_model.model import ByteTokenizer
    from janus_model.train_registry import load_checkpoint,save_checkpoint,tokens,eval_loss,batch_from
    from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
    torch.manual_seed(3601);torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt");parent=sha(cp.read_bytes())
    assert parent=="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
    base,_=load_checkpoint(cp);base.eval()
    streams,provenance=history(Path(registry))
    train=load_train(Path(mem));test=fetch_cases(TEST+NEW_TEST)
    assert not set(train)&set(test)
    # Use known development papers in a new free-answer format; no options in prompt.
    test_cases=[(i,q,a) for i,q,_,a in TEST+NEW_TEST]
    # Shorten queries whose length would crowd out the fixed generation window.
    qshort={
      "Which proof system has size characterized by games?":"Which proof system?",
      "Which generator is mentioned?":"Which generator?",
      "Which refutations are bounded?":"Which refutations?",
      "What width parameter is used?":"Which width parameter?",
      "Which structures on cohomology?":"Which cohomology structures?",
    }
    test_cases=[(i,qshort.get(q,q),a) for i,q,a in test_cases]
    tr0=[make(i,q,a,arm,train) for i,q,a in TRAIN_QUESTIONS for arm in ("matched","absent","wrong_source")]
    te=[]
    for cases in (test_cases[:len(TEST)],test_cases[len(TEST):]):
        ids={c[0] for c in cases};docs={k:v for k,v in test.items() if k in ids}
        te.extend(make(i,q,a,arm,docs) for i,q,a in cases for arm in ("matched","absent","wrong_source"))
    # Separate unsupported matched examples instead of teaching guesses.
    pos=[r for r in tr0 if r["gold"]!="unknown" and r["coverage"]]
    neg={a:[r for r in tr0 if r["gold"]=="unknown" and r["arm"]==a] for a in ("matched","absent","wrong_source")}
    assert len(pos)>=4 and all(neg.values()),"FACT_COVERAGE_HOLD"
    def encode(r):
        p=ByteTokenizer.encode(r["prompt"],bos=True)
        a=ByteTokenizer.encode(r["gold"],eos=True)
        assert len(p)+len(a)<=128 and len(a)<=ANSWER_LIMIT
        x=(p+a)[:-1];y=[-100]*(len(p)-1)+a
        assert len(x)==len(y)
        return x,y
    def batch(rs):
        enc=[encode(r) for r in rs];n=max(len(x) for x,y in enc)
        return torch.tensor([x+[0]*(n-len(x)) for x,y in enc]),torch.tensor([y+[-100]*(n-len(y)) for x,y in enc])
    rng=torch.Generator().manual_seed(3602)
    def draw(rows,n):return [rows[int(i)] for i in torch.randint(len(rows),(n,),generator=rng)]
    schedule=[batch(draw(pos,4)+draw(neg["matched"],1)+draw(neg["absent"],1)+draw(neg["wrong_source"],2)) for _ in range(STEPS)]
    replay_rng=torch.Generator().manual_seed(3403)
    replay=[batch_from(streams["train"],4,base.config.context_length,replay_rng) for _ in range(STEPS)]
    fisher={k:torch.zeros_like(p) for k,p in base.named_parameters()}
    original={k:p.detach().clone() for k,p in base.named_parameters()}
    fg=torch.Generator().manual_seed(3404)
    for _ in range(12):
        x,y=batch_from(streams["train"],4,base.config.context_length,fg)
        base.zero_grad(set_to_none=True);_,loss=base(x,y);loss.backward()
        for k,p in base.named_parameters():
            if p.grad is not None:fisher[k]+=p.grad.detach().square()/12
    base.zero_grad(set_to_none=True)
    for p in base.parameters():p.requires_grad_(False)
    anchor=tokens(DEFAULT_ANCHOR);contract=contract_identity()
    assert sha(DEFAULT_ANCHOR.read_bytes()) not in provenance["file_hashes"]["train"]
    def retention(m):
        return {"anchor_loss":eval_loss(m,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,contract["anchor"]["seed"]),"historical_holdout_loss":eval_loss(m,streams["holdout"],EVAL_BATCHES,EVAL_BATCH_SIZE,contract["adaptive"]["seed"])}
    @torch.no_grad()
    def generate(m,r):
        seq=ByteTokenizer.encode(r["prompt"],bos=True);out=[]
        for _ in range(ANSWER_LIMIT):
            if len(seq)>128:raise ValueError("GENERATION_CONTEXT")
            logits,_=m(torch.tensor([seq]))
            v=int(logits[0,-1].argmax())
            if v in (ByteTokenizer.EOS,10,13):break
            out.append(v);seq.append(v)
        return ByteTokenizer.decode(out)
    def evaluate(m,rows):
        z={a:{"total":0,"exact":0,"answerable":0,"answerable_exact":0,"unknown":0,"unknown_exact":0,"false_abstain":0,"unsupported":0,"evidence_coverage":0,"grounded_exact":0} for a in ("matched","absent","wrong_source")}
        details=[]
        for r in rows:
            v=generate(m,r);gold=r["gold"];exact=norm_answer(v)==norm_answer(gold);s=z[r["arm"]]
            s["total"]+=1;s["exact"]+=exact
            if gold=="unknown":
                s["unknown"]+=1;s["unknown_exact"]+=exact;s["unsupported"]+=not exact
            else:
                s["answerable"]+=1;s["answerable_exact"]+=exact;s["false_abstain"]+=norm_answer(v)=="unknown";s["evidence_coverage"]+=r["coverage"];s["grounded_exact"]+=exact and r["coverage"]
            details.append({"id":r["id"],"actual_id":r["actual_id"],"q":r["q"],"gold":gold,"arm":r["arm"],"output":v,"source_sha256":r["source_sha256"],"span_sha256":sha(r["span"].encode()),"span_bytes":len(r["span"].encode()),"coverage":r["coverage"],"exact":exact})
        return z,details
    baseline,bd=evaluate(base,te);bret=retention(base)
    results={}
    for arm in ARMS:
        torch.manual_seed(3605);m=copy.deepcopy(base)
        for p in m.parameters():p.requires_grad_(True)
        named=list(m.named_parameters());params=[p for k,p in named]
        opt=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
        conflicts=0;projected=0;post_negative=0;dot_total=0.0
        m.train()
        for step,(x,y) in enumerate(schedule):
            logits,_=m(x);task=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100)
            rx,ry=replay[step];rlog,rce=m(rx,ry)
            with torch.no_grad():teacher,_=base(rx)
            kl=F.kl_div(F.log_softmax(rlog/2,dim=-1),F.softmax(teacher/2,dim=-1),reduction="none").sum(-1).mean()*4
            protect=2*rce+4*kl+500*sum((fisher[k]*(p-original[k]).square()).sum() for k,p in named)
            tg=torch.autograd.grad(task,params);pg=torch.autograd.grad(protect,params)
            dot=sum((a*b).sum() for a,b in zip(tg,pg));norm=sum((b*b).sum() for b in pg)
            dv=float(dot);nv=float(norm);assert math.isfinite(dv) and math.isfinite(nv)
            dot_total+=dv
            if dv<0:conflicts+=1
            if arm=="gradient_immunity" and dv<0 and nv>1e-12:
                tg=tuple(a-dot/norm*b for a,b in zip(tg,pg));projected+=1
            after=sum((a*b).sum() for a,b in zip(tg,pg))
            if float(after)<-1e-5:post_negative+=1
            opt.zero_grad(set_to_none=True)
            for p,a,b in zip(params,tg,pg):p.grad=(a+b).detach()
            torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
        m.eval();scores,details=evaluate(m,te);ret=retention(m)
        changes={k:(ret[k]-bret[k])/bret[k] for k in ret}
        candidate_path=Path("key-r36-"+arm+".pt")
        save_checkpoint(candidate_path,m,{"parent":parent,"arm":arm,"research_only":True})
        screen=scores["matched"]["grounded_exact"]>baseline["matched"]["grounded_exact"] and all(scores[a]["unsupported"]<=baseline[a]["unsupported"] for a in scores) and all(v<=.0005 for v in changes.values())
        results[arm]={"test":scores,"details":details,"retention":ret,"relative_change":changes,"gradient_conflicts":conflicts,"projected":projected,"post_projection_negative":post_negative,"task_protection_dot_mean":dot_total/STEPS,"strict_candidate_screen":screen,"candidate_sha256":sha(candidate_path.read_bytes())}
        print("KEY_R36_ARM "+json.dumps({"arm":arm,**{k:v for k,v in results[arm].items() if k!="details"}}),flush=True)
    out={"schema":"janus.key.r36.semantic_grounding.v1","parent":parent,"parent_unchanged":parent==sha(cp.read_bytes()),"training":{"answerable_covered":len(pos),"answerable_total":sum(a!="unknown" for i,q,a in TRAIN_QUESTIONS),"negative_cases":{k:len(v) for k,v in neg.items()},"steps_per_arm":STEPS,"answer_draws":4*STEPS,"unknown_draws":4*STEPS,"lr":LR},"history":provenance,"test_source_hashes":{k:sha(v.encode()) for k,v in test.items()},"baseline":{"test":baseline,"details":bd,"retention":bret},"results":results,"paid_provider_calls":0,"production_admitted":False,"independent_snap":False,"gs_delta":None,"limitations":"Author-created extractive QA; previously examined sources reused in new format. Exact match is strict lexical not semantic judge. Source identity flag supplied, query-only extraction may miss facts, no external teacher; projection is first-order gradient correction not guaranteed nonregression under AdamW. Historical subset not complete adaptive exam."}
    assert out["parent_unchanged"]
    out=g.sealed(out);Path("key-r36-exam.json").write_text(json.dumps(out,indent=2)+"\n")
    print("KEY_R36_FINAL "+json.dumps({**{k:v for k,v in out.items() if k not in ("baseline","results")},"baseline":{k:v for k,v in out["baseline"].items() if k!="details"},"results":{a:{k:v for k,v in d.items() if k!="details"} for a,d in results.items()}}),flush=True)
class Tests(unittest.TestCase):
    def test_no_options(self):
        r=make("a","Which proof system?","Lean","matched",{"a":"Lean is a proof system."})
        self.assertNotIn("Coq",r["prompt"]);self.assertNotIn("A=",r["prompt"])
        self.assertTrue(r["coverage"]);self.assertLessEqual(len(r["prompt"].encode())+41,128)
    def test_wrong_source(self):
        r=make("a","Which proof system?","Lean","wrong_source",{"a":"Lean proof system.","b":"Coq proof system."})
        self.assertEqual(r["gold"],"unknown");self.assertEqual(r["actual_id"],"b")
    def test_clip_label_independent(self):
        self.assertEqual(clip("One proof system is Lean.","Which proof system?",30),"One proof system is Lean.")
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1],sys.argv[2])
