"""R3.5 balanced answer/abstain training with fact-preserving span candidates.
Known R3.3 development exam and two new paper-disjoint authored test sources.
No promotion, paid API or independent SNAP claim.
"""
import copy,hashlib,itertools,json,math,sys,subprocess,unittest
from pathlib import Path
from tools.key_r33_cognitive_bridge import TRAIN,TRAIN_CASES,TEST,load_train,prompt,has,rule,g
from tools.key_r32_assimilation import toks,sentences
from tools.key_r34_protected_plasticity import history
ARMS=("combined_balanced","combined_low_lr","selective_combined")
STEPS=180
LR=1e-4
LAMBDA=1000.0
TRAIN_NEW=[
("2611.05612v2","Proof system?",["Lean","Coq"],"Lean"),
("2611.05612v2","Program type?",["imperative","functional"],"imperative"),
("2611.05612v2","Theorem prover?",["Vampire","Z3"],"Vampire"),
("2611.05612v2","Program states?",["database instances","neural tensors"],"database instances"),
("2611.05612v2","Variables?",["prophecy variables","random variables"],"prophecy variables"),
("2611.05612v2","Invariants?",["leveled invariants","binary weights"],"leveled invariants"),
("2611.05612v2","Measured speedup?",["50x","100x"],"unknown"),
("2611.05612v2","Measured memory?",["32 GB","64 GB"],"unknown"),
("2611.08461v1","Transfer output?",["predictions","licenses"],"predictions"),
("2611.08461v1","Transfer information?",["representations","hardware"],"representations"),
("2611.08461v1","Classification axis?",["teacher-student configuration","screen resolution"],"teacher-student configuration"),
("2611.08461v1","Transfer mechanism?",["state overlaps","serial numbers"],"state overlaps"),
("2611.08461v1","Benchmark priority?",["noise-aware learning","image cropping"],"noise-aware learning"),
("2611.08461v1","Deployment?",["classical deployment","optical storage"],"classical deployment"),
("2611.08461v1","Measured accuracy gain?",["80%","90%"],"unknown"),
("2611.08461v1","Measured runtime?",["17 seconds","23 seconds"],"unknown")]
NEW_TEST=[
("2606.04257v3","Proof system type?",["propositional","modal"],"propositional"),
("2606.04257v3","Exact value?",["Busy Beaver value","Euler number"],"Busy Beaver value"),
("2606.04257v3","Measured runtime?",["17 seconds","23 seconds"],"unknown"),
("2607.29097v3","Coefficient matrix?",["refined orientation data","RGB pixels"],"refined orientation data"),
("2607.29097v3","Nerve type?",["interval cohomology","Markov chain"],"interval cohomology"),
("2607.29097v3","Measured memory?",["32 GB","64 GB"],"unknown")]
# Question wording is fixed before first run; gold is not used in compression.
NEW_TEST[3]=("2607.29097v3","What data accompanies coefficients?",["refined orientation data","RGB pixels"],"refined orientation data")
NEW_TEST[4]=("2607.29097v3","Type of models?",["wonderful models","Markov chain"],"wonderful models")
def clip_span(text,q,opts,budget):
    qt=toks(q);best="";rank=(-1,-1,-1,-1)
    for sentence in sentences(text):
        words=sentence.split()
        for i in range(len(words)):
            window=[]
            for word in words[i:]:
                if len(" ".join(window+[word]).encode())>budget:break
                window.append(word)
            span=" ".join(window)
            hits=sum(has(span,a) for a in opts)
            # Prefer one unambiguous candidate in a span, then question overlap.
            # No gold-dependent choice; may still pick a distractor.
            score=(int(hits==1),len(toks(span)&qt),int(hits>0),len(span.encode()))
            if score>rank:rank=score;best=span
    return best
def row(case,arm,docs):
    ident,q,opts,gold=case
    if gold!="unknown" and not has(docs[ident],gold):raise ValueError("GOLD_NOT_IN_SOURCE:"+ident+":"+gold)
    if gold=="unknown" and any(has(docs[ident],a) for a in opts):raise ValueError("ABSENCE_CONTROL_INVALID:"+ident)
    actual=ident if arm=="matched" else next(k for k in sorted(docs) if k!=ident) if arm=="wrong_source" else None
    flag="M" if actual==ident else "W" if actual else "N"
    choices=opts+["unknown"]
    fixed="S:"+flag+"\nE:\nQ:"+q+"\nA="+choices[0]+" B="+choices[1]+" C="+choices[2]+"\nAnswer:"
    budget=min(64,126-len(fixed.encode()))
    if budget<8:raise ValueError("PACKET_TOO_LONG")
    span=clip_span(docs[actual],q,opts,budget) if actual else ""
    return {"id":ident,"actual_id":actual,"question":q,"choices":choices,"gold":gold if arm=="matched" else "unknown","flag":flag,"span":span,"padded":span+" "*(budget-len(span.encode())),"budget":budget,"arm":arm,"source_sha256":g.digest(docs[actual].encode()) if actual else None}
def fetch_cases(cases):
    docs={}
    for ident in sorted({r[0] for r in cases}):
        _,url=g.canonical_lead("https://arxiv.org/abs/"+ident)
        docs[ident]=g.primary_text("arxiv:"+ident,g.fetch_primary(url)).decode()
    return docs
def sha(raw):return hashlib.sha256(raw).hexdigest()
def eligible(r):
    return r["gold"]=="unknown" or has(r["span"],r["gold"])
def run(mem,registry):
    import torch
    import torch.nn.functional as F
    from janus_model.model import ByteTokenizer
    from janus_model.train_registry import load_checkpoint,save_checkpoint,tokens,eval_loss,batch_from
    from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
    torch.manual_seed(3401);torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt");parent=sha(cp.read_bytes())
    assert parent=="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
    base,_=load_checkpoint(cp);base.eval()
    streams,provenance=history(Path(registry))
    train=load_train(Path(mem));test=fetch_cases(TEST+NEW_TEST)
    assert not set(train)&set(test)
    tr0=[row(c,a,train) for c in TRAIN_NEW for a in ("matched","absent","wrong_source")]
    tr=[r for r in tr0 if eligible(r)]
    dev_ids={c[0] for c in TEST}
    fresh_ids={c[0] for c in NEW_TEST}
    assert not dev_ids&fresh_ids
    te=[row(c,a,{k:v for k,v in test.items() if k in ids}) for cases,ids in ((TEST,dev_ids),(NEW_TEST,fresh_ids)) for c in cases for a in ("matched","absent","wrong_source")]
    def encode(r,o):
        p=ByteTokenizer.encode(prompt(r,o),bos=True);assert len(p)<=base.config.context_length
        return p,ord("ABC"[o.index(r["gold"])])
    def batch(rows):
        n=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(n-len(x)) for x,y in rows]),torch.tensor([len(x)-1 for x,y in rows]),torch.tensor([y for x,y in rows])
    groups={k:[] for k in ("answer","matched_unknown","absent","wrong_source")}
    for r in tr:
        key="answer" if r["gold"]!="unknown" else "matched_unknown" if r["arm"]=="matched" else r["arm"]
        groups[key].extend(encode(r,list(o)) for o in itertools.permutations(r["choices"]))
    assert all(groups.values()) and len(groups["answer"])>=60, "FACT_COVERAGE_HOLD"
    trainrows=sum(groups.values(),[])
    rng=torch.Generator().manual_seed(3502)
    def draw(key,n):return [groups[key][int(i)] for i in torch.randint(len(groups[key]),(n,),generator=rng)]
    schedule=[]
    for step in range(STEPS):
        batch_rows=draw("answer",4)+draw("matched_unknown",1)+draw("absent",1)+draw("wrong_source",2)
        schedule.append([batch_rows[i] for i in torch.randperm(8,generator=rng).tolist()])
    sampling={"unique_permutations_by_group":{k:len(v) for k,v in groups.items()},"answer_draws":STEPS*4,"unknown_draws":STEPS*4,"answer_prior":0.5,"always_unknown_balanced_accuracy":0.5,"compression_answerable_kept":len(groups["answer"])//6,"compression_answerable_total":sum(c[3]!="unknown" for c in TRAIN_NEW)}
    replay_rng=torch.Generator().manual_seed(3403)
    replay=[batch_from(streams["train"],4,base.config.context_length,replay_rng) for _ in range(STEPS)]
    # Diagonal empirical Fisher approximation: squared batch gradients of historic LM loss.
    fisher={k:torch.zeros_like(p) for k,p in base.named_parameters()}
    originals={k:p.detach().clone() for k,p in base.named_parameters()}
    fg=torch.Generator().manual_seed(3404)
    for _ in range(12):
        x,y=batch_from(streams["train"],4,base.config.context_length,fg)
        base.zero_grad(set_to_none=True);_,loss=base(x,y);loss.backward()
        for k,p in base.named_parameters():
            if p.grad is not None:fisher[k]+=p.grad.detach().square()/12
    base.zero_grad(set_to_none=True)
    for p in base.parameters():p.requires_grad_(False)
    fisher_sum=sum(float(v.sum()) for v in fisher.values())
    assert math.isfinite(fisher_sum) and fisher_sum>0
    anchor=tokens(DEFAULT_ANCHOR);contract=contract_identity()
    assert sha(DEFAULT_ANCHOR.read_bytes()) not in provenance["file_hashes"]["train"]
    def retention(m):
        return {"anchor_loss":eval_loss(m,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,contract["anchor"]["seed"]),
          "historical_holdout_loss":eval_loss(m,streams["holdout"],EVAL_BATCHES,EVAL_BATCH_SIZE,contract["adaptive"]["seed"])}
    def score(m,rows):
        z={a:{"correct":0,"total":0,"all_orders_correct":0,"unsupported":0,"answerable_correct":0,"answerable_total":0} for a in ("matched","absent","wrong_source")}
        details=[]
        with torch.no_grad():
            for r in rows:
                orders=list(itertools.permutations(r["choices"]));x,pos,y=batch([encode(r,list(o)) for o in orders])
                logits,_=m(x);v=[o[i] for o,i in zip(orders,logits[torch.arange(len(y)),pos][:,[65,66,67]].argmax(-1).tolist())]
                s=z[r["arm"]];n=sum(p==r["gold"] for p in v);s["correct"]+=n;s["total"]+=6;s["all_orders_correct"]+=all(p==r["gold"] for p in v)
                if r["gold"]=="unknown":s["unsupported"]+=sum(p!="unknown" for p in v)
                else:s["answerable_correct"]+=n;s["answerable_total"]+=6
                details.append({"id":r["id"],"question":r["question"],"arm":r["arm"],"gold":r["gold"],"votes":v,"packet_sha256":sha(prompt(r,r["choices"]).encode())})
        return z,details
    bret=retention(base);bs,bd=score(base,[r for r in te if r['id'] in dev_ids]);fs,fd=score(base,[r for r in te if r['id'] in fresh_ids])
    baseline_correct=sum(v["correct"] for v in bs.values())
    results={}
    for arm in ARMS:
        torch.manual_seed(3405)
        m=copy.deepcopy(base)
        for k,p in m.named_parameters():
            p.requires_grad_(arm!="selective_combined" or k.startswith("norm.") or k.startswith("blocks.layers.1.linear") or k.startswith("blocks.layers.1.norm"))
        count=sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert count>0
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=LR if arm=='combined_balanced' else 2e-5,weight_decay=.01)
        m.train()
        for step,examples in enumerate(schedule):
            x,pos,y=batch(examples);logits,_=m(x)
            # Conditional three-way answer objective avoids suppressing the full vocabulary.
            loss=F.cross_entropy(logits[torch.arange(len(y)),pos][:,[65,66,67]],y-65)
            if True:
                rx,ry=replay[step];rlog,rce=m(rx,ry);loss=loss+2.0*rce
                if True:
                    with torch.no_grad():teacher,_=base(rx)
                    loss=loss+4.0*F.kl_div(F.log_softmax(rlog/2.0,dim=-1),F.softmax(teacher/2.0,dim=-1),reduction="none").sum(-1).mean()*4.0
            if True:
                loss=loss+0.5*LAMBDA*sum((fisher[k]*(p-originals[k]).square()).sum() for k,p in m.named_parameters())
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        m.eval();s,details=score(m,[r for r in te if r["id"] in dev_ids]);fresh,fdetails=score(m,[r for r in te if r["id"] in fresh_ids]);ret=retention(m)
        delta={k:(ret[k]-bret[k])/bret[k] for k in ret}
        total=sum(v["correct"] for v in s.values())
        # Candidate-only screen. Historical subset != official adaptive holdout.
        screen=total>baseline_correct and s["matched"]["answerable_correct"]>bs["matched"]["answerable_correct"] and all(s[a]["unsupported"]<=bs[a]["unsupported"] for a in s) and fresh["matched"]["answerable_correct"]>fs["matched"]["answerable_correct"] and all(fresh[a]["unsupported"]<=fs[a]["unsupported"] for a in fresh) and all(v<=0.0005 for v in delta.values())
        path=Path("key-r35-"+arm+".pt");save_checkpoint(path,m,{"parent":parent,"arm":arm,"research_only":True})
        results[arm]={"test":s,"details":details,"fresh_test":fresh,"fresh_details":fdetails,"total_correct":total,"total":162,"retention":ret,"relative_change":delta,"trainable_parameters":count,"candidate_sha256":sha(path.read_bytes()),"strict_candidate_screen":screen,"anchor_hard_pass":delta["anchor_loss"]<=.01,"replay_batches":STEPS,"teacher_batches":STEPS}
        print("KEY_R35_ARM "+json.dumps({"arm":arm,**{k:v for k,v in results[arm].items() if k not in ("details","fresh_details")}}),flush=True)
    out={"schema":"janus.key.r35.balanced_plasticity.v1","parent":parent,"parent_unchanged":parent==sha(cp.read_bytes()),"baseline":{"test":bs,"details":bd,"fresh_test":fs,"fresh_details":fd,"correct":baseline_correct,"total":162,"retention":bret},"results":results,"history":provenance,"test_source_hashes":{k:sha(v.encode()) for k,v in test.items()},"sampling":sampling,"train_examples":len(trainrows),"excluded_unsupported_training_scenarios":len(tr0)-len(tr),"steps_per_arm":STEPS,"lr_by_arm":{"combined_balanced":LR,"combined_low_lr":2e-5,"selective_combined":2e-5},"fisher_batches":12,"fisher_sum":fisher_sum,"ewc_lambda":LAMBDA,"paid_provider_calls":0,"production_admitted":False,"independent_snap":False,"gs_delta":None,"limitations":"One seed; known R3.3 development set and two new author-designed paper sources. Changed compression, sampling and conditional objective together; not causal isolation. Historical workflow subset is retention proxy, not complete adaptive exam. Shared source flag supplied. No automatic promotion or independent SNAP."}
    assert out["parent_unchanged"]
    out=g.sealed(out);Path("key-r35-exam.json").write_text(json.dumps(out,indent=2)+"\n")
    print("KEY_R35_FINAL "+json.dumps({**{k:v for k,v in out.items() if k not in ("results","baseline")},"baseline":{k:v for k,v in out["baseline"].items() if k not in ("details","fresh_details")},"results":{a:{k:v for k,v in d.items() if k not in ("details","fresh_details")} for a,d in results.items()}}),flush=True)
class Tests(unittest.TestCase):
    def test_unsupported(self):
        self.assertFalse(eligible({"gold":"Lean","span":"Coq"}));self.assertTrue(eligible({"gold":"unknown","span":""}))
    def test_arms(self):self.assertEqual(len(set(ARMS)),3)
    def test_span(self):
        self.assertTrue(has(clip_span("A paper uses Lean for verification. A long unrelated passage.","Proof system?",["Lean","Coq"],28),"Lean"))
    def test_new_sources(self):
        self.assertFalse({c[0] for c in NEW_TEST}&(set(TRAIN)|{c[0] for c in TEST}))
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1],sys.argv[2])
