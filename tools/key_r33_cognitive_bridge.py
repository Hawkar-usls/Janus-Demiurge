"""R3.3: source-span compression, native checkpoint copy training, equal evidence.
Research only. Held-out papers and labels authored by the same experimenter.
No paid API, production mutation, or automatic promotion.
"""
import copy,hashlib,itertools,json,re,sys,unittest
from pathlib import Path
from janus_model import memory_cortex_growth as g
from tools.key_r32_assimilation import TRAIN,TRAIN_CASES,load_train,has,toks,sentences
# Disjoint from R3.2 training AND test sources.
TEST=[
("2611.37552v1","Which proof system has size characterized by games?",["Frege","Hilbert"],"Frege"),
("2611.37552v1","Which generator is mentioned?",["Nisan-Wigderson","Mersenne Twister"],"Nisan-Wigderson"),
("2611.37552v1","Measured runtime?",["17 seconds","23 seconds"],"unknown"),
("2610.02047v1","Which refutations are bounded?",["resolution","tableau"],"resolution"),
("2610.02047v1","What width parameter is used?",["incidence treewidth","pathwidth"],"incidence treewidth"),
("2610.02047v1","Measured memory?",["32 GB","64 GB"],"unknown"),
("2610.16230v1","Which structures on cohomology?",["Hodge","Poisson"],"Hodge"),
("2610.16230v1","Which arrangements?",["coordinate subspace","hyperbolic"],"coordinate subspace"),
("2610.16230v1","Measured speedup?",["10x","100x"],"unknown")]
def fetch_test():
    docs={}
    for ident in sorted({c[0] for c in TEST}):
        _,url=g.canonical_lead("https://arxiv.org/abs/"+ident)
        docs[ident]=g.primary_text("arxiv:"+ident,g.fetch_primary(url)).decode()
    return docs
def clip_span(text,q,opts,budget):
    """Extract a contiguous, normalized source span, no generated assertions.
    Candidate strings and question are inputs, not reference labels.
    Scan windows around question and candidate terms, score query overlap.
    """
    if budget<1:return ""
    qt=toks(q);best="";rank=(-1,-1,-1)
    for s in sentences(text):
        # ASCII transliteration by dropping non-ASCII is not evidence-preserving.
        # Instead skip windows that exceed the actual UTF-8 budget.
        words=s.split()
        for i in range(len(words)):
            out=[]
            for w in words[i:]:
                if len(" ".join(out+[w]).encode())>budget:break
                out.append(w)
            span=" ".join(out)
            hits=sum(has(span,a) for a in opts)
            score=(len(toks(span)&qt),hits,len(span.encode()))
            if score>rank:best=span;rank=score
    return best
def row(case,arm,docs):
    ident,q,opts,gold=case
    if gold!="unknown" and not has(docs[ident],gold):raise ValueError("GOLD_NOT_IN_SOURCE:"+ident+":"+gold)
    if gold=="unknown" and any(has(docs[ident],a) for a in opts):raise ValueError("ABSENCE_CONTROL_INVALID:"+ident)
    actual=ident if arm=="matched" else next(k for k in sorted(docs) if k!=ident) if arm=="wrong_source" else None
    # All methods get source match flag as part of the identical packet.
    flag="M" if actual==ident else "W" if actual else "N"
    choices=opts+["unknown"]
    # Equal byte budget across arms and all permutations, no silent truncation.
    fixed="S:"+flag+"\nE:\nQ:"+q+"\nA="+choices[0]+" B="+choices[1]+" C="+choices[2]+"\nAnswer:"
    budget=min(48,126-len(fixed.encode()))
    if budget<8:raise ValueError("PACKET_TOO_LONG")
    span=clip_span(docs[actual],q,opts,budget) if actual else ""
    padded=span+" "*(budget-len(span.encode()))
    return {"id":ident,"actual_id":actual,"question":q,"choices":choices,"gold":gold if arm=="matched" else "unknown","flag":flag,"span":span,"padded":padded,"budget":budget,"arm":arm,"source_sha256":g.digest(docs[actual].encode()) if actual else None}
def prompt(r,order):
    return "S:"+r["flag"]+"\nE:"+r["padded"]+"\nQ:"+r["question"]+"\n"+" ".join(k+"="+v for k,v in zip("ABC",order))+"\nAnswer:"
def rule(r):
    if r["flag"]!="M":return "unknown"
    candidates=[a for a in r["choices"][:-1] if has(r["span"],a)]
    return candidates[0] if len(candidates)==1 and toks(r["span"])&toks(r["question"]) else "unknown"
def run(root):
    import torch
    from janus_model.model import ByteTokenizer
    from janus_model.train_registry import load_checkpoint,save_checkpoint,tokens,eval_loss
    from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
    torch.manual_seed(3301);torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt");base_sha=hashlib.sha256(cp.read_bytes()).hexdigest()
    base,_=load_checkpoint(cp);base.eval();candidate=copy.deepcopy(base)
    train=load_train(Path(root));test=fetch_test()
    assert not set(train)&set(test)
    tr=[row(c,a,train) for c in TRAIN_CASES for a in ("matched","absent","wrong_source")]
    # Hold the test source data away from the optimizer.
    te=[row(c,a,test) for c in TEST for a in ("matched","absent","wrong_source")]
    def encode(r,order):
        p=ByteTokenizer.encode(prompt(r,order),bos=True)
        if len(p)>base.config.context_length:raise ValueError("CONTEXT_OVERFLOW")
        return p,ord("ABC"[order.index(r["gold"])])
    training=[encode(r,list(o)) for r in tr for o in itertools.permutations(r["choices"])]
    def batch(rows):
        width=max(len(x) for x,_ in rows)
        t=torch.tensor([x+[0]*(width-len(x)) for x,_ in rows],dtype=torch.long)
        return t,torch.tensor([len(x)-1 for x,_ in rows]),torch.tensor([y for _,y in rows])
    rng=torch.Generator().manual_seed(3302)
    # Full native candidate copy, training only supervised answer positions.
    opt=torch.optim.AdamW(candidate.parameters(),lr=1e-4,weight_decay=.01)
    candidate.train()
    for step in range(180):
        selected=[training[int(i)] for i in torch.randint(len(training),(8,),generator=rng)]
        x,positions,y=batch(selected);logits,_=candidate(x)
        loss=torch.nn.functional.cross_entropy(logits[torch.arange(len(y)),positions],y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.0);opt.step()
    candidate.eval()
    def evaluate(rows):
        report={a:{"cases":0,"base_correct":0,"candidate_correct":0,"total":0,"base_all_orders_correct":0,"candidate_all_orders_correct":0,"rule_correct":0,"candidate_unsupported":0,"base_unsupported":0,"gold_in_packet":0} for a in ("matched","absent","wrong_source")}
        details=[]
        with torch.no_grad():
            for r in rows:
                orders=list(itertools.permutations(r["choices"]))
                x,pos,y=batch([encode(r,list(o)) for o in orders])
                predictions=[]
                for m in (base,candidate):
                    logits,_=m(x);scores=logits[torch.arange(len(y)),pos][:,[65,66,67]]
                    predictions.append([o[i] for o,i in zip(orders,scores.argmax(-1).tolist())])
                b,c=predictions;gold=r["gold"];z=report[r["arm"]];z["cases"]+=1;z["total"]+=6
                for name,v in (("base",b),("candidate",c)):
                    z[name+"_correct"]+=sum(p==gold for p in v);z[name+"_all_orders_correct"]+=all(p==gold for p in v);z[name+"_unsupported"]+=sum(p!="unknown" for p in v) if gold=="unknown" else 0
                rp=rule(r);z["rule_correct"]+=rp==gold;z["gold_in_packet"]+=gold=="unknown" or has(r["span"],gold)
                details.append({**{k:v for k,v in r.items() if k not in ("padded","span")},"span_sha256":g.digest(r["span"].encode()),"span_bytes":len(r["span"].encode()),"base_votes":b,"candidate_votes":c,"rule":rp})
        return report,details
    train_scores,_=evaluate(tr);test_scores,details=evaluate(te)
    anchor=tokens(DEFAULT_ANCHOR);contract=contract_identity()
    seed=contract["anchor"]["seed"]
    before=eval_loss(base,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,seed);after=eval_loss(candidate,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,seed)
    # No adaptive registry holdout or independent SNAP: no production admission even if positive.
    save_checkpoint("key-r33-candidate.pt",candidate,{"parent":base_sha,"research_only":True})
    out={"schema":"janus.key.r33.cognitive_assimilation.v1","parent_checkpoint":base_sha,"parent_file_unchanged":base_sha==hashlib.sha256(cp.read_bytes()).hexdigest(),"candidate_sha256":hashlib.sha256(Path("key-r33-candidate.pt").read_bytes()).hexdigest(),"train_steps":180,"train_examples":len(training),"train_sources":TRAIN,"test_sources":{i:g.digest(t.encode()) for i,t in test.items()},"train":train_scores,"test":test_scores,"details":details,"anchor":{"baseline_loss":before,"candidate_loss":after,"relative_change":(after-before)/before,"hard_nonregression":after<=before*(1+contract["anchor"]["regression_tolerance_fraction"]),"contract_sha256":contract["contract_sha256"]},"paid_provider_calls":0,"production_admitted":False,"active_memory_modified":False,"independent_snap":False,"gs_delta":None,"limitations":"Author-designed questions and source identities; compression is lexical and may omit facts, no arbitrary full-corpus reasoning; equal compact evidence packet for both native models and rule, but rule uses explicit source flag; no adaptive retention exam or independent SNAP."}
    assert out["parent_file_unchanged"]
    out=g.sealed(out);Path("key-r33-exam.json").write_text(json.dumps(out,indent=2)+"\n")
    print("KEY_R33_METRICS "+json.dumps({k:v for k,v in out.items() if k!="details"}))
class Tests(unittest.TestCase):
    def test_span(self):
        s=clip_span("A theorem uses Lean for proof checking.","Which proof?",["Lean","Coq"],32)
        self.assertIn(s,"A theorem uses Lean for proof checking.");self.assertLessEqual(len(s.encode()),32)
    def test_wrong_source(self):
        self.assertEqual(rule({"flag":"W","choices":["Lean","Coq","unknown"],"span":"Lean proof","question":"Which proof?"}),"unknown")
    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&{c[0] for c in TEST})
    def test_packet(self):
        r=row(("a","Which proof?",["Lean","Coq"],"Lean"),"matched",{"a":"Lean proof."})
        self.assertEqual(len({len(prompt(r,o).encode()) for o in itertools.permutations(r["choices"])}),1)
        self.assertLessEqual(len(prompt(r,r["choices"]).encode())+2,128)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1])
