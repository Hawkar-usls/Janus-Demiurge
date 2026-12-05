"""KEY R3.2: source-bound candidate scorer, not a native weight promotion.
Train only on two previous KEY sources. Evaluate three separate papers fetched
from their official arXiv records. All gold labels are authored; no independent SNAP.
"""
import hashlib,json,re,sys,unittest,math,itertools
from pathlib import Path
from janus_model import memory_cortex_growth as g
TRAIN={
"2611.05612v2":"6b2218376216776d082f7825a6d04a6b01dc52935424872ff83d0bd0055a2225",
"2611.08461v1":"e77d45a4b88db8f5d189fff5986d420f726a4bc0a4901ab357560184a7ced2cf"}
# Each question refers only to the designated source. No unsupported numerical claims.
TRAIN_CASES=[
("2611.05612v2","Which proof system certifies reasoning?",["Lean","Coq"],"Lean"),
("2611.05612v2","Which programs are relational?",["imperative","functional"],"imperative"),
("2611.05612v2","Which theorem prover checks verification conditions?",["Vampire","Z3"],"Vampire"),
("2611.05612v2","What kind of program states?",["database instances","neural tensors"],"database instances"),
("2611.05612v2","What speedup was measured?",["50x","100x"],"unknown"),
("2611.08461v1","What does knowledge distillation transfer?",["predictions","licenses"],"predictions"),
("2611.08461v1","What supervisory information is transferred?",["representations","hardware"],"representations"),
("2611.08461v1","What is one classification axis?",["teacher-student configuration","screen resolution"],"teacher-student configuration"),
("2611.08461v1","What supports different transfer mechanisms?",["state overlaps","serial numbers"],"state overlaps"),
("2611.08461v1","What accuracy gain was measured?",["80%","90%"],"unknown")]
TEST_CASES=[
("2604.04830v3","What class contains a language with exponential circuit complexity?",["E","PSPACE"],"E"),
("2604.04830v3","What size circuits are required?",["exponential","quadratic"],"exponential"),
("2604.04830v3","How many seconds did the algorithm run?",["17 seconds","23 seconds"],"unknown"),
("2610.29690v1","What degree is the counterexample?",["two","three"],"two"),
("2610.29690v1","What type of arrangement gives a counterexample?",["A_5","B_7"],"A_5"),
("2610.29690v1","How much memory was used?",["32 GB","64 GB"],"unknown"),
("2611.07507v1","What type of boundary divisor is used?",["simple normal crossings","smooth cubic"],"simple normal crossings"),
("2611.07507v1","What model of subspace arrangements is mentioned?",["De Concini-Procesi","Markov chain"],"De Concini-Procesi"),
("2611.07507v1","What measured speedup is reported?",["10x","100x"],"unknown")]
STOP=set("which what how does did the a an is are was were of in to for from and or with kind type used one gives mentioned contains much many".split())
def toks(s):
    return set(re.findall(r"[a-z0-9_]+",s.lower()))-STOP
def normalize(s):
    return " ".join(re.sub(r"[-–—]+","-",s.replace("$","")).split())
def has(s,a):
    # Exact candidate boundaries, not substring leakage.
    return bool(re.search(r"(?<![a-z0-9_])"+re.escape(normalize(a))+r"(?![a-z0-9_])",normalize(s),re.I))
def sentences(text):
    return [normalize(x) for x in re.split(r"(?<=[.!?])\s+|\n+",text) if x.strip()]
def feature_rows(q,options,text):
    ss=sentences(text);qt=toks(q)
    def overlap(s):return len(toks(s)&qt)/max(1,len(qt))
    out=[]
    for a in options:
        matches=[s for s in ss if has(s,a)]
        best=max(matches,key=overlap,default="")
        # No gold labels or option position in this representation.
        out.append([float(bool(matches)),max((overlap(s) for s in matches),default=0.0),
                    min(1.0,len(matches)/3),float(bool(best) and any(has(best,b) for b in options if b!=a)),
                    max((overlap(s) for s in ss),default=0.0),0.0])
    strongest=max((r[1] for r in out),default=0.0)
    out.append([float(not any(r[0] for r in out)),1-strongest,0.0,0.0,strongest,1.0])
    return out
def rule(rows):
    # General extractive rule, no per-question answers.
    ranked=sorted(range(len(rows)-1),key=lambda i:rows[i][1],reverse=True)
    first=ranked[0];second=ranked[1]
    return first if rows[first][0] and rows[first][1]>0 and rows[first][1]>rows[second][1] else len(rows)-1
def load_train(root):
    result={}
    for ident,h in TRAIN.items():
        path=root/"data/memory-cortex/objects"/h[:2]/(h[2:]+".txt")
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError("TRAIN_SOURCE_HASH")
        result[ident]=raw.decode()
    return result
def load_test():
    result={}
    for ident in sorted({r[0] for r in TEST_CASES}):
        _,url=g.canonical_lead("https://arxiv.org/abs/"+ident)
        raw=g.fetch_primary(url)
        text=g.primary_text("arxiv:"+ident,raw)
        result[ident]=text.decode()
    return result
def labels(case,text):
    ident,q,opts,gold=case
    if gold!="unknown" and not has(text,gold):raise ValueError("GOLD_NOT_IN_SOURCE:"+ident+":"+gold)
    if gold=="unknown" and any(has(text,a) for a in opts):raise ValueError("ABSENCE_CONTROL_INVALID:"+ident)
def examples(cases,docs):
    out=[]
    for case in cases:
        ident,q,opts,gold=case;labels(case,docs[ident])
        out.append((case,"matched",docs[ident],gold))
        out.append((case,"absent","","unknown"))
        # Source identity is known. These are negative-context tests, not scientific refutations.
        other=next(k for k in docs if k!=ident)
        out.append((case,"wrong_source",docs[other],"unknown"))
    return out
def run(root):
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1);torch.manual_seed(3201)
    cp=Path("janus_model/checkpoints/promoted.pt");before=hashlib.sha256(cp.read_bytes()).hexdigest()
    m,_=load_checkpoint(cp);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    train=load_train(Path(root));test=load_test()
    assert not set(train)&set(test)
    tr=examples(TRAIN_CASES,train);te=examples(TEST_CASES,test)
    def rows(ex):
        case,arm,txt,gold=ex;ident,q,opts,_=case
        return feature_rows(q,opts,txt)
    x=torch.tensor([rows(e) for e in tr],dtype=torch.float32)
    y=torch.tensor([(e[0][2]+["unknown"]).index(e[3]) for e in tr])
    # Shared scoring network: permutation-equivariant by construction.
    head=torch.nn.Sequential(torch.nn.Linear(6,16),torch.nn.Tanh(),torch.nn.Linear(16,1))
    opt=torch.optim.AdamW(head.parameters(),lr=.015,weight_decay=.03)
    for _ in range(200):
        loss=torch.nn.functional.cross_entropy(head(x).squeeze(-1),y)
        opt.zero_grad();loss.backward();opt.step()
    def evaluate(exs,native=False):
        report={a:{"cases":0,"head_correct":0,"rule_correct":0,"head_unsupported":0,"native_correct":0,"native_total":0,"native_all_orders_correct":0,"head_order_consistent":0} for a in ("matched","absent","wrong_source")}
        details=[]
        with torch.no_grad():
            for ex in exs:
                case,arm,txt,gold=ex;ident,q,opts,_=case
                choices=opts+["unknown"];f=rows(ex);t=torch.tensor(f,dtype=torch.float32)
                p=choices[int(head(t).squeeze(-1).argmax())]
                ctrl=choices[rule(f)]
                r=report[arm];r["cases"]+=1;r["head_correct"]+=p==gold;r["rule_correct"]+=ctrl==gold;r["head_unsupported"]+=gold=="unknown" and p!="unknown"
                for perm in itertools.permutations(range(3)):
                    z=choices[perm[int(head(t[list(perm)]).squeeze(-1).argmax())]]
                    r["head_order_consistent"]+=z==p
                if native:
                    # Same bounded excerpt and question across native option permutations.
                    ss=sentences(txt);qt=toks(q)
                    evidence=max(ss,key=lambda s:len(toks(s)&qt),default="")
                    # Fixed prefix budget; byte-safe truncation, not an oracle span.
                    evidence=evidence.encode()[:38].decode(errors="ignore")
                    votes=[]
                    for order in itertools.permutations(choices):
                        prompt="E:"+evidence+"\n"+q+" "+" ".join(k+"="+v for k,v in zip("ABC",order))+"\nA:"
                        # Never silently trim the question/options.
                        while len(prompt.encode())+2>m.config.context_length and evidence:
                            evidence=evidence[:-1];prompt="E:"+evidence+"\n"+q+" "+" ".join(k+"="+v for k,v in zip("ABC",order))+"\nA:"
                        if len(prompt.encode())+2>m.config.context_length:raise ValueError("NATIVE_CONTEXT")
                        scores=[continuation_avg_nll(m,prompt,k) for k in "ABC"]
                        votes.append(order[min(range(3),key=lambda j:scores[j])])
                    r["native_correct"]+=sum(v==gold for v in votes);r["native_total"]+=len(votes);r["native_all_orders_correct"]+=all(v==gold for v in votes)
                details.append({"id":ident,"q":q,"arm":arm,"gold":gold,"head":p,"rule":ctrl,"features":f})
        return report,details
    training,_=evaluate(tr);heldout,details=evaluate(te,True)
    receipt={"schema":"janus.key.r32.assimilation.v1","train_source_hashes":TRAIN,"test_source_hashes":{i:g.digest(t.encode()) for i,t in test.items()},"train":training,"test":heldout,"details":details,"train_steps":200,"head_parameters":sum(p.numel() for p in head.parameters()),"checkpoint_sha256":before,"checkpoint_unchanged":before==hashlib.sha256(cp.read_bytes()).hexdigest(),"native_weights_frozen":True,"paid_provider_calls":0,"active_memory_modified":False,"independent_snap":False,"gs_delta":None,"limitations":"Author-generated extractive questions, two training and three held-out real sources, feature-based neural readout not native checkpoint learning; shared candidate score permutation invariant by construction except ties; native baseline receives bounded 38-byte retrieved excerpt, readout has full abstract lexical features, so not equal-information comparison; rule and head share inputs. No scientific validity or general intelligence claim."}
    assert receipt["checkpoint_unchanged"]
    receipt=g.sealed(receipt)
    Path("key-r32-exam.json").write_text(json.dumps(receipt,indent=2)+"\n")
    torch.save({"state":head.state_dict(),"train_hashes":TRAIN,"features":"r32_lexical_6","checkpoint":before},"key-r32-head.pt")
    print("KEY_R32_METRICS "+json.dumps({k:v for k,v in receipt.items() if k!="details"}))
class Tests(unittest.TestCase):
    def test_boundaries(self):
        self.assertFalse(has("theorem","E"));self.assertTrue(has("class E","E"))
    def test_rule(self):
        self.assertEqual(rule(feature_rows("Which prover checks conditions?",["Vampire","Coq"],"Vampire checks conditions.")),0)
        self.assertEqual(rule(feature_rows("Which prover?",["Vampire","Coq"],"Unrelated")),2)
    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&{c[0] for c in TEST_CASES})
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1])
