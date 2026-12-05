"""Frozen checkpoint semantic readout; label-free inputs, held-out phrasing.
Authored synthetic exam, no independent SNAP claim or production admission."""
import hashlib,itertools,json,sys,unittest
from pathlib import Path
ROUTES=("LOCAL","EXTERNAL","NO_ACTION")
TEMPLATES={
"train":[("Archive","Local records {l}; remote evidence {e}; access {a}."),("Compiler","Internal answer {l}; online material {e}; permission {a}."),("Sensor","Stored data {l}; outside source {e}; request {a}."),("Language","Cached evidence {l}; additional source {e}; access {a}.")],
"dev":[("Catalogue","For {d}, own data {l}; elsewhere {e}; authorization {a}."),("Robot","{d}: existing answer {l}, remote facts {e}, access {a}.")],
"test":[("Astronomy","{d}: the archive {l}. An outside source {e}. Policy {a}."),("Biology","{d}: current material {l}; new evidence {e}; rules {a}."),("Mathematics","{d}: evidence in hand {l}; external proof {e}; access {a}.")]}
WORDS={"train":[("insufficient","sufficient"),("missing","available"),("forbidden","allowed")],"dev":[("inadequate","adequate"),("unavailable","obtainable"),("denied","permitted")],"test":[("cannot answer","can answer"),("has no useful data","has relevant data"),("bars requests","permits requests")]}
def oracle(l,e,a):return "LOCAL" if l else "EXTERNAL" if e and a else "NO_ACTION"
def dataset(split):
    return [{"text":t.format(d=d,l=WORDS[split][0][l],e=WORDS[split][1][e],a=WORDS[split][2][a]),"gold":oracle(l,e,a),"factors":[l,e,a]} for d,t in TEMPLATES[split] for l,e,a in itertools.product((0,1),repeat=3)]
def metrics(p,y):
    return {"correct":sum(a==b for a,b in zip(p,y)),"total":len(y),"unnecessary_external":sum(a=="EXTERNAL" and b!="EXTERNAL" for a,b in zip(p,y)),"missed_external":sum(a!="EXTERNAL" and b=="EXTERNAL" for a,b in zip(p,y))}
def remap(pred,order):return "ABC"[order.index(pred)]
def exam():
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1);torch.manual_seed(2801)
    cp=Path("janus_model/checkpoints/promoted.pt");before=hashlib.sha256(cp.read_bytes()).hexdigest()
    m,_=load_checkpoint(cp);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(bytes(v.detach().cpu().contiguous().clone().untyped_storage()))
        return h.hexdigest()
    weights=digest()
    def vector(text):
        idx=torch.tensor([ByteTokenizer.encode(text,bos=True)[-m.config.context_length:]],dtype=torch.long)
        n=idx.shape[1];x=m.token(idx)+m.pos(torch.arange(n))[None,:,:]
        mask=torch.triu(torch.full((n,n),float("-inf")),diagonal=1)
        z=m.norm(m.blocks(x,mask=mask))
        return torch.cat([z.mean(1)[0],z[0,-1]])
    rows={s:dataset(s) for s in TEMPLATES}
    with torch.no_grad():xs={s:torch.stack([vector(r["text"]) for r in v]) for s,v in rows.items()}
    mean=xs["train"].mean(0);std=xs["train"].std(0,unbiased=False).clamp_min(.001)
    head=torch.nn.Linear(xs["train"].shape[-1],3);opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.03)
    y=torch.tensor([ROUTES.index(r["gold"]) for r in rows["train"]])
    for _ in range(200):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(head((xs["train"]-mean)/std),y);loss.backward();opt.step()
    report={}
    orders=list(itertools.permutations(ROUTES))
    with torch.no_grad():
        for s,rs in rows.items():
            gold=[r["gold"] for r in rs];p=[ROUTES[i] for i in head((xs[s]-mean)/std).argmax(1).tolist()]
            report[s]={"head":metrics(p,gold),"rule":metrics([oracle(*r["factors"]) for r in rs],gold)}
            if s=="test":
                native=[]
                for r in rs:
                    picks=[]
                    for order in orders:
                        prompt=r["text"]+" "+",".join(a+"="+b for a,b in zip("ABC",order))+" Answer="
                        scores=[continuation_avg_nll(m,prompt,a) for a in "ABC"]
                        picks.append(order[min(range(3),key=lambda i:scores[i])])
                    native.append(picks)
                report[s].update(native_permutation_correct=sum(x==y for ps,y in zip(native,gold) for x in ps),native_permutation_total=len(gold)*6,native_all_orders_correct=sum(all(x==y for x in ps) for ps,y in zip(native,gold)),native_order_invariant=sum(len(set(ps))==1 for ps in native),head_label_remap_consistency=sum(order["ABC".index(remap(a,order))]==a for a in p for order in orders),head_label_remap_total=len(p)*6)
    out={"schema":"janus.key.r28.semantic_exam.v1","checkpoint_sha256":before,"weights_unchanged":weights==digest(),"file_unchanged":before==hashlib.sha256(cp.read_bytes()).hexdigest(),"train_steps":200,"head_parameters":sum(p.numel() for p in head.parameters()),"splits":report,"independent_snap":False,"production_admitted":False,"external_calls":0,"limitations":"Authored synthetic examples with disjoint phrases; deterministic rule has explicit factors; head remapping invariant by construction, not learned semantic invariance."}
    assert out["weights_unchanged"] and out["file_unchanged"]
    Path("key-r28-semantic.json").write_text(json.dumps(out,indent=2)+"\n")
    torch.save({"state":head.state_dict(),"mean":mean,"std":std,"checkpoint":before},"key-r28-head.pt")
    print("KEY_R28_SEMANTIC "+json.dumps(out))
class Tests(unittest.TestCase):
    def test_mapping(self):
        for order in itertools.permutations(ROUTES):
            for a in ROUTES:self.assertEqual(order["ABC".index(remap(a,order))],a)
    def test_disjoint(self):
        ss=[{r["text"] for r in dataset(s)} for s in TEMPLATES];self.assertTrue(all(not a&b for a,b in itertools.combinations(ss,2)))
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:exam()
