"""KEY R2.7 bounded resource-decision exam; frozen JANUS + calibrated readout.
Author-generated structured scenarios, disjoint scenario templates by split.
No external providers, no checkpoint mutation, no operational admission.
"""
import hashlib,itertools,json,math,random,sys,unittest
from pathlib import Path
ROUTES=("NO_ACTION","LOCAL","EXTERNAL")
# Each split has distinct domain nouns; factors are deliberately explicit.
DOMAINS={"train":["weather station","proof archive","image corpus","language exercise"],
         "dev":["particle catalogue","robot log"],
         "test":["astronomy register","compiler report","medical bibliography","sensor calibration"]}
TEMPLATES={
"train":"Task: {domain}. Local evidence: {local}. External evidence: {external}. Authorization: {auth}.",
"dev":"For {domain}, available internally: {local}; obtainable remotely: {external}; permission: {auth}.",
"test":"Review {domain}: on-device material is {local}; provider material is {external}; access is {auth}."}
def oracle(l,e,a):
    return "LOCAL" if l else "EXTERNAL" if e and a else "NO_ACTION"
def dataset(split):
    rows=[]
    for domain in DOMAINS[split]:
        for l,e,a in itertools.product((False,True),repeat=3):
            # Explicit availability rather than real-world assertion.
            text=TEMPLATES[split].format(domain=domain,local="sufficient" if l else "insufficient",external="relevant" if e else "unavailable",auth="permitted" if a else "denied")
            rows.append({"text":text,"gold":oracle(l,e,a),"factors":[l,e,a]})
    return rows
def scores_for(model,rows,scorer):
    results=[]
    for r in rows:
        orders=[ROUTES,tuple(reversed(ROUTES))]
        values=[]
        for order in orders:
            p="JANUS RESOURCE DECISION|"+r["text"]+" Options: "+", ".join(order)+"|NEXT="
            s=[float(scorer(model,p,x)) for x in ROUTES]
            if any(not math.isfinite(v) for v in s):raise ValueError("nonfinite scores")
            values.append(s)
        results.append(values)
    return results
def metrics(pred,gold):
    cm={x:{y:0 for y in ROUTES} for x in ROUTES}
    for y,p in zip(gold,pred):cm[y][p]+=1
    return {"correct":sum(a==b for a,b in zip(pred,gold)),"total":len(gold),"confusion":cm,
      "external_recall":cm["EXTERNAL"]["EXTERNAL"]/max(1,sum(cm["EXTERNAL"].values())),
      "unnecessary_external":sum(cm[x]["EXTERNAL"] for x in ROUTES if x!="EXTERNAL"),
      "class_recall":{x:cm[x][x]/max(1,sum(cm[x].values())) for x in ROUTES}}
def choose(s):
    return ROUTES[min(range(3),key=lambda i:s[i])]
def features(scores):
    # Only actual checkpoint NLL; no labels, explicit factor fields or oracle features.
    m=[sum(v[i] for v in scores)/len(scores) for i in range(3)]
    z=sum(m)/3
    return [x-z for x in m]+[scores[0][i]-scores[1][i] for i in range(3)]
def exam():
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1);torch.manual_seed(2701)
    cp=Path("janus_model/checkpoints/promoted.pt");before=hashlib.sha256(cp.read_bytes()).hexdigest()
    model,_=load_checkpoint(cp);model.eval()
    def state_digest():
        h=hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(bytes(v.detach().cpu().contiguous().clone().untyped_storage()))
        return h.hexdigest()
    weights_before=state_digest()
    splits={s:dataset(s) for s in DOMAINS}
    with torch.no_grad():all_scores={s:scores_for(model,r,continuation_avg_nll) for s,r in splits.items()}
    def tensors(s):
        return torch.tensor([features(v) for v in all_scores[s]],dtype=torch.float32),torch.tensor([ROUTES.index(r["gold"]) for r in splits[s]])
    x,y=tensors("train");mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-4)
    head=torch.nn.Linear(6,3);opt=torch.optim.AdamW(head.parameters(),lr=0.03,weight_decay=0.01)
    for _ in range(160):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(head((x-mean)/std),y);loss.backward();opt.step()
    report={}
    for s,rows in splits.items():
        gold=[r["gold"] for r in rows]; raw=all_scores[s]
        p=[choose(v[0]) for v in raw];rev=[choose(v[1]) for v in raw]
        xx,_=tensors(s)
        with torch.no_grad():prob=head((xx-mean)/std).softmax(-1);hp=[ROUTES[i] for i in prob.argmax(-1).tolist()]
        # Compare frozen readout to explicit deterministic oracle on supplied structured factors.
        report[s]={"native":metrics(p,gold),"reversed":metrics(rev,gold),"order_agreement":sum(a==b for a,b in zip(p,rev)),"head":metrics(hp,gold),"structured_rule":metrics([oracle(*r["factors"]) for r in rows],gold),"rows":[{"text":r["text"],"gold":r["gold"],"native":a,"reverse":b,"head":c,"scores":v,"external_probability":float(pp[2])} for r,a,b,c,v,pp in zip(rows,p,rev,hp,raw,prob)]}
    receipt={"schema":"janus.key.r27.decision_exam.v1","checkpoint_sha256":before,"checkpoint_file_unchanged":before==hashlib.sha256(cp.read_bytes()).hexdigest(),"frozen_weights_unchanged":weights_before==state_digest(),"readout_parameters":sum(p.numel() for p in head.parameters()),"train_steps":160,"splits":report,"external_calls":0,"independent_snap":False,"production_admitted":False,"limitations":"Authored structured scenarios, domain/template disjoint but not independently authored. Readout uses frozen NLL only; structured oracle is tautological upper control. No real-world utility prediction or native weight training."}
    assert receipt["checkpoint_file_unchanged"] and receipt["frozen_weights_unchanged"]
    Path("key-r27-decision.json").write_text(json.dumps(receipt,indent=2)+"\n")
    torch.save({"state":head.state_dict(),"mean":mean,"std":std,"routes":ROUTES,"checkpoint_sha256":before},"key-r27-readout.pt")
    print(json.dumps({k:v for k,v in receipt.items() if k!="splits"}))
    print("KEY_R27_METRICS "+json.dumps({s:{k:v for k,v in d.items() if k!="rows"} for s,d in report.items()}))
class Tests(unittest.TestCase):
    def test_oracle(self):
        self.assertEqual(oracle(True,True,True),"LOCAL")
        self.assertEqual(oracle(False,True,True),"EXTERNAL")
        self.assertEqual(oracle(False,True,False),"NO_ACTION")
    def test_disjoint(self):
        sets=[{r["text"] for r in dataset(s)} for s in DOMAINS]
        self.assertTrue(all(not a&b for a,b in itertools.combinations(sets,2)))
    def test_metrics(self):
        self.assertEqual(metrics(["NO_ACTION","EXTERNAL"],["EXTERNAL","LOCAL"])["unnecessary_external"],1)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:exam()
