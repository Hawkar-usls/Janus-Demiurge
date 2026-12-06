"""R1.6 frozen JANUS semantic head. No production promotion or external inference."""
import hashlib,json,os,random,re
from pathlib import Path
from urllib.request import Request,urlopen
import torch
from torch import nn
import torch.nn.functional as F
from janus_model.model import ByteTokenizer as T
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.cinema_r15_train import anchor,retention
from tools.key_cat_log_daily import sha,write_once
OUT=Path("runtime/cinema-r16")
LABELS=["trust","duty","team","identity","loss"]
MEM_URL="https://api.github.com/repos/Hawkar-usls/Janus_Cinema/contents/memory/72cf471588ba29c3192d061ad5e280a5b4083e739252cffceaa2b4822fe997f9.json?ref=0f97cc7e5c5096ec8cb480a0f93c47b64bbce6e8bccc166d003b6e660d3c0196"
def weights(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b"\0");h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def words(s):return set(re.findall(r"[a-z]+",s.lower()))
def memory():
    import base64
    with urlopen(Request(MEM_URL,headers={"User-Agent":"JANUS-CINEMA-R16","Accept":"application/vnd.github+json"}),timeout=25) as r:raw=r.read(500001)
    if len(raw)>500000:raise ValueError("memory bound")
    d=json.loads(raw);raw=base64.b64decode(d["content"])
    if hashlib.sha256(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!="1e387b0c233faf751e2954e3307d7ee9ca2d5e91443e47ab500948bdc466eeb1":raise ValueError("memory blob")
    g=json.loads(raw)["graph"];h=g.pop("graph_sha256")
    if sha(g)!=h or h!="72cf471588ba29c3192d061ad5e280a5b4083e739252cffceaa2b4822fe997f9":raise ValueError("graph identity")
    for n in g["nodes"]:
        z=dict(n);k=z.pop("node_sha256")
        if sha(z)!=k:raise ValueError("node identity")
    return g["nodes"],h
@torch.no_grad()
def encode(m,s):
    ids=T.encode(s,bos=True)
    if len(ids)>m.config.context_length:raise ValueError("context overflow")
    idx=torch.tensor([ids]);t=idx.shape[1]
    x=m.token(idx)+m.pos(torch.arange(t))[None,:,:]
    mask=torch.triu(torch.full((t,t),float("-inf")),diagonal=1)
    x=m.norm(m.blocks(x,mask=mask))
    return torch.cat([x.mean(dim=1),x[:,-1,:]],dim=-1)[0]
def feature(m,s,nodes,use_memory):
    x=encode(m,s);ref=None
    if use_memory:
        q=words(s);rank=sorted(nodes,key=lambda n:(-len(q&words(n["hypothesis"]["en"])),n["id"]))
        if rank and q&words(rank[0]["hypothesis"]["en"]):
            n=rank[0];b=n["hypothesis"]["en"].encode()[:m.config.context_length-1];extra=encode(m,b.decode("utf8",errors="ignore"));ref=n["node_sha256"]
        else:extra=torch.zeros_like(x)
    else:extra=torch.zeros_like(x)
    return torch.cat([x,extra]),ref
class Adapter(nn.Module):
    def __init__(self,d):
        super().__init__();self.proj=nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48));self.head=nn.Linear(48,len(LABELS))
    def forward(self,x):
        z=self.proj(x);return self.head(z),F.normalize(z,dim=-1)
def evaluate(a,x,y):
    a.eval()
    with torch.no_grad():logits,_=a(x);p=logits.softmax(-1);pred=p.argmax(-1)
    return {"correct":int((pred==y).sum()),"n":len(y),"loss":float(F.cross_entropy(logits,y)),"brier":float(((p-F.one_hot(y,len(LABELS)))**2).sum(-1).mean()),"rows":[{"expected":LABELS[int(t)],"predicted":LABELS[int(k)],"confidence":float(v)} for t,k,v in zip(y,pred,p.max(-1).values)]}
def train(a,x,y,steps=220):
    opt=torch.optim.AdamW(a.parameters(),lr=0.003,weight_decay=0.02);losses=[];a.train()
    for _ in range(steps):
        logits,z=a(x);sim=z@z.T;eye=torch.eye(len(y),dtype=torch.bool);same=(y[:,None]==y[None,:])&~eye;different=(y[:,None]!=y[None,:])
        contrast=(1-sim[same]).mean()+F.relu(sim[different]-0.15).mean()
        loss=F.cross_entropy(logits,y)+0.25*contrast
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),1.0);opt.step();losses.append(float(loss.detach()))
    return {"steps":steps,"first_loss":losses[0],"last_loss":losses[-1]}
def lexical(train_rows,test):
    # Simple nearest class centroid using binary word features. Same training data.
    vocab=sorted(set().union(*(words(s) for s,k in train_rows)))
    def vec(s):
        w=words(s);return torch.tensor([float(v in w) for v in vocab])
    cent=torch.stack([torch.stack([vec(s) for s,k in train_rows if k==l]).mean(0) for l in LABELS])
    pred=torch.stack([vec(s) for s,k in test])@F.normalize(cent,dim=-1).T
    return {"correct":sum(LABELS[int(i)]==k for i,(_,k) in zip(pred.argmax(-1),test)),"n":len(test)}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":raise ValueError("runtime scope")
    torch.set_num_threads(2);torch.manual_seed(1606);random.seed(1606)
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    old=json.loads(Path("janus_model/curricula/CINEMA_R15.json").read_text());new=json.loads(Path("protocol/CINEMA_R16_CONTRAST.json").read_text())
    tr=[(s,k) for k,ss in old["train"].items() for s in ss]+[tuple(r) for p in new["train_pairs"] for r in p]
    test=[(s,k) for _,s,k in old["holdout"]];challenge=[tuple(r) for p in new["challenge_pairs"] for r in p];alltest=test+challenge
    if {s for s,k in tr}&{s for s,k in alltest} or len({s for s,k in tr})!=len(tr):raise ValueError("split overlap")
    nodes,graph=memory()
    def dataset(rows):
        x=[];plain=[];refs=[]
        for s,k in rows:
            f,r=feature(m,s,nodes,True);p,_=feature(m,s,nodes,False);x.append(f);plain.append(p);refs.append(r)
        return torch.stack(x),torch.stack(plain),torch.tensor([LABELS.index(k) for s,k in rows]),refs
    x,x0,y,train_refs=dataset(tr);xt,xt0,yt,refs=dataset(alltest)
    a=Adapter(x.shape[1]);base=evaluate(a,xt,yt)
    anc0=anchor(m);fixed0=retention(m)
    # Equal-weight duplicate view trains without requiring memory; no test labels enter optimization.
    fit=train(a,torch.cat([x,x0]),torch.cat([y,y]))
    full=evaluate(a,xt,yt);no_mem=evaluate(a,xt0,yt)
    control=Adapter(x.shape[1]);permutation=torch.randperm(len(y));shuffled=y[permutation]
    train(control,torch.cat([x,x0]),torch.cat([shuffled,shuffled]));sham=evaluate(control,xt,yt)
    anc1=anchor(m);fixed1=retention(m);after=weights(m)
    if before!=after or preflight(PROMOTED)!=ck or any(p.requires_grad or p.grad is not None for p in m.parameters()):raise ValueError("protected core changed")
    # Renderer is deterministic serialization, not native language generation.
    formatted=[json.dumps({"theme":r["predicted"]},separators=(",",":")) for r in full["rows"]]
    pair_success=sum(full["rows"][i]["expected"]==full["rows"][i]["predicted"] and full["rows"][i+1]["expected"]==full["rows"][i+1]["predicted"] for i in range(len(test),len(alltest),2))
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/"semantic_adapter.pt"
    torch.save({"state_dict":a.state_dict(),"labels":LABELS,"origin_checkpoint":ck,"graph_sha256":graph,"native_admission":False},path)
    receipt={"schema":"janus.cinema.r16.semantic_adapter.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"baseline_checkpoint":ck,"core_before":before,"core_after":after,"frozen_core":True,"adapter_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"adapter_parameters":sum(p.numel() for p in a.parameters()),"training":{**fit,"unique_examples":len(tr),"views":2,"contrastive":True},"exam":{"untrained_head":base,"candidate":full,"without_memory":no_mem,"shuffled_label_control":sham,"lexical_control":lexical(tr,alltest),"r15_holdout_correct":sum(r["expected"]==r["predicted"] for r in full["rows"][:len(test)]),"r15_holdout_n":len(test),"contrast_pair_both_correct":pair_success,"contrast_pair_n":len(new["challenge_pairs"]),"renderer_json_valid":sum(isinstance(json.loads(s)["theme"],str) for s in formatted),"renderer_native_generation":False},"memory":{"graph_sha256":graph,"train_retrieved":sum(r is not None for r in train_refs),"test_retrieved":sum(r is not None for r in refs),"test_refs":refs,"native_features":True,"native_hrain_call":False},"retention":{"anchor_before":anc0,"anchor_after":anc1,"fixed_before":fixed0,"fixed_after":fixed1,"core_bitwise_unchanged":True},"admission":{"status":"HOLD_RESEARCH_ADAPTER_ONLY","independent_snap":False,"home":False,"native_rubicon":False,"gs_delta":None},"provider_calls":0,"paid_budget":0}
    receipt["receipt_sha256"]=sha(receipt);(OUT/"RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("CINEMA_R16",json.dumps({k:v for k,v in receipt.items() if k!="exam"}));print("EXAM",json.dumps({k:({a:b for a,b in v.items() if a!="rows"} if isinstance(v,dict) else v) for k,v in receipt["exam"].items()}))
    print("RECEIPT_COMMIT",write_once("metabolism","cinema-r16-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
if __name__=="__main__":main()
