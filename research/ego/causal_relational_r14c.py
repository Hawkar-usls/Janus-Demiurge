"""R14C: learned relational question selection, not free text generation.
Exact TRIFORCE K3 specification and original R1D relation query used as
separate bounded reference. R13 checkpoints are frozen."""
import argparse,hashlib,json,math,random,time,sys,os,importlib.util
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import causal_inquiry_fixture as fx
from lingua_anima_train import Translator,sha,write
from neuralese_open_inquiry import make_rows
LSHA="fb4d0ad70a95b35cc8812229a98f8b8cf916964b0ea9f7f88b2bad05177cbeb8"
QSHA="78236437351349a6fa5789652ae405def6a9f4b8a96c2bdb319ed85df1a59e9f"
def read(p):return json.loads(p.read_text())
def blob(p):
    b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    tr=read(a.fixtures/"training-fixtures.json");te=read(a.fixtures/"heldout-fixtures.json")
    assert fx.digest(tr)=="e2f0c19b117963107fae535513e52890293780aa416fb5d459bc27078e18ab08"
    assert fx.digest(te)=="f2865fb720d2af1036168ada9fccceb1e39066ff38d01fa871e48dcab8e22b87"
    specpath=a.registry/"data/JANUS-TRIFORCE-STRUCTURAL-INVARIANCE-v1.0.json"
    assert blob(specpath)=="d80c083654922419ad65dd8a34669fa792a333bd"
    graph=read(specpath)["expanded_research"]["structure_as_graph"]
    L=torch.tensor(graph["laplacian"],dtype=torch.float32);assert L.tolist()==[[2,-1,-1],[-1,2,-1],[-1,-1,2]]
    # Original R1D is a numerical relation search, not a general semantic oracle.
    src=a.original/"experiments/triforce/r1d_generative.py";assert blob(src)=="6f45bc1f5df586b7063cb7e1ef2658f435ab84e6"
    cwd=Path.cwd()
    try:
        os.chdir(a.original.resolve());sp=importlib.util.spec_from_file_location("original_triforce",src.resolve() if src.is_absolute() else Path.cwd()/"experiments/triforce/r1d_generative.py");mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
        original_checks=0
        for seed in (831,832,833):
            for row in mod.make(seed+123456,32,True):
                c,reason=mod.graph(row,None,True);q=mod.choose(c)
                if q is not None:
                    gain,i,j,groups=q;assert gain>0 and sum(len(x) for x in groups.values())==len(c)
                    original_checks+=1
        assert original_checks>0
    finally:os.chdir(cwd)
    p=a.r13/"candidate.pt";assert sha(p)==LSHA
    rp=read(a.r13/"report.json");assert rp["question_candidate_digest"]==QSHA and rp["status"]=="BOUNDED_BRIDGE_PASS"
    adapter=a.r13/"question-adapter/candidate/adapter_model.safetensors";adapter_sha=sha(adapter)
    cp=torch.load(p,weights_only=True,map_location="cpu");vocab=cp["vocab"];ix={w:i for i,w in enumerate(vocab)}
    lm=Translator(len(vocab));lm.load_state_dict(cp["state"]);lm.eval();forms=read(a.r13/"grammar.json")["forms"]
    def decode(s,t):
        ws=("<"+t+"> "+s).split()
        if any(w not in ix for w in ws):return None
        x=torch.tensor([[1]+[ix[w] for w in ws]+[2]]);z=lm.generate(x,torch.tensor([x.shape[1]]))
        return " ".join(vocab[i] for i in z[:-1]) if z and z[-1]==2 and 3 not in z else None
    _,lt,_=make_rows(read(Path(__file__).with_name("lingua_anima_r1.json")))
    retention=sum(decode(r["source"].split(" ",1)[1],r["source"].split()[0][1:-1])==r["target"] for r in lt)
    known=sum(decode(f[s],t)==f[t] for f in forms.values() for s in f for t in f if s!=t)
    def exchange(q):
        f=forms[q];j=decode(f["en"],"jla")
        return j==f["jla"] and decode(j,"ru")==f["ru"] and decode(j,"en")==f["en"]
    # Shared per-property learner. Three observable views preserve the same
    # property/answer relation under row permutation and bit complementation.
    # No oracle entropy or target rank is supplied to the network.
    def encode(table,root,b,seed,blind=False):
        rng=random.Random(seed);ids=list(table);props=list(next(iter(table.values())))
        rng.shuffle(ids);rng.shuffle(props);views=[]
        for v in range(3):
            order=list(ids);random.Random(seed+v*997).shuffle(order)
            cols=[]
            for q in props:
                vals=[]
                for h in order:
                    active=1. if blind else float(table[h][root]==b)
                    bit=float(table[h][q]);bit=1-bit if v==2 else bit
                    vals.append([bit,active,float(q==root)])
                cols.append(vals)
            views.append(cols)
        rem=ids if blind else [h for h in ids if table[h][root]==b]
        gains=[fx.gain(table,rem,q) for q in props]
        return torch.tensor(views,dtype=torch.float32),torch.tensor(gains),props
    # Auxiliary learning of property balance on small isolated columns, with
    # 1/3 and 3/1 partitions absent from R14A train topology. Never read test.
    def auxiliary(seed):
        r=random.Random(seed);vs=[];ys=[]
        for k in range(32):
            n=r.randrange(5);bits=[1.]*n+[0.]*(4-n)+[float(r.randrange(2)) for _ in range(4)];mask=[1.]*4+[0.]*4
            v=[]
            for t in range(3):
                order=list(range(8));r.shuffle(order);v.append([[1-bits[i] if t==2 else bits[i],mask[i],0.] for i in order])
            vs.append(v);p=n/4;ys.append(-sum(x*math.log2(x) for x in (p,1-p) if x))
        return torch.tensor(vs).transpose(0,1),torch.tensor(ys)
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.row=nn.Sequential(nn.Linear(3,24),nn.Tanh(),nn.Linear(24,16));self.latent=nn.Sequential(nn.Linear(16,24),nn.Tanh());self.out=nn.Linear(24,1)
        def forward(self,x):
            z=self.latent(self.row(x).mean(-2));return self.out(z).squeeze(-1).sigmoid(),z
    rows=[encode(f["table"],f["root"],b,f["seed"]+int(b))[:2] for f in tr for b in (False,True)]
    X=torch.stack([r[0] for r in rows]);Y=torch.stack([r[1] for r in rows])
    modes=("single","three_ce","triforce","shuffled")
    allresults=[];models={}
    for mode in modes:
        torch.manual_seed(14101);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.004);rng=random.Random(14102)
        for step in range(600):
            j=rng.sample(range(len(rows)),24);x=X[j];y=Y[j]
            ax,ay=auxiliary(142000+step);pred,z=net(x);ap,az=net(ax)
            loss=F.mse_loss(pred[:,0],y)+F.mse_loss(ap[0],ay) if mode=="single" else F.mse_loss(pred,y[:,None].expand_as(pred))+F.mse_loss(ap,ay[None].expand_as(ap))
            if mode in ("triforce","shuffled"):
                zz=z if mode=="triforce" else torch.stack([z[:,0],z[:,1].roll(1,0),z[:,2].roll(2,0)],1)
                # Exact K3 agreement energy, normalized by feature and batch count.
                energy=torch.einsum("bipd,ij,bjpd->",zz,L,zz)/zz.numel()
                loss=loss+.2*energy
            opt.zero_grad();loss.backward();opt.step()
        torch.save(net.state_dict(),out/(mode+".pt"));models[mode]=net.eval()
    counts={m:{"branches":0,"pairs":0,"gain":0.,"blind_pairs":0,"holds":0} for m in modes}
    detailed=[]
    with torch.no_grad():
        for f in te:
            per={m:[] for m in modes};blind={m:[] for m in modes}
            for b in (False,True):
                x,y,props=encode(f["table"],f["root"],b,f["seed"]);xb,_,pb=encode(f["table"],f["root"],b,f["seed"],True)
                target=f["branches"][str(b).lower()]["unique_best"]
                for m,net in models.items():
                    pr,z=net(x);ps=pr[0] if m=="single" else pr.mean(0)
                    pblind,_=net(xb);pblind=pblind[0] if m=="single" else pblind.mean(0)
                    # root exclusion is a public repeat guard shared by all arms.
                    i=max((i for i,q in enumerate(props) if q!=f["root"]),key=lambda i:float(ps[i]))
                    bi=max((i for i,q in enumerate(pb) if q!=f["root"]),key=lambda i:float(pblind[i]))
                    q=props[i];ok=exchange(q);correct=q==target and ok
                    per[m].append(correct);blind[m].append(pb[bi]==target)
                    c=counts[m];c["branches"]+=correct;c["gain"]+=float(y[i]) if ok else 0.;c["holds"]+=not ok
                    detailed.append({"seed":f["seed"],"answer":b,"arm":m,"selected":q,"expected":target,"correct":correct,"jla_verified":ok,"blind_selected":pb[bi],"score":float(ps[i])})
            for m in modes:counts[m]["pairs"]+=all(per[m]);counts[m]["blind_pairs"]+=all(blind[m])
        for m in modes:print("RELATIONAL_ARM "+json.dumps({"arm":m,**counts[m]}),flush=True)
    checks={"paired_58_of_64":counts["triforce"]["pairs"]>=58,"beats_matched_three":counts["triforce"]["pairs"]>counts["three_ce"]["pairs"],"beats_shuffled":counts["triforce"]["pairs"]>counts["shuffled"]["pairs"],"causal_control":counts["triforce"]["pairs"]>counts["triforce"]["blind_pairs"],"language_exact":retention==696 and known==84,"parent_files_unchanged":sha(p)==LSHA and sha(adapter)==adapter_sha,"no_translation_holds":counts["triforce"]["holds"]==0}
    report={"status":"BOUNDED_RELATIONAL_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"arms":counts,"pairs":64,"branches":128,"steps_per_arm":600,"original_triforce_r1d_positive_query_checks":original_checks,"spec_blob":blob(specpath),"original_code_blob":blob(src),"frozen_language_retention":retention,"known_forms":known,"parent_question_report_digest":QSHA,"parent_adapter_file_sha256":adapter_sha,"weights":{m:sha(out/(m+".pt")) for m in modes},"scope":"new learned per-property head, not R13 LoRA update or free language generation; R13 question adapter preserved byte-for-byte but not re-executed; frozen JLA neural roundtrip; original R1D numeric reference separately called; K3 energy from original specification; three views share source, not independent agents; auxiliary synthetic arithmetic cases; no external truth or promotion","home":"HOLD","gs_delta":0}
    write(out/"rows.json",detailed);write(out/"report.json",report);print("RELATIONAL_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("fixtures","r13","registry","original","out"):p.add_argument("--"+k,type=lambda x:Path(x).resolve(),required=True)
    main(p.parse_args())
