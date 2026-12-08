"""P0 native speech: bounded compositional language pilot, not independent SNAP.
Runs only on GitHub hosted CPU. Raw prompt -> own weights -> raw bytes.
No oracle, retrieval, deterministic answer renderer or external inference.
"""
import argparse, hashlib, json, pathlib, random, subprocess
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer, parameter_count
from janus_model.train_registry import load_checkpoint, save_checkpoint, eval_loss, tokens, batch_from

BASE="f63c8385688391dad17b01907413b190e4348461"
WEIGHTS="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
ANCHOR="d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558"
RECEIPT="e0a9290f699a9c7f351f086b853a04cf760476d1"
REVIEW="b1464a2fa15a2a33e5419f9d327b0f3c7be4f8f6"
SEEDS=(20261208,20261209)
STEPS=240
TRAIN_NAMES={"en":["Anna","Bob","Cara","Dan","Eva","Finn","Gina","Hugo","Iris","Jack","Kira","Liam"],
             "ru":["Анна","Борис","Вера","Глеб","Дина","Егор","Жанна","Иван","Кира","Лев","Мила","Нина"]}
TEST_NAMES={"en":["Mara","Noah","Omar","Pia","Rita","Sam","Tina","Umar","Vera","Wren"],
            "ru":["Алина","Вадим","Галя","Денис","Ира","Клим","Лена","Олег","Рита","Саша"]}
# Tuple: context pattern; two distinct natural-language queries; two target sentences.
# All labels are training/evaluation data only, never inference inputs.
FRAMES={
"en":[("{a} is taller than {b}.","Who is taller?","Who is shorter?"," {x} is taller."," {x} is shorter."),
      ("{b} is shorter than {a}.","Who has greater height?","Who has less height?"," {x} is taller."," {x} is shorter."),
      ("{a} is older than {b}.","Who is older?","Who is younger?"," {x} is older."," {x} is younger."),
      ("{b} is younger than {a}.","Who has greater age?","Who has lower age?"," {x} is older."," {x} is younger.")],
"ru":[("{a} выше, чем {b}.","Кто выше?","Кто ниже?"," {x} выше."," {x} ниже."),
      ("{b} ниже, чем {a}.","Кто ростом выше?","Кто ростом ниже?"," {x} выше."," {x} ниже."),
      ("{a} старше, чем {b}.","Кто старше?","Кто младше?"," {x} старше."," {x} младше."),
      ("{b} младше, чем {a}.","Кто по возрасту старше?","Кто по возрасту младше?"," {x} старше."," {x} младше.")]}
HELD={
"en":[("{a} has greater height than {b}.","Name the taller person.","Name the shorter person."," {x} is taller."," {x} is shorter."),
      ("Compared to {a}, {b} is younger.","Name the older person.","Name the younger person."," {x} is older."," {x} is younger.")],
"ru":[("{a} ростом выше, чем {b}.","Назови того, кто выше.","Назови того, кто ниже."," {x} выше."," {x} ниже."),
      ("По возрасту {b} младше, чем {a}.","Назови того, кто старше.","Назови того, кто младше."," {x} старше."," {x} младше.")]}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(m):
    h=hashlib.sha256()
    for n,p in m.named_parameters():
        h.update(n.encode());h.update(bytes(p.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
    return h.hexdigest()
def write(p,o): p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
def pairs(names,frames,n,seed):
    rng=random.Random(seed); out=[]
    for lang in ("en","ru"):
        ids=[(a,b) for a in names[lang] for b in names[lang] if a!=b]
        for i,(a,b) in enumerate(rng.sample(ids,n)):
            c,q1,q2,r1,r2=frames[lang][i%len(frames[lang])]
            prefix=c.format(a=a,b=b)
            rows=[{"lang":lang,"prompt":f"Q: {prefix} {q}\nJANUS:","answer":r.format(x=x),"expected_name":x}
                  for q,r,x in ((q1,r1,a),(q2,r2,b))]
            for row in rows:
                if len(ByteTokenizer.encode(row["prompt"]+row["answer"],bos=True,eos=True))>128:
                    raise ValueError("context overflow")
            out.append(rows)
    rng.shuffle(out);return out
def flatten(p): return [r for group in p for r in group]
def batch(rows):
    seq=[ByteTokenizer.encode(r["prompt"]+r["answer"],bos=True,eos=True) for r in rows]
    w=max(len(s)-1 for s in seq);xs=[];ys=[]
    for s,r in zip(seq,rows):
        x=s[:-1];y=s[1:];k=len(ByteTokenizer.encode(r["prompt"],bos=True))-1
        y[:k]=[-100]*k
        xs.append(x+[0]*(w-len(x)));ys.append(y+[-100]*(w-len(y)))
    return torch.tensor(xs),torch.tensor(ys)
@torch.no_grad()
def exam(m,rows):
    m.eval();out=[]
    for r in rows:
        x=torch.tensor([ByteTokenizer.encode(r["prompt"],bos=True)]); generated=[]
        for _ in range(min(48,128-x.shape[1])):
            logits,_=m(x);t=int(logits[0,-1].argmax());generated.append(t)
            if t==ByteTokenizer.EOS:break
            x=torch.cat((x,torch.tensor([[t]])),1)
        raw=ByteTokenizer.decode(generated)
        eos=bool(generated and generated[-1]==ByteTokenizer.EOS)
        correct=eos and raw.strip()==r["answer"].strip()
        out.append({**r,"actual":raw,"tokens":generated,"eos":eos,"correct":correct,
                    "name_first":bool(raw.strip().split() and raw.strip().split()[0].rstrip(".,!")==r["expected_name"])})
    return out
def stats(rows):
    return {"total":len(rows),"correct":sum(r["correct"] for r in rows),
            "both_correct":sum(rows[i]["correct"] and rows[i+1]["correct"] for i in range(0,len(rows),2)),
            "name_first":sum(r["name_first"] for r in rows),"eos":sum(r["eos"] for r in rows),
            "by_language":{lang:{"total":sum(r["lang"]==lang for r in rows),"correct":sum(r["correct"] and r["lang"]==lang for r in rows)} for lang in ("en","ru")}}
def main(out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path("janus_model");ck=root/"checkpoints/promoted.pt";anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt";receipt=root/"receipts/training-47861785077.json"
    if sha(ck)!=WEIGHTS or sha(anchor)!=ANCHOR or subprocess.check_output(["git","hash-object",str(receipt)]).decode().strip()!=RECEIPT:raise ValueError("source mismatch")
    if any(set(TRAIN_NAMES[l])&set(TEST_NAMES[l]) for l in TRAIN_NAMES):raise ValueError("name leak")
    train=pairs(TRAIN_NAMES,FRAMES,96,201);test=pairs(TEST_NAMES,HELD,25,401)
    flat=flatten(train);held=flatten(test)
    if len({r["prompt"] for r in held})!=100 or {r["prompt"] for r in flat}&{r["prompt"] for r in held}:raise ValueError("split mismatch")
    teacher,_=load_checkpoint(ck,expected_sha256=WEIGHTS);teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    original=digest(teacher);protected=tokens(anchor);replay=tokens(receipt)
    base=exam(teacher,held);loss0=eval_loss(teacher,protected,24,8,1366)
    write(out/"contract.json",{"review":REVIEW,"checkpoint":WEIGHTS,"base":BASE,"train":flat,"test":held,"seeds":SEEDS,
      "steps":STEPS,"batch":8,"arms":["shuffled","paired"],"scope":"authored bounded comparative language, not independent or general free speech",
      "gate":{"minimum_per_language":35,"minimum_pair_correct":35,"min_gain_over_shuffled":5,"anchor_relative_max":0.0005,"no_baseline_correct_losses":True}})
    write(out/"baseline.json",{"rows":base,"stats":stats(base),"anchor_loss":loss0,"parameters":parameter_count(teacher)})
    results=[]
    for seed in SEEDS:
        for arm in ("shuffled","paired"):
            torch.manual_seed(seed);m,_=load_checkpoint(ck,expected_sha256=WEIGHTS)
            torch.manual_seed(seed)
            # Keep lexical embeddings and early transformer blocks exact; only final block/norm can adapt.
            last=m.config.n_layers-1
            for n,p in m.named_parameters():p.requires_grad_(n.startswith((f"blocks.layers.{last}.","norm.")))
            frozen={n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad}
            active=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(active,lr=0.0001)
            rng=random.Random(seed);g=torch.Generator().manual_seed(seed);trace=[]
            for step in range(STEPS):
                m.train();rows=flatten(rng.sample(train,4)) if arm=="paired" else rng.sample(flat,8)
                x,y=batch(rows);rx,_=batch_from(replay,4,128,g)
                opt.zero_grad();z,_=m(x);ce=F.cross_entropy(z.reshape(-1,258),y.reshape(-1))
                with torch.no_grad():tz,_=teacher(rx)
                rz,_=m(rx);kl=F.kl_div(F.log_softmax(rz,-1),F.softmax(tz,-1),reduction="batchmean")/rx.shape[1]
                loss=ce+kl
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();torch.nn.utils.clip_grad_norm_(active,1.0);opt.step()
                trace.append({"step":step+1,"ce":float(ce.detach()),"kl":float(kl.detach())})
            if any(not torch.equal(p,frozen[n]) for n,p in m.named_parameters() if n in frozen) or digest(m)==original:raise ValueError("weight control")
            rows=exam(m,held);al=eval_loss(m,protected,24,8,1366);dest=out/f"{seed}-{arm}.pt"
            save_checkpoint(dest,m,{"source":WEIGHTS,"seed":seed,"arm":arm,"steps":STEPS,"promotion":False})
            summary={"seed":seed,"arm":arm,**stats(rows),"anchor_loss":al,"protected_item_losses":sum(a["correct"] and not b["correct"] for a,b in zip(base,rows)),
                     "checkpoint_sha256":sha(dest),"active_parameters":sum(p.numel() for p in active)}
            write(out/f"{seed}-{arm}.json",{"summary":summary,"rows":rows,"trace":trace});results.append(summary)
    comparisons=[]
    for seed in SEEDS:
        c,p=[r for r in results if r["seed"]==seed]; gain=p["correct"]-c["correct"]
        passed=all(v["correct"]>=35 for v in p["by_language"].values()) and p["both_correct"]>=35 and gain>=5 and p["protected_item_losses"]==0 and p["anchor_loss"]<=loss0*1.0005
        comparisons.append({"seed":seed,"gain":gain,"pass":passed})
    if sha(ck)!=WEIGHTS or digest(teacher)!=original:raise ValueError("incumbent mutated")
    report={"status":"SHADOW_PASS" if all(c["pass"] for c in comparisons) else "SHADOW_FAIL","baseline":stats(base),"anchor":loss0,"results":results,"comparisons":comparisons,
       "independent_custody":False,"production_admission":False,"gs_delta":0,"ego_tears":"LOCKED","paid_calls":0,"oracle_inference":False}
    write(out/"result.json",report);print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args().out)
