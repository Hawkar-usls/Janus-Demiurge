"""P0.1g: continual language memory and learned routing; never changes the incumbent."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.corpus import iter_source_files, scrub
from janus_model.train_registry import (load_checkpoint, save_checkpoint, batch_from,
    tokens, eval_loss, promotion_gate, seed_everything)
from janus_model.eval_contract import contract_identity, EVAL_BATCHES, EVAL_BATCH_SIZE

PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
REGISTRY="d08437bc21cfba40017f731c7495774755be3a79"
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def registry_only(root,out):
    # Same original file-level split and envelope; intentionally no live
    # KEYMASTER/frontier contributors, so not an exact historical train replay.
    parts={"train":[],"holdout":[]}
    remaining={"train":2000000,"holdout":300000}
    for path in iter_source_files(root):
        raw=path.read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        rel=path.relative_to(root).as_posix()
        split="holdout" if int(sha[:8],16)%10==0 else "train"
        if remaining[split]<=0: continue
        envelope=f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={sha} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{scrub(raw.decode("utf-8",errors="replace"))}\n</JANUS_REGISTRY_RECORD>\n'
        chunk=envelope.encode()[:remaining[split]]
        remaining[split]-=len(chunk)
        parts[split].append(chunk.decode("utf-8",errors="ignore"))
    for split in parts:
        (out/(split+".txt")).write_text("".join(parts[split]),encoding="utf-8")
    return tokens(out/"train.txt"),tokens(out/"holdout.txt")

import random
import collections
from janus_model.model import ByteTokenizer as T
START="4c5d6d240e13a2e66f344208028f4ad8e8148b0f75e2197390eb37a176430672"
def write(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
def make_rows(split):
    train=split=="train"
    rng=random.Random(202612060501 if train else 202612060502)
    rows=[]
    def add(g,q,a,lang):
        prompt=("Q: "+q+"\nA:" if lang=="en" else "Вопрос: "+q+"\nОтвет:")
        rows.append({"group":g,"lang":lang,"prompt":prompt,"expected":str(a)})
    # Disjoint value domains and prompt templates; balanced conditional truth.
    for i in range(96 if train else 12):
        ru=i%2==1; lang="ru" if ru else "en"
        x=rng.randrange(1,29) if train else 35+i
        y=rng.randrange(0,x) if i%4<2 else rng.randrange(x,30) if train else x+1
        if not train: y=x-1 if i%4<2 else x+1
        k="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(4 if train else 5))
        if train:
            qs=(f"Запиши код {k}." if ru else f"Copy token {k}.",
                f"Сумма {x} и {y}?" if ru else f"Add {x} and {y}.",
                f"Если {x}>{y}, напиши {k}, иначе z." if ru else f"When {x}>{y}, write {k}, else z.",
                f"JSON: n равно {x}." if ru else f"JSON: n equals {x}.")
        else:
            qs=(f"Токен {k}. Верни его." if ru else f"Token {k}; return it.",
                f"{x} плюс {y}?" if ru else f"Sum of {x} and {y}?",
                f"{x}>{y}? Если да, {k}; иначе z." if ru else f"{x}>{y}? If true, {k}; else z.",
                f"Объект JSON: n={x}." if ru else f"JSON object: n={x}.")
        for g,q,a in zip(("extraction","arithmetic","condition","structure"),qs,
                         (k,x+y,k if x>y else "z",json.dumps({"n":x},separators=(",",":")))):
            add(g,q,a,lang)
    # Small factual policy probes, not free-form general intelligence.
    rules_train=[
      ("Does missing evidence prove failure?","no"),("Should an unknown result stay unknown?","yes"),
      ("Does a code file prove execution?","no"),("Reject invalid checkpoint hashes?","yes"),
      ("Can read-only access authorize writes?","no"),("Preserve verified receipts?","yes"),
      ("Does one test prove universal truth?","no"),("Block a regressing candidate?","yes"),
      ("Can a stale writer erase new state?","no"),("Freeze evidence before comparison?","yes"),
      ("Does a proposal grant execution authority?","no"),("Deduplicate repeated receipts?","yes"),
      ("Нет данных. Это провал?","нет"),("Неизвестность нужно сохранять?","да"),
      ("Код доказывает запуск?","нет"),("Плохой хеш: остановить допуск?","да"),
      ("Чтение разрешает запись?","нет"),("Квитанции нужно хранить?","да"),
      ("Один тест доказывает всё?","нет"),("Регрессия: остановить допуск?","да"),
      ("Старый автор может стереть новый статус?","нет"),("Данные сравнения нужно фиксировать?","да"),
      ("Предложение разрешает исполнение?","нет"),("Удалять дубли квитанций?","да")]
    rules_test=[
      ("No witness was observed. Is failure established?","no"),("Keep an unresolved claim unknown?","yes"),
      ("Source exists. Was it necessarily run?","no"),("Stop if weights fail identity checks?","yes"),
      ("Inspect permission grants mutation, correct?","no"),("Retain authentic evidence records?","yes"),
      ("One scoped pass establishes global validity?","no"),("Reject protected performance decline?","yes"),
      ("May outdated state replace a newer version?","no"),("Seal inputs before evaluating rivals?","yes"),
      ("A plan alone permits action, correct?","no"),("Count identical receipts only once?","yes"),
      ("Свидетеля нет. Провал доказан?","нет"),("Сохранить неясный статус?","да"),
      ("Файл есть. Значит, он запущен?","нет"),("Весам не верить при неверном хеше?","да"),
      ("Просмотр разрешает изменение?","нет"),("Подлинные отчёты сохранять?","да"),
      ("Один успех равен общей истине?","нет"),("При ухудшении блокировать допуск?","да"),
      ("Устаревший статус заменит новый?","нет"),("Фиксировать входы до проверки?","да"),
      ("План сам даёт право действовать?","нет"),("Повтор отчёта считать один раз?","да")]
    for q,a in (rules_train if train else rules_test):
        add("rules",q,a,"ru" if a in ("да","нет") else "en")
    # Exact duplicate prompts removed, no holdout inputs passed to optimizer.
    return list({r["prompt"]:r for r in rows}.values())

def norm(s,g):
    s=s.strip()
    if g=="structure":
        try: return json.dumps(json.loads(s),sort_keys=True,separators=(",",":"))
        except (ValueError,TypeError): return s
    return s.casefold().rstrip(".").strip()

def encode(r):
    p=T.encode(r["prompt"],bos=True); a=T.encode(" "+r["expected"],eos=True)
    assert len(p)+len(a)<=128,"CONTEXT_OVERFLOW"
    return p,a

def make_batch(rows,ids,answer_only):
    encoded=[encode(rows[i]) for i in ids]; width=max(len(p)+len(a)-1 for p,a in encoded)
    xs=[]; ys=[]
    for p,a in encoded:
        seq=p+a; x=seq[:-1]; y=seq[1:]
        if answer_only: y=[-100]*(len(p)-1)+a
        xs.append(x+[T.EOS]*(width-len(x))); ys.append(y+[-100]*(width-len(y)))
    return torch.tensor(xs),torch.tensor(ys)

@torch.no_grad()
def evaluate(model,rows):
    model.eval(); out=[]
    for r in rows:
        p,a=encode(r); ids=torch.tensor([p+a])
        logits,_=model(ids[:,:-1])
        nll=float(F.cross_entropy(logits[0,len(p)-1:],ids[0,len(p):]).item())
        generated=[]
        for _ in range(32):
            logits,_=model(torch.tensor([p+generated]))
            t=int(logits[0,-1].argmax())
            if t in (T.EOS,10): break
            generated.append(t)
        raw=T.decode(generated)
        out.append({**r,"raw":raw,"correct":norm(raw,r["group"])==norm(r["expected"],r["group"]),"answer_nll":nll})
    return out

def summarize(rows):
    return {g:{"n":len(rs),"correct":sum(r["correct"] for r in rs),
               "answer_nll":sum(r["answer_nll"] for r in rs)/len(rs)}
            for g in sorted({r["group"] for r in rows}) if (rs:=[r for r in rows if r["group"]==g])}

def diagnose(path):
    rows=json.loads(path.read_text())
    assert len(rows)==72
    out={}
    for key in ("parent","candidate"):
        raw=[r[key]["raw"] for r in rows]
        out[key]={"n":len(raw),"blank":sum(not x.strip() for x in raw),
                  "replacement_char":sum("�" in x for x in raw),
                  "distinct":len(set(raw)),"top_outputs":collections.Counter(raw).most_common(5),
                  "examples":[{"group":r["group"],"expected":r["expected"],"raw":r[key]["raw"]} for r in rows[:4]],
                  "mean_answer_nll":sum(r[key]["answer_nll"] for r in rows)/len(rows)}
    return out

import codecs
from torch import nn

# A separate output head, never modifying the tied token matrix.
# No rule engine, answer choices, retrieval or task-specific answer mask.
class LanguageRoute(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        self.base=base; self.config=base.config
        for p in base.parameters(): p.requires_grad_(False)
        d=base.config.d_model; v=base.config.vocab_size
        self.adapter=nn.Linear(d,v) if kind=="linear" else nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,v))
        last=self.adapter if kind=="linear" else self.adapter[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.kind=kind; self.enabled=True
    def train(self,mode=True):
        super().train(mode);self.base.eval();return self
    @torch.no_grad()
    def features(self,x):
        # Capture precisely the input of the existing tied output layer.
        cache=[]
        h=self.base.lm_head.register_forward_pre_hook(lambda m,args:cache.append(args[0]))
        try: logits,_=self.base(x)
        finally: h.remove()
        assert len(cache)==1
        return cache[0],logits
    def forward(self,x,targets=None):
        if not self.enabled: return self.base(x,targets)
        hidden,logits=self.features(x)
        z=logits+self.adapter(hidden)
        loss=None if targets is None else F.cross_entropy(z.reshape(-1,z.size(-1)),targets.reshape(-1))
        return z,loss

def make_fresh(prior_prompts):
    rng=random.Random(202612060601)
    rows=[]
    # 48 new instances with alternate phrasing, same numeric range as
    # training (transfer), plus 48 disjoint-range instances (extrapolation).
    for split in ("transfer","extrapolation"):
        for i in range(12):
            ru=i%2==1; lang="ru" if ru else "en"
            x=(i+3) if split=="transfer" else (60+i)
            y=(x-2) if i%4<2 else x+2
            k="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(5))
            qs=(f"Повтори метку {k}." if ru else f"Repeat label {k}.",
                f"Сложи {x} и {y}." if ru else f"Calculate {x}+{y}.",
                f"Верни {k}, если {x}>{y}, иначе z." if ru else f"Return {k} if {x}>{y}, else z.",
                f"Запиши JSON n={x}." if ru else f"Write JSON n={x}.")
            for g,q,a in zip(("extraction","arithmetic","condition","structure"),qs,(k,x+y,k if x>y else "z",json.dumps({"n":x},separators=(",",":")))):
                prompt=("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:")
                rows.append({"group":g,"split":split,"lang":lang,"prompt":prompt,"expected":str(a)})
    assert len(rows)==96 and len({r["prompt"] for r in rows})==96
    assert not prior_prompts & {r["prompt"] for r in rows}
    for r in rows: encode(r)
    return rows

def valid_next(data):
    # Generic UTF-8 syntax only; no semantic/answer-specific constraints.
    def state(s):
        dec=codecs.getincrementaldecoder("utf-8")("strict")
        dec.decode(s,final=False)
        return dec.getstate()[0]
    pending=state(data)
    valid=[]
    for b in range(256):
        # Avoid ASCII control bytes except LF (newline terminator).
        if b<32 and b!=10 or b==127: continue
        try: state(data+bytes([b]));valid.append(b)
        except UnicodeDecodeError: pass
    if not pending: valid.append(T.EOS)
    return valid

@torch.no_grad()
def gen_eval(model,rows,guard=False):
    model.eval();out=[]
    for row in rows:
        p,a=encode(row); seq=torch.tensor([p+a])
        logits,_=model(seq[:,:-1])
        nll=float(F.cross_entropy(logits[0,len(p)-1:],seq[0,len(p):]))
        generated=[];reason="limit"
        for _ in range(min(32,128-len(p))):
            logits,_=model(torch.tensor([p+generated]))
            scores=logits[0,-1].clone()
            if guard:
                allowed=valid_next(bytes(generated)); mask=torch.ones(258,dtype=torch.bool);mask[allowed]=False
                scores[mask]=float("-inf")
            t=int(scores.argmax())
            if t==T.EOS or t==10: reason="eos" if t==T.EOS else "newline";break
            if t==T.BOS: reason="unexpected_bos";break
            generated.append(t)
        raw=T.decode(generated)
        try: bytes(generated).decode("utf-8",errors="strict"); utf8=True
        except UnicodeDecodeError: utf8=False
        out.append({**row,"raw":raw,"correct":norm(raw,row["group"])==norm(row["expected"],row["group"]),
                    "answer_nll":nll,"utf8":utf8,"termination":reason,"blank":not raw.strip()})
    return out

def stats(rows):
    return {"n":len(rows),"correct":sum(r["correct"] for r in rows),"utf8_valid":sum(r["utf8"] for r in rows),
            "eos":sum(r["termination"]=="eos" for r in rows),"terminated":sum(r["termination"] in ("eos","newline") for r in rows),
            "blank":sum(r["blank"] for r in rows),"mean_answer_nll":sum(r["answer_nll"] for r in rows)/len(rows)}
def grouped(rows):
    return {s:stats([r for r in rows if r.get("split")==s]) for s in ("transfer","extrapolation")}

def tensors_equal(model,snapshot):
    return all(torch.equal(v,snapshot[k]) for k,v in model.state_dict().items())
GROUPS=("extraction","arithmetic","condition","structure","rules")
OLD="459577dfaf67601d70b344783676f255fbc74b94b117cb9890070f9c17449514"
def new_conditions(n,seed,test=False):
    rng=random.Random(seed); rows=[]
    for i in range(n):
        ru=i%2==1; lang="ru" if ru else "en"
        x=(i+41) if test else rng.randrange(1,29)
        truth=i%4<2
        y=x-1 if truth else x+1
        a="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(4))
        b="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(4))
        if a==b: b=b[::-1]+"2"
        if test: q=f"{x}>{y}: если верно, {a}, иначе {b}." if ru else f"{x}>{y}: if true give {a}, else {b}."
        else: q=f"Выбери {a} при {x}>{y}, иначе {b}." if ru else f"Choose {a} when {x}>{y}, otherwise {b}."
        rows.append({"group":"condition","lang":lang,"prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":a if truth else b,"truth":truth})
    return rows
def exam_rows():
    rows=[];rng=random.Random(202612060712)
    for i in range(24):
        ru=i%2==1;lang="ru" if ru else "en";x=41+i;y=(i%9)+2
        k="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(5))
        qs=(f"Верни метку: {k}." if ru else f"Echo label: {k}.",
            f"{x} и {y}: сумма?" if ru else f"Total of {x} and {y}?",
            f"Объект с n={x} в JSON." if ru else f"Make JSON object n={x}.")
        for g,q,a in zip(("extraction","arithmetic","structure"),qs,(k,x+y,json.dumps({"n":x},separators=(",",":")))):
            rows.append({"group":g,"lang":lang,"prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":str(a)})
    rows.extend(new_conditions(24,202612060713,True))
    rules=[("Can absence of a witness establish a negative?","no"),("Keep uncertain evidence unresolved?","yes"),
           ("Is a successful build proof of correct answers?","no"),("Reject a mismatched digest?","yes"),
           ("Does inspection confer write access?","no"),("Preserve a valid receipt?","yes"),
           ("Does one scoped success prove everything?","no"),("Block a known regression?","yes"),
           ("Can an older writer replace newer evidence?","no"),("Bind both rivals to identical evidence?","yes"),
           ("Does a suggestion alone permit execution?","no"),("Count a duplicate receipt once?","yes"),
           ("Нет свидетеля. Значит, провал?","нет"),("Неясный итог оставить неизвестным?","да"),
           ("Сборка доказывает верность ответа?","нет"),("Неверный хеш: отказать?","да"),
           ("Просмотр даёт право записи?","нет"),("Хранить верную квитанцию?","да"),
           ("Один успех доказывает всё?","нет"),("Блокировать регрессию?","да"),
           ("Старый статус может стереть новый?","нет"),("Сравнивать на одних данных?","да"),
           ("Совет сам разрешает действие?","нет"),("Дубль учитывать один раз?","да")]
    for q,a in rules:
        ru=a in ("да","нет")
        rows.append({"group":"rules","lang":"ru" if ru else "en","prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":a})
    assert len(rows)==120 and len({r["prompt"] for r in rows})==120
    return rows
def features(text):
    # Fixed hashed byte bigrams/trigrams. No keyword table or task metadata.
    b=text.casefold().encode("utf-8");v=torch.zeros(1024)
    for n in (2,3):
        for i in range(len(b)-n+1):
            key=int.from_bytes(b[i:i+n],"little")*2654435761%1024
            v[key]+=1
    return F.normalize(v,dim=0)
def router_fit(rows,other):
    seed_everything(202612060714)
    x=torch.stack([features(r["prompt"]) for r in rows]+[features(s) for s in other])
    y=torch.tensor([GROUPS.index(r["group"]) for r in rows]+[5]*len(other))
    model=nn.Linear(1024,6)
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.01)
    counts=torch.bincount(y,minlength=6).float()
    for _ in range(180):
        loss=F.cross_entropy(model(x),y,weight=counts.reciprocal())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval()
@torch.no_grad()
def select(router,prompt):
    prob=router(features(prompt)).softmax(-1)
    k=int(prob.argmax());confidence=float(prob[k])
    return (GROUPS[k] if k<5 and confidence>=.60 else "fallback"),confidence
def save(route,path,label):
    torch.save({"schema":"janus.language_residual.v1","base_sha256":PARENT,"kind":"linear","phase":label,"adapter":route.adapter.state_dict(),"research_only":True},path)
    return digest(path)
def main():
    p=argparse.ArgumentParser()
    for k in ("registry","source","archive","out"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    parent=a.source/"janus_model/checkpoints/promoted.pt";anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    d=a.archive/"research/organism_homeostasis/weight_archive/exam06/47640013061"
    e=a.archive/"research/organism_homeostasis/weight_archive/exam05/47639298708"
    checks={d/"linear_overfit.pt":OLD,d/"tiny_train.json":"d5d1e26a3eef2cfc76f8b01ad5d2ccb8777541fc301f284a411c950d34eb26c4",d/"train_pairs.json":"3659891d6a87fa9f05b40ad3811d8452be2a7ef6072963992eb3fbdda06e15d9",d/"linear_overfit_tiny.json":"70882fb55e785acc7a46dcd897627f15aaa32858cac33ed298cabbaedd7c539f",d/"fresh_exam.json":"e7007baef5d51626018df315bf7ebd48c4e9bead3cd5e6236e7af8148ad22845",e/"exam_pairs.json":"acf83d26aa82aa6079b11ff089e5a8dca54ede13449295b526e6b78c16bb1d1c",parent:PARENT,anchor:"d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558"}
    assert all(digest(p)==h for p,h in checks.items())
    tr=json.loads((d/"train_pairs.json").read_text());tiny=json.loads((d/"tiny_train.json").read_text())
    old=json.loads((d/"linear_overfit_tiny.json").read_text())
    previous=json.loads((d/"fresh_exam.json").read_text())+json.loads((e/"exam_pairs.json").read_text())
    tr+=new_conditions(96,202612060711)
    test=exam_rows()
    assert not {r["prompt"] for r in tr+tiny+previous}&{r["prompt"] for r in test}
    for r in tr+test: encode(r)
    write(a.out/"training_pairs.json",tr);write(a.out/"exam.json",test)
    _,hold=registry_only(a.registry,a.out)
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883"
    assert digest(a.out/"train.txt")=="b2f74a5138eedaa7db7f4880ddff1b4876d5dac1496278cf670c069b7c15c71f"
    base,_=load_checkpoint(parent,expected_sha256=PARENT);base.eval()
    snap={k:v.detach().clone() for k,v in base.state_dict().items()}
    obj=torch.load(d/"linear_overfit.pt",map_location="cpu",weights_only=True)
    assert obj["base_sha256"]==PARENT and obj["kind"]=="linear"
    def route():
        r=LanguageRoute(base,"linear");r.adapter.load_state_dict(obj["adapter"],strict=True);return r
    oldroute=route();oldfit=gen_eval(oldroute,tiny)
    assert [r["correct"] for r in oldfit]==[r["correct"] for r in old] and sum(r["correct"] for r in oldfit)==18
    baseline=gen_eval(base,test);oldfresh=gen_eval(oldroute,test)
    write(a.out/"base_outputs.json",baseline);write(a.out/"old_adapter_outputs.json",oldfresh)
    contract=contract_identity(anchor);anc=tokens(anchor)
    def metrics(m):
        return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),eval_loss(m,anc,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    original=metrics(base)
    def numerical(r):
        v=metrics(r);g=promotion_gate(candidate_loss=v[0],incumbent_loss=original[0],candidate_anchor_loss=v[1],incumbent_anchor_loss=original[1])
        return {"adaptive_loss":v[0],"anchor_loss":v[1],"gate":g}
    def fit(r,rows,steps,replay_rows=()):
        seed_everything(202612060715);rng=random.Random(202612060716)
        allrows=list(rows)+list(replay_rows);x,y=make_batch(allrows,list(range(len(allrows))),True)
        hs=[];zs=[]
        for i in range(0,len(allrows),16):
            h,z=r.features(x[i:i+16]);hs.append(h);zs.append(z)
        h,z=torch.cat(hs),torch.cat(zs)
        opt=torch.optim.AdamW(r.adapter.parameters(),lr=.001,weight_decay=.001)
        groups={g:[i for i,q in enumerate(rows) if q["group"]==g] for g in GROUPS}
        pools=[v for v in groups.values() if v]
        rp={g:[len(rows)+i for i,q in enumerate(replay_rows) if q["group"]==g] for g in GROUPS}
        rpools=[v for v in rp.values() if v]
        r.train()
        for step in range(steps):
            def sample(pools,n): return [rng.choice(rng.choice(pools)) for _ in range(n)]
            ids=sample(pools,8 if rpools else 12)+(sample(rpools,4) if rpools else [])
            pred=z[ids]+r.adapter(h[ids])
            loss=F.cross_entropy(pred.reshape(-1,258),y[ids].reshape(-1),ignore_index=-100)
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(r.adapter.parameters(),1,error_if_nonfinite=True);opt.step()
        return r.eval()
    def compare(rows,ref):
        return {"correct":sum(r["correct"] for r in rows),"n":len(rows),
                "lost":sum(b["correct"] and not c["correct"] for b,c in zip(ref,rows)),
                "won":sum(not b["correct"] and c["correct"] for b,c in zip(ref,rows))}
    def breakdown(rows):
        return {g:stats([r for r in rows if r["group"]==g]) for g in GROUPS}
    def summarize_arm(rows,ret):
        return {"fresh":breakdown(rows),"fresh_total":stats(rows),"retention":compare(ret,oldfit),
                "new_wins_vs_old_adapter":compare(rows,oldfresh)["won"],
                "lost_fresh_old_adapter":compare(rows,oldfresh)["lost"],
                "functional_gate":all(v["correct"]>=18 for v in breakdown(rows).values()) and compare(ret,oldfit)["lost"]==0}
    # Tiny predecessor remains immutable. Remove it from broad pool for a
    # clean replay ablation (otherwise tiny items occur implicitly).
    oldprompts={r["prompt"] for r in tiny}; broad=[r for r in tr if r["prompt"] not in oldprompts]
    results=[];artifacts={}
    for name,replay_rows in (("shared_no_replay",()),("shared_replay",tiny)):
        r=fit(route(),broad,480,replay_rows);dest=a.out/(name+".pt");artifacts[dest.name]=save(r,dest,name)
        rows=gen_eval(r,test);ret=gen_eval(r,tiny)
        write(a.out/(name+"_fresh.json"),rows);write(a.out/(name+"_retention.json"),ret)
        results.append({"arm":name,"steps":480,**summarize_arm(rows,ret),"active_original_gate":numerical(r)})
    specialists={}
    for g in GROUPS:
        r=fit(route(),[q for q in broad if q["group"]==g],96,[q for q in tiny if q["group"]==g])
        dest=a.out/("specialist_"+g+".pt");artifacts[dest.name]=save(r,dest,g);specialists[g]=r
    # Train routing only on prompt/group labels, never on answer strings.
    traintext=(a.out/"train.txt").read_text()
    other=[traintext[i:i+100] for i in range(1000,1000+120*131,131)]
    router=router_fit(tr,other)
    dest=a.out/"router.pt";torch.save({"schema":"janus.language_router.v1","labels":list(GROUPS)+["fallback"],"state":router.state_dict(),"threshold":.60,"research_only":True},dest);artifacts[dest.name]=digest(dest)
    # Separate oracle (upper bound with correct route supplied) and actual
    # learned prompt routing. No oracle metadata fed to learned selection.
    def dispatch(rows,oracle=False):
        out=[]
        for q in rows:
            g,conf=(q["group"],1.0) if oracle else select(router,q["prompt"])
            r=gen_eval(specialists[g] if g in specialists else base,[q])[0]
            out.append({**r,"selected_route":g,"route_confidence":conf})
        return out
    oracle=dispatch(test,True);learned=dispatch(test);ret_oracle=dispatch(tiny,True);ret=dispatch(tiny)
    for name,rows in (("oracle_fresh",oracle),("learned_fresh",learned),("oracle_retention",ret_oracle),("learned_retention",ret)): write(a.out/(name+".json"),rows)
    heldtext=(a.out/"holdout.txt").read_text();ood=[heldtext[i:i+100] for i in range(2000,2000+32*173,173)]
    ood_results=[{"prompt":s,"selected_route":select(router,s)[0],"confidence":select(router,s)[1]} for s in ood]
    write(a.out/"router_ood.json",ood_results)
    results.extend([{"arm":"specialist_oracle","steps":480,**summarize_arm(oracle,ret_oracle)},
                    {"arm":"specialist_learned","steps":480,**summarize_arm(learned,ret),
                     "route_correct":sum(r["selected_route"]==r["group"] for r in learned),
                     "route_fallback":sum(r["selected_route"]=="fallback" for r in learned),
                     "ood_fallback":sum(r["selected_route"]=="fallback" for r in ood_results),"ood_n":len(ood_results)}])
    # Unmodified predecessor, base, and immutable archived bytes are proven.
    for r in specialists.values():
        r.enabled=False
        assert torch.equal(r(torch.tensor([encode(tiny[0])[0]]))[0],base(torch.tensor([encode(tiny[0])[0]]))[0])
    assert tensors_equal(base,snap) and metrics(base)==original and all(digest(p)==h for p,h in checks.items())
    assert gen_eval(base,test)==baseline
    report={"schema":"janus.organism_homeostasis.p01g.v1","base_sha256":PARENT,"protected_predecessor_sha256":OLD,
            "predecessor_correct":18,"training_pairs":len(tr),"exam_pairs":len(test),"exam_sha256":digest(a.out/"exam.json"),
            "base_fresh":breakdown(baseline),"old_adapter_fresh":breakdown(oldfresh),"arms":results,"checkpoint_hashes":artifacts,
            "base_exact":True,"old_checkpoint_exact":True,"router_threshold":.60,"router_type":"trained hashed byte ngrams",
            "specialist_active_original_gate":"NOT_EVALUATED_AS_COMPOSITE_NO_PRODUCTION_ADMISSION",
            "conditional_answers":"two distinct varying labels, balanced truth","independent_snap":False,"production_authority":False,"gs_credit":0,
            "status":"RESEARCH_ONLY_REQUIRES_FRESH_POSTFREEZE_SNAP_AND_LIVE_ADMISSION"}
    write(a.out/"receipt.json",report);print("P01G_RECEIPT="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__": main()
