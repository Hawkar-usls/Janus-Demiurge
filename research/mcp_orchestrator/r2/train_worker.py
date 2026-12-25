"""P0.1j: isolated numerical grounding and matched feature ablation."""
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
REPLAY="8a7c64422484fd3d8a77136f68b3f444a57f3554dfb7d96b8594f364efc2f0ea"
class SequenceResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte=nn.Embedding(258,64)
        self.pos=nn.Embedding(128,64)
        self.project=nn.Linear(128,64)
        self.block=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,dropout=0.0,batch_first=True,norm_first=True)
        self.norm=nn.LayerNorm(64)
        self.out=nn.Linear(64,258)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,h):
        t=x.shape[1]
        mask=torch.triu(torch.ones(t,t,dtype=torch.bool,device=x.device),diagonal=1)
        z=self.byte(x)+self.pos(torch.arange(t,device=x.device))[None,:,:]+self.project(h)
        return self.out(self.norm(self.block(z,src_mask=mask)))

class Cortex(LanguageRoute):
    def __init__(self,base,state,sequence):
        super().__init__(base,"linear")
        self.adapter.load_state_dict(state,strict=True)
        self.sequence=SequenceResidual() if sequence else None
    def residual(self,x,h,z):
        pred=z+self.adapter(h)
        return pred if self.sequence is None else pred+self.sequence(x,h)
    def forward(self,x,targets=None):
        if not self.enabled: return self.base(x,targets)
        h,z=self.features(x)
        logits=self.residual(x,h,z)
        loss=None if targets is None else F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
        return logits,loss

SEQUENCE_PARENT="3f79c161ae2fd814bfd4ce2d8ccb24c39597e0b90c83905d7209a86b181e4e1c"
FAMILIES=("copy","sum","select","json","sum_json","select_json","copy_json")
PRIMITIVES=FAMILIES[:4]
COMPOSITIONS=FAMILIES[4:6]
class MatchedBlock(nn.Module):
    # Both mixers use 3*d*d+3*d+d*d+d parameters. In the control
    # the three projections interact only at the same token position.
    def __init__(self,attention):
        super().__init__()
        self.attention=attention
        self.byte=nn.Embedding(258,64);self.pos=nn.Embedding(128,64)
        self.project=nn.Linear(128,64)
        self.qkv=nn.Linear(64,192);self.mix=nn.Linear(64,64)
        self.n1=nn.LayerNorm(64);self.n2=nn.LayerNorm(64);self.n3=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.out=nn.Linear(64,258)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,h):
        b,t=x.shape
        v=self.byte(x)+self.pos(torch.arange(t,device=x.device))[None,:,:]+self.project(h)
        q,k,z=self.qkv(self.n1(v)).chunk(3,dim=-1)
        if self.attention:
            def heads(a): return a.reshape(b,t,4,16).transpose(1,2)
            z=F.scaled_dot_product_attention(heads(q),heads(k),heads(z),dropout_p=0.0,is_causal=True).transpose(1,2).reshape(b,t,64)
        else: z=z*torch.sigmoid(q)*torch.sigmoid(k)
        v=v+self.mix(z);v=v+self.ff(self.n2(v))
        return self.out(self.n3(v))

class CompositionRoute(nn.Module):
    def __init__(self,previous,attention):
        super().__init__()
        self.previous=previous;self.config=previous.config
        for p in previous.parameters(): p.requires_grad_(False)
        self.extra=MatchedBlock(attention)
        self.enabled=True;self.previous_only=False
    def train(self,mode=True):
        super().train(mode);self.previous.eval();return self
    def forward(self,x,targets=None):
        if not self.enabled: return self.previous.base(x,targets)
        if self.previous_only: return self.previous(x,targets)
        with torch.no_grad():
            h,z=self.previous.features(x);z=self.previous.residual(x,h,z)
        logits=z+self.extra(x,h)
        loss=None if targets is None else F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
        return logits,loss

COMP_PARENT="a676c52c80a3c7523be7b9acdd2f2cb96f61d5dc7a244da1aff7bd07ceddd668"
NUM_GROUPS=("copy","sum","select","json")
class DigitBlock(MatchedBlock):
    def __init__(self,numeric):
        super().__init__(True)
        self.numeric=numeric
        self.category=nn.Embedding(11,64)
        self.run_position=nn.Embedding(8,64)
    def forward(self,x,h):
        b,t=x.shape
        pos=torch.arange(t,device=x.device)[None,:].expand(b,t)
        if self.numeric:
            digit=(x>=48)&(x<=57)
            category=torch.where(digit,x-47,0)
            # Causal digit-run index from the left; no parsed operands,
            # answer labels, lookahead, arithmetic, or copy operation.
            last_non_digit=torch.where(~digit,pos,torch.full_like(pos,-1)).cummax(dim=1).values
            run=torch.where(digit,(pos-last_non_digit).clamp(max=7),0)
        else:
            # Same embedding tables and attention capacity, generic
            # byte buckets and absolute position instead of digit features.
            category=x.remainder(11)
            run=pos.remainder(8)
        v=self.byte(x)+self.pos(pos)+self.project(h)+self.category(category)+self.run_position(run)
        q,k,z=self.qkv(self.n1(v)).chunk(3,dim=-1)
        def heads(a):return a.reshape(b,t,4,16).transpose(1,2)
        z=F.scaled_dot_product_attention(heads(q),heads(k),heads(z),dropout_p=0.0,is_causal=True).transpose(1,2).reshape(b,t,64)
        v=v+self.mix(z);v=v+self.ff(self.n2(v))
        return self.out(self.n3(v))

class NumberRoute(nn.Module):
    def __init__(self,previous,numeric):
        super().__init__()
        self.previous=previous;self.config=previous.config
        for p in previous.parameters():p.requires_grad_(False)
        self.extra=DigitBlock(numeric)
        self.enabled=True;self.previous_only=False
    def train(self,mode=True):
        super().train(mode);self.previous.eval();return self
    @torch.no_grad()
    def features(self,x):
        h,z=self.previous.previous.features(x)
        z=self.previous.previous.residual(x,h,z)+self.previous.extra(x,h)
        return h,z
    def forward(self,x,targets=None):
        if not self.enabled:return self.previous.previous.base(x,targets)
        if self.previous_only:return self.previous(x,targets)
        h,z=self.features(x);logits=z+self.extra(x,h)
        loss=None if targets is None else F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
        return logits,loss

def row(f,a,b,flag,ru,band,test,style=0):
    if f=="copy":
        if test:q=f"Число {a}. Напиши его." if ru else f"Number {a}; echo it."
        elif style:q=f"Повтори число: {a}." if ru else f"Repeat number: {a}."
        else:q=f"Копия {a}?" if ru else f"Copy {a}?"
        ans=str(a)
    elif f=="sum":
        if test:q=f"Сумма чисел {a} и {b}?" if ru else f"Total of numbers {a} and {b}?"
        elif style:q=f"Сложение: {a}, {b}." if ru else f"Addition: {a}, {b}."
        else:q=f"Посчитай {a}+{b}." if ru else f"Compute {a}+{b}."
        ans=str(a+b)
    elif f=="select":
        if test:q=f"Выбор {flag}. A={a}, B={b}. 1:A,0:B." if ru else f"Choice {flag}. A={a}, B={b}. 1:A,0:B."
        elif style:q=f"Бит {flag}: 0->{b},1->{a}." if ru else f"Bit {flag}: 0->{b},1->{a}."
        else:q=f"Бит {flag}: 1->{a},0->{b}." if ru else f"Bit {flag}: 1->{a},0->{b}."
        ans=str(a if flag else b)
    else:
        if test:q=f"Число {a} в JSON с ключом n." if ru else f"Number {a} as JSON with key n."
        elif style:q=f"JSON объект n, значение {a}." if ru else f"JSON object n, value {a}."
        else:q=f"Запиши n:{a} в JSON." if ru else f"Write n:{a} in JSON."
        ans=json.dumps({"n":a},separators=(",",":"))
    return {"family":f,"group":{"copy":"extraction","sum":"arithmetic","select":"condition","json":"structure"}[f],
            "band":band,"lang":"ru" if ru else "en","operands":[a,b],"flag":flag,
            "prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":ans}

def partition(a,b):return (a*7+b*11)%5
def datasets():
    rng=random.Random(202612061001);train=[];test=[]
    for band in ("single","double"):
        vals=list(range(10)) if band=="single" else list(range(10,40))
        ev=vals if band=="single" else list(range(40,70))
        for ru in (False,True):
            for f in NUM_GROUPS:
                if f in ("copy","json"):
                    for a in vals:
                        for style in (0,1):train.append(row(f,a,0,0,ru,band,False,style))
                    picked=rng.sample(ev,8)
                    for a in picked:test.append(row(f,a,0,0,ru,band,True))
                else:
                    pairs=[(a,b) for a in vals for b in vals if a!=b and partition(a,b)!=0]
                    rng.shuffle(pairs);pairs=pairs[:64 if band=="single" else 128]
                    for i,(a,b) in enumerate(pairs):
                        for flag in ((0,1) if f=="select" else (0,)):
                            train.append(row(f,a,b,flag,ru,band,False,i%2))
                    ep=[(a,b) for a in ev for b in ev if a!=b and partition(a,b)==0]
                    rng.shuffle(ep)
                    for i,(a,b) in enumerate(ep[:8]):test.append(row(f,a,b,i%2 if f=="select" else 0,ru,band,True))
    assert len(test)==128 and len({r["prompt"] for r in test})==128
    assert len({r["prompt"] for r in train})==len(train)
    assert not {r["prompt"] for r in train}&{r["prompt"] for r in test}
    assert all(partition(*r["operands"])!=0 for r in train if r["family"] in ("sum","select"))
    assert all(partition(*r["operands"])==0 for r in test if r["family"] in ("sum","select"))
    return train,test

def compare(before,after):
    assert len(before)==len(after) and all(a["prompt"]==b["prompt"] for a,b in zip(before,after))
    return {"n":len(after),"correct":sum(r["correct"] for r in after),"lost":sum(a["correct"] and not b["correct"] for a,b in zip(before,after)),"won":sum(not a["correct"] and b["correct"] for a,b in zip(before,after))}
def summary(rows):
    return {b:{f:stats([r for r in rows if r["band"]==b and r["family"]==f]) for f in NUM_GROUPS} for b in ("single","double")}
def main():
    p=argparse.ArgumentParser()
    for k in ("registry","source","archive","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--task",choices=("byte_seed1","digit_seed1","byte_seed2","digit_seed2"),required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    root=a.archive/"research/organism_homeostasis/weight_archive"
    i=root/"exam09/47643395736";h=root/"exam08/47642783313";g=root/"exam07/47641210084"
    f=root/"exam06/47640013061";e=root/"exam05/47639298708"
    parent=a.source/"janus_model/checkpoints/promoted.pt";anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    checks={parent:PARENT,anchor:"d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558",
        h/"sequence_attention.pt":SEQUENCE_PARENT,i/"attention_consolidation.pt":COMP_PARENT,
        i/"curriculum.json":"1c93222da5bc6292c492e5871ec1620068218fd6ad21620535c4e07590e6b5a6",
        i/"replay.json":"c82b2143792827432c8f65a5497b91f752f79b3ec97db1ec28c02a881519ef93",
        i/"tiny.json":"d5d1e26a3eef2cfc76f8b01ad5d2ccb8777541fc301f284a411c950d34eb26c4",
        i/"exam.json":"8414ce1f7ba57f2b6b0e3c4379bfe3f2a16255e7e8de59ad6d0f611e432db5d7",
        i/"attention_exam.json":"9eb1b2d7ed8f026105cf778ce64d95ae14a77fd41d15d4e23f603385df4b6996",
        i/"attention_tiny.json":"e9f4b877be6488e204d9f20a6f39542c1527597b7244f4aed21c5ca0e19b0843",
        i/"attention_prior07.json":"8aa744ff6ddbeb0b25acb182ecc91b3032315b4db7c5fd1c0027d39026289457",
        i/"attention_prior08.json":"adbb27b6ad0305a555ba4802d783c1796cc3d6100b3f97a30f0cf763911731b7",
        g/"exam.json":"b1e14acf7456e9856deead357b1819681ec787418ea449bc75699b9031c64ffb",
        h/"fresh.json":"681051ded512646c12e9c7134840bab6b0aaa6a9607cee8db8315a8e7ac81832",
        f/"fresh_exam.json":"e7007baef5d51626018df315bf7ebd48c4e9bead3cd5e6236e7af8148ad22845",
        e/"exam_pairs.json":"acf83d26aa82aa6079b11ff089e5a8dca54ede13449295b526e6b78c16bb1d1c"}
    assert all(digest(path)==sha for path,sha in checks.items()),"SOURCE_HASH_MISMATCH"
    def read(path):return json.loads(path.read_text())
    tiny=read(i/"tiny.json")
    priors=[read(g/"exam.json"),read(h/"fresh.json"),read(i/"exam.json")]
    refs=[read(i/"attention_prior07.json"),read(i/"attention_prior08.json"),read(i/"attention_exam.json")]
    tiny_ref=read(i/"attention_tiny.json")
    replay=list({r["prompt"]:r for r in read(i/"curriculum.json")+read(i/"replay.json")}.values())
    tp={r["prompt"] for r in tiny};replay=[r for r in replay if r["prompt"] not in tp]
    known={r["prompt"] for r in sum(priors,[])+read(f/"fresh_exam.json")+read(e/"exam_pairs.json")}
    train,test=datasets()
    assert not known&{r["prompt"] for r in train+replay+tiny}
    assert not (known|{r["prompt"] for r in train+replay+tiny})&{r["prompt"] for r in test}
    for r in train+test+replay+tiny:encode(r)
    write(a.out/"train.json",train);write(a.out/"exam.json",test);write(a.out/"replay.json",replay)
    _,hold=registry_only(a.registry,a.out)
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883"
    base,_=load_checkpoint(parent,expected_sha256=PARENT);base.eval()
    s=torch.load(h/"sequence_attention.pt",map_location="cpu",weights_only=True)
    c=torch.load(i/"attention_consolidation.pt",map_location="cpu",weights_only=True)
    assert s["base_sha256"]==PARENT and c["base_sha256"]==PARENT and c["sequence_parent_sha256"]==SEQUENCE_PARENT and c["mixer"]=="attention"
    seq=Cortex(base,s["adapter"],True);seq.sequence.load_state_dict(s["sequence"],strict=True);seq.eval()
    previous=CompositionRoute(seq,True);previous.extra.load_state_dict(c["extra"],strict=True);previous.eval()
    for p in previous.parameters():p.requires_grad_(False)
    snapshot={k:v.detach().clone() for k,v in previous.state_dict().items()}
    for rows,ref in [(tiny,tiny_ref)]+list(zip(priors,refs)):
        actual=gen_eval(previous,rows)
        assert [r["correct"] for r in actual]==[r["correct"] for r in ref],"PREDECESSOR_REPLAY_MISMATCH"
    base_test=gen_eval(base,test);prev_test=gen_eval(previous,test)
    write(a.out/"base_exam.json",base_test);write(a.out/"predecessor_exam.json",prev_test)
    contract=contract_identity(anchor);anc=tokens(anchor)
    def metrics(m):return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),eval_loss(m,anc,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    base_losses=metrics(base);prev_losses=metrics(previous)
    rows=train+replay+tiny;x,y=make_batch(rows,list(range(len(rows))),True)
    hs=[];zs=[]
    cache=NumberRoute(previous,False).eval()
    for j in range(0,len(rows),16):
        hh,zz=cache.features(x[j:j+16]);hs.append(hh);zs.append(zz)
    hidden,logits=torch.cat(hs),torch.cat(zs)
    pools={b:[[j for j,r in enumerate(train) if r["band"]==b and r["family"]==f] for f in NUM_GROUPS] for b in ("single","double")}
    rp=[[len(train)+j for j,r in enumerate(replay) if r["group"]==q] for q in GROUPS]
    tiny_ids=list(range(len(train)+len(replay),len(rows)))
    assert all(rp) and all(all(v) for v in pools.values())
    arms=[];hashes={}
    for name,numeric in ((a.task,a.task.startswith("digit")),):
        seed_everything(202612061002+int(a.task[-1])*100);m=NumberRoute(previous,numeric).eval()
        params=list(m.extra.parameters());count=sum(p.numel() for p in params)
        if arms:assert count==arms[0]["trainable_parameters"]
        with torch.no_grad():
            for r in tiny:
                xx=torch.tensor([encode(r)[0]])
                assert torch.equal(previous(xx)[0],m(xx)[0])
        opt=torch.optim.AdamW(params,lr=.002,weight_decay=.001)
        rng=random.Random(202612061003+int(a.task[-1])*100);phases=[]
        for stage,steps in (("single",600),("double",600),("mixed",600)):
            m.train();losses=[]
            for _ in range(steps):
                def sample(p,n):return [rng.choice(rng.choice(p)) for _ in range(n)]
                if stage=="single":ids=sample(pools["single"],6)
                elif stage=="double":ids=sample(pools["single"],2)+sample(pools["double"],4)
                else:ids=sample(pools["single"],3)+sample(pools["double"],3)
                ids+=sample(rp,4)+[rng.choice(tiny_ids) for _ in range(2)]
                pred=logits[ids]+m.extra(x[ids],hidden[ids])
                loss=F.cross_entropy(pred.reshape(-1,258),y[ids].reshape(-1),ignore_index=-100)
                assert bool(torch.isfinite(loss))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
                losses.append(float(loss.detach()))
            m.eval();dest=a.out/(name+"_"+stage+".pt")
            torch.save({"schema":"janus.numeric_residual.v1","base_sha256":PARENT,"composition_parent_sha256":COMP_PARENT,
                        "numeric":numeric,"stage":stage,"extra":m.extra.state_dict(),"research_only":True},dest)
            hashes[dest.name]=digest(dest)
            fit=gen_eval(m,tiny);write(a.out/(name+"_"+stage+"_tiny.json"),fit)
            phases.append({"stage":stage,"steps":steps,"last20_loss":sum(losses[-20:])/20,"tiny":stats(fit)})
        fr=gen_eval(m,test);ret=gen_eval(m,tiny);prior_results=[gen_eval(m,p) for p in priors]
        write(a.out/(name+"_exam.json"),fr);write(a.out/(name+"_tiny.json"),ret)
        for j,rs in enumerate(prior_results,7):write(a.out/(name+"_prior"+str(j)+".json"),rs)
        active=metrics(m);gate=promotion_gate(candidate_loss=active[0],incumbent_loss=base_losses[0],candidate_anchor_loss=active[1],incumbent_anchor_loss=base_losses[1])
        delta=0.
        with torch.no_grad():
            for r in tiny[:5]+test[:4]:
                xx=torch.tensor([encode(r)[0]])
                extended=torch.cat([xx,torch.tensor([[49,50,51]])],dim=1)
                delta=max(delta,float((m(xx)[0]-m(extended)[0][:,:xx.shape[1]]).abs().max()))
        assert delta<1e-4,"CAUSAL_PREFIX"
        m.previous_only=True
        assert metrics(m)==prev_losses and gen_eval(m,test)==prev_test
        m.enabled=False
        assert metrics(m)==base_losses and gen_eval(m,test)==base_test and tensors_equal(previous,snapshot)
        retention=[compare(tiny_ref,ret)]+[compare(a,b) for a,b in zip(refs,prior_results)]
        fresh=summary(fr)
        arms.append({"arm":name,"trainable_parameters":count,"phases":phases,"fresh":fresh,"fresh_total":stats(fr),
                     "fresh_vs_predecessor":compare(prev_test,fr),"retention":retention,
                     "causal_prefix_max_delta":delta,"previous_disabled_extra_exact":True,"base_disabled_all_exact":True,
                     "active_adaptive_loss":active[0],"active_anchor_loss":active[1],"original_active_gate":gate,
                     "functional_gate":all(v["correct"]>=12 for band in fresh.values() for v in band.values()) and all(v["lost"]==0 for v in retention)})
    assert tensors_equal(previous,snapshot) and all(digest(path)==sha for path,sha in checks.items())
    report={"schema":"janus.organism_homeostasis.p01j.v1","base_sha256":PARENT,"composition_parent_sha256":COMP_PARENT,
            "train_pairs":len(train),"replay_pairs":len(replay),"tiny_pairs":len(tiny),"exam_pairs":len(test),"prior_exam_pairs":sum(map(len,priors)),
            "exam_sha256":digest(a.out/"exam.json"),"base_fresh":summary(base_test),"predecessor_fresh":summary(prev_test),
            "base_losses":base_losses,"predecessor_losses":prev_losses,"arms":arms,"checkpoint_hashes":hashes,
            "matched_trainable_capacity":True,"matched_updates":True,"matched_attention_structure":True,
            "feature_ablation":"digit identity and causal digit-run index versus generic byte buckets and absolute position",
            "numeric_training_range":"single 0..9; double 10..39","double_test_range":"40..69",
            "binary_pair_partitioned_in_new_curriculum":True,"historical_operand_overlap_possible":True,
            "no_runtime_arithmetic":True,"predecessor_exact":True,"prior_exam_prompts_excluded":True,"independent_snap":False,
            "production_authority":False,"gs_credit":0,"status":"RESEARCH_ONLY_REQUIRES_POSTFREEZE_SNAP_AND_LIVE_ADMISSION"}
    write(a.out/"receipt.json",report);print("R2_TRAINING_RECEIPT="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
