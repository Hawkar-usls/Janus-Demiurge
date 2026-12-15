"""P0.1i: matched-capacity compositional curriculum on an immutable sequence predecessor."""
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

def example(family,x,y,ru,test,flag):
    # A fixed semantic generator, with no answer-bearing runtime helper.
    # The test templates differ from all training templates.
    a=x;b=y
    if family=="copy":
        q=(f"Верни число {a}." if ru else f"Return number {a}.") if test else (f"Повтори {a}." if ru else f"Repeat {a}.")
        answer=str(a)
    elif family=="sum":
        q=(f"Найди сумму {a} и {b}." if ru else f"Find the sum of {a} and {b}.") if test else (f"Сложи {a}+{b}." if ru else f"Add {a}+{b}.")
        answer=str(a+b)
    elif family=="select":
        q=(f"При {flag} выбери: 1={a},0={b}." if ru else f"Flag {flag}; pick 1:{a},0:{b}.") if test else (f"Флаг {flag}: 1={a}; 0={b}." if ru else f"Choose: flag {flag}; 1={a}; 0={b}.")
        answer=str(a if flag else b)
    elif family=="json":
        q=(f"Объект JSON, значение n — {a}." if ru else f"JSON object, n has value {a}.") if test else (f"JSON n:{a}." if ru else f"JSON n:{a}.")
        answer=json.dumps({"n":a},separators=(",",":"))
    elif family=="sum_json":
        q=(f"Сумму {a} и {b} запиши в JSON n." if ru else f"Put the sum of {a} and {b} in JSON n.") if test else (f"JSON n = {a}+{b}." if ru else f"JSON n = {a}+{b}.")
        answer=json.dumps({"n":a+b},separators=(",",":"))
    elif family=="select_json":
        q=(f"Флаг {flag}, 1:{a}, 0:{b}; ответ JSON n." if ru else f"Flag {flag}, 1:{a}, 0:{b}; output JSON n.") if test else (f"JSON n, выбор {flag}: 1={a};0={b}." if ru else f"JSON n, select {flag}: 1={a};0={b}.")
        answer=json.dumps({"n":a if flag else b},separators=(",",":"))
    else:
        assert family=="copy_json" and test
        q=f"Скопируй {a} в объект JSON с ключом n." if ru else f"Copy {a} into JSON object with key n."
        answer=json.dumps({"n":a},separators=(",",":"))
    group="structure" if family.endswith("json") else {"copy":"extraction","sum":"arithmetic","select":"condition"}[family]
    return {"family":family,"group":group,"lang":"ru" if ru else "en","prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":answer,"operands":[a,b],"flag":flag}

def partition(a,b): return (a*7+b*11)%5
def curriculum(test=False):
    rng=random.Random(202612060902 if test else 202612060901)
    rows=[]
    for family in (FAMILIES if test else PRIMITIVES+COMPOSITIONS):
        unary=family in ("copy","json","copy_json")
        for ru in (False,True):
            if unary:
                # Reuse familiar values with new prompt families; explicitly
                # not unseen primitive values. Entire copy_json wording held out.
                pairs=[(a,0,0) for a in range(20)]
            else:
                pairs=[(a,b,flag) for a in range(10) for b in range(10) if a!=b
                       and ((partition(a,b)==0)==test) for flag in ((0,1) if family.startswith("select") else (0,))]
            rng.shuffle(pairs)
            if family.startswith("select"):
                quota=6 if test else 30
                chosen=[q for flag in (0,1) for q in [p for p in pairs if p[2]==flag][:quota]]
            else: chosen=pairs[:12 if test else (20 if unary else 60)]
            for a,b,flag in chosen: rows.append(example(family,a,b,ru,test,flag))
    assert len({r["prompt"] for r in rows})==len(rows)
    return rows

def compare(before,after):
    assert len(before)==len(after) and all(a["prompt"]==b["prompt"] for a,b in zip(before,after))
    return {"n":len(after),"correct":sum(r["correct"] for r in after),"lost":sum(a["correct"] and not b["correct"] for a,b in zip(before,after)),"won":sum(not a["correct"] and b["correct"] for a,b in zip(before,after))}
def families(rows): return {f:stats([r for r in rows if r["family"]==f]) for f in FAMILIES if any(r["family"]==f for r in rows)}
def main():
    p=argparse.ArgumentParser()
    for k in ("registry","source","archive","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    root=a.archive/"research/organism_homeostasis/weight_archive"
    h=root/"exam08/47642783313";g=root/"exam07/47641210084";f=root/"exam06/47640013061";e=root/"exam05/47639298708"
    parent=a.source/"janus_model/checkpoints/promoted.pt";anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    checks={parent:PARENT,anchor:"d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558",
       h/"sequence_attention.pt":SEQUENCE_PARENT,h/"train.json":"d327917d9b7416322ea996e8b508bf8ee20ba58cd127c059e0abbd5e0f59c147",
       h/"replay.json":"0b5227dee5f7f580dd4140622c4e1a53d70428371abb80f42dc5ec23a6a01af9",
       h/"tiny.json":"d5d1e26a3eef2cfc76f8b01ad5d2ccb8777541fc301f284a411c950d34eb26c4",
       h/"fresh.json":"681051ded512646c12e9c7134840bab6b0aaa6a9607cee8db8315a8e7ac81832",
       h/"sequence_attention_fresh.json":"a4ddfe163450f89edfff5de3b7021cdd63d69612e57d044c58f6a53ca3a3e855",
       h/"sequence_attention_prior.json":"06c4929129950c0874064c44383fcd57edafbb727423bb733604d2b9b8c33415",
       h/"sequence_attention_tiny.json":"8122e590d49acee470681498243dfcc8e23d47f535f8f3c293c32822f22fff89",
       g/"exam.json":"b1e14acf7456e9856deead357b1819681ec787418ea449bc75699b9031c64ffb",
       f/"fresh_exam.json":"e7007baef5d51626018df315bf7ebd48c4e9bead3cd5e6236e7af8148ad22845",
       e/"exam_pairs.json":"acf83d26aa82aa6079b11ff089e5a8dca54ede13449295b526e6b78c16bb1d1c"}
    assert all(digest(path)==sha for path,sha in checks.items()),"SOURCE_HASH_MISMATCH"
    def read(path):return json.loads(path.read_text())
    tiny=read(h/"tiny.json")
    prior=read(g/"exam.json");prior2=read(h/"fresh.json")
    prior_scores=read(h/"sequence_attention_prior.json");prior2_scores=read(h/"sequence_attention_fresh.json");tiny_scores=read(h/"sequence_attention_tiny.json")
    replay=list({r["prompt"]:r for r in read(h/"train.json")+read(h/"replay.json")}.values())
    known={r["prompt"] for r in prior+prior2+read(f/"fresh_exam.json")+read(e/"exam_pairs.json")}
    train=curriculum();test=curriculum(True)
    assert len(test)==168 and not any(r["family"]=="copy_json" for r in train)
    assert not known&{r["prompt"] for r in train+replay+tiny}
    assert not ({r["prompt"] for r in train+replay+tiny}|known)&{r["prompt"] for r in test}
    assert all(partition(*r["operands"])!=0 for r in train if r["family"] not in ("copy","json"))
    assert all(partition(*r["operands"])==0 for r in test if r["family"] not in ("copy","json","copy_json"))
    for r in train+test+replay+tiny:encode(r)
    write(a.out/"curriculum.json",train);write(a.out/"exam.json",test);write(a.out/"replay.json",replay);write(a.out/"tiny.json",tiny)
    _,hold=registry_only(a.registry,a.out)
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883"
    base,_=load_checkpoint(parent,expected_sha256=PARENT);base.eval()
    obj=torch.load(h/"sequence_attention.pt",map_location="cpu",weights_only=True)
    assert obj["base_sha256"]==PARENT and obj["sequence"] is not None
    previous=Cortex(base,obj["adapter"],True);previous.sequence.load_state_dict(obj["sequence"],strict=True);previous.eval()
    for p in previous.parameters():p.requires_grad_(False)
    snapshot={k:v.detach().clone() for k,v in previous.state_dict().items()}
    references=[(tiny,tiny_scores),(prior,prior_scores),(prior2,prior2_scores)]
    for rows,expected in references:
        actual=gen_eval(previous,rows)
        assert [r["correct"] for r in actual]==[r["correct"] for r in expected],"PREDECESSOR_REPLAY_MISMATCH"
    original_base=gen_eval(base,test);original_prev=gen_eval(previous,test)
    write(a.out/"base_exam.json",original_base);write(a.out/"predecessor_exam.json",original_prev)
    contract=contract_identity(anchor);anc=tokens(anchor)
    def metrics(m):
        return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),eval_loss(m,anc,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    base_losses=metrics(base);previous_losses=metrics(previous)
    rows=train+replay+tiny;x,y=make_batch(rows,list(range(len(rows))),True)
    hs=[];zs=[]
    with torch.no_grad():
        for i in range(0,len(rows),16):
            xx=x[i:i+16];hh,zz=previous.features(xx);hs.append(hh);zs.append(previous.residual(xx,hh,zz))
    hidden,logits=torch.cat(hs),torch.cat(zs)
    primitive=[[i for i,r in enumerate(train) if r["family"]==f] for f in PRIMITIVES]
    composite=[[i for i,r in enumerate(train) if r["family"]==f] for f in COMPOSITIONS]
    replay_pools=[[len(train)+i for i,r in enumerate(replay) if r["group"]==g] for g in GROUPS]
    tiny_ids=list(range(len(train)+len(replay),len(rows)))
    assert all(primitive) and all(composite) and all(replay_pools)
    # All stages predeclared; training sample and optimizer update count
    # identical, no exam-driven checkpoint selection.
    arms=[];hashes={}
    for name,attention in (("pointwise",False),("attention",True)):
        seed_everything(202612060903);m=CompositionRoute(previous,attention).eval()
        params=list(m.extra.parameters())
        count=sum(p.numel() for p in params)
        if arms:assert count==arms[0]["trainable_parameters"],"CAPACITY_MISMATCH"
        with torch.no_grad():
            for r in tiny:
                ids=torch.tensor([encode(r)[0]])
                assert torch.equal(m(ids)[0],previous(ids)[0]),"INITIAL_ROUTE_DRIFT"
        opt=torch.optim.AdamW(params,lr=.002,weight_decay=.001)
        rng=random.Random(202612060904)
        phases=[]
        for stage,nsteps in (("primitive",400),("composition",400),("consolidation",400)):
            m.train();losses=[]
            for _ in range(nsteps):
                def sample(pools,n):return [rng.choice(rng.choice(pools)) for _ in range(n)]
                if stage=="primitive": ids=sample(primitive,6)
                elif stage=="composition": ids=sample(primitive,2)+sample(composite,4)
                else:ids=sample(primitive,3)+sample(composite,3)
                ids+=sample(replay_pools,4)+[rng.choice(tiny_ids) for _ in range(2)]
                pred=logits[ids]+m.extra(x[ids],hidden[ids])
                loss=F.cross_entropy(pred.reshape(-1,258),y[ids].reshape(-1),ignore_index=-100)
                assert bool(torch.isfinite(loss))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
                losses.append(float(loss.detach()))
            m.eval()
            dest=a.out/(name+"_"+stage+".pt")
            torch.save({"schema":"janus.composition_residual.v1","base_sha256":PARENT,"sequence_parent_sha256":SEQUENCE_PARENT,
                        "mixer":name,"stage":stage,"extra":m.extra.state_dict(),"research_only":True},dest)
            hashes[dest.name]=digest(dest)
            phase_fit=gen_eval(m,tiny)
            write(a.out/(name+"_"+stage+"_tiny.json"),phase_fit)
            phases.append({"stage":stage,"steps":nsteps,"last20_loss":sum(losses[-20:])/20,"tiny":stats(phase_fit)})
        fr=gen_eval(m,test);rr=gen_eval(m,tiny);p1=gen_eval(m,prior);p2=gen_eval(m,prior2)
        for name2,rs in (("exam",fr),("tiny",rr),("prior07",p1),("prior08",p2)):write(a.out/(name+"_"+name2+".json"),rs)
        active=metrics(m);gate=promotion_gate(candidate_loss=active[0],incumbent_loss=base_losses[0],candidate_anchor_loss=active[1],incumbent_anchor_loss=base_losses[1])
        delta=0.
        with torch.no_grad():
            for r in tiny[:5]:
                ids=torch.tensor([encode(r)[0]])
                extended=torch.cat([ids,torch.tensor([[65,66,67]])],dim=1)
                delta=max(delta,float((m(ids)[0]-m(extended)[0][:,:ids.shape[1]]).abs().max()))
        assert delta<1e-4,"CAUSAL_PREFIX"
        m.previous_only=True
        assert metrics(m)==previous_losses and gen_eval(m,test)==original_prev
        m.enabled=False
        assert metrics(m)==base_losses and gen_eval(m,test)==original_base and tensors_equal(previous,snapshot)
        ret=[compare(tiny_scores,rr),compare(prior_scores,p1),compare(prior2_scores,p2)]
        fam=families(fr)
        arms.append({"arm":name,"trainable_parameters":count,"phases":phases,"fresh":fam,"fresh_total":stats(fr),
                     "fresh_vs_predecessor":compare(original_prev,fr),"retention_tiny":ret[0],"retention_prior07":ret[1],"retention_prior08":ret[2],
                     "causal_prefix_max_delta":delta,"previous_disabled_extra_exact":True,"base_disabled_all_exact":True,
                     "active_adaptive_loss":active[0],"active_anchor_loss":active[1],"original_active_gate":gate,
                     "functional_diagnostic_gate":all(v["correct"]>=18 for v in fam.values()) and all(v["lost"]==0 for v in ret)})
    assert tensors_equal(previous,snapshot) and all(digest(path)==sha for path,sha in checks.items())
    report={"schema":"janus.organism_homeostasis.p01i.v1","base_sha256":PARENT,"sequence_parent_sha256":SEQUENCE_PARENT,
            "train_pairs":len(train),"replay_pairs":len(replay),"tiny_pairs":len(tiny),"exam_pairs":len(test),
            "exam_sha256":digest(a.out/"exam.json"),"base_fresh":families(original_base),"predecessor_fresh":families(original_prev),
            "base_losses":base_losses,"predecessor_losses":previous_losses,"arms":arms,"checkpoint_hashes":hashes,
            "matched_trainable_capacity":True,"matched_optimizer_steps":True,"matched_compute":False,
            "comparison_scope":"ADDITIONAL_ATTENTION_VS_POINTWISE_ON_SAME_FROZEN_ATTENTION_PREDECESSOR",
            "untrained_composition_family":"copy_json","unary_test_values_familiar":True,"binary_operands_partitioned":True,
            "predecessor_exact":True,"prior_exam_prompts_excluded":True,"independent_snap":False,
            "production_authority":False,"gs_credit":0,"status":"RESEARCH_ONLY_REQUIRES_POSTFREEZE_SNAP_AND_LIVE_ADMISSION"}
    write(a.out/"receipt.json",report);print("P01I_RECEIPT="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
