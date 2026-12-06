"""P0.1e: answer-supervised semantic plasticity experiment; never changes the incumbent."""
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
def main():
    p=argparse.ArgumentParser()
    for k in ("registry","source","start","prior-train","prior-exam","out"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    parent=a.source/"janus_model/checkpoints/promoted.pt"
    anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    assert digest(parent)==PARENT and digest(a.start)==START
    assert digest(a.prior_train)=="3659891d6a87fa9f05b40ad3811d8452be2a7ef6072963992eb3fbdda06e15d9"
    assert digest(a.prior_exam)=="acf83d26aa82aa6079b11ff089e5a8dca54ede13449295b526e6b78c16bb1d1c"
    assert digest(anchor)=="d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558"
    tr=json.loads(a.prior_train.read_text());old=json.loads(a.prior_exam.read_text())
    assert len(tr)==353
    tiny=[]
    for lang in ("en","ru"):
        for g in ("extraction","arithmetic","condition","structure","rules"):
            pool=[r for r in tr if r["lang"]==lang and r["group"]==g]
            tiny.extend(pool[:2])
    assert len(tiny)==20
    fresh=make_fresh({r["prompt"] for r in tr+old})
    write(a.out/"tiny_train.json",tiny);write(a.out/"train_pairs.json",tr);write(a.out/"fresh_exam.json",fresh)
    _,hold=registry_only(a.registry,a.out)
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883"
    anchor_stream=tokens(anchor);contract=contract_identity(anchor)
    incumbent,_=load_checkpoint(parent,expected_sha256=PARENT);incumbent.eval()
    # Compare disabled adapter against the EXACT incumbent, not merely its parent.
    base=incumbent
    snapshot={k:v.detach().clone() for k,v in base.state_dict().items()}
    def text_metrics(m):
        return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),
                eval_loss(m,anchor_stream,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    original=text_metrics(base)
    baseline=gen_eval(base,fresh);baseline_guard=gen_eval(base,fresh,True)
    write(a.out/"base_raw.json",baseline);write(a.out/"base_guard.json",baseline_guard)
    results=[]
    for kind in ("linear","mlp"):
        seed_everything(202612060602)
        route=LanguageRoute(base,kind);route.eval()
        probes=[torch.tensor([encode(r)[0]]) for r in tiny]
        with torch.no_grad():
            for x in probes:
                assert torch.equal(base(x)[0],route(x)[0]),"INITIAL_RESIDUAL_NOT_ZERO"
        opt=torch.optim.AdamW(route.adapter.parameters(),lr=2e-3,weight_decay=.001)
        rng=random.Random(202612060603)
        phases=[]
        # Cache exact frozen features for all training rows. No evaluation
        # features or target answers enter any optimizer.
        def cache(rows):
            x,y=make_batch(rows,list(range(len(rows))),True)
            chunks=[]
            for i in range(0,len(rows),16):
                h,z=route.features(x[i:i+16]);chunks.append((h,z))
            return torch.cat([q[0] for q in chunks]),torch.cat([q[1] for q in chunks]),y
        for phase,rows,steps in (("overfit",tiny,360),("broader",tr,480)):
            h,z,y=cache(rows); losses=[]
            route.train()
            for step in range(steps):
                ids=[rng.randrange(len(rows)) for _ in range(12)]
                pred=z[ids]+route.adapter(h[ids])
                loss=F.cross_entropy(pred.reshape(-1,258),y[ids].reshape(-1),ignore_index=-100)
                assert bool(torch.isfinite(loss))
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(route.adapter.parameters(),1,error_if_nonfinite=True);opt.step()
                losses.append(float(loss.detach()))
            route.eval()
            fit=gen_eval(route,tiny)
            write(a.out/(kind+"_"+phase+"_tiny.json"),fit)
            dest=a.out/(kind+"_"+phase+".pt")
            torch.save({"schema":"janus.language_residual.v1","base_sha256":PARENT,"kind":kind,"phase":phase,
                        "adapter":route.adapter.state_dict(),"research_only":True},dest)
            phases.append({"phase":phase,"steps":steps,"mean_last_20_loss":sum(losses[-20:])/20,
                           "tiny_fit":stats(fit),"adapter_sha256":digest(dest)})
        raw=gen_eval(route,fresh);guard=gen_eval(route,fresh,True)
        write(a.out/(kind+"_fresh_raw.json"),raw);write(a.out/(kind+"_fresh_guard.json"),guard)
        active=text_metrics(route)
        route.enabled=False
        with torch.no_grad():
            assert all(torch.equal(base(x)[0],route(x)[0]) for x in probes)
        disabled=text_metrics(route)
        assert disabled==original and tensors_equal(base,snapshot),"BASE_ROUTE_REGRESSION"
        disabled_outputs=gen_eval(route,fresh)
        assert disabled_outputs==baseline,"DISABLED_OUTPUT_DRIFT"
        assert digest(parent)==PARENT and digest(a.start)==START
        # Retain original gate for shared route evaluation. Exact unchanged
        # base is not a meaningful improvement and cannot pass that gate.
        gate=promotion_gate(candidate_loss=active[0],incumbent_loss=original[0],
                            candidate_anchor_loss=active[1],incumbent_anchor_loss=original[1])
        results.append({"arm":kind,"adapter_parameters":sum(p.numel() for p in route.adapter.parameters()),
                       "phases":phases,"fresh_raw":grouped(raw),"fresh_guard":grouped(guard),
                       "base_disabled_exact":True,"frozen_base_exact":True,
                       "active_adaptive_loss":active[0],"active_anchor_loss":active[1],
                       "disabled_adaptive_loss":disabled[0],"disabled_anchor_loss":disabled[1],"original_active_gate":gate,
                       "overfit_gate":phases[0]["tiny_fit"]["correct"]>=18,
                       "functional_raw_gate":all(v["correct"]>=36 for v in grouped(raw).values())})
    report={"schema":"janus.organism_homeostasis.p01f.v1","base_sha256":PARENT,"archived_projection_sha256":START,
            "archived_projection_used_for_training":False,"base_choice":"EXACT_INCUMBENT_FOR_ROUTE_ISOLATION",
            "training_pairs":len(tr),"tiny_pairs":len(tiny),"fresh_pairs":len(fresh),"fresh_sha256":digest(a.out/"fresh_exam.json"),
            "base_raw":grouped(baseline),"base_guard":grouped(baseline_guard),"original_text_losses":original,
            "arms":results,"utf8_guard":"SYNTAX_ONLY_NOT_ANSWER_FILTER","external_independent_custodian":False,
            "synthetic_diagnostic_only":True,"live_aura":False,"production_authority":False,"gs_credit":0,
            "status":"RESEARCH_ONLY_REQUIRES_POSTFREEZE_SNAP_AND_REPEAT_LEARNING"}
    write(a.out/"receipt.json",report);print("P01F_RECEIPT="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__": main()
