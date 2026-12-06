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

def main():
    p=argparse.ArgumentParser()
    for k in ("registry","source","start","prior-outputs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    parent=a.source/"janus_model/checkpoints/promoted.pt"
    anchor=a.source/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"
    assert digest(parent)==PARENT and digest(a.start)==START
    assert digest(anchor)=="d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558"
    diagnostic=diagnose(a.prior_outputs);write(a.out/"prior_diagnosis.json",diagnostic)
    print("EXAM04_RAW_DIAGNOSIS="+json.dumps(diagnostic,ensure_ascii=False),flush=True)
    train,hold=registry_only(a.registry,a.out)
    assert digest(a.out/"train.txt")=="b2f74a5138eedaa7db7f4880ddff1b4876d5dac1496278cf670c069b7c15c71f"
    assert digest(a.out/"holdout.txt")=="56d4edf83750b842daa8d764a1b607bbacab6fce5b4cbda1d5186576e9ce1883"
    tr,te=make_rows("train"),make_rows("test")
    assert len(te)==72 and not set(r["prompt"] for r in tr)&set(r["prompt"] for r in te)
    prior_prompts={r["prompt"] for r in json.loads(a.prior_outputs.read_text())}
    assert not prior_prompts&set(r["prompt"] for r in tr+te)
    for r in tr+te: encode(r)
    write(a.out/"train_pairs.json",tr);write(a.out/"exam_pairs.json",te)
    incumbent,_=load_checkpoint(parent,expected_sha256=PARENT)
    teacher,_=load_checkpoint(a.start,expected_sha256=START)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    contract=contract_identity(anchor); anchor_stream=tokens(anchor)
    def text_metrics(m):
        return [eval_loss(m,hold,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["adaptive"]["seed"])),
                eval_loss(m,anchor_stream,EVAL_BATCHES,EVAL_BATCH_SIZE,int(contract["anchor"]["seed"]))]
    base=text_metrics(incumbent); start=text_metrics(teacher)
    raw_base=evaluate(incumbent,te);raw_start=evaluate(teacher,te)
    write(a.out/"incumbent_outputs.json",raw_base);write(a.out/"start_outputs.json",raw_start)
    arms=[]
    for name,answer_only in (("full_sequence",False),("answer_only",True)):
        m,_=load_checkpoint(a.start,expected_sha256=START)
        seed_everything(202612060503)
        for k,p in m.named_parameters(): p.requires_grad_(k.startswith(("blocks.layers.1.","norm.")))
        params=[p for p in m.parameters() if p.requires_grad]
        frozen={k:p.detach().clone() for k,p in m.named_parameters() if not p.requires_grad}
        initial=[p.detach().clone() for p in params]
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
        rng=random.Random(202612060504); replay=torch.Generator().manual_seed(202612060505)
        proj=0; losses=[]
        for _ in range(480):
            m.train()
            x,y=make_batch(tr,[rng.randrange(len(tr)) for _ in range(12)],answer_only)
            logits,_=m(x)
            ce=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100)
            task=torch.autograd.grad(ce,params)
            rx,_=batch_from(train,12,m.config.context_length,replay)
            m.eval()
            with torch.no_grad(): old,_=teacher(rx)
            new,_=m(rx)
            kl=F.kl_div(F.log_softmax(new/2,dim=-1),F.softmax(old/2,dim=-1),reduction="none").sum(-1).mean()*4
            retain=torch.autograd.grad(kl,params)
            norm2=sum((r*r).sum() for r in retain)
            dot=sum((g*r).sum() for g,r in zip(task,retain))
            assert all(bool(torch.isfinite(v)) for v in (ce,kl,norm2,dot))
            if dot.item()<0 and norm2.item()>1e-20: task=tuple(g-dot/norm2*r for g,r in zip(task,retain))
            opt.zero_grad(set_to_none=True)
            for p,g,r in zip(params,task,retain): p.grad=(g+2*r).detach()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            with torch.no_grad(): prev=[p.detach().clone() for p in params]
            opt.step()
            with torch.no_grad():
                delta=[p-q for p,q in zip(params,prev)]
                d=sum((v*r).sum() for v,r in zip(delta,retain))
                if d.item()>0 and norm2.item()>1e-20:
                    for p,q,v,r in zip(params,prev,delta,retain): p.copy_(q+v-d/norm2*r)
                    proj+=1
            losses.append(float(ce))
        assert all(torch.equal(p,frozen[k]) for k,p in m.named_parameters() if k in frozen)
        changed=sum(int((p!=q).sum()) for p,q in zip(params,initial));assert changed>0
        # Save final weights before evaluating the sealed diagnostic set.
        dest=a.out/(name+".pt");save_checkpoint(dest,m,{"research_only":True,"parent_sha256":START,"arm":name})
        after=text_metrics(m); rows=evaluate(m,te);write(a.out/(name+"_outputs.json"),rows)
        groups=summarize(rows);lost=sum(b["correct"] and not r["correct"] for b,r in zip(raw_base,rows))
        wins=sum(not b["correct"] and r["correct"] and r["group"]!="rules" for b,r in zip(raw_base,rows))
        function=all(v["correct"]>=.75*v["n"] for v in groups.values()) and lost==0 and wins>=3
        gate=promotion_gate(candidate_loss=after[0],incumbent_loss=base[0],candidate_anchor_loss=after[1],incumbent_anchor_loss=base[1])
        arms.append({"arm":name,"answer_only":answer_only,"steps":480,"changed_elements":changed,
                     "frozen_parameters":sum(p.numel() for p in frozen.values()),"frozen_exact":True,"actual_update_projections":proj,
                     "mean_last_20_train_loss":sum(losses[-20:])/20,"groups":groups,"lost_incumbent_correct":lost,
                     "fresh_wins":wins,"functional_diagnostic_pass":function,"original_gate":gate,
                     "adaptive_loss":after[0],"anchor_loss":after[1],"weight_sha256":digest(dest)})
    assert digest(parent)==PARENT and digest(a.start)==START
    report={"schema":"janus.organism_homeostasis.p01e.v1","parent_sha256":PARENT,"start_sha256":START,
            "prior_outputs_sha256":digest(a.prior_outputs),"prior_diagnosis":diagnostic,
            "train_pairs":len(tr),"exam_pairs":len(te),"train_pairs_sha256":digest(a.out/"train_pairs.json"),
            "exam_pairs_sha256":digest(a.out/"exam_pairs.json"),"incumbent_groups":summarize(raw_base),"start_groups":summarize(raw_start),
            "incumbent_adaptive_loss":base[0],"incumbent_anchor_loss":base[1],"start_adaptive_loss":start[0],"start_anchor_loss":start[1],
            "arms":arms,"old_exam_used_for_training":False,"heldout_prompts_disjoint":True,"external_independent_custodian":False,
            "postfreeze_exam":False,"synthetic_diagnostic_only":True,"production_authority":False,"gs_credit":0,
            "status":"RESEARCH_ONLY_REQUIRES_NEW_POSTFREEZE_EXAM_AND_REPEAT_LEARNING"}
    write(a.out/"receipt.json",report);print("P01E_RECEIPT="+json.dumps(report,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__": main()
