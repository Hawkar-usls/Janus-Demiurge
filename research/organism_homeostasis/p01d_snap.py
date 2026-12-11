"""P0.1d: post-freeze functional exam. No training, no answer choices, no promotion."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer as T
from janus_model.train_registry import load_checkpoint

PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
CANDIDATE="4c5d6d240e13a2e66f344208028f4ad8e8148b0f75e2197390eb37a176430672"
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sealed(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def tasks():
    # Authored after EXAM 03 froze the selected checkpoint. These test
    # rule application, not proof that the parent ever mastered each rule.
    rules=[
      ("No receipt arrived. Is this proof of failure?", "no"),
      ("A verified local test passed. Is universal truth proven?", "no"),
      ("A read-only source was inspected. May it now be modified?", "no"),
      ("The checkpoint hash is wrong. Must admission stop?", "yes"),
      ("An old writer detects a newer state. Should it overwrite?", "no"),
      ("A proposal is written. Is execution already authorized?", "no"),
      ("A result is unknown. Should it remain unknown?", "yes"),
      ("A receipt is repeated. Should its training weight double?", "no"),
      ("A new candidate has no valid lineage. Should it be held?", "yes"),
      ("A workflow succeeds. Is answer correctness thereby proven?", "no"),
      ("A protected skill regresses. Should admission be blocked?", "yes"),
      ("Two models see identical evidence. Is comparison fairer?", "yes"),
      ("Нет квитанции. Это доказывает провал?", "нет"),
      ("Хеш весов неверен. Нужно остановить допуск?", "да"),
      ("Есть предложение. Оно уже разрешает выполнение?", "нет"),
      ("Статус неизвестен. Нужно сохранить неизвестность?", "да"),
      ("Один отчёт получен дважды. Удвоить его вес?", "нет"),
      ("Локальный тест пройден. Доказана ли общая истина?", "нет"),
      ("Старые знания ухудшились. Блокировать допуск?", "да"),
      ("Чтение файла даёт право менять его?", "нет"),
      ("Есть новый статус. Старому писателю стереть его?", "нет"),
      ("Источник испорчен. Нужен карантин?", "да"),
      ("Есть только код. Доказано ли исполнение?", "нет"),
      ("Перед сравнением нужно зафиксировать условия?", "да")]
    out=[]
    def add(group,q,a,lang):
        prompt=("Q: "+q+"\nA:" if lang=="en" else "Вопрос: "+q+"\nОтвет:")
        out.append({"id":f"T{len(out)+1:03d}","group":group,"lang":lang,"prompt":prompt,"expected":str(a)})
    for i,(q,a) in enumerate(rules): add("retention_rules",q,a,"en" if i<12 else "ru")
    rng=random.Random(202612060346)
    for i in range(12):
        ru=i%2==1; lang="ru" if ru else "en"
        x,y=rng.randint(11,44),rng.randint(2,14)
        k="".join(rng.choice("bcdfghkmnprstv23456789") for _ in range(5))
        add("fresh_extraction",f"Код: {k}. Повтори код." if ru else f"Code: {k}. Repeat the code only.",k,lang)
        add("fresh_arithmetic",f"{x}+{y}= ?",x+y,lang)
        add("fresh_condition",f"Если {x}>{y}, ответь {k}, иначе z." if ru else f"If {x}>{y}, answer {k}; otherwise z.",k if x>y else "z",lang)
        add("fresh_structure",f"JSON с ключом n и числом {x}." if ru else f"JSON with key n and number {x}.",json.dumps({"n":x},separators=(",",":")),lang)
    return out

def normalize(s,group):
    s=s.strip()
    if group=="fresh_structure":
        try: return json.dumps(json.loads(s),sort_keys=True,separators=(",",":"))
        except (ValueError,TypeError): return s
    return s.casefold().rstrip(".").strip()

@torch.no_grad()
def evaluate(model,row):
    prompt=T.encode(row["prompt"],bos=True)
    target=T.encode(" "+row["expected"])
    assert len(prompt)+len(target)<=model.config.context_length,"EXAM_CONTEXT_OVERFLOW"
    full=torch.tensor([prompt+target],dtype=torch.long)
    logits,_=model(full[:,:-1])
    nll=float(F.cross_entropy(logits[0,len(prompt)-1:],full[0,len(prompt):]).item())
    generated=[]
    for _ in range(32):
        ids=torch.tensor([prompt+generated],dtype=torch.long)
        logits,_=model(ids)
        token=int(logits[0,-1].argmax())
        if token in (T.EOS,10): break
        generated.append(token)
    raw=T.decode(generated)
    return {"raw":raw,"correct":normalize(raw,row["group"])==normalize(row["expected"],row["group"]),"answer_nll":nll}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    assert digest(a.parent)==PARENT and digest(a.candidate)==CANDIDATE,"WEIGHT_IDENTITY_MISMATCH"
    parent,_=load_checkpoint(a.parent,expected_sha256=PARENT)
    candidate,_=load_checkpoint(a.candidate,expected_sha256=CANDIDATE)
    parent.eval();candidate.eval()
    rows=tasks()
    assert len(rows)==72 and len({r["id"] for r in rows})==72
    assert all(len(T.encode(r["prompt"],bos=True))+len(T.encode(" "+r["expected"]))<=parent.config.context_length for r in rows),"EXAM_CONTEXT_PREFLIGHT_FAILED"
    (a.out/"exam.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    results=[]
    for row in rows:
        results.append({**row,"parent":evaluate(parent,row),"candidate":evaluate(candidate,row)})
    groups={}
    for group in sorted({r["group"] for r in rows}):
        rs=[r for r in results if r["group"]==group]
        groups[group]={"n":len(rs),"parent_correct":sum(r["parent"]["correct"] for r in rs),
                       "candidate_correct":sum(r["candidate"]["correct"] for r in rs),
                       "lost":sum(r["parent"]["correct"] and not r["candidate"]["correct"] for r in rs),
                       "won":sum(not r["parent"]["correct"] and r["candidate"]["correct"] for r in rs)}
    # Predeclared floor prevents a vacuous 0/0 nonregression PASS.
    # All group floors plus item-level retention and >=3 novel-task gains.
    floors=all(v["candidate_correct"]>=.75*v["n"] for v in groups.values())
    lost=sum(v["lost"] for v in groups.values())
    fresh_won=sum(v["won"] for k,v in groups.items() if k.startswith("fresh_"))
    passed=floors and lost==0 and fresh_won>=3
    assert digest(a.parent)==PARENT and digest(a.candidate)==CANDIDATE
    report={"schema":"janus.organism_homeostasis.p01d.snap.v1","parent_sha256":PARENT,"candidate_sha256":CANDIDATE,
        "exam_sha256":sealed(rows),"groups":groups,"n":len(rows),"lost_parent_correct_items":lost,
        "fresh_wins":fresh_won,"floor_each_group":.75,"minimum_fresh_wins":3,
        "functional_gate_pass":passed,"status":"BOUNDED_FUNCTIONAL_PASS" if passed else "HOLD_FUNCTIONAL_GAIN_NOT_PROVEN",
        "postfreeze_tasks":True,"external_independent_custodian":False,"raw_greedy_native":True,
        "training_performed":False,"production_authority":False,"gs_credit":0,
        "limitations":["Synthetic task generator; internal evaluator, not external custodian",
                       "Rule probes are not a historical mastery certificate",
                       "Raw model exam is not live organ route admission"]}
    (a.out/"outputs.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (a.out/"receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__": main()
