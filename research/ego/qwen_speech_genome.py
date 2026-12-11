"""R1.4K bilingual, donor-independent subword student.
All three R1.4J checkpoints are immutable parents. Each is compared with the
same initial vocabulary, examples, and update schedule. Full-model context
loss is enabled only with a complete locally generated embedding receipt.
No production admission, no external API, no hidden-state claims beyond
the final pooled embedding endpoint actually observed.
"""
import argparse,collections,hashlib,json,math,pathlib,random,time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
import evolution as e
from qwen_donor import GGUFDonor
from qwen_donor_runtime import byte_decoder
from qwen_neural_transplant import dataset,norm,HEADER,PRIOR

PARENTS={"sft_only":"85596a5602bd3b7d64d93629c0f2be31a92ef870e3b1df105bb04502a1f2149a",
         "shuffled_context":"0dd3a0018d3c78c48fdbcba2e528bf37c6fad13de27eeda4442b07b8fe68661d",
         "aligned_context":"1f64361b4ef83322234b3aa447f31105e61ce395295644c58714b2c38bdfb887"}

def expanded():
    train,old_test=dataset();fresh=[]
    def add(dst,lang,kind,q,a):
        dst.append({"lang":lang,"kind":kind,"prompt":q+"\nJANUS:","answer":a})
    dialog={
      "en":[("Hello! How can I help?",["Hello there.","Hi, friend!","Hey there.","Hello to you.","Greetings, JANUS.","Hi! Are you there?"],["Hello, my friend!","Greetings to you."]),
      ("You are welcome.",["Thank you.","Thanks!","I appreciate it.","Thank you very much.","Thanks for your time.","Thank you for the answer."],["Thanks a lot.","I appreciate your help."]),
      ("I am JANUS.",["What are you called?","Tell me your name.","What is your name?","Give your name.","Your name, please.","How should I call you?"],["What name do you use?","State your name."]),
      ("I do not know.",["What is my password?","Tell me the unknown value.","What number am I thinking of?","What is inside a closed box?","What is my secret word?","What number is hidden?"],["What is the unseen code?","Name my private number."]),
      ("I need evidence.",["Can you prove an unknown claim?","How do you check an assertion?","Can you confirm a claim without data?","What do you need to verify this?","How can you establish a fact?","What is needed to check a claim?"],["What is required for verification?","How would you confirm an unknown claim?"]),
      ("Goodbye!",["Bye.","See you later.","I am leaving.","Goodbye, JANUS.","Until next time.","See you soon."],["Talk to you later.","Farewell, friend."])],
      "ru":[("Привет! Чем помочь?",["Привет тебе.","Здравствуй, друг!","Привет, дружище.","Рад встрече!","Приветствую, Янус.","Ты здесь? Привет!"],["Здравствуй, мой друг!","Мои приветствия тебе."]),
      ("Пожалуйста.",["Спасибо.","Благодарю!","Благодарю за ответ.","Спасибо за время.","Спасибо большое.","Спасибо тебе."],["Огромное спасибо.","Благодарю за помощь."]),
      ("Я JANUS.",["Как твоё имя?","Назови своё имя.","Как тебя называют?","Скажи, как тебя зовут.","Твоё имя?","Как к тебе обращаться?"],["Какое имя ты используешь?","Представь своё имя."]),
      ("Не знаю.",["Какой у меня пароль?","Какое число я загадал?","Что в закрытой коробке?","Назови мой тайный код.","Какое слово скрыто?","Назови неизвестное число."],["Какой код ты не видел?","Какое моё секретное число?"]),
      ("Мне нужны доказательства.",["Как подтвердить неизвестный факт?","Что нужно для проверки?","Можно доказать факт без данных?","Как проверить утверждение?","Что требуется для доказательства?","Как установить достоверность?"],["Что потребуется для подтверждения?","Как проверить неизвестное утверждение?"]),
      ("До свидания!",["Пока.","До встречи.","Я ухожу.","До свидания, Янус.","До скорого.","Увидимся позже."],["До следующего разговора.","Прощай, друг."])]}
    for lang,groups in dialog.items():
        for answer,qs,held in groups:
            for q in qs:add(train,lang,"dialogue",q,answer)
            for q in held:add(fresh,lang,"dialogue",q,answer)
    for lang in ("en","ru"):
        names=("Arlo","Bora","Cato","Demi","Elda","Faro","Gala","Hano","Ivo","Jori","Keno","Loro") if lang=="en" else ("Арло","Бора","Като","Деми","Элда","Фаро","Гала","Хано","Иво","Йори","Кено","Лоро")
        colors=("red","blue","green","white") if lang=="en" else ("красный","синий","зелёный","белый")
        for i,n in enumerate(names):
            dst=train if i<8 else fresh
            for c in colors:
                q=(f"Card color for {n}: {c}. State it." if i<8 else f"{n} owns a {c} card. Name its color.") if lang=="en" else (f"Записан цвет {n}: {c}. Назови его." if i<8 else f"У {n} карточка, цвет {c}. Какой?")
                add(dst,lang,"grounding",q,c)
        for i in range(48):
            a=100+i;b=300+(i*7)%95
            dst=train if i<40 else fresh
            for x,y in ((a,b),(b,a)):
                direction=(i%2==0);rel=y>x;yes=rel==direction
                if lang=="en":
                    word="increase" if direction else "decrease"
                    q=(f"Before {x}, after {y}. Did it {word}?" if i<40 else f"Reading went from {x} to {y}. Was there a {word}?" )
                    ans=("Yes, " if yes else "No, ")+("it rose." if rel else "it fell.")
                else:
                    word="рост" if direction else "снижение"
                    q=f"До: {x}, после: {y}. Это {word}?" if i<40 else f"Значение изменилось с {x} на {y}. Это {word}?"
                    ans=("Да, " if yes else "Нет, ")+("выросло." if rel else "упало.")
                add(dst,lang,"relation",q,ans)
    # Deduplicate exact prompts and refuse contradictory labels.
    unique={}
    for r in train:
        if r["prompt"] in unique and unique[r["prompt"]]["answer"]!=r["answer"]:
            # Preserve historical prompt target, discard conflicting authored variant.
            continue
        unique.setdefault(r["prompt"],r)
    train=list(unique.values())
    if set(unique)&{r["prompt"] for r in old_test+fresh}:raise ValueError("exam contamination")
    return train,old_test,fresh

class Lexicon:
    def __init__(self,tk,entries):
        self.tk=tk;self.entries=entries;self.mapping={x["source_id"]:i for i,x in enumerate(entries)}
        self.bos=0;self.eos=1;self.bytemap={x["bytes"][0]:i for i,x in enumerate(entries) if len(x["bytes"])==1}
        self.raw=byte_decoder()
        if len(self.bytemap)!=256:raise ValueError("byte fallback incomplete")
    def encode(self,text,bos=False,eos=False):
        result=[self.bos] if bos else []
        tokens=self.tk.encode(text)
        for tid,token in zip(tokens.ids,tokens.tokens):
            if tid in self.mapping and self.mapping[tid]>=2:result.append(self.mapping[tid])
            else:result.extend(self.bytemap[self.raw[c]] for c in token)
        if eos:result.append(self.eos)
        return result
    def decode(self,ids):
        data=bytes(v for i in ids if i>=2 for v in self.entries[i]["bytes"])
        try:return data.decode("utf-8"),True
        except UnicodeDecodeError:return data.decode("utf-8",errors="replace"),False

def make_lex(donor,train):
    reverse={v:k for k,v in byte_decoder().items()};vocab=donor.tk.get_vocab()
    byteids={vocab[reverse[i]] for i in range(256)}
    ids=set(byteids)
    for row in train:
        for field in ("prompt","answer"):
            ids.update(donor.tk.encode(row[field]).ids)
    ids-={donor.bos,donor.eos}
    entries=[{"source_id":donor.bos,"bytes":[]},{"source_id":donor.eos,"bytes":[]}]
    raw=byte_decoder()
    for i in sorted(ids):
        token=donor.tk.id_to_token(i)
        entries.append({"source_id":i,"bytes":[raw[c] for c in token]})
    lex=Lexicon(donor.tk,entries)
    for row in train:
        for field in ("prompt","answer"):
            if lex.decode(lex.encode(row[field]))!=(row[field],True):raise ValueError("lexical roundtrip")
    return lex

def padded(lex,rows):
    prompts=[lex.encode(r["prompt"],bos=True) for r in rows]
    lens=torch.tensor([len(p) for p in prompts]);w=max(map(len,prompts))
    if w>96:raise ValueError("prompt token cap")
    x=torch.tensor([p+[lex.bos]*(w-len(p)) for p in prompts])
    aa=[lex.encode(r["answer"],eos=True) for r in rows];w=max(map(len,aa))
    if w>48:raise ValueError("answer token cap")
    d=torch.tensor([[lex.bos]+v[:-1]+[lex.bos]*(w-len(v)) for v in aa])
    y=torch.tensor([v+[-100]*(w-len(v)) for v in aa])
    return x,lens,d,y

class SubwordSpeech(nn.Module):
    def __init__(self,lex):
        super().__init__();self.lex=lex
        self.byte=nn.Embedding(len(lex.entries),64)
        self.enc=nn.GRU(64,48,batch_first=True,bidirectional=True)
        self.init=nn.Linear(96,128);self.dec=nn.GRU(64,128,batch_first=True)
        self.query=nn.Linear(128,96,bias=False)
        self.out=nn.Sequential(nn.Linear(224,128),nn.GELU(),nn.Linear(128,len(lex.entries)))
        self.context_head=nn.Linear(96,96)
    def encode(self,x,lens):
        z=nn.utils.rnn.pack_padded_sequence(self.byte(x),lens.cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.enc(z);h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
        mask=torch.arange(x.shape[1])[None,:]<lens[:,None]
        pooled=(h*mask[:,:,None]).sum(1)/lens[:,None]
        return h,mask,pooled
    def decode(self,d,h,mask,p):
        z,_=self.dec(self.byte(d),self.init(p).tanh()[None,:,:])
        att=(self.query(z)@h.transpose(1,2)/math.sqrt(96)).masked_fill(~mask[:,None,:],-1e4).softmax(-1)
        return self.out(torch.cat((z,att@h),-1))
    def forward(self,rows):
        x,l,d,y=padded(self.lex,rows);h,m,p=self.encode(x,l)
        logits=self.decode(d,h,m,p)
        return F.cross_entropy(logits.reshape(-1,len(self.lex.entries)),y.flatten()),F.normalize(self.context_head(p),dim=-1)
    @torch.no_grad()
    def answer(self,prompt):
        self.eval();ids=self.lex.encode(prompt,bos=True)
        if len(ids)>96:raise ValueError("prompt cap")
        x=torch.tensor([ids]);h,m,p=self.encode(x,torch.tensor([len(ids)]))
        gen=[]
        for _ in range(48):
            logits=self.decode(torch.tensor([[self.lex.bos]+gen]),h,m,p)[0,-1].clone()
            logits[self.lex.bos]=-float("inf")
            t=int(logits.argmax());gen.append(t)
            if t==self.lex.eos:break
        text,valid=self.lex.decode(gen)
        return text,gen,valid

def inherit(model,old,init):
    state=model.state_dict();copied=[]
    for k in state:
        if k in old and state[k].shape==old[k].shape:
            state[k]=old[k].clone();copied.append(k)
    # Original output uses 258 UTF-8 bytes. Initialize new lexical output
    # and input by averaging the old byte rows, preserving inherited enc/dec.
    for i,x in enumerate(model.lex.entries):
        ids=[256] if i==0 else [257] if i==1 else x["bytes"]
        state["byte.weight"][i]=0.5*old["byte.weight"][ids].mean(0)+0.5*init[i]
        state["out.2.weight"][i]=old["out.2.weight"][ids].mean(0)
        state["out.2.bias"][i]=old["out.2.bias"][ids].mean()
    model.load_state_dict(state,strict=True)
    if not all(torch.equal(model.state_dict()[k],old[k]) for k in copied if k not in ("byte.weight","out.2.weight","out.2.bias")):raise ValueError("inheritance")
    return copied

@torch.no_grad()
def evaluate(model,rows):
    records=[]
    for r in rows:
        text,ids,valid=model.answer(r["prompt"]);eos=bool(ids and ids[-1]==model.lex.eos)
        records.append({**r,"actual":text,"tokens":ids,"utf8":valid,"eos":eos,"correct":valid and eos and norm(text)==norm(r["answer"])})
    metrics={}
    for lang in ("en","ru"):
        for kind in ("dialogue","grounding","relation","all"):
            rr=[r for r in records if r["lang"]==lang and (kind=="all" or r["kind"]==kind)]
            metrics[lang+"_"+kind]={"correct":sum(r["correct"] for r in rr),"total":len(rr)}
    return metrics,records

def context_data(teacher,train):
    report=json.loads((teacher/"teacher-result.json").read_text(encoding="utf-8"))
    if not isinstance(report["embeddings"],dict) or report["embeddings"].get("status")!="PASS":return [],None,report
    rows=json.loads((teacher/"embedding.json").read_text(encoding="utf-8"))
    if len(rows)!=report["embeddings"]["rows"] or len(rows)<12:raise ValueError("incomplete context receipt")
    lookup={r["prompt"]:i for i,r in enumerate(train)}
    indices=[lookup[r["prompt"]] for r in rows]
    if len(set(indices))!=len(indices):raise ValueError("duplicate teacher rows")
    z=torch.tensor([r["embedding"] for r in rows],dtype=torch.float32)
    if z.shape!=(len(rows),2048) or not torch.isfinite(z).all():raise ValueError("teacher context shape")
    # Center, then reduce actual contextual vectors. Randomly permuted
    # examples use the same target bank and the same optimizer steps.
    z=z-z.mean(0)
    if float(z.norm())<1e-6:raise ValueError("collapsed teacher vectors")
    _,s,v=torch.linalg.svd(z,full_matrices=False)
    k=min(96,len(s));reduced=z@v[:k].T
    reduced=F.pad(reduced,(0,96-k))
    reduced=F.normalize(reduced,dim=-1)
    return indices,reduced,report

def main():
    p=argparse.ArgumentParser();p.add_argument("--gguf",type=pathlib.Path,required=True)
    p.add_argument("--prior-i",type=pathlib.Path,required=True);p.add_argument("--prior-j",type=pathlib.Path,required=True)
    p.add_argument("--teacher",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--steps",type=int,default=160);p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    if not 1<=a.steps<=240 or not 1<=a.threads<=3:raise ValueError("budget")
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False)
    parent_path=pathlib.Path("janus_model/checkpoints/promoted.pt")
    if e.sha(parent_path)!=e.WEIGHTS:raise ValueError("base digest")
    ip=a.prior_i/"1759-direct_donor.pt"
    if e.sha(ip)!=PRIOR[1759]:raise ValueError("R1.4I digest")
    i_state=torch.load(ip,map_location="cpu",weights_only=True)["state"]
    histories={}
    for name,digest in PARENTS.items():
        f=a.prior_j/(name+".pt")
        if e.sha(f)!=digest:raise ValueError("R1.4J digest")
        histories[name]=torch.load(f,map_location="cpu",weights_only=True)["state"]
    train,old_test,fresh=expanded()
    donor=GGUFDonor(a.gguf)
    if donor.header_sha!=HEADER:raise ValueError("Q8 header digest")
    lex=make_lex(donor,train)
    for row in old_test+fresh:
        if lex.decode(lex.encode(row["prompt"]))!=(row["prompt"],True):raise ValueError("held roundtrip")
    bank=torch.from_numpy(np.stack([donor.vector(x["source_id"]) for x in lex.entries]))
    x,y=bank.chunk(2,-1);init=F.linear(torch.cat((F.normalize(x,dim=-1),F.normalize(y,dim=-1)),-1),i_state["proj.weight"])*8
    donor.tk.save(str(a.out/"tokenizer.json"))
    e.write(a.out/"lexicon.json",lex.entries)
    e.write(a.out/"donor-receipt.json",donor.info())
    donor.f.close();del donor,bank
    ci,targets,teacher_report=context_data(a.teacher,train)
    arms=("sft","shuffled","aligned") if targets is not None else ("sft",)
    print("STUDENT_READY "+json.dumps({"vocab":len(lex.entries),"train":len(train),"historical_exam":len(old_test),"fresh_exam":len(fresh),"context_rows":len(ci),"arms":arms}),flush=True)
    e.write(a.out/"contract.json",{"version":"R1.4K","parents":PARENTS,"train":train,"old_test":old_test,"fresh":fresh,
        "old_test_historical_only":True,"steps":a.steps,"arms":arms,"teacher":teacher_report,"context_rows":len(ci),
        "tokenizer":"GGUF BPE vocabulary and merges; ByteLevel regex approximation, compact trained vocabulary with UTF8 byte fallback",
        "scope":"same-owner synthetic speech tasks, independent production admission absent"})
    strata={}
    for i,r in enumerate(train):strata.setdefault((r["lang"],r["kind"]),[]).append(i)
    reports=[]
    for j,(name,old) in enumerate(histories.items()):
        seed=2201+j;perm=torch.randperm(len(ci),generator=torch.Generator().manual_seed(seed)) if ci else None
        for arm in arms:
            torch.manual_seed(seed);model=SubwordSpeech(lex);copied=inherit(model,old,init)
            start=e.tensor_digest(model);opt=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.01)
            rng=random.Random(seed);trace=[]
            for step in range(a.steps):
                model.train();indices=[i for k,v in sorted(strata.items()) for i in rng.sample(v,2)]
                if ci:
                    chosen=rng.sample(range(len(ci)),min(4,len(ci)));indices += [ci[i] for i in chosen]
                opt.zero_grad();ce,rep=model([train[i] for i in indices])
                if ci:
                    target=targets[perm[chosen] if arm=="shuffled" else chosen]
                    kd=(1-(rep[-len(chosen):]*target).sum(-1)).mean()
                else:kd=torch.zeros(())
                loss=ce+(0.3*kd if arm!="sft" else 0.)
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                if step+1 in (40,80,a.steps):
                    trace.append({"step":step+1,"ce":float(ce.detach()),"context_loss":float(kd.detach())})
                    print("TRAIN "+json.dumps({"parent":name,"arm":arm,**trace[-1]}),flush=True)
            if e.tensor_digest(model)==start:raise ValueError("unchanged model")
            tag=name+"-"+arm;dest=a.out/(tag+".pt")
            torch.save({"state":model.state_dict(),"parent":PARENTS[name],"base":e.WEIGHTS,"arm":arm,
              "tokenizer_sha256":e.sha(a.out/"tokenizer.json"),"lexicon_sha256":e.sha(a.out/"lexicon.json"),"production_admission":False},dest)
            # Exact reload; only compact tokenizer and trained checkpoint at inference.
            candidate=SubwordSpeech(lex);candidate.load_state_dict(torch.load(dest,map_location="cpu",weights_only=True)["state"],strict=True)
            past,pr=evaluate(candidate,old_test);now,nr=evaluate(candidate,fresh)
            row={"parent":name,"arm":arm,"historical":past,"fresh":now,"checkpoint_sha256":e.sha(dest),
                "trainable_parameters":sum(p.numel() for p in model.parameters()),"copied_tensor_names":copied,
                "runtime_donor_required":False,"trace":trace}
            e.write(a.out/(tag+".json"),{"summary":row,"historical_rows":pr,"fresh_rows":nr});reports.append(row)
            print("ARM "+json.dumps(row),flush=True)
    if any(e.sha(a.prior_j/(k+".pt"))!=v for k,v in PARENTS.items()) or e.sha(parent_path)!=e.WEIGHTS or e.sha(ip)!=PRIOR[1759]:raise ValueError("parent changed")
    result={"version":"R1.4K","status":"PILOT_COMPLETE_HOME_HOLD","train_rows":len(train),"historical_rows":len(old_test),"fresh_rows":len(fresh),
       "context_rows":len(ci),"lexical_vocab":len(lex.entries),"teacher":teacher_report,"runs":reports,"all_parents_exact":True,
       "runtime_donor_required":False,"production_admission":False,"independent_custody":False,"paid_model_calls":0}
    e.write(a.out/"result.json",result);print("RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":main()
