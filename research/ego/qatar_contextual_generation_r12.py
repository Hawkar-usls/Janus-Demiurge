"""QATAR R1.2: trained source-sense classifier and independent Marian translation.
Curated English gloss substitution is explicit; not native semantic generation.
No gold test sense enters translation except post-hoc scoring. Frozen translators.
"""
import argparse,collections,random,re,pathlib,json,hashlib
from qatar_language_interface_r1 import *
# family, two senses: (gloss, training-only phrases, heldout (source, ru, uk, marker ru, marker uk))
FAMILIES=[
("bow",[
("archery bow",["The archer held the bow and arrow.","The hunter aimed the bow at a target.","The bow shot an arrow.","He drew the bow before shooting.","The arrow flew from the bow.","The archer carried a wooden bow."],[
("The hunter drew the bow to fire an arrow.","Охотник натянул лук, чтобы выпустить стрелу.","Мисливець натягнув лук, щоб випустити стрілу.","лук","лук"),
("The archer raised the bow toward the target.","Лучник поднял лук в сторону мишени.","Лучник підняв лук у бік мішені.","лук","лук")]),
("decorative ribbon",["She tied a bow on a gift.","The ribbon formed a bow.","The bow decorated the package.","A red bow adorned the present.","He put a bow on the box.","The ribbon was tied in a bow."],[
("She fastened a bow to the wrapped present.","Она прикрепила бант к упакованному подарку.","Вона прикріпила бант до загорнутого подарунка.","бант","бант"),
("He tied a red bow on the gift box.","Он завязал красный бант на подарочной коробке.","Він зав’язав червоний бант на подарунковій коробці.","бант","бант")])]),
("bank",[
("riverbank",["The boat reached the bank.","The river flooded the bank.","The fisherman sat on the bank.","Water flowed beside the bank.","The bank of the river was muddy.","We walked along the bank near the water."],[
("The fisherman left his boat on the bank.","Рыбак оставил лодку на берегу.","Рибалка залишив човен на березі.","берег","берез|берег"),
("The river washed away part of the bank.","Река размыла часть берега.","Річка розмила частину берега.","берег","берег")]),
("financial institution",["The bank approved a loan.","The clerk worked at the bank.","The bank opened an account.","She deposited money at the bank.","The bank lent money.","The bank rejected the credit request."],[
("The clerk at the bank approved the credit application.","Служащий банка одобрил заявку на кредит.","Працівник банку схвалив заявку на кредит.","банк","банк"),
("She opened a savings account at the bank.","Она открыла сберегательный счёт в банке.","Вона відкрила ощадний рахунок у банку.","банк","банк")])]),
("key",[
("door key",["The key opened the locked door.","He turned the key in the lock.","The key was needed to open the gate.","She lost the key to the door.","The lock required a key.","The key unlocked the chest."],[
("He inserted the key into the locked gate.","Он вставил ключ в замок запертых ворот.","Він вставив ключ у замок замкнених воріт.","ключ","ключ"),
("She found the key that opened the chest.","Она нашла ключ, которым открывался сундук.","Вона знайшла ключ, яким відкривалася скриня.","ключ","ключ")]),
("musical tonality",["The song was in a major key.","The musician changed the key of the melody.","The key of the music was minor.","The pianist played in a different key.","The composer selected a key for the song.","The melody changed its key."],[
("The pianist changed the key of the song.","Пианист изменил тональность песни.","Піаніст змінив тональність пісні.","тональност|тональн|тон","тональн|тон"),
("The composer wrote the melody in a minor key.","Композитор написал мелодию в минорной тональности.","Композитор написав мелодію в мінорній тональності.","минор","мінор")])]),
("spring",[
("water source",["Water flowed from the spring.","The spring supplied drinking water.","The traveler drank from the spring.","The spring bubbled from the ground.","The village used water from the spring.","The spring was clear and cold."],[
("The traveler filled a bottle at the spring.","Путник наполнил бутылку у родника.","Мандрівник наповнив пляшку біля джерела.","родник|источник","джерел"),
("Cold water flowed from the mountain spring.","Холодная вода текла из горного родника.","Холодна вода текла з гірського джерела.","родник|источник","джерел")]),
("spring season",["Flowers bloom in spring.","Spring follows winter.","The birds return in spring.","Spring brings warmer weather.","The garden grows in spring.","The snow melts in spring."],[
("The flowers appeared when spring arrived.","Цветы появились с приходом весны.","Квіти з'явилися з приходом весни.","весн","весн"),
("The birds returned to the garden in spring.","Птицы вернулись в сад весной.","Птахи повернулися до саду навесні.","весн","весн|навесн")])])]
# Fresh nonambiguous controls, including subject reversal and negation. No rewriting.
CONTROL=[
("The doctor followed the nurse.","Врач пошёл за медсестрой.","Лікар пішов за медсестрою.","врач|доктор","лікар"),
("The nurse followed the doctor.","Медсестра пошла за врачом.","Медсестра пішла за лікарем.","медсестр","медсестр"),
("The student did not open the window.","Студент не открыл окно.","Студент не відчинив вікно.","не","не"),
("The student opened the window.","Студент открыл окно.","Студент відчинив вікно.","окн","вікн")]
def chrf(x,y):
    # transparent character ngram F1, not standardized sacreBLEU chrF
    a=" ".join(normalized(x));b=" ".join(normalized(y));scores=[]
    for n in range(1,5):
        aa=collections.Counter(a[i:i+n] for i in range(max(0,len(a)-n+1)))
        bb=collections.Counter(b[i:i+n] for i in range(max(0,len(b)-n+1)))
        scores.append(2*sum((aa&bb).values())/max(1,sum(aa.values())+sum(bb.values())))
    return sum(scores)/4
def main(parent,oldparent,out):
    out.mkdir(parents=True,exist_ok=True)
    r11=json.loads((parent/"result.json").read_text());assert r11["status"]=="SHADOW_FAIL"
    assert file_sha(parent/"verifier-91.pt")==r11["training"][0]["checkpoint_sha256"]
    assert file_sha(parent/"verifier-92.pt")==r11["training"][1]["checkpoint_sha256"]
    r1=json.loads((oldparent/"model-receipt.json").read_text());assert r1["revision"]==REV
    atlas=load_atlas()
    train=[];test=[]
    for fam,senses in FAMILIES:
        for label,(gloss,phrases,held) in enumerate(senses):
            train.extend({"family":fam,"text":s,"sense":label} for s in phrases)
            test.extend({"family":fam,"text":s,"sense":label,"ru":ru,"uk":uk,"marker_ru":mr,"marker_uk":mu} for s,ru,uk,mr,mu in held)
    test.extend({"family":None,"text":s,"sense":None,"ru":ru,"uk":uk,"marker_ru":mr,"marker_uk":mu} for s,ru,uk,mr,mu in CONTROL)
    assert not {r["text"] for r in train}&{r["text"] for r in test}
    write(out/"contract.json",{"parent":48091515306,"train":train,"test":test,"seeds":[101,102],"steps":240,
      "arms":["m2m_direct","marian_direct","m2m_context","marian_context","marian_shuffled"],"gate":"both sense heads >=12/16; contextual Marian vs direct mean char ngram F1 improves >=0.01 with controls exactly unchanged; marker results separate; contextual vs shuffled reported",
      "scope":"4 authored ambiguity families, English to Russian/Ukrainian only. Curated glosses, no target answer lookup, no native JANUS core or independent examiner."})
    import torch
    from torch import nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download,model_info
    from transformers import M2M100Tokenizer,M2M100ForConditionalGeneration,MarianTokenizer,MarianMTModel
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    # Trainable source context representation grounded in stable Qatar IDs.
    # Map only training-context indices into small local embedding; no vocabulary payload redistributed.
    indices=sorted({atlas[w] for r in train for w in normalized(r["text"]) if w in atlas and w!=r["family"]})
    lookup={v:i+1 for i,v in enumerate(indices)}
    families=[f for f,_ in FAMILIES];glosses={f:[s[0] for s in ss] for f,ss in FAMILIES}
    def pack(rows):
        seq=[[lookup.get(atlas.get(w,-1),0) for w in normalized(r["text"]) if w!=r["family"]] for r in rows]
        n=max(map(len,seq));return torch.tensor([s+[0]*(n-len(s)) for s in seq]),torch.tensor([families.index(r["family"]) for r in rows])
    class Sense(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(len(indices)+1,32,padding_idx=0);self.fam=nn.Embedding(len(families),8);self.head=nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,2))
        def forward(self,x,f):
            m=x!=0;v=(self.emb(x)*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1);return self.head(torch.cat([v,self.fam(f)],-1))
    x,f=pack(train);y=torch.tensor([r["sense"] for r in train]);heads={};training=[]
    for seed in (101,102):
        for arm in ("aligned","shuffled"):
            torch.manual_seed(seed);m=Sense();opt=torch.optim.AdamW(m.parameters(),lr=.01)
            yy=y.clone()
            if arm=="shuffled":
                rng=random.Random(seed)
                for fam in range(len(families)):
                    ids=(f==fam).nonzero().flatten().tolist();v=yy[ids].tolist();rng.shuffle(v);yy[ids]=torch.tensor(v)
            rng=random.Random(seed);trace=[]
            for step in range(240):
                ids=rng.sample(range(len(train)),16);opt.zero_grad();loss=F.cross_entropy(m(x[ids],f[ids]),yy[ids]);loss.backward();opt.step()
                if step in (0,239):trace.append(float(loss.detach()))
            ck=out/f"{seed}-{arm}.pt";torch.save({"state":m.state_dict(),"qatar_ids":indices,"families":families,"seed":seed,"arm":arm},ck)
            reloaded=Sense();reloaded.load_state_dict(torch.load(ck,weights_only=True)["state"]);m.eval();reloaded.eval()
            with torch.inference_mode():assert torch.equal(m(x,f),reloaded(x,f))
            heads[seed,arm]=reloaded;training.append({"seed":seed,"arm":arm,"sha256":file_sha(ck),"loss":trace})
    def reform(row,m):
        if row["family"] is None:return row["text"],None,None
        xx,ff=pack([row])
        with torch.inference_mode():p=m(xx,ff).softmax(-1)[0];n=int(p.argmax())
        # Rewrites are selected by learned context, not reference sense.
        return re.sub(r"\b"+row["family"]+r"\b",glosses[row["family"]][n],row["text"],count=1,flags=re.I),n,float(p[n])
    pre=[]
    for row in test:
        item={"source":row["text"],"family":row["family"],"routes":{}}
        for (seed,arm),m in heads.items():
            txt,n,p=reform(row,m);item["routes"][f"{seed}-{arm}"]={"text":txt,"predicted_sense":n,"probability":p}
        pre.append(item)
    write(out/"source-predictions.json",pre)
    receipt={}
    modeldir=pathlib.Path(snapshot_download(repo_id=MODEL,revision=REV,allow_patterns=["config.json","generation_config.json","pytorch_model.bin","sentencepiece.bpe.model","special_tokens_map.json","tokenizer_config.json","vocab.json"],max_workers=2))
    assert {p.name:file_sha(p) for p in modeldir.iterdir() if p.is_file()}==r1["files_sha256"]
    mtok=M2M100Tokenizer.from_pretrained(str(modeldir),local_files_only=True)
    mm=M2M100ForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True).eval()
    bridge=Interface(atlas,mtok,mm,torch)
    exams=[]
    for lang in ("ru","uk"):
        mid="Helsinki-NLP/opus-mt-en-"+lang;rev=model_info(mid).sha;assert len(rev)==40
        md=pathlib.Path(snapshot_download(repo_id=mid,revision=rev,allow_patterns=["config.json","generation_config.json","pytorch_model.bin","model.safetensors","source.spm","target.spm","tokenizer_config.json","vocab.json","special_tokens_map.json"],max_workers=2))
        receipt[lang]={"model":mid,"revision":rev,"files_sha256":{p.name:file_sha(p) for p in md.iterdir() if p.is_file()}}
        write(out/"marian-receipts.json",receipt)
        tok=MarianTokenizer.from_pretrained(str(md),local_files_only=True);model=MarianMTModel.from_pretrained(str(md),local_files_only=True).eval()
        cache={}
        def translate(text,kind):
            key=kind,text
            if key not in cache:
                if kind=="m2m":v=bridge.translate(text,"en",lang)
                else:
                    with torch.inference_mode():ids=model.generate(**tok(text,return_tensors="pt"),num_beams=3,max_new_tokens=96,do_sample=False)[0].tolist()
                    v={"text":tok.decode(ids,skip_special_tokens=True),"eos":ids[-1]==tok.eos_token_id,"token_ids":ids}
                cache[key]=v
            return cache[key]
        for row,item in zip(test,pre):
            src=row["text"];cands={"m2m_direct":translate(src,"m2m"),"marian_direct":translate(src,"marian")}
            for seed in (101,102):
                for arm in ("aligned","shuffled"):
                    rewritten=item["routes"][f"{seed}-{arm}"]["text"]
                    if arm=="aligned":cands[f"m2m_context_{seed}"]=translate(rewritten,"m2m")
                    cands[f"marian_{'context' if arm=='aligned' else 'shuffled'}_{seed}"]=translate(rewritten,"marian")
            record={"source":src,"target_lang":lang,"family":row["family"],"routes":item["routes"],"candidates":cands}
            record["sha256"]=sha(json.dumps(record,sort_keys=True,ensure_ascii=False).encode())
            with (out/"translations-pre.jsonl").open("a",encoding="utf8") as fp:fp.write(json.dumps(record,ensure_ascii=False)+"\n")
            scores={}
            for k,v in cands.items():
                t=" ".join(normalized(v["text"]));marker=bool(re.search(row["marker_"+lang],t));polarity=("not" in normalized(src))==("не" in normalized(v["text"]))
                scores[k]={"marker":marker and polarity and v["eos"],"char_f1":chrf(v["text"],row[lang]),"eos":v["eos"]}
            exams.append({**record,"reference":row[lang],"expected_sense":row["sense"],"scores":scores})
            print("QATAR_R12_CASE "+json.dumps({"src":src,"lang":lang,"candidates":{k:v["text"] for k,v in cands.items()},"scores":scores},ensure_ascii=True),flush=True)
        del model,tok
    stats={}
    for k in exams[0]["scores"]:
        stats[k]={}
        for cohort in ("all","ambiguous","control"):
            group=[e for e in exams if cohort=="all" or (e["family"] is not None)==(cohort=="ambiguous")]
            stats[k][cohort]={"n":len(group),"marker_pass":sum(e["scores"][k]["marker"] for e in group),"mean_char_f1":sum(e["scores"][k]["char_f1"] for e in group)/len(group)}
    sense={f"{seed}-{arm}":sum(it["routes"][f"{seed}-{arm}"]["predicted_sense"]==r["sense"] for r,it in zip(test,pre) if r["family"] is not None) for seed,arm in heads}
    gates={}
    for seed in (101,102):
        k=f"marian_context_{seed}";gates[str(seed)]={"sense":sense[f"{seed}-aligned"]>=12,"gain":stats[k]["ambiguous"]["mean_char_f1"]>=stats["marian_direct"]["ambiguous"]["mean_char_f1"]+.01,"control_unchanged":all(e["candidates"][k]==e["candidates"]["marian_direct"] for e in exams if e["family"] is None)}
    checks={"jla_in":route("jla","ru",bridge.supported)=="ROUTE_LINGUA_ANIMA_ONLY","jla_out":route("en","jla",bridge.supported)=="ROUTE_LINGUA_ANIMA_ONLY","atlas":len(atlas)==100000}
    result={"status":"SHADOW_PASS" if all(all(v.values()) for v in gates.values()) and all(checks.values()) else "SHADOW_FAIL","gates":gates,"checks":checks,"stats":stats,"sense_correct":sense,"sense_total":16,"training":training,"train_count":len(train),"test_count":len(exams),"marian_receipts":{k:{"model":v["model"],"revision":v["revision"]} for k,v in receipt.items()},"scope":"limited authored diagnostic; independent model family not independent human review; character F1 and marker proxies not comprehensive semantic quality; no native core or full organ integration","qatar_verified":True,"r11_weights_preserved":True,"lingua_anima_changed":False,"paid_calls":0,"pc_used":False,"production_admission":False,"gs_delta":0}
    write(out/"exam.json",exams);write(out/"result.json",result);print("QATAR_R12_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",type=pathlib.Path,required=True);p.add_argument("--oldparent",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args();main(a.parent,a.oldparent,a.out)
