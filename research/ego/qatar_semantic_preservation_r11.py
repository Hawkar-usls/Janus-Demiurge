"""QATAR R1.1: learned round-trip semantic risk and structural candidate routing.
Frozen M2M100, exact Qatar indices, authored diagnostic labels; no native speech claim.
"""
import argparse,collections,hashlib,json,math,pathlib,random,re
from qatar_language_interface_r1 import *
# Training-only pairs (English); valid paraphrases are authored, not external teachers.
TRAIN=[
("The cook chopped an onion.","The chef sliced an onion.","The corn pulled the oil."),
("She pulled the bow to shoot an arrow.","She drew the bow to fire an arrow.","She pulled a whale to shoot a gun."),
("The child opened the window.","The kid opened the window.","The window opened the child."),
("The dog chased the cat.","The dog ran after the cat.","The cat chased the dog."),
("The woman closed the door.","The lady shut the door.","The woman opened the door."),
("The teacher read the letter.","The teacher read a letter.","The letter read the teacher."),
("He did not buy bread.","He did not purchase bread.","He bought bread."),
("The farmer sold wheat.","The farmer sold grain.","The farmer bought wheat."),
("The doctor examined the patient.","The physician examined the patient.","The patient examined the doctor."),
("The girl lifted the box.","The girl picked up the box.","The girl dropped the box."),
("They crossed the bridge.","They went across the bridge.","They destroyed the bridge."),
("The bird flew over the lake.","The bird flew above the lake.","The fish flew over the lake."),
("We waited beside the river.","We waited near the river.","We waited inside the bank."),
("The clerk counted the coins.","The clerk counted coins.","The clerk lost the coins."),
("The boy found the key.","The boy discovered the key.","The boy lost the key."),
("The nurse helped the man.","The nurse assisted the man.","The man helped the nurse."),
("The hunter carried a rifle.","The hunter held a rifle.","The hunter carried a flower."),
("The painter painted the wall.","The artist painted the wall.","The wall painted the artist."),
("The worker repaired the machine.","The worker fixed the machine.","The worker broke the machine."),
("The driver stopped the car.","The driver halted the car.","The driver started the car."),
("The fish swam under the boat.","The fish swam below the boat.","The boat swam under the fish."),
("The shop did not open.","The shop remained closed.","The shop opened."),
("The student wrote a note.","The pupil wrote a note.","The student erased a note."),
("The woman gave the child a book.","The lady gave the child a book.","The child gave the woman a book.")]
# Held-out phrases and authored diagnostic target morphology markers.
# Each required group is an OR of regex stems; groups are ANDed.
# Markers are evaluation only, never passed to the translator or verifier.
TEST=[
("The archer aimed the bow at the target.",["лучник","лук","цел|мишен"],["лучник|стрілец","лук","ціл|мішен"]),
("The musician tied a bow around the gift.",["музыкант","бант","подар"],["музикант","бант","подар"]),
("The baker sliced a fresh onion.",["пекар","нарез|разрез","лук"],["пекар","наріз|розріз","цибул"]),
("The chef poured oil into the pan.",["повар|шеф","масл","сковород"],["кухар|шеф","олі|масл","сковорід|пательн"]),
("The fisherman rested on the river bank.",["рыбак","берег","рек"],["рибалк","берег","річк"]),
("The bank rejected the application.",["банк","отклони|отказ","заяв"],["банк","відхил|відмов","заяв"]),
("The captain followed the sailor.",["капитан","след|пошел|пошёл","моряк|матрос"],["капітан","слід|пішов","моряк|матрос"]),
("The sailor followed the captain.",["моряк|матрос","след|пошел|пошёл","капитан"],["моряк|матрос","слід|пішов","капітан"]),
("The engineer did not repair the engine.",["инженер","не","ремонт|почини","двигател|мотор"],["інженер","не","ремонт|полагод","двигун|мотор"]),
("The engineer repaired the engine.",["инженер","ремонт|почини","двигател|мотор"],["інженер","ремонт|полагод","двигун|мотор"]),
("The librarian returned the map to the student.",["библиотекар","вернул|возврат","карт","студент|ученик"],["бібліотекар","поверн","карт","студент|учен"]),
("The mechanic pushed the cart toward the gate.",["механик","толк|подтолк","тележ|повоз","ворот"],["механік","штовх|підштовх","віз|візок","воріт|ворот|брам"])]
NEG={"not","no","never","without","n't","cannot"}
def toks(s):return normalized(s)
def anchor_ids(s,atlas):return [atlas.get(w,-1) for w in toks(s)]
def lcs(a,b):
    v=[0]*(len(b)+1)
    for x in a:
        cur=[0]
        for j,y in enumerate(b):cur.append(v[j]+1 if x==y else max(v[j+1],cur[-1]))
        v=cur
    return v[-1]/max(1,len(a),len(b))
def grams(x):return set(zip(x,x[1:]))
def jac(a,b):return len(a&b)/max(1,len(a|b))
def features(s,t,atlas):
    a,b=toks(s),toks(t);aa,bb=anchor_ids(s,atlas),anchor_ids(t,atlas)
    # Same indexed lexical identity, order, negation and contextual sequence cues.
    # No semantic ID oracle: all features derive from observed source and backtranslation.
    aset,bset=set(a),set(b);ac,bc=collections.Counter(a),collections.Counter(b)
    av,bv=set(x for x in aa if x>=0),set(x for x in bb if x>=0)
    char=lambda x:set(x[i:i+3] for i in range(max(0,len(x)-2)))
    return [f1(s,t),jac(aset,bset),lcs(a,b),jac(grams(a),grams(b)),jac(av,bv),
            lcs(aa,bb),1-abs(len(a)-len(b))/max(1,len(a),len(b)),
            float(bool(aset&NEG)==bool(bset&NEG)),float(a[:2]==b[:2]),float(a[-2:]==b[-2:]),
            len(aset&bset)/max(1,len(aset)),len(aset&bset)/max(1,len(bset)),
            jac(char(" ".join(a)),char(" ".join(b))),
            float(a==b),sum((ac&bc).values())/max(1,len(a))]
def target_proxy(row,text,lang):
    s=" ".join(toks(text));patterns=row[1 if lang=="ru" else 2]
    matches=[re.search(p,s) for p in patterns]
    # For role reversal pair, the actor must precede the recipient.
    if "followed" in row[0]:
        order=bool(all(matches) and matches[0].start()<matches[-1].start())
    else:order=True
    polarity=("did not" in row[0])==("не" in toks(text))
    return {"pass":bool(all(matches) and order and polarity),"markers":[m is not None for m in matches],"order":order,"polarity":polarity}
def main(parent,out):
    out.mkdir(parents=True,exist_ok=True)
    prev=json.loads((parent/"result.json").read_text());assert prev["status"]=="INTERFACE_SMOKE_PASS" and prev["matched_anchors"]==65
    old=json.loads((parent/"packets.json").read_text());old_receipt=json.loads((parent/"model-receipt.json").read_text())
    assert old_receipt["revision"]==REV
    atlas=load_atlas()
    write(out/"contract.json",{"parent_run":48089248935,"source_sha256":QATAR_SHA,"model_revision":REV,"train":TRAIN,"test":TEST,
        "seeds":[91,92],"threshold":.7,"arms":["direct","lexical_roundtrip","neural_rank","neural_abstention"],
        "gate":"neural rank >= direct and lexical rank on target marker proxy; improve >=2/24 vs direct in both seeds; abstention selective risk and coverage separately; JLA isolated; no independent semantic exam",
        "limits":"English source, Russian/Ukrainian target; regex morphology proxies can miss valid paraphrases or accept errors; backtranslation shares translator failure modes; no production authority"})
    from huggingface_hub import snapshot_download
    import torch
    from torch import nn
    import torch.nn.functional as F
    from transformers import M2M100Tokenizer,M2M100ForConditionalGeneration
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    modeldir=pathlib.Path(snapshot_download(repo_id=MODEL,revision=REV,
       allow_patterns=["config.json","generation_config.json","pytorch_model.bin","sentencepiece.bpe.model","special_tokens_map.json","tokenizer_config.json","vocab.json"],max_workers=2))
    files={p.name:file_sha(p) for p in modeldir.iterdir() if p.is_file()}
    assert files==old_receipt["files_sha256"],"frozen translator digest mismatch"
    tok=M2M100Tokenizer.from_pretrained(str(modeldir),local_files_only=True)
    model=M2M100ForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True).eval()
    bridge=Interface(atlas,tok,model,torch)
    checks={"jla_in":route("jla","ru",bridge.supported)=="ROUTE_LINGUA_ANIMA_ONLY","jla_out":route("en","jla",bridge.supported)=="ROUTE_LINGUA_ANIMA_ONLY","atlas":len(atlas)==100000}
    train=[]
    for s,p,n in TRAIN:
        for a,b,y in [(s,s,1),(s,p,1),(p,s,1),(s,n,0),(n,s,0)]:
            train.append((a,b,y,"authored"))
    # Actual R1 errors are training-only. Corrected Ukrainian phrases are authored.
    corrections={"She pulled the bow to shoot an arrow.":"Вона натягнула лук, щоб випустити стрілу.","The cook chopped an onion.":"Кухар нарізав цибулю."}
    actual=[]
    for row in old:
        s=row["original_text"]
        if s not in corrections:continue
        bad=row["pivot_translation"]["text"]
        badback=bridge.translate(bad,"uk","en")["text"];goodback=bridge.translate(corrections[s],"uk","en")["text"]
        train.append((s,badback,0,"actual_R1_failure"))
        # A correct target may backtranslate incorrectly. Do not automatically label that positive.
        actual.append({"source":s,"bad_target":bad,"bad_back":badback,"corrected_target":corrections[s],"corrected_back_unlabeled":goodback})
    assert len(actual)==2
    assert not {x[0] for x in TEST}&{x[0] for x in train}
    x=torch.tensor([features(s,t,atlas) for s,t,y,k in train],dtype=torch.float32)
    y=torch.tensor([y for s,t,y,k in train],dtype=torch.float32)
    def network():return nn.Sequential(nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))
    heads={};training=[]
    for seed in (91,92):
        torch.manual_seed(seed);head=network();opt=torch.optim.AdamW(head.parameters(),lr=.005)
        rng=random.Random(seed);trace=[]
        for i in range(240):
            ids=rng.sample(range(len(train)),24);opt.zero_grad();pred=head(x[ids]).squeeze(-1)
            loss=F.binary_cross_entropy_with_logits(pred,y[ids]);loss.backward();opt.step()
            if i in (0,239):trace.append(float(loss.detach()))
        head.eval();p=out/f"verifier-{seed}.pt";torch.save({"state":head.state_dict(),"seed":seed,"features":x.shape[1],"qatar_sha256":QATAR_SHA},p)
        restored=network();restored.load_state_dict(torch.load(p,weights_only=True)["state"]);restored.eval()
        with torch.inference_mode():assert torch.equal(head(x),restored(x))
        heads[seed]=restored;training.append({"seed":seed,"checkpoint_sha256":file_sha(p),"loss":trace,"train_accuracy":float(((head(x).squeeze(-1)>0)==(y>0)).float().mean())})
    write(out/"training.json",{"examples":train,"actual_R1_failures":actual,"heads":training})
    # Prediction-before-evaluation: generate/rank candidates without gold markers.
    exams=[]
    for row in TEST:
        s=row[0]
        for tgt in ("uk","ru"):
            candidates=[]
            for via in (None,"de","ru" if tgt=="uk" else "uk"):
                first=bridge.translate(s,"en",via) if via else None
                translation=bridge.translate(first["text"],via,tgt) if via else bridge.translate(s,"en",tgt)
                back=bridge.translate(translation["text"],tgt,"en")
                feat=torch.tensor([features(s,back["text"],atlas)],dtype=torch.float32)
                with torch.inference_mode():probs={str(k):float(v(feat).sigmoid().item()) for k,v in heads.items()}
                candidates.append({"route":"direct" if via is None else "via_"+via,"text":translation["text"],"raw":translation,"intermediate":first,
                    "back":back,"lexical_f1":f1(s,back["text"]),"risk_scores":probs,"eos":translation["eos"] and back["eos"],"qatar_indices":anchor_ids(back["text"],atlas)})
            sels={"direct":0,"lexical_roundtrip":max(range(3),key=lambda i:(candidates[i]["eos"],candidates[i]["lexical_f1"],-i))}
            for seed in heads:
                i=max(range(3),key=lambda i:(candidates[i]["eos"],candidates[i]["risk_scores"][str(seed)],-i))
                sels[f"neural_rank_{seed}"]=i
                sels[f"neural_abstain_{seed}"]=i if candidates[i]["eos"] and candidates[i]["risk_scores"][str(seed)]>=.7 else None
            # Durable same-run record before reference-marker settlement.
            pre={"source":s,"target_language":tgt,"source_qatar_indices":anchor_ids(s,atlas),"candidates":candidates,"selections":sels}
            pre["prediction_sha256"]=sha(json.dumps(pre,sort_keys=True,ensure_ascii=False).encode())
            with (out/"predictions.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(pre,ensure_ascii=False)+"\n")
            scores=[target_proxy(row,c["text"],tgt) for c in candidates]
            exams.append({**pre,"proxy":scores})
            print("SEMANTIC_CASE "+json.dumps({"source":s,"tgt":tgt,"candidates":[{k:c[k] for k in ("route","text","back","risk_scores","lexical_f1")} for c in candidates],"selections":sels,"proxy":scores},ensure_ascii=True),flush=True)
    stats={}
    for arm in exams[0]["selections"]:
        answered=[e for e in exams if e["selections"][arm] is not None];correct=sum(e["proxy"][e["selections"][arm]]["pass"] for e in answered)
        stats[arm]={"correct":correct,"answered":len(answered),"total":len(exams),"risk":(len(answered)-correct)/len(answered) if answered else None}
    d=stats["direct"]["correct"];l=stats["lexical_roundtrip"]["correct"]
    gates={str(k):stats[f"neural_rank_{k}"]["correct"]>=max(d+2,l) for k in heads}
    result={"status":"SHADOW_PASS" if all(gates.values()) and all(checks.values()) else "SHADOW_FAIL",
      "checks":checks,"gates":gates,"stats":stats,"training":training,"test_cases":len(exams),
      "candidate_oracle_proxy":sum(any(c["pass"] for c in e["proxy"]) for e in exams),
      "scope":"learned verifier and authored target marker proxy; no independent semantic exam or native JANUS speech",
      "qatar_source_verified":True,"translator_files_match_r1":True,"native_weights_changed":False,"lingua_anima_changed":False,
      "production_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"exam.json",exams);write(out/"result.json",result);print("QATAR_SEMANTIC_RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args();main(a.parent,a.out)
