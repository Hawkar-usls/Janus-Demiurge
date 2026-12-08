"""QATAR external-language interface. Translation is an explicitly attributed
local pretrained model, NOT JANUS native thought. Lingua Anima is never routed.
Qatar indices are immutable lexical anchors, not semantic/sense identifiers.
"""
import argparse, hashlib, json, pathlib, re, unicodedata, urllib.request, collections
QATAR_URL="https://huggingface.co/helboukkouri/character-bert/resolve/main/mlm_vocab.txt"
QATAR_SHA="7af5d55214b16be542f82c7f57cba838a1790c16284edbcb2f5bee9f8d98bec3"
MODEL="facebook/m2m100_418M"
REV="55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636"
EXCLUDED={"jla","lingua_anima","lingua anima"}
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
def load_atlas():
    req=urllib.request.Request(QATAR_URL,headers={"User-Agent":"JANUS-QATAR-R1"})
    with urllib.request.urlopen(req,timeout=45) as f:b=f.read(2000000)
    if len(b)!=807732 or sha(b)!=QATAR_SHA:raise ValueError("QATAR_SOURCE_INTEGRITY_HOLD")
    words=b.decode("utf8").splitlines()
    if len(words)!=100000 or len(set(words))!=100000 or any(not w for w in words):raise ValueError("QATAR_INDEX_HOLD")
    return {w:i for i,w in enumerate(words)}
def lexical_anchors(text,atlas):
    out=[]
    for m in re.finditer(r"[A-Za-z]+(?:['-][A-Za-z]+)*",text):
        w=m.group();candidate=w if w in atlas else w.lower()
        out.append({"surface":w,"span":[m.start(),m.end()],"qatar_index":atlas.get(candidate),
                    "match":"exact" if w in atlas else "lowercase" if candidate in atlas else "unknown",
                    "semantic_status":"UNVERIFIED_LEXICAL_ANCHOR"})
    return out
def route(src,tgt,supported):
    if src.lower() in EXCLUDED or tgt.lower() in EXCLUDED:return "ROUTE_LINGUA_ANIMA_ONLY"
    if src not in supported or tgt not in supported:return "HOLD_UNSUPPORTED_LANGUAGE"
    return "EXTERNAL_LANGUAGE"
class Interface:
    def __init__(self,atlas,tok,model,torch):
        self.atlas=atlas;self.tok=tok;self.model=model;self.torch=torch
        self.supported=set(tok.lang_code_to_id)
    def translate(self,text,src,tgt):
        if route(src,tgt,self.supported)!="EXTERNAL_LANGUAGE":raise ValueError(route(src,tgt,self.supported))
        if src==tgt:return {"text":text,"kind":"identity","eos":None}
        self.tok.src_lang=src
        x=self.tok(text,return_tensors="pt",truncation=False)
        if x["input_ids"].shape[1]>256:raise ValueError("HOLD_INPUT_LIMIT")
        with self.torch.inference_mode():
            ids=self.model.generate(**x,forced_bos_token_id=self.tok.get_lang_id(tgt),num_beams=3,max_new_tokens=96,do_sample=False)[0].tolist()
        return {"text":self.tok.decode(ids,skip_special_tokens=True),"kind":"m2m100_local_neural","eos":len(ids)>2 and ids[-1]==self.tok.eos_token_id,"token_ids":ids}
    def packet(self,text,src,tgt,role="external_channel"):
        status=route(src,tgt,self.supported)
        packet={"schema":"janus.qatar.external_language.v1","source_language":src,"target_language":tgt,"original_text":text,
                "original_sha256":sha(text.encode()),"role":role,"status":status,"native_thought":False,
                "translator":{"model":MODEL,"revision":REV,"execution":"local CPU","paid_api":False}}
        if status!="EXTERNAL_LANGUAGE":return packet
        en=self.translate(text,src,"en");target=en if tgt=="en" else self.translate(en["text"],"en",tgt)
        direct=target if src=="en" or tgt=="en" else self.translate(text,src,tgt)
        # Keep both candidates, never assume either is semantically correct.
        anchors=lexical_anchors(en["text"],self.atlas)
        packet.update({"english_pivot":en,"qatar_anchors":anchors,"qatar_sha256":QATAR_SHA,
            "pivot_translation":target,"direct_translation":direct,
            "translation_status":"CANDIDATE_UNVERIFIED" if all(x["eos"] is not False for x in (en,target,direct)) else "HOLD_INCOMPLETE",
            "lexical_coverage":{"matched":sum(a["qatar_index"] is not None for a in anchors),"total":len(anchors)},
            "semantic_binding":"HOLD_UNTIL_VERIFIED; lexical identity is not meaning"})
        return packet
def normalized(s):return re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold())
def f1(a,b):
    a=collections.Counter(normalized(a));b=collections.Counter(normalized(b))
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
# Authored test phrases only. No user messages or private data.
CASES=[
 ("ru","uk","Я наблюдаю свет.","I observe light."),
 ("uk","ru","Я пам'ятаю музику.","I remember the music."),
 ("de","ru","Wir prüfen das Signal.","We check the signal."),
 ("es","ru","Entiendo la pregunta.","I understand the question."),
 ("fr","ru","Nous observons le monde.","We observe the world."),
 ("ja","ru","私は光を観察します。","I observe light."),
 ("ar","ru","نحن ندرس العالم.","We study the world."),
 ("zh","ru","我记得这个问题。","I remember this question."),
 ("en","ru","We sat on the bank of the river.","We sat on the bank of the river."),
 ("en","ru","The bank approved the loan.","The bank approved the loan."),
 ("en","uk","She pulled the bow to shoot an arrow.","She pulled the bow to shoot an arrow."),
 ("en","uk","The cook chopped an onion.","The cook chopped an onion."),
 ("ru","en","Мы проверяем ответ.","We check the answer."),
 ("uk","en","Ми вивчаємо світ.","We study the world.")]
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    # Contract precedes inference; no claimed independent blind test.
    write(out/"contract.json",{"qatar_sha256":QATAR_SHA,"model":MODEL,"revision":REV,"cases":CASES,
        "gate":"source exact digest/indices; exclusion and unsupported routes; all tested translations complete; nonempty English pivots with anchors; report lexical coverage and reference overlap, no semantic pass claim",
        "scope":"external-language transport and lexical anchors, not native weights or all-language quality; no redistribution of vocabulary or model"})
    atlas=load_atlas()
    write(out/"atlas-receipt.json",{"status":"VERIFIED","count":len(atlas),"source_sha256":QATAR_SHA,"source_order_preserved":True,"redistributed":False})
    from huggingface_hub import snapshot_download
    import torch
    from transformers import M2M100Tokenizer,M2M100ForConditionalGeneration
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    modeldir=pathlib.Path(snapshot_download(repo_id=MODEL,revision=REV,
       allow_patterns=["config.json","generation_config.json","pytorch_model.bin","sentencepiece.bpe.model","special_tokens_map.json","tokenizer_config.json","vocab.json"],max_workers=2))
    files={p.name:file_sha(p) for p in modeldir.iterdir() if p.is_file()}
    write(out/"model-receipt.json",{"model":MODEL,"revision":REV,"files_sha256":files})
    tok=M2M100Tokenizer.from_pretrained(str(modeldir),local_files_only=True)
    model=M2M100ForConditionalGeneration.from_pretrained(str(modeldir),local_files_only=True).eval()
    bridge=Interface(atlas,tok,model,torch)
    checks={"jla_in":bridge.packet("elo selari lumera","jla","ru")["status"]=="ROUTE_LINGUA_ANIMA_ONLY",
            "jla_out":bridge.packet("I observe light.","en","jla")["status"]=="ROUTE_LINGUA_ANIMA_ONLY",
            "unknown":bridge.packet("test","xx","ru")["status"]=="HOLD_UNSUPPORTED_LANGUAGE",
            "index_integrity":len(atlas)==100000 and set(atlas.values())==set(range(100000))}
    rows=[]
    for src,tgt,text,reference in CASES:
        p=bridge.packet(text,src,tgt);p["reference_english"]=reference
        p["english_reference_token_f1"]=f1(p["english_pivot"]["text"],reference)
        rows.append(p)
        print("QATAR_CASE "+json.dumps({"src":src,"tgt":tgt,"source":text,"en":p["english_pivot"]["text"],"target":p["pivot_translation"]["text"],"direct":p["direct_translation"]["text"],"coverage":p["lexical_coverage"],"status":p["translation_status"]},ensure_ascii=True),flush=True)
    checks["all_complete"]=all(p["translation_status"]=="CANDIDATE_UNVERIFIED" for p in rows)
    checks["all_anchored"]=all(p["lexical_coverage"]["matched"]>0 for p in rows)
    write(out/"packets.json",rows)
    result={"status":"INTERFACE_SMOKE_PASS" if all(checks.values()) else "INTERFACE_HOLD","checks":checks,
        "available_language_codes":sorted(bridge.supported),"available_languages":len(bridge.supported),"tested_cases":len(rows),
        "matched_anchors":sum(p["lexical_coverage"]["matched"] for p in rows),"all_anchors":sum(p["lexical_coverage"]["total"] for p in rows),
        "english_reference_f1":sum(p["english_reference_token_f1"] for p in rows)/len(rows),
        "native_weights_changed":False,"qatar_vocabulary_trained":False,"lingua_anima_changed":False,"independent_semantic_exam":False,
        "production_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("QATAR_INTERFACE_RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args().out)
