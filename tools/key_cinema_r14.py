"""R1.4: title-independent native source experiment; no generated code execution."""
import hashlib,json,os,re,unittest
from html.parser import HTMLParser
from urllib.request import Request,build_opener
from urllib.error import HTTPError
from tools.key_cat_log_daily import Hold,NoRedirect,sha,write_once
from tools.key_cinema_r11 import CAT,get,inspect
from pathlib import Path
REPO="Hawkar-usls/Janus-Demiurge"
STATE="https://raw.githubusercontent.com/Hawkar-usls/Janus_Cinema/main/state/SPIRAL.json"
HISTORY="https://raw.githubusercontent.com/Hawkar-usls/Janus-Demiurge/janus/key-observation-history/key-history/metabolism/"
class Paragraphs(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.active=False;self.rows=[];self.parts=[]
    def handle_starttag(self,t,a):
        if t=="p":self.active=True;self.parts=[]
    def handle_endtag(self,t):
        if t=="p" and self.active:self.rows.append(" ".join(" ".join(self.parts).split()));self.active=False
    def handle_data(self,d):
        if self.active:self.parts.append(d)
def fetch(url,limit=600000):
    with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"JANUS-CINEMA-R14"}),timeout=25) as r:raw=r.read(limit+1)
    if len(raw)>limit:raise Hold("response_bound")
    return raw
def frontier(cat,state):
    d=dict(state);h=d.pop("state_sha256",None)
    if h!=sha(d):raise Hold("state_integrity")
    s=d["source_study"];ident=s["next_film_id"];epoch=s["epoch"]
    rows=cat["films"]
    if len(rows)!=1202 or len({r["id"] for r in rows})!=1202 or type(ident) is not int or type(epoch) is not int or epoch<1:raise Hold("catalog")
    match=[r for r in rows if r["id"]==ident]
    if len(match)!=1 or match[0]["source_url"]!="https://www.janusfilms.com/films/"+str(ident):raise Hold("source_identity")
    return match[0],epoch,h
def extract(row,raw):
    ev=inspect(row,raw);p=Paragraphs();p.feed(raw.decode("utf-8",errors="replace"))
    # General structural selection, not title-specific semantic rules.
    rows=[x for x in p.rows if 100<=len(x)<=4000 and len(x.split())>=20]
    if not rows:raise Hold("no_substantive_paragraph")
    para=max(rows,key=len)
    sentences=[x.strip() for x in re.split(r"(?<=[.!?])\s+",para) if len(x.split())>=8]
    if not sentences:raise Hold("no_sentence")
    ev.update({"scope":"OFFICIAL_PAGE_PARAGRAPH_CANDIDATE","paragraph_sha256":hashlib.sha256(para.encode()).hexdigest(),"paragraph_words":len(para.split()),"raw_persisted":False})
    return ev,sentences[:3]
def pack(sentence,context,key="theme"):
    if key not in ("theme","rule"):raise ValueError("key")
    prefix='Q: Return only JSON {"'+key+'":"..."} for text: ';suffix="\nA:"
    budget=context-1-len((prefix+suffix).encode())
    if budget<24:raise Hold("context_insufficient")
    raw=sentence.encode()[:budget];piece=raw.decode("utf-8",errors="ignore")
    return prefix+piece+suffix
def gate(answer,key="theme"):
    # A free-form reply is NOT a grounded bilingual decomposition or executable code.
    if not isinstance(answer,str) or not answer.strip():return "EMPTY"
    try:d=json.loads(answer)
    except (ValueError,TypeError):return "NON_JSON"
    if not isinstance(d,dict) or set(d)!={key} or not isinstance(d[key],str) or not 4<=len(d[key])<=80:return "INVALID_SCHEMA"
    return "STRUCTURAL_CANDIDATE_REVIEW_REQUIRED"
def native(sentences):
    import torch
    from janus_model.checkpoint_admission import PROMOTED,preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    checkpoint=preflight(PROMOTED);model,_=load_checkpoint(PROMOTED);model.eval();torch.set_num_threads(2)
    results=[]
    for i,sentence in enumerate(sentences):
        key=("theme","rule","theme")[i]
        prompt=pack(sentence,model.config.context_length,key)
        ids=ByteTokenizer.encode(prompt,bos=True)
        if len(ids)>model.config.context_length:raise Hold("context_overflow")
        torch.manual_seed(1400+i)
        with torch.no_grad():out=model.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=96,temperature=0.65,top_k=20)
        answer=ByteTokenizer.decode(out[0].tolist()[len(ids):])
        results.append({"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"output_sha256":hashlib.sha256(answer.encode()).hexdigest(),"output_chars":len(answer),"requested_key":key,"format_gate":gate(answer,key)})
    return checkpoint,model.config.context_length,results
def prepare():
    row,epoch,h=frontier(json.loads(get(CAT)),json.loads(fetch(STATE)))
    return row,epoch,h
def main():
    rid=os.environ["GITHUB_RUN_ID"];g=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal():raise Hold("runtime_scope")
    row,epoch,h=prepare()
    from janus_model.checkpoint_admission import PROMOTED,preflight
    ck=preflight(PROMOTED)
    name="cinema-r14b-"+str(row["id"])+"-e"+str(epoch)+"-"+sha([h,ck])[:20]
    try:
        old=json.loads(fetch(HISTORY+name+".json"));copy=dict(old);digest=copy.pop("receipt_sha256",None)
        if digest!=sha(copy) or copy.get("request")!=name:raise Hold("old_receipt_invalid")
        print("ALREADY_OBSERVED",name);return
    except HTTPError as e:
        if e.code!=404:raise
    claim=write_once("reservations",name,{"schema":"janus.rowan.reservation.v1","organ":"cinema","request":name,"credits":0,"paid_budget":0,"run_id":rid,"no_retry":True},g)
    receipt={"schema":"janus.cinema.r14.native_probe.v2","film":row,"epoch":epoch,"request":name,"spiral_sha256":h,"reservation":claim,"run_id":rid,"paid_budget":0,"provider_calls":0,"status":"HOLD","prompt_protocol":"EXPLICIT_SINGLE_KEY_JSON__STRUCTURAL_ONLY","native_training":False,"native_admission":False,"independent_snap":False,"gs_delta":None}
    try:
        ev,sentences=extract(row,get(row["source_url"]));receipt["source"]=ev
        checkpoint,context,results=native(sentences)
        if checkpoint!=ck:raise Hold("checkpoint_drift")
        receipt.update({"checkpoint_sha256":checkpoint,"context_length":context,"native_outputs":results,"status":"NATIVE_INFERENCE_OBSERVED__SEMANTIC_REVIEW_HOLD"})
    except (Hold,OSError,ValueError,RuntimeError,ImportError) as e:receipt["reason"]=type(e).__name__
    receipt["receipt_sha256"]=sha(receipt);commit=write_once("metabolism",name,receipt,g)
    print("CINEMA_R14",json.dumps({"receipt":receipt,"commit":commit},ensure_ascii=False))
class Tests(unittest.TestCase):
    def test_generic(self):
        row={"title":"Example","source_url":"https://www.janusfilms.com/films/1"}
        raw=b"<title>Example</title><p>One long sentence about people in a difficult situation who must decide how to understand their world and choose what they should do next.</p>"
        ev,s=extract(row,raw);self.assertTrue(s);self.assertFalse(ev["raw_persisted"])
    def test_no_text(self):
        with self.assertRaises(Hold):extract({"title":"Example","source_url":"x"},b"<title>Example</title><p>short</p>")
    def test_context(self):self.assertLessEqual(len(pack("a"*500,128).encode())+1,128)
    def test_utf8(self):self.assertLessEqual(len(pack("я"*500,128).encode())+1,128)
    def test_gate(self):
        self.assertEqual(gate("some text"),"NON_JSON")
        self.assertEqual(gate("{}"),"INVALID_SCHEMA")
        self.assertEqual(gate(json.dumps({"theme":"test value"})),"STRUCTURAL_CANDIDATE_REVIEW_REQUIRED")
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
