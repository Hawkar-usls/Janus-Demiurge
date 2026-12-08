"""R1B: diagnose native communication, never train or promote checkpoint."""
import argparse,hashlib,json,math,re,sqlite3,time,tempfile,statistics as st
from collections import Counter
from pathlib import Path
from janus_model import memory_cortex_growth as g
from janus_model import memory_cognitive_utility_r1a as r
from janus_model.cli import _pack_prompt
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint,sha256_file
from aura_semantic_predictive_core_v2 import choose_question

def require(ok,msg):
    if not ok:raise ValueError(msg)
def mean(x):return st.mean(x) if x else 0.
def hash_text(x):return hashlib.sha256(x.encode()).hexdigest()
def trace(model,p):
    import torch
    ids=torch.tensor([ByteTokenizer.encode(p,bos=True)],dtype=torch.long)
    require(ids.shape[1]<=128,"PROMPT_OVERFLOW")
    tokens=[];top=[];t=time.perf_counter();cpu=time.process_time()
    with torch.no_grad():
        for _ in range(32):
            logits,_=model(ids[:,-128:]);prob=torch.softmax(logits[0,-1],dim=-1)
            require(bool(torch.isfinite(prob).all()),"NONFINITE")
            vals,ix=prob.topk(3);nxt=int(torch.argmax(prob));tokens.append(nxt)
            top.append([[int(i),float(v)] for i,v in zip(ix,vals)])
            if nxt==257:break
            ids=torch.cat([ids,torch.tensor([[nxt]],dtype=torch.long)],1)
    text=ByteTokenizer.decode(tokens);first=text.split("\n")[0].strip()
    nonempty=next((x.strip() for x in text.splitlines() if x.strip()),"")
    info={"tokens":len(tokens),"forward_calls":len(tokens),"raw_token_sha256":hashlib.sha256(json.dumps(tokens,separators=(",",":")).encode()).hexdigest(),
          "raw_text_sha256":hash_text(text),"histogram":dict(Counter(str(x) for x in tokens)),"first_token":tokens[0],"first_top3":top[0],
          "mean_max_prob":mean([x[0][1] for x in top]),"newline_count":tokens.count(10),"eos":tokens[-1]==257,"bos_emitted":tokens.count(256),
          "first_line_empty":not first,"first_nonempty_empty":not nonempty,"raw_whitespace_only":not text.strip(),"seconds":time.perf_counter()-t,"cpu_seconds":time.process_time()-cpu,
          "first_line_sha256":hash_text(first),"first_nonempty_sha256":hash_text(nonempty)}
    return text,first,nonempty,info
def native(q,excerpt=""):
    if excerpt:
        p=_pack_prompt(q,excerpt,128)
        require(p.startswith("Q:"+q+"\n"),"QUESTION_TRUNCATED")
        require("C:"+excerpt+"\nJANUS:" in p,"EXCERPT_TRUNCATED")
        return p
    return "Q:"+q+"\nJANUS:"
def anchor(q):
    return sorted(r.words(q),key=lambda x:(-len(x),x))[0]
def lex(q,chunk):
    terms=r.words(q);w=r.words(chunk);a=anchor(q)
    return (float(a in w),len(terms&w)/len(terms),float(all(x in w for x in terms)))
def train_rank():
    # Deliberately artificial development data, distinct from G12 and copy fixtures.
    train=[]
    for i in range(12):
        q=f"unit{i} temperature_reading status"
        pos=f'unit{i} {{ "temperature_reading": "{i+11}", "status": "ready" }}'
        neg=[f"unit{i} status history",f"temperature_reading archive unit{i+50}",f"status temperature_reading log"]
        train.append((q,pos,neg))
    grid=[(a,b,c) for a in (0,1,2,4) for b in (1,2) for c in (0,1)]
    def score(w,q,s):return sum(a*b for a,b in zip(w,lex(q,s)))
    def loss(w):return sum(score(w,q,p)<=score(w,q,n) for q,p,ns in train for n in ns)
    chosen=min(grid,key=lambda w:(loss(w),sum(w),w))
    # Separate lexical transfer fixtures, not a claim of learned semantic relevance.
    test=[(f"sector{i} pressure_measurement flag",f"sector{i} pressure_measurement flag valid",f"sector{i} flag") for i in range(40,46)]
    return chosen,{"train_pairs":36,"training_errors":loss(chosen),"synthetic_transfer_pairs":len(test),"transfer_correct":sum(score(chosen,q,p)>score(chosen,q,n) for q,p,n in test),"weights":chosen}
def span(q,chunk):
    # Exact contiguous source span; prefer a complete query field token and right context.
    term=anchor(q);matches=[m for m in re.finditer(r"\w+",chunk) if m.group().lower()==term]
    if not matches:return ""
    start=max(0,matches[0].start()-1);best=""
    for end in range(start+1,min(len(chunk),start+128)+1):
        s=chunk[start:end]
        if len(ByteTokenizer.encode("Q:"+q+"\nC:"+s+"\nJANUS:",bos=True))>128:break
        best=s
    return best
def query(conn,expr,limit,metrics):
    ticks=[0]
    def tick():ticks[0]+=1;return 0
    conn.set_progress_handler(tick,100)
    t=time.perf_counter();cpu=time.process_time()
    try:rows=conn.execute("SELECT sha,content,bm25(snippets) FROM snippets WHERE snippets MATCH ? ORDER BY bm25(snippets),sha,rowid LIMIT ?",(expr,limit)).fetchall()
    finally:conn.set_progress_handler(None,0)
    metrics["sql_ticks"]+=ticks[0];metrics["sql_queries"]+=1
    metrics["sql_seconds"]+=time.perf_counter()-t;metrics["sql_cpu_seconds"]+=time.process_time()-cpu
    metrics["candidate_rows"]+=len(rows);metrics["candidate_bytes"]+=sum(len(x[1].encode()) for x in rows)
    return rows
def retrieve(conn,root,state,q,arm,w):
    t=time.perf_counter();cpu=time.process_time()
    m={"sql_ticks":0,"sql_queries":0,"sql_seconds":0.,"sql_cpu_seconds":0.,"candidate_rows":0,"candidate_bytes":0,"source_bytes_read":0,"strict_used":False}
    terms=sorted(r.words(q),key=lambda x:(-len(x),x));expr=" OR ".join('"'+x+'"' for x in terms)
    rows=[]
    if arm=="D" and len(terms)>=2:
        rows=query(conn," AND ".join('"'+x+'"' for x in terms[:2]),16,m)
        if rows and any(lex(q,z[1])[0] and lex(q,z[1])[1]>=.66 and span(q,z[1]) for z in rows):m["strict_used"]=True
    if not m["strict_used"]:rows=query(conn,expr,128,m)
    selected=None;aq={}
    if rows:
        if arm=="B":
            selected=rows[0];excerpt=r.packet(q,selected[1])
            # reserve native suffix while preserving exact prefix of selected source span
            while excerpt and len(ByteTokenizer.encode("Q:"+q+"\nC:"+excerpt+"\nJANUS:",bos=True))>128:excerpt=excerpt[:-1]
        else:
            items=[{"id":str(i),"weight":1/(1+i),"features":{x:float(x in r.words(z[1])) for x in terms}} for i,z in enumerate(rows)]
            aq=choose_question(items);feature=aq.get("feature");gain=aq.get("information_gain_bits",0.)
            def score(z):
                i,row=z
                return sum(a*b for a,b in zip(w,lex(q,row[1])))+.15*gain*items[i]["features"].get(feature,0.)
            order=sorted(enumerate(rows),key=lambda z:(-score(z),z[0]))
            for _,z in order:
                excerpt=span(q,z[1])
                if excerpt:selected=z;break
    cit=None;excerpt=excerpt if selected else ""
    if excerpt:
        sha=selected[0];require(sha in state["active"],"OUTSIDE_ACTIVE")
        raw=g.read_object(root,sha,state["records"][sha]["size"]);m["source_bytes_read"]=len(raw)
        pos=raw.find(excerpt.encode());require(pos>=0,"SPAN_NOT_VERIFIED")
        cit={"sha256":sha,"offset":pos,"length":len(excerpt.encode()),"excerpt_sha256":hash_text(excerpt)}
    m.update({"seconds":time.perf_counter()-t,"cpu_seconds":time.process_time()-cpu,"aura":aq,"anchor_present":anchor(q) in r.words(excerpt),"citation":cit})
    return excerpt,m
FIXTURES=[
("symbol1","symbol","glyph","K","Z"),("symbol2","symbol","mark","@","#"),("symbol3","symbol","letter","V","J"),
("number1","number","count","47","83"),("number2","number","mass","206","519"),("number3","number","level","9.25","4.75"),
("json1","json","mode","READY","HOLD"),("json2","json","color","amber","violet"),("json3","json","enabled","true","false"),
("relation1","relation","parent","Mira","Leto"),("relation2","relation","owner","Niko","Tara"),("relation3","relation","link","north","south")]
def copy_prompts(field,val,typ,mode,fmt):
    q=f"{field}?"
    # Context is explicitly supplied for copy-capacity diagnostics, not retrieval.
    src="" if mode=="absent" else json.dumps({field:val},separators=(",",":"))
    if fmt=="legacy":return r.prompt(q,src)
    if fmt=="native":return native(q,src)
    if fmt=="json":
        return (src+"\n" if src else "")+'{"'+field+'":"'
    raise ValueError("format")
def eval_copy(model):
    rows=[]
    for id,typ,field,target,alt in FIXTURES:
        for fmt in ("legacy","native","json"):
            for mode in ("absent","present","swapped"):
                v=alt if mode=="swapped" else target
                p=copy_prompts(field,v,typ,mode,fmt)
                raw,first,nonempty,info=trace(model,p)
                rows.append({"id":id,"type":typ,"format":fmt,"mode":mode,"exact_nonempty":nonempty==v,"raw_prefix":raw.startswith(v),"follows_original":nonempty==target,"trace":info})
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--model-id",choices=tuple(r.MODELS),required=True);ap.add_argument("--questions",type=Path,required=True);ap.add_argument("--fixture",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    import torch
    torch.set_num_threads(2);expected=r.MODELS[a.model_id]
    require(g.git_head(a.root)==r.PIN,"G12_DRIFT");state=g.load_state(a.root)
    manifest=g.checked(json.loads((a.root/"generations/000012.json").read_text()))
    require(state["generation"]==12 and manifest["receipt_sha256"]==r.MANIFEST and len(state["active"])==6895 and manifest["verified_unique_source_bytes"]==98087626,"MANIFEST")
    model,_=load_checkpoint(a.checkpoint,expected_sha256=expected);require(model.config.context_length==128,"CONTEXT");model.eval()
    w,ranking=train_rank();qs=r.questions(a.questions);out=[];ret=[]
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"index.sqlite";idx=g.build_active_index(a.root,state,state["active"],db)
        conn=sqlite3.connect(f"file:{db}?mode=ro",uri=True)
        try:
            for q in qs:
                text=q["question"]
                old,_c,_m=r.retrieve(conn,a.root,state,text,"B")
                for arm in ("A","B_legacy"):
                    p=r.prompt(text,old if arm=="B_legacy" else "")
                    raw,first,nonempty,info=trace(model,p)
                    replay_first,_,_=r.generate(model,p)
                    require(first==replay_first,"LEGACY_DECODER_DRIFT")
                    out.append({"id":q["id"],"arm":arm,"format":"legacy","trace":info,"first":first,"nonempty":nonempty,"excerpt":old if arm=="B_legacy" else ""})
                raw,first,nonempty,info=trace(model,native(text))
                out.append({"id":q["id"],"arm":"A","format":"native","trace":info,"first":first,"nonempty":nonempty,"excerpt":""})
                for arm in ("B","C","D"):
                    excerpt,m=retrieve(conn,a.root,state,text,arm,w)
                    raw,first,nonempty,info=trace(model,native(text,excerpt))
                    out.append({"id":q["id"],"arm":arm,"format":"native","trace":info,"first":first,"nonempty":nonempty,"excerpt":excerpt})
                    ret.append({"id":q["id"],"arm":arm,**m})
        finally:conn.close()
    # Score historical fixture only after prospective outputs exist; freeze digest first.
    frozen=hash_text(json.dumps(out,sort_keys=True,ensure_ascii=False))
    gold={x["id"]:x["expect_value"] for x in json.loads(a.fixture.read_text())["cases"]}
    for v in out:
        target=gold[v["id"]];answer=target if target is not None else "ABSTAIN"
        v.update({"first_exact":v["first"]==answer,"nonempty_exact":v["nonempty"]==answer,"historical_literal_support":target is not None and target in v["excerpt"]})
        for k in ("first","nonempty","excerpt"):del v[k]
    copies=eval_copy(model);require(sha256_file(a.checkpoint)==expected,"MUTATION")
    summary={}
    for fmt,arm in (("legacy","A"),("legacy","B_legacy"),("native","A"),("native","B"),("native","C"),("native","D")):
        rows=[v for v in out if v["arm"]==arm and v["format"]==fmt]
        summary[fmt+"_"+arm]={k:sum(v[k] for v in rows) for k in ("first_exact","nonempty_exact","historical_literal_support")}
        summary[fmt+"_"+arm].update({k:sum(v["trace"][k] for v in rows) for k in ("first_line_empty","first_nonempty_empty","raw_whitespace_only","eos","newline_count","forward_calls")})
    copy_summary={}
    for fmt in ("legacy","native","json"):
        for mode in ("absent","present","swapped"):
            rows=[v for v in copies if v["format"]==fmt and v["mode"]==mode]
            copy_summary[fmt+"_"+mode]={"n":len(rows),"exact":sum(v["exact_nonempty"] for v in rows),"prefix":sum(v["raw_prefix"] for v in rows)}
    retrieval={arm:{k:sum(v[k] for v in ret if v["arm"]==arm) for k in ("sql_ticks","sql_queries","sql_seconds","sql_cpu_seconds","candidate_rows","candidate_bytes","source_bytes_read","strict_used","anchor_present","seconds","cpu_seconds")} for arm in ("B","C","D")}
    result={"id":"MEMORY_CORTEX_R1B","status":"VISIBLE_DIAGNOSTIC_ONLY__BLIND_HOLD","model":a.model_id,"checkpoint":expected,"index":idx,"frozen_outputs_hash":frozen,"summary":summary,"copy_summary":copy_summary,"ranking":ranking,"retrieval":retrieval,"cases":out,"copy_cases":copies,"retrieval_cases":ret,"independent_qa_passed":False,"model_weights_updated":False,"authority_delta":0}
    g.write_json(a.out,g.sealed(result))
    print("R1B_SUMMARY="+json.dumps({k:v for k,v in result.items() if k not in ("cases","copy_cases","retrieval_cases")},sort_keys=True),flush=True)
if __name__=="__main__":main()
