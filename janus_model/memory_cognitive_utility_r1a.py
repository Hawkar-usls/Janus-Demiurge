"""Read-only G12 cognitive utility engineering harness; independent admission forbidden."""
import argparse,hashlib,json,math,re,sqlite3,statistics,time,tempfile,sys
from pathlib import Path
from janus_model import memory_cortex_growth as g
from janus_model.memory_512_answer_eval_r5 import CHECKPOINT
MODELS={"historical":CHECKPOINT,"current":"06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"}
from janus_model.train_registry import load_checkpoint,sha256_file
from janus_model.model import ByteTokenizer
from aura_semantic_predictive_core_v2 import choose_question

PIN="59c53db0f4ae5e96438162ec373b86bb955eef88"
MANIFEST="fd8ccf024bf3c976ee6d61a81023d872c5441b9f038fa2551a8e48f595dd80c9"
ARMS=("A","B","C","D")
def require(ok,reason):
    if not ok:raise ValueError(reason)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def words(s):return set(re.findall(r"\w+",s.lower()))
def prompt(question,excerpt=""):
    prefix="Q:"+question+"\n"
    suffix="\nA:" if excerpt else "A:"
    memory="C:"+excerpt if excerpt else ""
    p=prefix+memory+suffix
    require(len(ByteTokenizer.encode(p,bos=True))<=128,"CONTEXT_OVERFLOW")
    return p
def packet(question,chunk):
    # Select a contiguous source span near a matching question term, never an oracle field.
    terms=words(question)
    hits=[m.start() for m in re.finditer(r"\w+",chunk) if m.group().lower() in terms]
    if not hits:return ""
    start=max(0,hits[0]-12)
    best=""
    for end in range(start+1,min(len(chunk),start+128)+1):
        s=chunk[start:end]
        if len(ByteTokenizer.encode("Q:"+question+"\nC:"+s+"\nA:",bos=True))>128:break
        best=s
    return best
def get_rank(rows,terms,use_aura):
    # Deduplicate by source, preserving best BM25 rank.
    seen=set();cand=[]
    for sha,chunk,score in rows:
        if sha in seen:continue
        seen.add(sha)
        overlap=words(chunk)&terms
        cand.append({"sha":sha,"chunk":chunk,"weight":1/(1+len(cand)),"features":{t:float(t in overlap) for t in terms},"coverage":len(overlap)/len(terms)})
    if not cand:return [],{}
    if not use_aura:return cand,{}
    q=choose_question([{"id":x["sha"],"weight":x["weight"],"features":x["features"]} for x in cand])
    t=q.get("feature");gain=q.get("information_gain_bits",0.)
    # Query-token presence is an observed lexical property, NOT a factual resolution.
    cand.sort(key=lambda x:(-(x["coverage"]+.15*gain*x["features"].get(t,0.)),-x["weight"],x["sha"]))
    return cand,q
def retrieve(conn,root,state,question,arm):
    if arm=="A":return "",[],{"candidate_rows":0,"candidate_bytes":0,"source_bytes_read":0,"fts_queries":0,"depth":0}
    terms=words(question)
    require(terms and len(terms)<=12,"QUERY_TERMS")
    expr=" OR ".join('"'+t+'"' for t in sorted(terms))
    cur=conn.execute("SELECT sha,content,bm25(snippets) FROM snippets WHERE snippets MATCH ? ORDER BY bm25(snippets),sha,rowid LIMIT 128",(expr,))
    rows=[];rank=[];q={};depth=0
    for target in ((16,64,128) if arm=="D" else (128,)):
        rows.extend(cur.fetchmany(target-len(rows)));depth=target
        rank,q=get_rank(rows,terms,arm!="B")
        if arm=="D" and rank:
            best=rank[0]["coverage"];second=rank[1]["coverage"] if len(rank)>1 else 0.
            if best>=.75 and best-second>=.25:break
        if len(rows)<target:break
    cur.close()
    metrics={"candidate_rows":len(rows),"candidate_bytes":sum(len(r[1].encode()) for r in rows),"source_bytes_read":0,"fts_queries":1,"depth":depth,"aura_question":q}
    if not rank:return "",[],metrics
    item=rank[0];sha=item["sha"]
    require(sha in state["active"],"OUTSIDE_G12")
    rec=state["records"][sha];raw=g.read_object(root,sha,rec["size"])
    metrics["source_bytes_read"]=len(raw)
    excerpt=packet(question,item["chunk"])
    if not excerpt:return "",[],metrics
    content=raw.decode("utf-8")
    pos=content.find(excerpt)
    require(pos>=0,"EXCERPT_NOT_VERIFIED")
    offset=len(content[:pos].encode())
    require(raw[offset:offset+len(excerpt.encode())]==excerpt.encode(),"SPAN_MISMATCH")
    return excerpt,[{"sha256":sha,"origin":rec["origin"],"offset_bytes":offset,"length_bytes":len(excerpt.encode()),"excerpt_sha256":digest(excerpt)}],metrics
def questions(path):
    rows=json.loads(path.read_text())
    require(type(rows) is list and 1<=len(rows)<=20,"QUESTION_COUNT")
    seen=set()
    for r in rows:
        require(set(r)=={"id","question"} and isinstance(r["id"],str) and isinstance(r["question"],str),"QUESTION_ONLY_REQUIRED")
        require(r["id"] not in seen and 1<=len(r["question"].encode())<=70 and "\n" not in r["question"],"QUESTION_INVALID")
        seen.add(r["id"]);prompt(r["question"])
    return rows
def generate(model,prefix):
    import torch
    ids=torch.tensor([ByteTokenizer.encode(prefix,bos=True)],dtype=torch.long)
    tokens=[];calls=0
    with torch.no_grad():
        for _ in range(32):
            logits,_=model(ids[:,-model.config.context_length:]);calls+=1
            nxt=int(torch.argmax(logits[0,-1]).item())
            if nxt==ByteTokenizer.EOS:break
            tokens.append(nxt);ids=torch.cat([ids,torch.tensor([[nxt]],dtype=torch.long)],dim=1)
    return ByteTokenizer.decode(tokens).split("\n")[0].strip(),calls,len(tokens)
def run(root,checkpoint,question_file,out,model_id):
    expected=MODELS[model_id]
    import torch
    torch.set_num_threads(2)
    require(g.git_head(root)==PIN,"G12_SNAPSHOT_DRIFT")
    state=g.load_state(root)
    manifest=g.checked(json.loads((root/"generations/000012.json").read_text()))
    require(state["generation"]==12 and manifest["receipt_sha256"]==MANIFEST and len(state["active"])==6895 and manifest["verified_unique_source_bytes"]==98087626,"G12_MANIFEST_DRIFT")
    require(sha256_file(checkpoint)==expected,"CHECKPOINT_DRIFT")
    model,_=load_checkpoint(checkpoint,expected_sha256=expected)
    require(model.config.context_length==128,"CONTEXT_CHANGED");model.eval()
    qs=questions(question_file);records=[]
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"index.sqlite";t=time.perf_counter();cpu=time.process_time()
        index=g.build_active_index(root,state,state["active"],db)
        index.update(seconds=time.perf_counter()-t,cpu_seconds=time.process_time()-cpu)
        conn=sqlite3.connect(f"file:{db}?mode=ro",uri=True)
        try:
            for i,r in enumerate(qs):
                # Rotate arm order to limit systematic warm-cache bias.
                order=ARMS[i%4:]+ARMS[:i%4]
                for arm in order:
                    t=time.perf_counter();cpu=time.process_time()
                    excerpt,citations,metrics=retrieve(conn,root,state,r["question"],arm)
                    rt=time.perf_counter()-t
                    p=prompt(r["question"],excerpt);it=time.perf_counter()
                    answer,calls,emitted=generate(model,p)
                    records.append({"id":r["id"],"arm":arm,"answer":answer,"answer_sha256":digest(answer),"excerpt":excerpt,"citations":citations,"prompt_sha256":digest(p),"prompt_bytes":len(p.encode()),"answer_utf8_bytes":len(answer.encode()),"forward_calls":calls,"emitted_tokens":emitted,"retrieval_seconds":rt,"inference_seconds":time.perf_counter()-it,"total_seconds":time.perf_counter()-t,"cpu_seconds":time.process_time()-cpu,**metrics})
        finally:conn.close()
    require(sha256_file(checkpoint)==expected,"CHECKPOINT_MUTATION")
    report={"schema":"janus.memory.cognitive_utility.predictions.v1","status":"NATIVE_OUTPUTS_FROZEN__NOT_INDEPENDENT","checkpoint":expected,"model_id":model_id,"g12":PIN,"questions_sha256":sha256_file(question_file),"index":index,"rows":records,"model_inference_executed":True,"independent_qa_passed":False,"authority_delta":0}
    g.write_json(out,g.sealed(report))
def percentile(x,p):return sorted(x)[max(0,math.ceil(p*len(x))-1)]
def score(pred,fixture,out):
    r=g.checked(json.loads(pred.read_text()))
    require(r["status"]=="NATIVE_OUTPUTS_FROZEN__NOT_INDEPENDENT","PREDICTIONS_STATUS")
    old=json.loads(fixture.read_text())
    gold={x["id"]:x for x in old["cases"]}
    require(len(gold)==5 and len(r["rows"])==20 and {x["id"] for x in r["rows"]}==set(gold),"VISIBLE_FIXTURE_ONLY")
    summary={};items=[]
    for arm in ARMS:
        rows=[x for x in r["rows"] if x["arm"]==arm]
        require(len(rows)==5 and len({x["id"] for x in rows})==5,"ARM_COUNT")
        for x in rows:
            label=gold[x["id"]];target=label["expect_value"]
            exact=x["answer"]==(target if target is not None else "ABSTAIN")
            # Literal support is a narrow proxy; it does not prove semantic entailment.
            support=target is not None and target in x["excerpt"] and bool(x["citations"])
            items.append({"id":x["id"],"arm":arm,"exact":exact,"literal_input_support":support,"grounded_exact_proxy":exact and support,"correct_abstention":target is None and exact,"answer_sha256":x["answer_sha256"],"citations":x["citations"]})
        a=[x for x in items if x["arm"]==arm]
        summary[arm]={"exact":sum(x["exact"] for x in a),"grounded_exact_proxy":sum(x["grounded_exact_proxy"] for x in a),"abstentions":sum(x["correct_abstention"] for x in a),"p50_seconds":percentile([x["total_seconds"] for x in rows],.5),"p95_seconds":percentile([x["total_seconds"] for x in rows],.95),"cpu_seconds":sum(x["cpu_seconds"] for x in rows),"source_bytes_read":sum(x["source_bytes_read"] for x in rows),"candidate_bytes":sum(x["candidate_bytes"] for x in rows),"candidate_rows":sum(x["candidate_rows"] for x in rows),"depths":[x["depth"] for x in rows],"prompt_bytes":sum(x["prompt_bytes"] for x in rows),"forward_calls":sum(x["forward_calls"] for x in rows),"emitted_tokens":sum(x["emitted_tokens"] for x in rows)}
    result={"status":"VISIBLE_DEVELOPMENT_ONLY__BLIND_HOLD","native_model_executed":True,"model_id":r["model_id"],"checkpoint":r["checkpoint"],"historical_fixture_not_g12_gold":True,"predictions_receipt":r["receipt_sha256"],"index":r["index"],"summary":summary,"items":items,"independent_qa_passed":False,"financial_cost_measured":False,"authority_delta":0}
    g.write_json(out,g.sealed(result));print("COGNITIVE_UTILITY_CANARY="+json.dumps(result,sort_keys=True),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("run","score"));p.add_argument("--root",type=Path);p.add_argument("--checkpoint",type=Path);p.add_argument("--questions",type=Path);p.add_argument("--predictions",type=Path);p.add_argument("--fixture",type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--model-id",choices=tuple(MODELS))
    a=p.parse_args()
    if a.mode=="run":run(a.root,a.checkpoint,a.questions,a.out,a.model_id)
    else:score(a.predictions,a.fixture,a.out)
if __name__=="__main__":main()
