"""Small preregistered comparative prototype exam. No admission authority.
Uses the existing R8 gateway; public inputs only; no execution of model code.
The public Iris dataset is not a secret or contamination-proof holdout.
"""
import csv, hashlib, io, json, math, os, random, re, sys, tempfile
from pathlib import Path
from tools.pantheon_r8 import Gateway, Budget, Hold
from tools.pantheon_r83_selective import parse_choice, voice_structure
from janus_model import memory_cortex_growth as cortex

def emit(**data):
    print("R82 "+json.dumps(data,ensure_ascii=False,sort_keys=True),flush=True)

def iris(path):
    raw=Path(path).read_bytes()
    rows=list(csv.reader(io.StringIO(raw.decode())))
    assert rows[0][:2]==["150","4"]
    values=[([float(x) for x in row[:4]],int(row[4])) for row in rows[1:] if row]
    assert len(values)==150 and {y for _,y in values}=={0,1,2}
    rng=random.Random(8202)
    context=[]; test=[]
    for c in range(3):
        pool=[x for x,y in values if y==c];rng.shuffle(pool)
        context.extend((x,str(int(c==2))) for x in pool[:25])
        test.extend((x,str(int(c==2))) for x in pool[25:])
    rng.shuffle(context);rng.shuffle(test)
    return raw,context,test

def table(cols,rows): return {"format":"arrays","columns":cols,"rows":rows}

def tabular(context,test):
    fields=["sepal_length","sepal_width","petal_length","petal_width"]
    cols={"id":{"dtype":"string","stype":"ID"},**{k:{"dtype":"float64","stype":"numerical"} for k in fields},"label":{"dtype":"string","stype":"categorical"}}
    return {"task":{"kind":"classification","target":{"column_name":"label","dtype":"string","classes":["0","1"],"positive_class":"1"}},
      "schema":{"instance_table":{"columns":cols,"primary_key":"id"},"related_tables":{},"relationships":[]},
      "context":{"instance_table":table(["id",*fields,"label"],[[f"c{i}",*x,y] for i,(x,y) in enumerate(context)]),"related_tables":{}},
      "predict":{"instance_table":table(["id",*fields],[[f"q{i}",*x] for i,(x,y) in enumerate(test)]),"related_tables":{}},
      "output":{"fields":["prediction","probabilities"]}}

def relational(context,test):
    ids={"dtype":"int64","stype":"ID","nullable":False}
    fields=["sepal_length","sepal_width","petal_length","petal_width"]
    cols={"instance_id":ids,"plant_id":ids,"anchor_time":{"dtype":"timestamp[us]","stype":"timestamp","nullable":False},"label":{"dtype":"bool","stype":"categorical"}}
    rel={"instance_id":ids,"plant_id":ids,**{k:{"dtype":"float64","stype":"numerical"} for k in fields}}
    def section(data,offset,labeled):
        rows=[];features=[]
        for i,(x,y) in enumerate(data,offset):
            rows.append([i,"2025-01-01T00:00:00Z",i+1000]+([y=="1"] if labeled else []))
            features.append([i,i+1000,*x])
        return {"instance_table":table(["instance_id","anchor_time","plant_id"]+(["label"] if labeled else []),rows),"related_tables":{"measurements":table(["instance_id","plant_id",*fields],features)}}
    return {"task":{"kind":"binary_classification","target":{"column_name":"label","dtype":"bool","classes":["false","true"],"positive_class":"true"},"entity_table_names":["measurements"],"anchor_time_column":"anchor_time"},
      "schema":{"instance_table":{"columns":cols,"primary_key":"instance_id"},"related_tables":{"measurements":{"columns":rel,"primary_key":["instance_id","plant_id"]}},"relationships":[{"source_columns":["instance_id","plant_id"],"target_table":"measurements","target_columns":["instance_id","plant_id"]}]},
      "context":section(context,0,True),"predict":section(test,100,False),"output":{"fields":["prediction","probabilities"]}}

def binary(v):
    if type(v) is bool:return str(int(v))
    if str(v).lower() in ("1","true"):return "1"
    if str(v).lower() in ("0","false"):return "0"
    raise ValueError("unrecognized class")

def score_predictions(result,test,rel):
    # Require explicit row IDs to prevent silent order mismatch.
    if not isinstance(result,list):raise ValueError("predictions not a list")
    byid={}
    for r in result:
        ident=r.get("id",r.get("row_id",r.get("instance_id")))
        if ident is None or str(ident) in byid:raise ValueError("missing/duplicate prediction id")
        byid[str(ident)]=binary(r["prediction"])
    expected={str(i+100) if rel else f"q{i}":y for i,(_,y) in enumerate(test)}
    if set(byid)!=set(expected):raise ValueError("prediction id mismatch")
    return sum(byid[k]==v for k,v in expected.items())

def tachyon(g,path,mode):
    raw,context,test=iris(path)
    # Standardized nearest-neighbor baseline, fit on context only.
    means=[sum(x[j] for x,_ in context)/len(context) for j in range(4)]
    scales=[math.sqrt(sum((x[j]-means[j])**2 for x,_ in context)/len(context)) or 1 for j in range(4)]
    def predict(x):
        nearest=sorted(context,key=lambda r:sum(((a-b)/s)**2 for a,b,s in zip(x,r[0],scales)))[:3]
        return max(("0","1"),key=lambda label:sum(y==label for _,y in nearest))
    baseline=sum(predict(x)==y for x,y in test)
    rel=mode=="relational"
    emit(track=mode,dataset_sha256=hashlib.sha256(raw).hexdigest(),context=len(context),holdout=len(test),baseline_correct=baseline,baseline="standardized 3-NN")
    receipt=g.call("TACHYON."+mode,relational(context,test) if rel else tabular(context,test),public_synthetic=True)
    try:
        score=score_predictions(receipt["result"],test,rel)
    except (ValueError,KeyError,TypeError):
        result=receipt["result"]
        emit(track=mode,status="HOLD_RESPONSE_SCHEMA",response_sha256=receipt["response_sha256"],result_type=type(result).__name__,first_row_keys=sorted(result[0]) if isinstance(result,list) and result and isinstance(result[0],dict) else [],container_keys=sorted(result) if isinstance(result,dict) else [])
        return
    emit(track=mode,status="SCORED",baseline_correct=baseline,model_correct=score,n=len(test),delta=score-baseline,response_sha256=receipt["response_sha256"])

def semantic(g):
    files=["README.md","docs/MEMORY_CORTEX_CONTINUOUS_INTAKE.md","docs/JANUS_HRAIN_NATIVE_MEMORY_CORTEX_R1.md","protocol/PANTHEON_R8.json"]
    questions=[("memory cortex continuous intake",files[1]),("memory cortex exact HRain source",files[2])]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);state=cortex.new_state();approved=set();names={}
        for name in files:
            # Public repository documents, bounded excerpts; no private memory.
            raw=Path(name).read_text(encoding="utf8")[:3500].encode()
            sha=cortex.digest(raw);approved.add(sha);names[sha]=name
            cortex.add_text(root,state,raw,{"repository":"Hawkar-usls/Janus-Demiurge","commit":os.environ["GITHUB_SHA"],"path":name,"exam_fixture_public_excerpt":True})
        cortex.publish(root,state,"R82_PUBLIC_FIXTURE")
        cortex.write_json(root/"STATE.json",cortex.sealed(state))
        rows=[]
        for q,target in questions:
            r=cortex.semantic_query(root,q,g,approved_public_sha256=approved,public_query=True,limit=4)
            def rr(citations):
                return next((1/(i+1) for i,c in enumerate(citations) if names[c["sha256"]]==target),0)
            a=rr(r["baseline"]["citations"]);b=rr(r["semantic_citations"])
            rows.append((a,b))
            emit(track="semantic",query=q,baseline_rr=a,semantic_rr=b,caller=r.get("caller"),receipt_sha256=r.get("receipt_sha256"),external_calls=len(r["external_calls"]))
        emit(track="semantic",status="SCORED",queries=len(rows),baseline_mrr=sum(a for a,b in rows)/len(rows),semantic_mrr=sum(b for a,b in rows)/len(rows))

def rubicon(g):
    # A constrained engineering patch: choose one expression for stable dedup.
    # The model's text is never executed. Each allowed option is trusted code.
    prompt='Select the correct Python expression for stable deduplication preserving first occurrence, including unhashable inputs. Return only A, B, or C. A: list(set(xs)); B: [x for i,x in enumerate(xs) if x not in xs[:i]]; C: sorted(xs).'
    functions={"A":lambda xs:list(set(xs)),"B":lambda xs:[x for i,x in enumerate(xs) if x not in xs[:i]],"C":lambda xs:sorted(xs)}
    fixtures=[([2,1,2],[2,1]),([[1],[2],[1]],[[1],[2]]),([],[]),([3,1,3,2],[3,1,2]),(["b","a","b"],["b","a"])]
    def score(fn):
        hits=0
        for xs,want in fixtures:
            try:hits+=fn(xs)==want
            except (TypeError,ValueError):pass
        return hits
    r=g.call("RUBICON.suggest",{"prompt":prompt},public_synthetic=True)
    try:
        answer=parse_choice(r["result"],tuple(functions))
    except Hold:
        emit(track="rubicon",status="HOLD_FORMAT",response_sha256=r["response_sha256"]);return
    emit(track="rubicon",status="SCORED",baseline_correct=score(functions["A"]),model_correct=score(functions[answer]),n=len(fixtures),choice=answer,executed_model_code=False,response_sha256=r["response_sha256"])

def voice(g,mode):
    # Candidate translation route is trial-only and uses same gateway.
    phrase={"ru-en":"Проверка JANUS-42: ровно 17 записей, не удалять ни одной.","en-ru":"JANUS-42 audit: exactly 17 records; do not delete any."}[mode]
    r=g.call("VOICE.translate",{"text":phrase,"direction":mode},public_synthetic=True)
    a=r["result"]
    identifiers="JANUS-42" in a and bool(re.search(r"\b17\b",a))
    negation=bool(re.search(r"\b(not|never|no)\b",a,re.I)) if mode=="ru-en" else bool(re.search(r"\b(не|нельзя)\b",a,re.I))
    review=voice_structure(phrase,a,mode)
    emit(track="voice",direction=mode,status=review["status"],identifiers_preserved=identifiers,negation_present=negation,structural_checks=review["checks"],translation=a[:300],semantic_review="required",response_sha256=r["response_sha256"])

def main():
    case=sys.argv[1]
    # One per-job budget, not a production distributed quota.
    limits={"tabular":1,"relational":1,"semantic":4,"rubicon":1,"ru-en":1,"en-ru":1}
    with tempfile.TemporaryDirectory() as tmp:
        g=Gateway(Budget(Path(tmp)/"budget.sqlite",limits[case]))
        try:
            if case in ("tabular","relational"):tachyon(g,sys.argv[2],case)
            elif case=="semantic":semantic(g)
            elif case=="rubicon":rubicon(g)
            else:voice(g,case)
        except (Hold,ValueError,KeyError,TypeError,AssertionError,OSError) as e:
            emit(track=case,status="HOLD",reason=type(e).__name__,detail=str(e)[:100] if isinstance(e,Hold) else "contract or fixture failure")
            sys.exit(1)

if __name__=="__main__":main()
