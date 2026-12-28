"""CINEMA logical capability: reusable, deterministic lexical evidence; not formal deduction."""
import math,re
from collections import Counter
LABELS=("trust","duty","team","identity","loss")
def words(s):
    if not isinstance(s,str) or not 1<=len(s.encode("utf8"))<=127:raise ValueError("bounded input")
    return set(re.findall(r"[a-z]+",s.lower()))
def fit(rows):
    counts={k:Counter() for k in LABELS};vocab=set();ns=Counter()
    for s,k in rows:
        w=words(s);counts[k].update(w);vocab.update(w);ns[k]+=1
    if any(ns[k]==0 for k in LABELS):raise ValueError("missing class")
    return {"schema":"janus.logical.lexical.v1","labels":list(LABELS),"vocab":sorted(vocab),"centroids":{k:{w:c/math.sqrt(sum(x*x for x in counts[k].values())) for w,c in sorted(counts[k].items())} for k in LABELS}}
def classify(model,s):
    if model["schema"]!="janus.logical.lexical.v1" or tuple(model["labels"])!=LABELS:raise ValueError("logical model")
    w=words(s)&set(model["vocab"]);scores=[sum(model["centroids"][k].get(x,0.0) for x in sorted(w)) for k in LABELS]
    ranked=sorted(range(len(scores)),key=lambda i:(-scores[i],i));margin=scores[ranked[0]]-scores[ranked[1]]
    return {"label":LABELS[ranked[0]],"scores":scores,"margin":margin,"matched":len(w),"coverage":len(w)/max(1,len(words(s)))}
def softmax(values,temp):
    m=max(values);v=[math.exp((x-m)/temp) for x in values];return [x/sum(v) for x in v]
def combine(lex,neural,policy,*,labels=LABELS):
    """AURA candidate: lexical fast path or calibrated neural/combined choice."""
    if lex["margin"]>=policy["margin"] and lex["matched"]>=policy["matched"]:
        return {"label":lex["label"],"method":"LOGICAL","neural_calls":0}
    if neural is None:return {"label":None,"method":"NEURAL_REQUIRED","neural_calls":0}
    if policy["mode"]=="neural":p=neural
    else:
        q=softmax(lex["scores"],policy["temperature"]);p=[policy["alpha"]*a+(1-policy["alpha"])*b for a,b in zip(q,neural)]
    return {"label":labels[max(range(len(p)),key=lambda i:p[i])],"method":"NEURAL" if policy["mode"]=="neural" else "HYBRID","neural_calls":1}
def choose(logic,neural,policy,*,labels=LABELS):
    """Lazy runtime interface. No neural call on accepted logical fast path."""
    r=combine(logic,None,policy,labels=labels)
    return r if r["label"] is not None else combine(logic,neural(),policy,labels=labels)
