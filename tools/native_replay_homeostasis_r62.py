"""R6.2A: document-disjoint registry cohorts from one pinned EYE training pack.
All eight KEYMASTER contributions (and optional admitted frontier suffix) remain
shared. Frozen evaluation bytes are never added to a training cohort.
No invented samples, adaptive predictor admission or production promotion.
"""
import re
from janus_model.extensions import native_continuity as c,native_portable as p
from tools import native_hereditary_optimization_r58 as h

HEADER=re.compile(rb'(?m)^<JANUS_REGISTRY_RECORD path="(?:[^"\\\\]|\\\\.)*" sha256=([a-f0-9]{64}) authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n')
CLOSE=b"\n</JANUS_REGISTRY_RECORD>\n"

def build_cohorts(corpus,out,mem_ids,eval_ids,train_sha,manifest_sha):
    raw=(corpus/"train.txt").read_bytes()
    registry=(corpus/"registry_train.txt").read_bytes()
    manifest=(corpus/"corpus_manifest.json").read_bytes()
    h.need(p.digest(raw)==train_sha and p.digest(manifest)==manifest_sha and raw.startswith(registry),"R62_SOURCE_PACK")
    original=h.read(corpus/"corpus_manifest.json")
    tail=raw[len(registry):]
    h.need(original["keymaster_contributor_count"]==8 and original["keymaster_training_only"] is True and len(tail)>=original["keymaster_training_bytes"],"R62_SHARED_KEYMASTER")
    # No train/holdout document overlap by source hash, including shared suffix.
    h.need(not set(re.findall(rb'sha256=([a-f0-9]{64})',tail))&eval_ids,"R62_SHARED_EVAL_OVERLAP")
    heads=list(HEADER.finditer(registry))
    eligible=[];seen=set()
    for i,m in enumerate(heads):
        end=heads[i+1].start() if i+1<len(heads) else len(registry)
        doc=registry[m.start():end].rstrip(b"\n")+b"\n"
        sha=m.group(1)
        if not doc.endswith(CLOSE):continue  # exclude truncated last record
        h.need(sha not in eval_ids,"R62_REGISTRY_EVAL_OVERLAP")
        if sha in seen or sha in mem_ids:continue
        seen.add(sha);eligible.append((sha,b"\n"+doc))
    h.need(len(eligible)>=6,"R62_TOO_FEW_COMPLETE_DOCS")
    buckets=[[],[]];sizes=[0,0]
    for sha,doc in sorted(eligible,key=lambda q:(-len(q[1]),q[0])):
        idx=min(range(2),key=lambda k:(sizes[k],k))
        buckets[idx].append((sha,doc));sizes[idx]+=len(doc)
    result=[]
    for idx,bucket in enumerate(buckets):
        tag=("A","B")[idx]
        data=b"".join(doc for sha,doc in sorted(bucket))+tail
        h.need(len(bucket)>=3 and sizes[idx]>=50000 and sizes[idx]/len(data)>=.2,"R62_DISTINCT_CORPUS_MINIMUM")
        path=out/"cohorts"/tag
        receipt=p.seal({"schema":"janus.causal.gradient.cohort.r62a.v1","cohort":tag,"source_train_sha256":train_sha,"source_manifest_sha256":manifest_sha,"train_sha256":p.digest(data),"registry_document_sha256":[sha.decode() for sha,_ in sorted(bucket)],"registry_bytes":sizes[idx],"shared_suffix_bytes":len(tail),"shared_suffix_sha256":p.digest(tail),"train_bytes":len(data),"keymaster_contributors":8,"authority":False})
        c.atomic(path/"train.txt",data);h.write(path/"manifest.json",receipt)
        result.append({"receipt":receipt,"train":path/"train.txt","manifest":path/"manifest.json"})
    a,b=(x["receipt"] for x in result)
    h.need(a["train_sha256"]!=b["train_sha256"] and not set(a["registry_document_sha256"])&set(b["registry_document_sha256"]),"R62_COHORT_OVERLAP")
    print("R62_COHORTS="+p.canonical([a,b]).decode(),flush=True)
    return result

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(mixture=True)
