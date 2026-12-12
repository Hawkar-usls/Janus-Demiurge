"""R6.2B: prospective cohort validation and incremental acquisition over memory-only.
No protected evaluation is fed into gradients. Registry documents can have been seen in
earlier experiments or the historical model; no lifetime-unseen or skill claim.
"""
import re, math
from janus_model.extensions import native_continuity as c,native_portable as p
from tools import native_hereditary_optimization_r58 as h
from tools.native_replay_homeostasis_r62 import HEADER,CLOSE

def reserve_acquisition(cohorts,out,memory,old_eval):
    parsed=[]
    for item in cohorts:
        raw=item["train"].read_bytes()
        rec=item["receipt"]
        tail_size=rec["shared_suffix_bytes"]
        h.need(tail_size>0 and p.digest(raw[-tail_size:])==rec["shared_suffix_sha256"],"R62B_SUFFIX")
        registry,tail=raw[:-tail_size],raw[-tail_size:]
        heads=list(HEADER.finditer(registry))
        docs=[]
        for i,m in enumerate(heads):
            stop=heads[i+1].start() if i+1<len(heads) else len(registry)
            doc=registry[m.start():stop].rstrip(b"\n")+b"\n"
            h.need(doc.endswith(CLOSE),"R62B_COMPLETE_DOC")
            body=doc[m.end()-m.start():-len(CLOSE)]
            docs.append((m.group(1).decode(),b"\n"+doc,body))
        h.need(set(x[0] for x in docs)==set(rec["registry_document_sha256"]),"R62B_DOC_BIND")
        parsed.append((item,docs,tail))
    body_counts={}
    for _,docs,_ in parsed:
        for _,_,body in docs:
            key=p.digest(body)
            body_counts[key]=body_counts.get(key,0)+1
    held={}; kept={}; paths={}; receipts=[]
    for item,docs,tail in parsed:
        tag=item["receipt"]["cohort"]
        eligible=[d for d in docs if len(d[2])>=512 and body_counts[p.digest(d[2])]==1 and all(d[2] not in x for x in [memory,tail,*old_eval])]
        # Source-hash ordered, deterministic reservation. No outcomes used.
        selected=[];size=0
        for d in sorted(eligible,key=lambda x:x[0]):
            if size+len(d[1])>200000:continue
            selected.append(d);size+=len(d[1])
            if size>=100000 and len(selected)>=20:break
        h.need(len(selected)>=20 and size>=50000,"R62B_VALIDATION_BUDGET")
        ids={x[0] for x in selected}; held[tag]=selected
        kept[tag]=[x for x in docs if x[0] not in ids]
        h.need(len(kept[tag])>=100,"R62B_TRAIN_BUDGET")
    held_ids={x[0].encode() for docs in held.values() for x in docs}
    h.need(len(held_ids)==sum(len(x) for x in held.values()),"R62B_HELD_DUPLICATE")
    for item,_,tail in parsed:
        tag=item["receipt"]["cohort"];path=out/"acquisition"/tag
        train=b"".join(x[1] for x in kept[tag])+tail
        # Check exact IDs and whole texts against BOTH new training streams below.
        h.need(not held_ids & set(re.findall(rb'sha256=([a-f0-9]{64})',train)),"R62B_EVAL_HASH_OVERLAP")
        valid=b"".join(x[1] for x in held[tag])
        c.atomic(path/"train.txt",train);c.atomic(path/"valid.bin",valid)
        receipt=p.seal({"schema":"janus.causal.gradient.cohort.r62b.v1","cohort":tag,
            "source_cohort_sha256":item["receipt"]["sha256"],"train_sha256":p.digest(train),
            "train_documents":[x[0] for x in kept[tag]],"validation_documents":[x[0] for x in held[tag]],
            "validation_sha256":p.digest(valid),"validation_bytes":len(valid),"shared_suffix_sha256":p.digest(tail),
            "authority":False})
        h.write(path/"manifest.json",receipt);paths["new_"+tag.lower()]=path/"valid.bin"
        receipts.append({"receipt":receipt,"train":path/"train.txt","manifest":path/"manifest.json"})
    training=[x["train"].read_bytes() for x in receipts]+[memory]
    for docs in held.values():
        for _,_,body in docs:
            h.need(all(body not in x for x in training),"R62B_EVAL_TEXT_OVERLAP")
    return receipts,paths

def summarize_acquisition(rows,plan):
    controls={(x["cohort"],x["seed"]):x for x in rows if x["arm"]=="MEMORY_ONLY"}
    contexts={(x["cohort"],x["seed"]) for x in rows}
    h.need(set(controls)==contexts and len(contexts)==4,"R62B_CONTROL")
    expected={(x,s,a) for x,s in contexts for a in plan["arms"]}
    h.need({(x["cohort"],x["seed"],x["arm"]) for x in rows}==expected and len(rows)==len(expected),"R62B_ARMS")
    records=[];threshold=plan["acquisition_min_relative_gain"]
    for row in rows:
        key=(row["cohort"],row["seed"]);control=controls[key]
        own="new_"+key[0].lower(); other="new_b" if own=="new_a" else "new_a"
        base=row["baseline"];loss=row["losses"]
        h.need(base==control["baseline"] and row["paired_batch_sha256"]==control["paired_batch_sha256"],"R62B_MATCH")
        h.need(all(math.isfinite(base[k]) and base[k]>0 and math.isfinite(loss[k]) for k in base),"R62B_FINITE")
        gain=(base[own]-loss[own])/base[own]
        excess=(control["losses"][own]-loss[own])/base[own]
        other_gain=(base[other]-loss[other])/base[other]
        safe=bool(row["gate"]["promote"] and row["additional_improved"] and other_gain>=-threshold)
        records.append({"cohort":key[0],"seed":key[1],"arm":row["arm"],"receipt_sha256":row["sha256"],"own_gain":gain,"own_gain_over_memory_only":excess,"other_gain":other_gain,"protected_gate":safe,"acquisition_pass":bool(safe and gain>=threshold and excess>=threshold)})
    admitted=[a for a in plan["arms"] if a!="MEMORY_ONLY" and all(x["acquisition_pass"] for x in records if x["arm"]==a)]
    return {"records":records,"eligible_acquisition_across_contexts":admitted,"minimum_relative_gain":threshold,"predictor_training_updates":0,"production_authority":False,"claim_ceiling":"byte-level validation only; not skill retention or lifetime unseen"}

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(mixture=True,acquisition=True)
