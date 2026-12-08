"""Causal inquiry R1.4A: preregistered fixture and reference audit, NOT neural evidence."""
import argparse,hashlib,json,math,random,time
from pathlib import Path

PROPS=("is aquatic","is nocturnal","conducts heat","is flexible","is periodic","is noisy","is encrypted","is compressed","has a roof","has a door","has strings","needs air")
TRAIN_SEEDS=tuple(range(140400,140496))
TEST_SEEDS=tuple(range(140500,140564))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+"\n")
def gain(table,remaining,q):
    if not remaining:return 0.
    p=sum(table[h][q] for h in remaining)/len(remaining)
    return -sum(x*math.log2(x) for x in (p,1-p) if x>0)
def best(table,remaining):
    g={q:gain(table,remaining,q) for q in next(iter(table.values()))}
    v=max(g.values());return sorted(q for q,x in g.items() if v>0 and abs(x-v)<1e-12)
def update(table,remaining,q,answer,status):
    if status!="VERIFIED" or type(answer) is not bool or q not in next(iter(table.values())):
        return list(remaining),"HOLD_UNKNOWN"
    nxt=[h for h in remaining if table[h][q]==answer]
    return (nxt,"VERIFIED") if nxt else (list(remaining),"HOLD_CONFLICT")
def fixture(seed,split):
    r=random.Random(seed)
    labels=r.sample(PROPS,7);root,b,c,*leaves=labels
    ids=[f"{split[0]}{seed}x{i}" for i in range(8)];r.shuffle(ids)
    cols={root:[0]*4+[1]*4,b:[0,0,1,1]+[0]*4,c:[0]*4+[0,0,1,1]}
    for i,q in enumerate(leaves):
        v=[0]*8;v[2*i+r.randrange(2)]=1;cols[q]=v
    if split=="test":
        # Cross-branch interactions absent in training. Only b/c have
        # balanced splits in the appropriate branch; distractors are 1/3.
        for q,lo in ((b,4),(c,0)):
            v=[0]*4;v[r.randrange(4)]=1
            if r.random()<.5:v=[1-x for x in v]
            cols[q][lo:lo+4]=v
        for i,q in enumerate(leaves):
            j=r.randrange(4)+(4 if i<2 else 0);cols[q][j]=1
    for q in labels:
        if r.random()<.5:cols[q]=[1-x for x in cols[q]]
    r.shuffle(labels)
    table={h:{q:bool(cols[q][i]) for q in labels} for i,h in enumerate(ids)}
    rr=list(table);r.shuffle(rr);table={h:table[h] for h in rr}
    branches={}
    for a in (False,True):
        rem,status=update(table,rr,root,a,"VERIFIED");assert len(rem)==4 and status=="VERIFIED"
        opt=best(table,rem);assert len(opt)==1 and gain(table,rem,opt[0])==1.
        branches[str(a).lower()]={"answer":a,"remaining":rem,"unique_best":opt[0]}
        for z in (False,True):
            pair,status=update(table,rem,opt[0],z,"VERIFIED")
            assert len(pair)==2 and best(table,pair)
    assert branches["false"]["unique_best"]!=branches["true"]["unique_best"]
    # Invariant under reordering identifiers and properties, column complement,
    # and swapping first-answer branches. Distinguishes train/test topology.
    halves=[branches["false"]["remaining"],branches["true"]["remaining"]]
    topology=sorted(tuple(sorted(min(sum(table[h][q] for h in half),4-sum(table[h][q] for h in half)) for half in halves)) for q in labels if q!=root)
    return {"seed":seed,"split":split,"table":table,"root":root,"branches":branches,"topology":topology}
def main(out):
    t=time.perf_counter_ns();out.mkdir(parents=True,exist_ok=True)
    train=[fixture(s,"train") for s in TRAIN_SEEDS];test=[fixture(s,"test") for s in TEST_SEEDS]
    assert not set(TRAIN_SEEDS)&set(TEST_SEEDS)
    assert not {digest(f["topology"]) for f in train}&{digest(f["topology"]) for f in test}
    write(out/"training-fixtures.json",train);write(out/"heldout-fixtures.json",test)
    paired=0;nohistory=0;solutions=0;unknown=0;conflict=0;repeat=0;rows=[]
    for f in test:
        tab=f["table"];rr=list(tab);root=f["root"];bs=f["branches"]
        # This fixed choice receives identical information for both answers.
        prior_options=[q for q in sorted(next(iter(tab.values()))) if q!=root]
        prior_choice=max(prior_options,key=lambda q:gain(tab,rr,q))
        got=[];no=[]
        for a in (False,True):
            b=bs[str(a).lower()];rem=b["remaining"];opt=b["unique_best"];q=best(tab,rem)[0];got.append(q==opt);no.append(prior_choice==opt)
            after,status=update(tab,rem,opt,None,"UNKNOWN");assert after==rem and status=="HOLD_UNKNOWN";unknown+=1
            after,status=update(tab,rem,root,not a,"VERIFIED");assert after==rem and status=="HOLD_CONFLICT";conflict+=1
            assert gain(tab,rem,root)==0;repeat+=1
            for secret in rem:
                state=list(rem);asked={root}
                for step in range(2):
                    if len(state)==1:break
                    choice=best(tab,state)[0];assert choice not in asked;asked.add(choice)
                    state,status=update(tab,state,choice,tab[secret][choice],"VERIFIED");assert status=="VERIFIED"
                solutions+=state==[secret]
            rows.append({"seed":f["seed"],"answer":a,"correct_history_reference":q,"unique_best":opt,"no_history_reference":prior_choice,"gain_bits":gain(tab,rem,q),"no_history_gain_bits":gain(tab,rem,prior_choice)})
        paired+=all(got);nohistory+=all(no)
    report={"status":"FIXTURE_REFERENCE_AUDIT_PASS","train_fixtures":len(train),"heldout_pairs":len(test),"heldout_branches":2*len(test),"reference_paired_correct":paired,"no_history_paired_correct":nohistory,"reference_solutions":solutions,"reference_total":8*len(test),"unknown_no_mutation":unknown,"conflict_no_mutation":conflict,"duplicate_zero_gain_controls":repeat,"train_test_topologies_disjoint":True,"train_digest":digest(train),"test_digest":digest(test),"wall_ns":time.perf_counter_ns()-t,"native_neural_exam":False,"training_started":False,"tachyon_measured":False,"jla_measured":False,"independent_custody":False,"home":"HOLD","gs_delta":0,"scope":"deterministic synthetic reference only; fixture family held out, not an independent blind exam; no neural scores"}
    write(out/"reference-rows.json",rows);write(out/"report.json",report);print("CAUSAL_R14A "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);main(p.parse_args().out)
