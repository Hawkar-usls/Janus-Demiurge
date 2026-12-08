"""TRIFORCE three voices unison: exact R1 child checkpoints, rotate languages.
No free speech claim. Raw text, concurrent execution, no audio synthesis.
"""
import argparse, pathlib, json, random, concurrent.futures, threading,time
import torch
import torch.nn.functional as F
from lingua_anima_train import write,sha
from lingua_triforce_r2 import dataset,LANG
from three_voices_r1 import Model,ROLES,PARENTS,rows,role_rows
def main(archive,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    spec=json.loads(pathlib.Path(__file__).with_name("lingua_anima_r1.json").read_text(encoding="utf8"))
    train,test=dataset(spec)
    roletrain=role_rows(rows(train,240,9001));roletest=role_rows(rows(test,24,9002))
    replay=[{"source":"<"+t+"> "+r["texts"][s],"target":r["texts"][t]} for r in train for s in LANG for t in LANG]
    retain=[{"source":"<"+t+"> "+r["texts"][s],"target":r["texts"][t]} for r in test for s in LANG for t in LANG if s!=t]
    resultfiles=list(archive.rglob("result.json"))
    if len(resultfiles)!=1:raise ValueError("R1 result absent")
    r1=json.loads(resultfiles[0].read_text(encoding="utf8"))
    if r1["status"] not in ("SHADOW_PASS","SHADOW_FAIL"):raise ValueError("R1 status")
    write(out/"contract.json",{"r1_status":r1["status"],"r1_result_sha256":sha(resultfiles[0]),"seeds":list(PARENTS),"roles":ROLES,"languages":LANG,"steps_per_role":180,"train_meanings":len(train),"heldout_meanings":len(test),"groups_per_seed":len(test)*9,"gate":"all-three exact >=90%; role and old translation retention within 2pp; both seeds; real concurrent sample overlap >0","limits":"closed grammar; same heldout meanings as R2, no independent custody, no audio or free EGO question"})
    reports=[];contacts=[]
    for seed,parent in PARENTS.items():
        models={};baselines={};receipts={}
        for role in ROLES:
            matches=list(archive.rglob(f"{seed}-{role}.pt"))
            expected=[x["sha256"] for x in r1["reports"] if x["seed"]==seed and x["arm"]==role]
            if len(matches)!=1 or len(expected)!=1 or sha(matches[0])!=expected[0]:raise ValueError("child digest")
            p=torch.load(matches[0],map_location="cpu",weights_only=True)
            if p["parent_sha256"]!=parent or p["role"]!=role:raise ValueError("lineage")
            if role==ROLES[0]:vocab=p["vocab"]
            if p["vocab"]!=vocab:raise ValueError("vocabulary mismatch")
            m=Model(len(vocab));m.load_state_dict(p["state"],strict=True);m.eval();models[role]=m
            receipts[role]=expected[0]
        idx={w:i for i,w in enumerate(vocab)}
        def enc(s):
            a=[idx.get(w,3) for w in s.split()]
            if 3 in a:raise ValueError("unexpected OOV")
            return a
        def pack(batch):
            xx=[[1]+enc(r["source"])+[2] for r in batch];yy=[enc(r["target"])+[2] for r in batch]
            l=torch.tensor([len(v) for v in xx]);w=max(map(len,xx));n=max(map(len,yy))
            x=torch.tensor([v+[0]*(w-len(v)) for v in xx]);d=torch.tensor([[1]+v[:-1]+[0]*(n-len(v)) for v in yy]);y=torch.tensor([v+[-100]*(n-len(v)) for v in yy])
            return x,l,d,y
        @torch.no_grad()
        def answer(m,source):
            x=torch.tensor([[1]+enc(source)+[2]]);a=m.generate2(x,torch.tensor([x.shape[1]]),idx["<ask>"])
            return " ".join(vocab[t] for t in a if t!=2),a[-1]==2,a
        def score(m,batch):
            m.eval();n=0
            for r in batch:
                a,e,_=answer(m,r["source"]);n+=int(e and a==r["target"])
            return n
        def unison(models):
            raw=[]
            for r in test:
                for sl in LANG:
                    for rot in range(3):
                        q=r["texts"][sl];responses=[]
                        for i,role in enumerate(ROLES):
                            tl=LANG[(i+rot)%3];a,e,t=answer(models[role],"<"+tl+"> "+q)
                            responses.append({"role":role,"language":tl,"actual":a,"eos":e,"tokens":t,"target":r["texts"][tl],"correct":e and a==r["texts"][tl]})
                        raw.append({"meaning":r["key"],"source_language":sl,"source":q,"rotation":rot,"responses":responses,"all_correct":all(x["correct"] for x in responses)})
            return {"groups":len(raw),"all_correct":sum(r["all_correct"] for r in raw),"answers":sum(x["correct"] for r in raw for x in r["responses"]),"answer_total":len(raw)*3},raw
        before,braw=unison(models);write(out/f"{seed}-before.json",{"summary":before,"raw":braw})
        for role,m in models.items():
            pool=[r for r in roletrain if r["role"]==role];rt=[r for r in roletest if r["role"]==role]
            old={"role":score(m,rt),"role_total":len(rt),"translation":score(m,retain),"translation_total":len(retain)}
            rng=random.Random(seed+ROLES.index(role)*100);opt=torch.optim.AdamW(m.parameters(),lr=.0007)
            for step in range(180):
                m.train();x,l,d,y=pack(rng.sample(replay,18)+rng.sample(pool,6));opt.zero_grad();z=m.forward2(x,l,d,idx["<ask>"])
                loss=F.nll_loss(z.clamp_min(1e-9).log().flatten(0,1),y.flatten())
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            m.eval();new={"role":score(m,rt),"role_total":len(rt),"translation":score(m,retain),"translation_total":len(retain)}
            ck=out/f"{seed}-{role}-unison.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"role":role,"parent_sha256":receipts[role]},ck)
            restored=Model(len(vocab));restored.load_state_dict(torch.load(ck,weights_only=True)["state"]);restored.eval()
            if score(restored,rt)!=new["role"] or score(restored,retain)!=new["translation"]:raise ValueError("reload mismatch")
            models[role]=restored
            baselines[role]={"before":old,"after":new,"sha256":sha(ck),"parent_sha256":receipts[role]}
            print("ROLE "+json.dumps({"seed":seed,"role":role,**baselines[role]}),flush=True)
        after,araw=unison(models);write(out/f"{seed}-after.json",{"summary":after,"raw":araw})
        # Same Russian utterance, three different language targets, simultaneous native heads.
        sample=test[0];q=sample["texts"]["ru"];barrier=threading.Barrier(3)
        def speak(i):
            role=ROLES[i];lang=LANG[i]
            barrier.wait();start=time.time_ns();a,e,t=answer(models[role],"<"+lang+"> "+q);end=time.time_ns()
            return {"role":role,"language":lang,"actual":a,"tokens":t,"eos":e,"correct":e and a==sample["texts"][lang],"start_ns":start,"end_ns":end}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rr=list(ex.map(speak,range(3)))
        overlap=max(0,min(r["end_ns"] for r in rr)-max(r["start_ns"] for r in rr))
        contacts.append({"seed":seed,"question_context_ru":q,"responses":rr,"overlap_ns":overlap})
        retention_ok=all(v["after"]["role"]>=v["before"]["role"]-.02*v["before"]["role_total"] and v["after"]["translation"]>=v["before"]["translation"]-.02*v["before"]["translation_total"] for v in baselines.values())
        passed=after["all_correct"]>=.9*after["groups"] and retention_ok and overlap>0 and all(r["correct"] for r in rr)
        report={"seed":seed,"before":before,"after":after,"roles":baselines,"retention_ok":retention_ok,"pass":passed};reports.append(report);print("UNISON "+json.dumps(report),flush=True)
    result={"status":"SHADOW_PASS" if all(r["pass"] for r in reports) else "SHADOW_FAIL","reports":reports,"contacts":contacts,"scope":"structured closed grammar unison only","free_ego_dialogue":False,"audio":False,"native_core_changed":False,"independent_custody":False,"gs_delta":0,"paid_calls":0,"pc_used":False}
    write(out/"result.json",result);print("UNISON_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args();main(a.archive,a.out)
