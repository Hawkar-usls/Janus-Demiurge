"""R15C: masked declaration and evidence-link prediction from real registry.
Structural knowledge only. No claim of source truth or arbitrary semantic
understanding; labels are recorded declarations, not independent evidence."""
import argparse,collections,hashlib,json,re,math,random,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import meta_registry_full_exam_r15 as audit
PIN="0a258552048add7eb261d1ee8a0583495fa9f80f"
ROOT="7d86957771b12ab62ffc9ecf6d4f33abec658f9e99ecdb626bb5ffd66a348958"
DIM=128
CLASSES=("DECLARED_POSITIVE","DECLARED_FAIL","DECLARED_UNRESOLVED")
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blob(p):
    b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def tokens(s):return re.findall(r"[^\W\d_]+",s.casefold(),re.UNICODE)
def feat(items):
    v=[0.]*DIM
    for s in items:
        for t in tokens(s):
            h=hashlib.sha256(t.encode()).digest();v[int.from_bytes(h[:4],"big")%DIM]+=1 if h[4]%2 else -1
    norm=math.sqrt(sum(x*x for x in v))
    return [x/max(1,norm) for x in v]
def family(p):
    # Keep version/date/numeric variants of the same named file together.
    p=Path(p);parts=tokens(p.stem)
    return "/".join([p.parts[0] if len(p.parts)>1 else "(root)"]+parts[:4])
def split(f):
    n=int(hashlib.sha256(f.encode()).hexdigest()[:8],16)%10
    return "train" if n<7 else "cal" if n==7 else "test"
def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);start=time.monotonic()
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    assert audit.git(a.registry,"rev-parse","HEAD").decode().strip()==PIN
    sam=audit.load_sam(a.samurai/"tools/samurai_r52_selective_intelligence.py")
    snap=read(a.parent/"report.json");assert snap["snapshot"]==PIN and snap["receipt_root"]==ROOT and snap["tracked_json"]==9801
    spec=a.registry/"data/JANUS-TRIFORCE-STRUCTURAL-INVARIANCE-v1.0.json"
    assert blob(spec)=="d80c083654922419ad65dd8a34669fa792a333bd"
    L=torch.tensor(read(spec)["expanded_research"]["structure_as_graph"]["laplacian"],dtype=torch.float32)
    # Validate complete parent receipt chain and re-read every PASS file from
    # the immutable Git snapshot. Exact duplicate contents are counted once.
    rows=[];seen=set();prev=None;files=0;eligible_files=0;dup=0;issues=[];all_labels=collections.Counter();gap_questions=[]
    for line in (a.parent/"file-exam.jsonl").open():
        rec=json.loads(line);h=rec.pop("receipt_sha256")
        assert rec["sequence"]==files and rec["previous"]==prev and audit.sha(rec)==h and rec["snapshot"]==PIN
        prev=h;files+=1
        if rec["status"]!="SOURCE_GROUNDED_PASS":
            issues.append({"path":rec["path"],"status":rec["status"],"blob":rec["git_blob"]});continue
        path=a.registry/rec["path"];b=path.read_bytes();assert hashlib.sha256(b).hexdigest()==rec["sha256"]
        if rec["sha256"] in seen:dup+=1;continue
        seen.add(rec["sha256"]);x,d=audit.parse(b);assert d==0;eligible_files+=1
        fam=family(rec["path"]);part=split(fam);stack=[((),x)];local=[]
        while stack:
            p,v=stack.pop()
            if isinstance(v,dict):
                keys=[str(k) for k in v if str(k).lower() not in audit.STATUS|audit.EVIDENCE]
                types=[str(k)+" "+type(v[k]).__name__ for k in v if str(k).lower() not in audit.STATUS|audit.EVIDENCE]
                # Sibling evidence link presence is separate from evidence validity.
                evidence=[str(k) for k in v if str(k).lower() in audit.EVIDENCE]
                for k,z in v.items():
                    if str(k).lower() not in audit.STATUS or not isinstance(z,str):continue
                    c=audit.status_class(z)
                    if c not in CLASSES:continue
                    all_labels[c]+=1
                    pointer="/"+"/".join(audit.escape(i) for i in p+(k,))
                    if c=="DECLARED_UNRESOLVED" and len(gap_questions)<4000:
                        gap_questions.append({"path":rec["path"],"pointer":pointer,"source_blob":rec["git_blob"],"declared_unresolved":True,"sibling_evidence_fields":evidence,"question":"Какое проверяемое свидетельство необходимо для уточнения этого незавершённого состояния?","truth":"UNKNOWN_UNTIL_VERIFIED"})
                    # Mask the status text and ALL evidence keys/values. Inputs
                    # are public structural context only, no raw contents.
                    views=[feat([Path(rec["path"]).stem,Path(rec["path"]).parts[0]]),feat([str(i) for i in p if isinstance(i,str)]+[str(k)]),feat(keys+types)]
                    local.append({"family":fam,"split":part,"path":rec["path"],"pointer":pointer,"blob":rec["git_blob"],"x":views,"y":CLASSES.index(c),"link":int(bool(evidence))})
                stack.extend((p+(k,),z) for k,z in v.items() if isinstance(z,(dict,list)))
            elif isinstance(v,list):stack.extend((p+(i,),z) for i,z in enumerate(v) if isinstance(z,(dict,list)))
        # Stable sample cap per file; all status occurrences above counted.
        local.sort(key=lambda r:hashlib.sha256(r["pointer"].encode()).hexdigest())
        rows+=local[:24]
    assert files==9801 and prev==ROOT and len(issues)==5
    groups={k:{r["family"] for r in rows if r["split"]==k} for k in ("train","cal","test")}
    assert all(not groups[a]&groups[b] for a,b in (("train","test"),("train","cal"),("test","cal")))
    data={}
    for k in groups:
        rr=[r for r in rows if r["split"]==k];assert len(rr)>0
        data[k]=(torch.tensor([r["x"] for r in rr],dtype=torch.float32),torch.tensor([r["y"] for r in rr]),torch.tensor([r["link"] for r in rr]),rr)
    x,y,l,_=data["train"];counts=torch.bincount(y,minlength=3).float();assert (counts>0).all()
    classw=(counts.sum()/counts).sqrt();classw/=classw.mean()
    linkw=torch.bincount(l,minlength=2).float().clamp_min(1);linkw=(linkw.sum()/linkw).sqrt();linkw/=linkw.mean()
    def metrics(pred,y,n):
        cm=[[int(((y==i)&(pred==j)).sum()) for j in range(n)] for i in range(n)]
        f=[]
        for i in range(n):
            tp=cm[i][i];den=sum(cm[i])+sum(row[i] for row in cm)
            f.append(2*tp/max(1,den))
        return {"n":len(y),"accuracy":float((pred==y).float().mean()),"macro_f1":sum(f)/n,"class_f1":f,"confusion":cm}
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.enc=nn.ModuleList([nn.Sequential(nn.Linear(DIM,48),nn.Tanh(),nn.Linear(48,32)) for _ in range(3)])
            self.status=nn.Linear(32,3);self.link=nn.Linear(32,2)
        def forward(self,x,mode):
            z=torch.stack([m(x[:,i]) for i,m in enumerate(self.enc)],1)
            h=z[:,0] if mode=="path_only" else z.mean(1)
            return self.status(h),self.link(h),z
    modes=("path_only","three_ce","triforce","shuffled")
    results={};raw=[]
    xt,yt,lt,testrows=data["test"]
    results["majority"]={"status":metrics(torch.full_like(yt,int(y.bincount().argmax())),yt,3),"link":metrics(torch.full_like(lt,int(l.bincount().argmax())),lt,2)}
    for mode in modes:
        torch.manual_seed(15150);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.003);gen=torch.Generator().manual_seed(15151)
        for step in range(500):
            j=torch.randint(len(y),(128,),generator=gen);p,q,z=net(x[j],mode)
            loss=F.cross_entropy(p,y[j],weight=classw)+F.cross_entropy(q,l[j],weight=linkw)
            if mode in ("triforce","shuffled"):
                zz=z if mode=="triforce" else torch.stack([z[:,0],z[:,1].roll(1,0),z[:,2].roll(2,0)],1)
                loss=loss+.1*torch.einsum("bid,ij,bjd->",zz,L,zz)/zz.numel()
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            p,q,z=net(xt,mode);pp=p.argmax(1);qq=q.argmax(1)
            results[mode]={"status":metrics(pp,yt,3),"link":metrics(qq,lt,2)}
            if mode=="triforce":
                for i,r in enumerate(testrows):
                    # Predictions cannot turn declarations into facts. An
                    # inferred absent link is a question, not an invented edge.
                    atom=(r["blob"],r["pointer"],"external_verification")
                    verdict,_=sam.session(((atom,True,"external"),),((atom,),),"adaptive")
                    assert verdict==["UNKNOWN"]
                    raw.append({"path":r["path"],"pointer":r["pointer"],"blob":r["blob"],"declared_class":CLASSES[r["y"]],"predicted_class":CLASSES[int(pp[i])],"recorded_sibling_evidence_presence":bool(r["link"]),"predicted_sibling_evidence_presence":bool(qq[i]),"external_truth":"UNKNOWN"})
        torch.save(net.state_dict(),out/(mode+".pt"));results[mode]["weight_sha256"]=sha(out/(mode+".pt"))
        print("GAP_ARM "+json.dumps({"arm":mode,**results[mode]}),flush=True)
    t=results["triforce"];controls=[results[k] for k in ("majority","path_only","three_ce","shuffled")]
    checks={"snapshot_full_coverage":files==9801,"file_family_disjoint":True,"parent_receipt_chain":prev==ROOT,"no_truth_promotion":len(raw)==len(testrows),"status_gain":t["status"]["macro_f1"]>max(x["status"]["macro_f1"] for x in controls),"link_gain":t["link"]["macro_f1"]>max(x["link"]["macro_f1"] for x in controls)}
    report={"status":"BOUNDED_STRUCTURAL_GAP_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"snapshot":PIN,"files_seen":files,"distinct_pass_files":eligible_files,"duplicate_contents_skipped":dup,"issues":issues,"all_label_occurrences":dict(all_labels),"sampled_rows":len(rows),"splits":{k:{"rows":len(data[k][1]),"families":len(groups[k])} for k in groups},"gap_questions":len(gap_questions),"results":results,"steps_per_arm":500,"wall_seconds":time.monotonic()-start,"scope":"actual registry fields, masked status prediction and structural sibling evidence-presence prediction; no raw values used, no full semantic comprehension, inferred links are not real evidence, limited to 24 samples/file and 4000 gap questions; family grouping heuristic and same-source views, no independent custody; original Samurai external-unknown gate; separate new heads not native Akinator/Tachyon weights","gs_delta":0,"home":"HOLD"}
    audit.write(out/"gap-questions.json",gap_questions);audit.write(out/"predictions.json",raw);audit.write(out/"report.json",report);print("KNOWLEDGE_GAP_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("registry","parent","samurai","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
