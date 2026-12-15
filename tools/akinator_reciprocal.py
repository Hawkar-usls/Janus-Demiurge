"""R1.2: isolated deterministic Scout peer workers over real read-only GitHub sources.
No LLM calls, production promotion, or independent source claim."""
import hashlib,json,math,os,random,re,resource,subprocess,sys,time,urllib.request,urllib.parse
from pathlib import Path
import demiurge_scout_swarm as engine

QS={"readme":"Is a README present at the root?","workflow_dir":"Is .github present at the root?","tests_dir":"Is tests present at the root?","docs_dir":"Is docs present at the root?","python_project":"Is pyproject.toml present at the root?","license":"Is a LICENSE file present at the root?"}
NAMES={"readme":"readme","workflow_dir":".github","tests_dir":"tests","docs_dir":"docs","python_project":"pyproject.toml","license":"license"}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
def calc(q,names):
    key=NAMES[q];return any(n==key or (q in ("readme","license") and n.startswith(key+".")) for n in names)
def sigmoid(x):return 1/(1+math.exp(-max(-40,min(40,x))))
class Net:
    def __init__(self,seed):
        r=random.Random(seed);self.w=[[r.uniform(-.1,.1) for _ in range(7)] for _ in range(6)];self.v=[r.uniform(-.1,.1) for _ in range(7)]
    def forward(self,q):
        x=[float(q==k) for k in QS]+[1.];h=[math.tanh(sum(a*b for a,b in zip(w,x))) for w in self.w]+[1.]
        return x,h,sigmoid(sum(a*b for a,b in zip(self.v,h)))
    def update(self,q,y):
        x,h,p=self.forward(q);err=p-int(y);old=self.v[:]
        for j in range(7):self.v[j]-=.08*err*h[j]
        for j in range(6):
            for k in range(7):self.w[j][k]-=.08*err*old[j]*(1-h[j]**2)*x[k]
    def state(self):return {"w":self.w,"v":self.v}

def api(path):
    req=urllib.request.Request("https://api.github.com/"+path,headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-AKINATOR-R12"})
    token=os.getenv("GITHUB_TOKEN")
    if token:req.add_header("Authorization","Bearer "+token)
    with urllib.request.urlopen(req,timeout=15) as r: raw=r.read(2_000_001)
    if len(raw)>2_000_000:raise ValueError("response bound")
    return json.loads(raw),len(raw)
def source(agent):
    repo=agent["target_repo"];ref=agent["target_ref"];t=time.perf_counter_ns();c=time.process_time_ns();n=0
    try:
        if not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo):raise ValueError("allowlist")
        obj,b=api("repos/"+repo+"/commits/"+urllib.parse.quote(ref,safe=""));n+=b
        sha=obj["sha"];tree=obj["commit"]["tree"]["sha"]
        if not all(re.fullmatch(r"[0-9a-f]{40}",s) for s in (sha,tree)):raise ValueError("sha")
        root,b=api("repos/"+repo+"/git/trees/"+tree);n+=b
        if root["sha"]!=tree or root.get("truncated") or not isinstance(root["tree"],list):raise ValueError("tree")
        names=sorted(x["path"].lower() for x in root["tree"])
        out={"status":"SOURCE_READ","repo":repo,"ref":ref,"commit":sha,"tree":tree,"names":names}
    except Exception as e:out={"status":"UNKNOWN","repo":repo,"ref":ref,"reason":type(e).__name__}
    out["cost"]={"wall_ns":time.perf_counter_ns()-t,"cpu_ns":time.process_time_ns()-c,"bytes":n,"remote_compute":"UNKNOWN"}
    out["sha256"]=digest(out);return out

def worker(aid):
    agents=engine.agent_map();agent=agents[aid];net=Net(sum(map(ord,aid)));initial=digest(net.state());counts={q:[0,0] for q in QS};used={};cache=None;pending=None
    for line in sys.stdin:
        m=json.loads(line);op=m["op"];t=time.process_time_ns()
        if op=="plan":
            target=m["target"];assert target in agents and target!=aid and pending is None
            opts=[]
            for q in QS:
                if q in used.get(target,[]):continue
                p=net.forward(q)[2];h=-sum(z*math.log2(z) for z in (p,1-p) if z>0);a,b=counts[q]
                opts.append((h,q,p,(b+1)/(a+b+2)))
            h,q,p,base=max(opts);used.setdefault(target,[]).append(q)
            pending={"kind":"PRECOMMIT","agent":aid,"target":target,"question":q,"text":QS[q],"p":p,"frequency":base,"uniform":.5,"round":m["round"],"weight_sha":digest(net.state()),"declared_cost":1,"score":h}
            pending["sha256"]=digest(pending);out=pending
        elif op=="answer":
            q=m["question"];assert q in QS
            fresh=cache is None
            if fresh:cache=source(agent)
            out={"kind":"PEER_ANSWER","agent":aid,"question":q,"precommit":m["precommit"],"source":cache,"fresh_read":fresh,"answer":calc(q,cache["names"]) if cache["status"]=="SOURCE_READ" else None}
        elif op=="settle":
            assert pending and m["precommit"]==pending["sha256"]
            y=m["answer"];before=digest(net.state())
            if type(y) is bool and m["train"]:
                net.update(pending["question"],y);counts[pending["question"]][int(y)]+=1
            out={"kind":"SETTLE","agent":aid,"precommit":pending["sha256"],"answer":y,"train":m["train"],"before":before,"after":digest(net.state())}
            pending=None
        elif op=="state":out={"agent":aid,"initial":initial,"weights":net.state(),"sha256":digest(net.state())}
        else:raise ValueError("bad op")
        print(json.dumps({"payload":out,"cpu_ns":time.process_time_ns()-t}),flush=True)

def main():
    start=time.perf_counter_ns();cpu=time.process_time_ns();agents=engine.agent_map();ids=sorted(agents);assert len(ids)==17
    procs={a:subprocess.Popen([sys.executable,__file__,"worker",a],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) for a in ids}
    events=[];tracks=[];cost=0;rows=[];seen=set()
    def call(a,msg):
        nonlocal cost
        p=procs[a];p.stdin.write(json.dumps(msg)+"\n");p.stdin.flush();r=json.loads(p.stdout.readline());cost+=r["cpu_ns"];return r["payload"]
    def record(e):
        events.append({"seq":len(events),"prev":events[-1]["hash"] if events else None,"event":e})
        events[-1]["hash"]=digest(events[-1])
    try:
        # fixed peer rotation; each worker selects a question without seeing peer state.
        for rnd in range(8):
            train=rnd<5
            for i,a in enumerate(ids):
                target=ids[(i+1+rnd%3)%len(ids)]
                p=call(a,{"op":"plan","target":target,"round":rnd});record(p)
                assert p["sha256"] not in seen;seen.add(p["sha256"])
                t=time.perf_counter_ns();r=call(target,{"op":"answer","question":p["question"],"precommit":p["sha256"]});record(r)
                s=r["source"];valid=(r["agent"]==target and r["question"]==p["question"] and r["precommit"]==p["sha256"] and s["repo"]==agents[target]["target_repo"] and s["ref"]==agents[target]["target_ref"] and s["sha256"]==digest({k:v for k,v in s.items() if k!="sha256"}) and s["status"]=="SOURCE_READ" and type(r["answer"]) is bool and r["answer"]==calc(p["question"],s["names"]))
                y=r["answer"] if valid else None
                z=call(a,{"op":"settle","precommit":p["sha256"],"answer":y,"train":train});record(z)
                row={"agent":a,"target":target,"round":rnd,"train":train,"question":p["question"],"answer":y,"p":p["p"],"frequency":p["frequency"],"uniform":.5,"local_roundtrip_ns":time.perf_counter_ns()-t}
                rows.append(row);tracks.append({"schema":"janus.beatmaker.metric_event.v1","organ":"AKINATOR","agent":a,"round":rnd,"prediction":p["p"],"observed":y,"error":(p["p"]-int(y))**2 if valid else None,"latency_ns":row["local_roundtrip_ns"],"unknown":not valid})
        weights=[call(a,{"op":"state"}) for a in ids]
    finally:
        for p in procs.values():p.stdin.close()
        for p in procs.values():p.wait(timeout=10)
    hold=[r for r in rows if not r["train"] and type(r["answer"]) is bool]
    brier={m:sum((r[m]-int(r["answer"]))**2 for r in hold)/len(hold) if hold else None for m in ("p","frequency","uniform")}
    result={"status":"DETERMINISTIC_SCOUT_PEER_PILOT","agents":ids,"rows":rows,"events":events,"brier":brier,"heldout_labels":len(hold),"unknown":sum(r["answer"] is None for r in rows),"changed_weights":sum(w["initial"]!=w["sha256"] for w in weights),"cost":{"wall_ns":time.perf_counter_ns()-start,"controller_cpu_ns":time.process_time_ns()-cpu,"worker_cpu_ns":cost,"child_cpu_seconds":resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,"remote_compute":"UNKNOWN"},"beatmaker_tracks":tracks,"authority_delta":0,"production_admission":False,"llm_dialogue":False}
    Path("akinator-r12-result.json").write_text(json.dumps(result,indent=2));Path("akinator-r12-weights.json").write_text(json.dumps(weights,indent=2))
    print("AKINATOR_R12",json.dumps({k:v for k,v in result.items() if k not in ("rows","events","beatmaker_tracks")}))
if __name__=="__main__":
    if len(sys.argv)>1:worker(sys.argv[2])
    else:main()
