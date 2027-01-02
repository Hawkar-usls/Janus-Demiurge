"""Separate canonical-organ examiner: candidate code is never imported here.
Real graph premises frozen before candidate job. No training or admission.
"""
import hashlib, json, os, pathlib, secrets, statistics, subprocess, sys
P=pathlib.Path
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(P(p).read_bytes())
def raw(p): return P(p).read_bytes()
def write(p,x):
    P(p).parent.mkdir(parents=True,exist_ok=True)
    with open(p,"xb") as f: f.write((json.dumps(x,sort_keys=True,separators=(",",":"))+"\n").encode())
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
PIN="2399bae6becab171183bd1c82c87b33e98f94a63"
CANDIDATE="3ecb2fb3e1d15cbc780bfe88958f8d63cc03cdfa"
def git(repo,*args): return subprocess.check_output(["git","-C",repo,*args])
def freeze(repo):
    need(git(repo,"rev-parse","HEAD").decode().strip()==PIN,"SOURCE_PIN")
    nodes=git(repo,"rev-list","--topo-order","--max-count=96","HEAD").decode().splitlines()
    need(len(nodes)==len(set(nodes))==96,"GRAPH_COHORT")
    idx={n:i for i,n in enumerate(nodes)}; edges=[]; objects={}
    for n in nodes:
        b=git(repo,"cat-file","commit",n)
        need(hashlib.sha1(b"commit "+str(len(b)).encode()+b"\0"+b).hexdigest()==n,"GIT_OBJECT_HASH")
        objects[n]=sha(b)
        for line in b.split(b"\n\n",1)[0].splitlines():
            if line.startswith(b"parent "):
                p=line.split()[1].decode()
                if p in idx:
                    need(idx[n]<idx[p],"GRAPH_ORDER")
                    edges.append([n,p])
    need(95<=len(edges)<=384,"GRAPH_EDGE_COHORT")
    graph={"schema":"NIMB_R2_GRAPH_INPUT_V1","nodes":nodes,"edges":edges}
    write("public/graph.json",graph)
    # Independent breadth-first reference over the exact induced observed DAG.
    adj={n:[] for n in nodes}
    for a,b in edges: adj[a].append(b)
    labels=[]
    for n in nodes:
        frontier=[n]; reached={n}
        while frontier:
            next_frontier=[]
            for x in frontier:
                for y in adj[x]:
                    if y not in reached:
                        reached.add(y);next_frontier.append(y)
            frontier=next_frontier
        labels.extend(int(y in reached) for y in nodes if y!=n)
    need(len(labels)==9120 and 0<sum(labels)<len(labels),"HOLDOUT_LABEL_DIVERSITY")
    write("truth/truth.json",{"schema":"NIMB_R2_REAL_GRAPH_TRUTH_V1","source_commit":PIN,"candidate":CANDIDATE,"graph_sha256":sha(raw("public/graph.json")),"objects_sha256":objects,"edges":len(edges),"labels":labels,"scope":"induced observed actual Git graph; not full-history negatives","native_admission":False})
    print("FROZEN_GRAPH_SHA256",sha(raw("public/graph.json")),"TRUTH_SHA256",sha(raw("truth/truth.json")),"POSITIVE",sum(labels),flush=True)
def blind():
    rows=[read("candidate/AFTERGLOW.json"),read("candidate/CONTROL.json")]
    need(rows[0]["arm"]=="AFTERGLOW" and rows[1]["arm"]=="CONTROL","ARM_ORDER")
    need(rows[0]["source_sha256"]==rows[1]["source_sha256"],"SOURCE_SPLIT")
    for r in rows:
        need(r["schema"]=="NIMB_R2_GRAPH_OUTPUT_V1" and r["native_admission"] is False and len(r["answers"])==9120 and all(type(x) is int and x in (-1,0,1) for x in r["answers"]) and type(r["operations"]) is int and 0<=r["operations"]<=50000 and len(r["cpu_us"])==7 and all(type(x) is int and x>=0 for x in r["cpu_us"]),"OUTPUT_SCOPE")
    # CPU/operation metadata is kept from blind grader.
    swap=secrets.randbelow(2); nonce=secrets.token_hex(32)
    packet={"schema":"NIMB_R2_REAL_GRAPH_BLIND_PACKET_V1","source_sha256":rows[0]["source_sha256"],"A":rows[swap]["answers"],"B":rows[1-swap]["answers"]}
    write("packet/packet.json",packet)
    ph=sha(raw("packet/packet.json"))
    mapping={"packet_sha256":ph,"nonce":nonce,"treatment":"B" if swap else "A","candidate":CANDIDATE,"metrics":{r["arm"]:{"operations":r["operations"],"cpu_us":r["cpu_us"]} for r in rows}}
    write("mapping/mapping.json",mapping)
    write("packet/commitment.json",{"packet_sha256":ph,"mapping_sha256":sha(raw("mapping/mapping.json")),"candidate":CANDIDATE})
    print("BLIND_COMMITMENT_SHA256",sha(raw("packet/commitment.json")),flush=True)
def score(answer,truth):
    return {"correct_positive":sum(a==1 and t==1 for a,t in zip(answer,truth)),"correct_negative":sum(a==0 and t==0 for a,t in zip(answer,truth)),"false_positive":sum(a==1 and t==0 for a,t in zip(answer,truth)),"false_negative":sum(a==0 and t==1 for a,t in zip(answer,truth)),"abstained":sum(a==-1 for a in answer)}
def grade():
    packet=read("packet/packet.json"); commit=read("packet/commitment.json"); truth=read("truth/truth.json")
    need(commit["packet_sha256"]==sha(raw("packet/packet.json")) and commit["candidate"]==truth["candidate"]==CANDIDATE and packet["source_sha256"]==truth["graph_sha256"],"GRADE_BINDING")
    need(all(len(packet[k])==len(truth["labels"])==9120 for k in ("A","B")),"GRA coverage")
    write("grades/grades.json",{"schema":"NIMB_R2_REAL_GRAPH_SEALED_GRADES_V1","packet_sha256":commit["packet_sha256"],"commitment_sha256":sha(raw("packet/commitment.json")),"truth_sha256":sha(raw("truth/truth.json")),"scores":{k:score(packet[k],truth["labels"]) for k in ("A","B")},"candidate":CANDIDATE,"native_admission":False})
    print("SEALED_GRADES_SHA256",sha(raw("grades/grades.json")),flush=True)
def reveal():
    commit=read("packet/commitment.json"); m=read("mapping/mapping.json"); g=read("grades/grades.json")
    need(commit["mapping_sha256"]==sha(raw("mapping/mapping.json")) and commit["packet_sha256"]==m["packet_sha256"]==g["packet_sha256"]==sha(raw("packet/packet.json")) and g["commitment_sha256"]==sha(raw("packet/commitment.json")) and m["candidate"]==g["candidate"]==CANDIDATE,"REVEAL_BINDING")
    need(m["treatment"] in ("A","B"),"MAPPING")
    treatment=g["scores"][m["treatment"]]; control=g["scores"]["B" if m["treatment"]=="A" else "A"]
    quality=treatment["correct_positive"]>control["correct_positive"] and treatment["false_positive"]==0 and treatment["correct_negative"]>=control["correct_negative"]
    metrics=m["metrics"]
    for r in metrics.values():r["median_cpu_us"]=statistics.median(r["cpu_us"])
    efficiency=treatment==control and metrics["AFTERGLOW"]["operations"]<metrics["CONTROL"]["operations"] and metrics["AFTERGLOW"]["median_cpu_us"]<metrics["CONTROL"]["median_cpu_us"]
    out={"schema":"NIMB_R2_INDEPENDENT_GRAPH_EXAM_V1","status":"HOLD_FULL_SCIENTIFIC_ADMISSION","source_commit":PIN,"candidate":CANDIDATE,"run_id":os.environ["GITHUB_RUN_ID"],"sealed_grades_sha256":sha(raw("grades/grades.json")),"commitment_sha256":sha(raw("packet/commitment.json")),"mapping":m["treatment"],"treatment":treatment,"control":control,"metrics":metrics,"primary_quality_advantage":quality,"secondary_engineering_efficiency":efficiency,"actual_external_novelty":"NOT_ESTABLISHED_FORMAL_GRAPH_ONLY","independent_source_scope":"real distinct frozen Git corpus, independent evaluator, not hidden physical facts","survive":"HOLD","maat":"HOLD","native_admission":False,"scientific_pass":False}
    write("result/result.json",out);print(json.dumps(out,sort_keys=True),flush=True)
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="freeze":freeze(sys.argv[2])
    elif cmd=="blind":blind()
    elif cmd=="grade":grade()
    elif cmd=="reveal":reveal()
    else:raise RuntimeError("INVALID_PHASE")
