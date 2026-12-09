"""Bounded real computation stress test: original JanusAgent, finite SAT and learned policy.
Synthetic test population, not historical residents. No remote dispatch or external APIs."""
import gzip,json,math,os,pathlib,random,resource,sys,time
from native_agent_continuity_r11 import JanusAgent,capture,wake,canonical,sha
from universal_agent_genome_r2 import genome,verify
ROOT=pathlib.Path(".janus-population-stress")
LEVELS=(128,512,2048,8192)
CONFIG=dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.)
# Fixed planted instances, training and holdout disjoint.
def task(seed):
    r=random.Random(seed);n=10;plant=[r.choice([True,False]) for _ in range(n)]
    clauses=[]
    for _ in range(32):
        cl=[(i,r.choice([True,False])) for i in r.sample(range(1,n+1),3)]
        if not any(plant[i-1]!=neg for i,neg in cl):
            i,neg=cl[0];cl[0]=(i,not neg)
        clauses.append(cl)
    return clauses
TRAIN=[task(i) for i in (11,12,13,14)]
TEST=[task(i) for i in (201,202,203,204)]
def valid(x,clauses):
    return len(x)==10 and all(any(x[i-1]!=neg for i,neg in cl) for cl in clauses)
class StopWork(Exception):pass
def trial(a,clauses,seed,mode):
    # identical seed and maximum clause-check budget for both methods.
    old=JanusAgent._clause_satisfied;count=0
    def check(self,cl,sol):
        nonlocal count
        if count>=1500:raise StopWork
        count+=1
        return old(self,cl,sol)
    rng=random.getstate();random.seed(seed)
    x=[random.choice([True,False]) for _ in range(10)]
    JanusAgent._clause_satisfied=check
    try:
        if mode==0:a._walksat(x,clauses,steps=12)
        else:a._hill_climb(x,clauses,steps=12)
    except StopWork:pass
    finally:
        JanusAgent._clause_satisfied=old;random.setstate(rng)
    return {"solved":valid(x,clauses),"work":count,"assignment":x}
def rank(t):return (int(t["solved"]),-t["work"] if t["solved"] else 0)
def create(i):
    random.seed(190000+i)
    a=JanusAgent(CONFIG)
    g0=genome(capture(a),0)
    w=random.uniform(-.1,.1);train=[]
    for j,cl in enumerate(TRAIN):
        seed=10000+i*17+j
        l,r=trial(a,cl,seed,0),trial(a,cl,seed,1)
        label=1. if rank(r)>rank(l) else 0. if rank(l)>rank(r) else .5
        before=w;w-=.8*(1/(1+math.exp(-w))-label)
        mode=int(w>=0);chosen=(l,r)[mode]
        a.train_reward(float(chosen["solved"]))
        if chosen["solved"]:a.sat_memory.append(chosen["assignment"])
        train.append({"task":j,"seed":seed,"trials":[l,r],"chosen":mode,"weight_before":before,"weight_after":w})
    hold=[]
    for j,cl in enumerate(TEST):
        seed=200000+j # shared initial condition for fair head-to-head
        # Fixed baseline and selected policy use same seed and cap.
        base=trial(a,cl,seed,0);selected=trial(a,cl,seed,int(w>=0))
        hold.append({"task":j,"seed":seed,"selected":selected,"baseline":base})
    g=genome(capture(a),1,sha(canonical(g0)))
    return {"genome":g,"birth_sha256":sha(canonical(g0)),
      "biography":{"agent_id":a.id,"birth_time":a.creation_time,"origin_repo":os.environ["GITHUB_REPOSITORY"],
        "origin_run":os.environ["GITHUB_RUN_ID"],"generation":1,"training":train,"holdout":hold,
        "teachers":[],"migration":[],"policy_weight":w,"neural_weights":"UNKNOWN",
        "gs_status":"REFERENCE_PVP_ONLY","elo":1000.0}}
def score(r):
    h=r["biography"]["holdout"];return (sum(x["selected"]["solved"] for x in h),-sum(x["selected"]["work"] for x in h if x["selected"]["solved"]))
def duel(a,b):
    # Original PvP success-first / efficiency-second + Elo K=32; work replaces noisy time.
    # Both failure -> draw; losers archived, never deleted.
    x,y=score(a),score(b)
    s=1 if x>y else 0 if y>x else .5
    ea=a["biography"]["elo"];eb=b["biography"]["elo"]
    d=32*(s-1/(1+10**((eb-ea)/400)))
    a["biography"]["elo"]+=d;b["biography"]["elo"]-=d
    a["biography"]["duel"]={"opponent":b["genome"]["agent_id"],"score":s}
    b["biography"]["duel"]={"opponent":a["genome"]["agent_id"],"score":1-s}
def seed():
    ROOT.mkdir(exist_ok=False)
    start=time.monotonic();rows=[];stages=[]
    for n in LEVELS:
        while len(rows)<n:
            if time.monotonic()-start>100:break
            a=create(len(rows));rows.append(a)
            if len(rows)%2==0:duel(rows[-2],rows[-1])
        stages.append({"requested":n,"completed":len(rows),"seconds":time.monotonic()-start,
                       "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        if len(rows)<n:break
    if len(rows)%2:rows.pop()
    assert rows
    with gzip.open(ROOT/"population.jsonl.gz","wb",compresslevel=1) as f:
        for r in rows:f.write(canonical(r)+b"\n")
    p=ROOT/"population.jsonl.gz"
    meta={"stages":stages,"agents":len(rows),"bytes":p.stat().st_size,"sha256":sha(p.read_bytes()),
          "origin_run":os.environ["GITHUB_RUN_ID"],"source":os.environ["GITHUB_SHA"]}
    (ROOT/"manifest.json").write_bytes(canonical(meta))
    print("POPULATION_STRESS_SEED",json.dumps(meta))
def restore():
    meta=json.loads((ROOT/"manifest.json").read_bytes());p=ROOT/"population.jsonl.gz"
    assert sha(p.read_bytes())==meta["sha256"]
    seen=set();n=solved=baseline=updates=0;best=[];work=0
    old=JanusAgent.__init__
    def blocked(*a,**k):raise AssertionError("constructor during wake")
    JanusAgent.__init__=blocked
    start=time.monotonic()
    try:
        with gzip.open(p,"rb") as f:
            for line in f:
                r=json.loads(line);g=r["genome"];b=r["biography"];a=wake(verify(g))
                assert canonical(capture(a))==canonical(g["native"])
                assert a.id==b["agent_id"] and a.id not in seen and len(a.config_memory)==4
                seen.add(a.id);n+=1;updates+=len(b["training"])
                for h in b["holdout"]:
                    cl=TEST[h["task"]]
                    for k in ("selected","baseline"):
                        t=h[k];assert t["solved"]==valid(t["assignment"],cl) and 0<=t["work"]<=1500
                    # Independent deterministic replay on restored original agent.
                    assert h["selected"]==trial(a,cl,h["seed"],int(b["policy_weight"]>=0))
                    assert h["baseline"]==trial(a,cl,h["seed"],0)
                    solved+=h["selected"]["solved"];baseline+=h["baseline"]["solved"];work+=h["selected"]["work"]
                best.append({"uuid":a.id,"elo":b["elo"],"solved":score(r)[0]})
    finally:JanusAgent.__init__=old
    assert n==meta["agents"]
    report={"status":"PASS_STRESS_REFERENCE","agents":n,"unique_uuid":len(seen),"restored":n,
      "training_updates":updates,"learned_policy_parameters":n,"holdout_solved":solved,"holdout_total":4*n,
      "baseline_solved":baseline,"selected_clause_checks":work,"cache_bytes":meta["bytes"],
      "stages":meta["stages"],"restore_and_replay_seconds":time.monotonic()-start,
      "top_reference_elo":sorted(best,key=lambda x:(-x["elo"],-x["solved"],x["uuid"]))[:5],
      "scope":"synthetic SAT; sequential original agents; one scalar policy per agent; not neural weights",
      "gs_status":"REFERENCE_PVP_ONLY","p_vs_np":"OPEN","production_admission":"HOLD"}
    pathlib.Path("population-stress-report.json").write_bytes(canonical(report))
    print("POPULATION_STRESS_RESULT",json.dumps(report))
if __name__=="__main__":
    if sys.argv[1]=="seed":seed()
    elif sys.argv[1]=="restore":restore()
    else:raise ValueError("mode")
