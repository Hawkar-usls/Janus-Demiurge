"""Bounded cache experiment using the existing SWARM R3.5 agent factory.
No external data, API keys, autonomous execution, or production admission."""
import ast,copy,hashlib,json,math,random,statistics,sys,time
from pathlib import Path
ROOT=Path(".key-agent-bank")
SOURCE=Path("tools/swarm_prime_r35.py")
# Extract only the four original pure factory/training functions; exclude live sensor imports.
tree=ast.parse(SOURCE.read_text())
names={"init","predict","train","agent"}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
assert {n.name for n in nodes}==names
seed_node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="SEED" for t in n.targets))
assert isinstance(seed_node.value,ast.Constant) and type(seed_node.value.value) is int
ns=dict(random=random,math=math,copy=copy,SEED=seed_node.value.value)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),"exec"),ns)
agent,predict,train=[ns[k] for k in ("agent","predict","train")]
N=23
def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def sample(r):
    x=[r.uniform(-1,1) for _ in range(4)]
    return x,.5*x[0]-.4*x[1]+.25*x[2]+.1*x[3]
def learn(bank,seed,n):
    r=random.Random(seed)
    for _ in range(n):
        x,y=sample(r)
        for a in bank: train(a["model"],x,y)
def exam(bank):
    r=random.Random(901)
    samples=[sample(r) for _ in range(128)]
    return statistics.mean((predict(a["model"],x)[0]-y)**2 for a in bank for x,y in samples)
def fresh():
    return [agent(i) for i in range(1,N+1)]
def source_hash():return hashlib.sha256(SOURCE.read_bytes()).hexdigest()
def birth():
    t=time.perf_counter()
    bank=fresh()
    initial=exam(bank)
    learn(bank,101,4096)
    trained=exam(bank)
    payload={"schema":"janus.key.agent_cache.r3","source_sha256":source_hash(),"agents":bank}
    ROOT.mkdir(exist_ok=True)
    (ROOT/"bank.json").write_text(json.dumps(payload,sort_keys=True,allow_nan=False))
    receipt={"digest":digest(payload),"initial_mse":initial,"trained_mse":trained,"birth_seconds":time.perf_counter()-t,"agents":N,"updates_per_agent":4096}
    Path("birth.json").write_text(json.dumps(receipt,indent=2))
    print("AGENT_BIRTH",json.dumps(receipt))
    assert trained<initial
def restore(expected):
    t=time.perf_counter()
    payload=json.loads((ROOT/"bank.json").read_text())
    assert digest(payload)==expected
    assert payload["source_sha256"]==source_hash()
    bank=payload["agents"]
    assert [a["id"] for a in bank]==list(range(1,N+1))
    assert all(a["model"]["updates"]==4096 for a in bank)
    warm=exam(bank)
    warm_seconds=time.perf_counter()-t
    t=time.perf_counter()
    control=fresh()
    initial=exam(control)
    learn(control,101,4096)
    cold=exam(control)
    cold_seconds=time.perf_counter()-t
    assert digest(control)==digest(bank) and cold==warm
    learn(bank,102,256)
    learn(control,102,256)
    assert digest(bank)==digest(control)
    report={"status":"PASS_STATE_CONTINUITY","agents":N,"parameters_per_agent":25,"updates_before":4096,"updates_after":4352,"initial_mse":initial,"restored_mse":warm,"continued_mse":exam(bank),"exact_replay":True,"exact_continuation":True,"cold_retrain_seconds":cold_seconds,"warm_decode_and_exam_seconds":warm_seconds,"cache_download_seconds":None,"paid_api_calls":0,"gs_delta":0,"native_admission":"HOLD","scope":"synthetic regression; original factory; state not running processes; cache transport timing separate"}
    Path("agent-cache-report.json").write_text(json.dumps(report,indent=2))
    print("AGENT_CACHE_RESULT",json.dumps(report))
if __name__=="__main__":
    if sys.argv[1]=="birth": birth()
    elif sys.argv[1]=="restore": restore(sys.argv[2])
    else: raise ValueError("unknown mode")
