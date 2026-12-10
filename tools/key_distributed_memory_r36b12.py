"""Distributed synthetic corpus streaming, exact source/offset checkpoint, disk graph.
No provider dispatch, no knowledge promotion. Never execute corpus text."""
import gzip,hashlib,json,os,resource,sqlite3,sys,time
from pathlib import Path
from tools.key_massive_memory_r36b11 import records,canonical
from tools.beacon_external_receiver import seal,check

N=6144
SHARDS=3
MEM=64*1024*1024
MAX=160*1024*1024
ROOT=Path("shard")
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(65536),b""):h.update(b)
    return h.hexdigest()
def write(path,obj):path.write_bytes(canonical(obj)+b"\n")
def read(path):return json.loads(path.read_bytes())
def limit():
    resource.setrlimit(resource.RLIMIT_AS,(MEM,MEM))
def setup(i):
    ROOT.mkdir(exist_ok=False)
    with gzip.open(ROOT/"source.jsonl.gz","wb",compresslevel=1) as f:
        for j in range(N):
            rid=i*N+j
            # Synthetic content, never training or real-world claims.
            f.write(canonical({"id":rid,"target":((i+1)%SHARDS)*N+j,"text":("synthetic memory "+str(rid)+" ")*1000})+b"\n")
    write(ROOT/"source.json",seal({"shard":i,"records":N,"source_sha256":digest(ROOT/"source.jsonl.gz"),"scope":"SYNTHETIC"}))
def scan(i,stop):
    limit()
    source=read(ROOT/"source.json");s=check(source)
    assert s["shard"]==i and s["source_sha256"]==digest(ROOT/"source.jsonl.gz")
    db=sqlite3.connect(ROOT/"index.sqlite")
    db.execute("PRAGMA cache_size=-512")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE IF NOT EXISTS edges(id INTEGER PRIMARY KEY,target INTEGER NOT NULL,sha TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS progress(k INTEGER PRIMARY KEY CHECK(k=1),n INTEGER,chain TEXT,offset INTEGER)")
    prior=db.execute("SELECT n,chain,offset FROM progress WHERE k=1").fetchone() or (0,"0"*64,0)
    if prior[0]:
        cp=check(read(ROOT/"checkpoint.json"))
        assert cp["source_sha256"]==s["source_sha256"] and (cp["n"],cp["chain"],cp["offset"])==prior
        assert digest(ROOT/"index.sqlite")==cp["db_sha256"]
    n=0;chain="0"*64;offset=0;start=time.monotonic()
    for x in records(ROOT/"source.jsonl.gz",max_bytes=MAX):
        r=x["record"];rid=i*N+n
        assert r["id"]==rid and r["target"]==((i+1)%SHARDS)*N+n
        rh=x["raw_sha256"];chain=hashlib.sha256((chain+rh).encode()).hexdigest()
        n+=1;offset=x["next_offset"]
        if n<=prior[0]:
            assert db.execute("SELECT target,sha FROM edges WHERE id=?",(rid,)).fetchone()==(r["target"],rh)
            if n==prior[0]:assert (n,chain,offset)==prior
        else:
            db.execute("INSERT INTO edges VALUES (?,?,?)",(rid,r["target"],rh))
        if n==stop and stop<N:break
    assert n==stop and db.execute("SELECT count(*) FROM edges").fetchone()[0]==n
    db.execute("INSERT OR REPLACE INTO progress VALUES(1,?,?,?)",(n,chain,offset));db.commit();db.close()
    cp=seal({"schema":"janus.distributed.memory.checkpoint.v1","shard":i,"source_sha256":s["source_sha256"],"source_receipt":source["sha256"],"n":n,"chain":chain,"offset":offset,"db_sha256":digest(ROOT/"index.sqlite"),"previous_n":prior[0],"memory_limit_bytes":MEM,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"elapsed_s":time.monotonic()-start,"scope":"SYNTHETIC","authority":False})
    write(ROOT/"checkpoint.json",cp);print(json.dumps(cp,sort_keys=True))
    if stop==N:assert offset>MEM
def merge():
    limit()
    from nimb_r2 import Journal
    out=Path("merged");out.mkdir(exist_ok=False)
    db=sqlite3.connect(out/"graph.sqlite");db.execute("PRAGMA cache_size=-512");db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE edges(id INTEGER PRIMARY KEY,target INTEGER,sha TEXT)")
    cps=[]
    for i in range(SHARDS):
        p=Path(f"final-{i}");c=read(p/"checkpoint.json");v=check(c)
        assert v["shard"]==i and v["n"]==N and v["previous_n"]==N//2 and v["offset"]>MEM
        assert digest(p/"index.sqlite")==v["db_sha256"]
        with sqlite3.connect(f"file:{p/'index.sqlite'}?mode=ro",uri=True) as src:
            db.executemany("INSERT INTO edges VALUES(?,?,?)",src.execute("SELECT id,target,sha FROM edges ORDER BY id"))
        cps.append(c)
    db.commit()
    count=db.execute("SELECT count(*) FROM edges").fetchone()[0]
    missing=db.execute("SELECT count(*) FROM edges a LEFT JOIN edges b ON a.target=b.id WHERE b.id IS NULL").fetchone()[0]
    cycles=db.execute("SELECT count(*) FROM edges a JOIN edges b ON a.target=b.id JOIN edges c ON b.target=c.id WHERE c.target=a.id").fetchone()[0]
    assert count==SHARDS*N and missing==0 and cycles==count
    db.close()
    j=Journal(out/"nimb.sqlite")
    state=j.state({"checkpoints":[c["sha256"] for c in cps],"graph_sha256":digest(out/"graph.sqlite"),"scope":"SYNTHETIC"})
    fork=j.fork(0,state)
    assert Journal(out/"nimb.sqlite").state({"checkpoints":[c["sha256"] for c in cps],"graph_sha256":digest(out/"graph.sqlite"),"scope":"SYNTHETIC"})==state
    report=seal({"schema":"janus.key.distributed_memory.r36b12","run_id":os.environ["GITHUB_RUN_ID"],"shards":SHARDS,"records":count,"logical_bytes":sum(c["offset"] for c in cps),"process_address_space_limit":MEM,"max_worker_peak_rss_kib":max(c["peak_rss_kib"] for c in cps),"resume_verified":SHARDS,"cross_shard_edges":count,"missing_targets":missing,"three_hop_cycles":cycles,"checkpoints":[c["sha256"] for c in cps],"nimb_state":state,"nimb_branch":fork,"synthetic_only":True,"physical_runner_ram_exceeded":False,"original_beetle_scarab_executed":False,"original_hrain_inaihr_executed":False,"external_model_calls":0,"new_optimizer_updates":0,"production_authority":False,"gs_delta":0})
    write(out/"report.json",report);print(json.dumps(report,sort_keys=True))
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="merge":merge()
    elif mode=="seed":setup(int(sys.argv[2]));scan(int(sys.argv[2]),N//2)
    elif mode=="resume":scan(int(sys.argv[2]),N)
    else:raise ValueError("mode")
