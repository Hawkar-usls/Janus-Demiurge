"""KENSHI fixed-cell specialist archive: actual lineage, no eviction or authority."""
import hashlib,json,math,os
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
R1=Path("demiurge/conductor/state/CHAMPION_LEAGUE_BIDIRECTIONAL_R1/f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9")
R2=Path("demiurge/conductor/state/CHAMPION_LEAGUE_ASYNC_R2/770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708")
DEST=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_KENSHI_R1")
PROTOCOL=Path("protocol/ATLAS_KENSHI_NIMB_R1.json")
AGENTS=("CHAMPION","SCOUT_GENESIS_17","SCOUT_HRAIN_02")
DOMAINS=("SCOUT_GENESIS_17","SCOUT_HRAIN_02","anchor")
def need(v,msg):
    if not v:raise ValueError(msg)
def checked(p):
    q=json.loads(p.read_bytes());need(verified(q) and q["authority"] is False,"SEAL");return q
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def classify(loss):
    need(set(loss)==set(DOMAINS) and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in loss.values()),"PROFILE")
    a,b=(loss[d] for d in DOMAINS[:2])
    bias=(b-a)/((a+b)/2)
    return ("HRAIN" if bias<-.01 else "GENESIS" if bias>.01 else "BALANCED"),bias,math.fsum(math.exp(-loss[d]) for d in DOMAINS)/3
def elites(entries):
    out={}
    for x in entries:
        c=x["cell"]
        if c not in out or (-x["quality"],x["id"])<(-out[c]["quality"],out[c]["id"]):out[c]=x
    return out
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    spec=json.loads(PROTOCOL.read_bytes())
    raw=Path(".janus/KENSHI_SWARM_FOUNDATION.json").read_bytes()
    need(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==spec["foundation_blob"],"FOUNDATION")
    a=checked(R1/"result.json");b=checked(R2/"result.json");p=checked(R2/"plan.json")
    need(a["sha256"]==spec["source_r1"] and b["sha256"]==spec["source_r2"] and p["sha256"]==spec["source_r2_plan"]==b["plan"]
         and b["source"]==p["source"]==a["sha256"] and b["exact_serial_parallel"] is True,"LINEAGE")
    entries=[]
    for gen in (1,2):
        for agent in AGENTS:
            if gen==1:
                row=a["rows"][agent]["SELECTIVE_DONOR"];folder=R1;name=row["archive"]["name"]
            else:
                worker=b["modes"]["parallel"]["workers"][agent]
                need(verified(worker) and worker["agent"]==agent and worker["plan"]==p["sha256"],"WORKER")
                row=worker["rows"]["SELECTIVE_DONOR"];folder=R2;name=agent+"-selective.json.gz"
                prev=next(x for x in entries if x["agent"]==agent)
                need(p["parents"][agent]==prev["tensor"] and p["archives"][agent]==prev["archive"],"PARENT")
            path=folder/name;need(row["retention"] is True and path.is_file() and filehash(path)==row["archive"]["sha256"],"CUSTODY")
            cell,bias,quality=classify(row["after"])
            entries.append({"id":agent+":"+str(gen),"agent":agent,"generation":gen,"tensor":row["tensor"],"archive":row["archive"]["sha256"],"archive_path":str(path),"cell":cell,"specialization":bias,"quality":quality,"loss":row["after"]})
    need(len({x["tensor"] for x in entries})==len(entries),"DISTINCT_TENSORS")
    old=[x for x in entries if x["generation"]==1];latest=[x for x in entries if x["generation"]==2]
    historic=elites(entries);current=elites(latest);top=sorted(latest,key=lambda x:(-x["quality"],x["id"]))[:2]
    report=seal({"schema":"janus.kenshi.specialist_archive.r1","run":os.environ["GITHUB_RUN_ID"],"source":[a["sha256"],b["sha256"]],"foundation":spec["foundation_blob"],
      "entries":entries,"all_identity_generations_retained":True,"historical_elites":{k:v["id"] for k,v in historic.items()},
      "latest_elites":{k:v["id"] for k,v in current.items()},"historical_coverage":len(historic)/3,
      "latest_coverage":len(current)/3,"baseline_top2_coverage":len(elites(top))/3,
      "latest_elite_count":len(current),"baseline_count":len(top),"latest_qd_score":sum(x["quality"] for x in current.values()),
      "previous_coverage":len(elites(old))/3,"status":"HISTORICAL_SPECIALIST_ARCHIVE__ROUTING_HOLD","independent_exam":False,"authority":False,"production_promotion":False,"gs_delta":0})
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/(os.environ["GITHUB_RUN_ID"]+".json")).open("x",encoding="utf8") as f:json.dump(report,f,sort_keys=True,allow_nan=False)
    print("ATLAS_KENSHI",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
