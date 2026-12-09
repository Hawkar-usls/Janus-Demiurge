"""R1.1 bounded recovery reference. Actual GitHub observations; synthetic learning separate."""
import json, os, sys, hashlib, subprocess, random, math
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
sys.path.insert(0, str(Path("anarchy/tools").resolve()))
from anarchy_r1_shadow import Observation, Snapshot, evaluate
from anarchy_r11_journal import Journal, canonical, digest
from tools.key_r25_resource_memory import reserve_transition, PROVIDERS

OUT=Path("recovery-r11"); OUT.mkdir(exist_ok=True)
OWNER="Hawkar-usls"
def get(path):
    req=Request("https://api.github.com/"+path,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","User-Agent":"JANUS-R11"})
    with urlopen(req,timeout=20) as f:
        data=f.read(2_000_001)
        if len(data)>2_000_000: raise ValueError("response bound")
        return json.loads(data)
def run(repo,id,expected_path):
    try:
        r=get(f"repos/{OWNER}/{repo}/actions/runs/{id}")
        if r.get("id")!=id or r.get("repository",{}).get("full_name")!=f"{OWNER}/{repo}" or r.get("path")!=expected_path: raise ValueError("binding")
        return {k:r.get(k) for k in ("id","path","status","conclusion","head_sha","html_url","updated_at")}
    except (OSError,ValueError,KeyError) as e:
        return {"id":id,"status":"UNKNOWN","reason":type(e).__name__}
def write(name,data):
    (OUT/name).write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
def main():
    cases=[
      ("GENESIS","Janus_Genesis",48293415512,48314078422,".github/workflows/test.yml"),
      ("CINEMA","Janus_Cinema",48290111057,48314440420,".github/workflows/cinema-r11.yml")]
    quota=get("rate_limit")["resources"]["core"]
    if quota["remaining"]<12: raise RuntimeError("HOLD_GITHUB_READ_BUDGET")
    rows=[]; old=[]; new=[]
    for organ,repo,before,after,path in cases:
        b=run(repo,before,path); a=run(repo,after,path)
        verified=b.get("status")=="completed" and b.get("conclusion")=="failure"
        state="CRITICAL" if verified else "UNKNOWN"
        old.append(Observation(organ,state,digest(b),verified))
        recovered=verified and a.get("status")=="completed" and a.get("conclusion")=="success"
        new.append(Observation(organ,"RECOVERED" if recovered else "UNKNOWN",digest(a),recovered))
        rows.append({"organ":organ,"before":b,"after":a,"recovered_workflow":recovered})
    # NIMB run success alone cannot prove actual payload persistence.
    n=run("Janus-Demiurge",48314324533,".github/workflows/janus-nimb-payload-durability.yml")
    try:
        ref=get("repos/Hawkar-usls/Janus-Demiurge/git/ref/heads/janus/living-timeline-v1")["object"]["sha"]
        import base64
        data=get("repos/Hawkar-usls/Janus-Demiurge/contents/research/living_timeline/48310709916/1/payload-pair.json?ref="+ref)
        raw=base64.b64decode(data["content"],validate=False)
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==data["sha"]
        pair=json.loads(raw); assert pair["sha256"]=="3b4b0c13acb17ac41220223a0ac4041489cab529772829a26437a3d1be6ee0fd"
        nim={"status":"PAIR_METADATA_COMMITTED","ledger_commit":ref,"blob":data["sha"],"pair":pair["sha256"]}
    except (OSError,ValueError,KeyError,AssertionError) as e: nim={"status":"HOLD_PAIR_NOT_CONFIRMED","reason":type(e).__name__}
    rows.append({"organ":"NIMB","exam":n,"durability":nim})
    deps={"GENESIS":[],"CINEMA":[],"NIMB":[],"DEMIURGE":["NIMB"],"KEY":["CINEMA"],"AUTODIDACT":[],"RUBICON":[]}
    s,detect=evaluate(Snapshot(),0,old,dependencies=deps,free_budget=0)
    s2,restore=evaluate(s,1,new,dependencies=deps,free_budget=0)
    _,replay=evaluate(s2,2,new,dependencies=deps,free_budget=0)
    assert not replay["accepted_receipts"] and replay["system_debt"]==s2.debt
    # Original compiler on exact committed registry document, not arbitrary generated shell.
    reg=Path("registry"); path="data/JANUS-ORGANISM-RECOVERY-R11.json"
    commit=subprocess.check_output(["git","-C",str(reg),"rev-parse","HEAD"],text=True).strip()
    blob=subprocess.check_output(["git","-C",str(reg),"rev-parse",commit+":"+path],text=True).strip()
    assert commit=="f006025a6c6326ce37c71582d31e4b4c637bb10a"
    node="const fs=require('fs');const r=require('./head/tools/rubicon_builder_r1.cjs');const d=JSON.parse(fs.readFileSync(process.argv[1]));const s=JSON.parse(process.argv[2]);console.log(JSON.stringify(r.compileRubicon(d,s)));"
    proposals=json.loads(subprocess.check_output(["node","-e",node,str(reg/path),json.dumps({"repository":"Hawkar-usls/janus-meta-registry","commit":commit,"blob":blob,"path":path})],text=True))
    assert proposals["status"]=="COMPILED_PROPOSALS" and len(proposals["candidates"])==3 and proposals["automatic_execution"] is False
    # Original KEY transition proves fail-closed zero quota; actual GitHub reads separately metered.
    k={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":dict.fromkeys(PROVIDERS,0),"reservations":{}}
    for p in PROVIDERS:
        try: reserve_transition(k,"r11-"+p,{p:1})
        except ValueError: pass
        else: raise AssertionError("quota bypass")
    # Original ANARCHY journal exercised in separate fixture, no claim of authenticated BEACON.
    from anarchy_r11_journal import self_test
    self_test()
    # Append-only actual observation record, local receipt plus durable artifact after upload.
    journal=[]; parent="GENESIS"
    for row in rows:
        item={"parent":parent,"evidence":row}; parent=digest(item); journal.append({**item,"sha256":parent})
    write("evidence.json",journal)
    # AUTODIDACT-style candidate: 4-class linear softmax trained on synthetic fault features only.
    def sample(seed,count):
        rng=random.Random(seed); examples=[]
        for i in range(count):
            y=i%4; x=[rng.uniform(-0.25,0.25) for _ in range(8)]
            if y: x[2*(y-1)]+=rng.uniform(.65,1.25); x[2*(y-1)+1]+=rng.uniform(.45,1.0)
            examples.append((x+[1.0],y))
        rng.shuffle(examples);return examples
    train=sample(1101,320); test=sample(2202,160); protected=sample(3303,80)
    w=[[0.0]*9 for _ in range(4)]
    def pred(x):return [sum(a*b for a,b in zip(row,x)) for row in w]
    def accuracy(ds):return sum(max(range(4),key=lambda j:pred(x)[j])==y for x,y in ds)
    base=accuracy(test); prot=accuracy(protected)
    for _ in range(20):
        for x,y in train:
            z=pred(x); ex=[math.exp(v-max(z)) for v in z]; total=sum(ex)
            for j in range(4):
                for i,v in enumerate(x):w[j][i]+=.08*((j==y)-ex[j]/total)*v
    final=accuracy(test); after=accuracy(protected)
    write("synthetic-weights.json",{"weights":w,"labels":["healthy","dependency","quota","capacity"],"train_seed":1101,"holdout_seed":2202,"protected_seed":3303,"admitted":False})
    assert final>base and after>=prot
    report={"status":"SHADOW_REFERENCE_ONLY","actual_observations":rows,"anarchy_detect":detect,"anarchy_restore":restore,"replay_guard":True,"rubicon":proposals,"key":{"external_provider_calls":0,"github_remaining_before":quota["remaining"],"github_remaining_after":get("rate_limit")["resources"]["core"]["remaining"],"quota_guard":"PASS","production_reservation":False},"nimb":{"local_journal_head":parent,"actual_payload_metadata":nim,"full_snapshot_replay":False},"autodidact":{"scope":"SYNTHETIC_LINEAR_CANDIDATE_NOT_ORIGINAL_AUTODIDACT","train":320,"holdout":160,"baseline_correct":base,"candidate_correct":final,"protected_before":prot,"protected_after":after,"production_admission":False},"gs_delta":0,"independent_snap":"NOT_RUN","production_admission":"HOLD"}
    write("report.json",report);print("ORGANISM_RECOVERY_R11="+json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
