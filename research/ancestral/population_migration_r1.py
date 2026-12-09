"""Export disjoint cohorts of the original completed R1 test population.
Never recreate identities or publish historical/private agent state."""
import gzip,json,pathlib,hashlib,sys,os
from population_stress_r1 import ROOT
from native_agent_continuity_r11 import canonical,sha
from universal_agent_genome_r2 import verify
ORIGIN_RUN=48276085653
SOURCE_SHA="d40e53f202f6c8e8c48defdc15075145e78d44070d6d4917a77f46cc9cea3582"
ROUTES=("Hawkar-usls/TOPA","Hawkar-usls/janus-distributed-ai-swarm","Hawkar-usls/Janus_Genesis","Hawkar-usls/Janus-Demiurge")
def main():
    src=ROOT/"population.jsonl.gz"
    assert sha(src.read_bytes())==SOURCE_SHA
    meta=json.loads((ROOT/"manifest.json").read_bytes())
    assert meta["origin_run"]==str(ORIGIN_RUN) and meta["agents"]==8192 and meta["sha256"]==SOURCE_SHA
    rows=[]
    with gzip.open(src,"rb") as f:
        for line in f:
            r=json.loads(line)
            verify(r["genome"])
            assert r["biography"]["origin_run"]==str(ORIGIN_RUN)
            assert r["biography"]["agent_id"]==r["genome"]["agent_id"]
            rows.append(r)
    assert len(rows)==len({r["genome"]["agent_id"] for r in rows})==8192
    # Partition pairs together to preserve original PvP records.
    result=[]
    for i,repo in enumerate(ROUTES):
        organ=("TOPA","SWARM","GENESIS","DEMIURGE")[i]
        cohort=rows[i*2048:(i+1)*2048]
        p=pathlib.Path("migration")/organ
        p.mkdir(parents=True,exist_ok=False)
        with gzip.open(p/"population.jsonl.gz","wb",compresslevel=1) as f:
            for r in cohort:f.write(canonical(r)+b"\n")
        b=(p/"population.jsonl.gz").read_bytes()
        ids=[r["genome"]["agent_id"] for r in cohort]
        m={"schema":"janus.agent.migration.reference.r1","origin_run":str(ORIGIN_RUN),
           "source_population_sha256":SOURCE_SHA,"export_run":os.environ["GITHUB_RUN_ID"],
           "destination_repo":repo,"agents":len(cohort),"bytes":len(b),"sha256":sha(b),
           "identity_set_sha256":sha(canonical(sorted(ids))),
           "stages":[],"source":meta["source"],"scope":"synthetic original JanusAgent test cohort only",
           "production_admission":"HOLD","p_vs_np":"OPEN"}
        (p/"manifest.json").write_bytes(canonical(m))
        result.append({"organ":organ,"destination":repo,"agents":m["agents"],"bytes":m["bytes"],
                       "manifest_sha256":sha(canonical(m)),"identity_set_sha256":m["identity_set_sha256"]})
    assert sum(x["agents"] for x in result)==8192
    print("MIGRATION_EXPORT_RESULT",json.dumps(result))
if __name__=="__main__":main()
