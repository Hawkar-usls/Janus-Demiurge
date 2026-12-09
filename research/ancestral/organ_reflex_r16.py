"""One expiring, reference-only SWARM reflex command; no production grant."""
import json,os,time,pathlib
from population_control_r13 import sha,canonical,new_registry,plan
ROOT=pathlib.Path(__file__).resolve().parents[2]
def main():
    s=new_registry(json.loads((ROOT/"research/ancestral/population_observations_r13.json").read_bytes()))
    now=int(time.time())
    _,tasks=plan(s,now,sha(s),budget=1)
    t=tasks[0]
    assert t["organ"]=="SWARM"
    body={"schema":"janus.organ.reflex.r16","source_repo":"Hawkar-usls/Janus-Demiurge",
      "source_run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],
      "source_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"destination_repo":t["repo"],
      "agent_id":t["agent_id"],"operation":"VERIFY_SWARM_SPIRAL_CONTRACT",
      "issued":now,"expires":now+86400,"max_updates":0,"reference_only":True,
      "p_vs_np":"OPEN","authority_delta":0}
    c=dict(body,command_id=sha(body))
    pathlib.Path("reflex-command.json").write_bytes(canonical(c))
    print("REFLEX_R16_SHA="+sha(c))
    print("REFLEX_R16_ID="+c["command_id"])
    print("REFLEX_R16_COMMIT="+c["source_commit"])
if __name__=="__main__":main()
