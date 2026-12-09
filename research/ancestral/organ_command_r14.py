"""R1.4: emit one bounded research command, not general execution authority."""
import json,os,pathlib,sys
from population_control_r13 import new_registry,plan,sha,canonical,timestamp
ROOT=pathlib.Path(__file__).resolve().parents[2]
def main():
    obs=json.loads((ROOT/"research/ancestral/population_observations_r13.json").read_bytes())
    s=new_registry(obs)
    now=int(os.environ["COMMAND_NOW"])
    assert now>=max(timestamp(a["observed_utc"]) for a in obs["agents"])
    state,tasks=plan(s,now,sha(s),budget=1)
    assert len(tasks)==1
    task=tasks[0]
    assert task["organ"]=="SWARM" and task["dispatch_allowed"] is False
    # Separate reference command, explicitly not a production grant.
    body={"schema":"janus.organ.command.reference.r14","source_repo":"Hawkar-usls/Janus-Demiurge",
        "source_run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],
        "source_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"destination_repo":task["repo"],
        "agent_id":task["agent_id"],"operation":"VERIFY_EXISTING_SPIRAL_RESIDENCE",
        "task":task,"max_updates":0,"reference_only":True,"p_vs_np":"OPEN","authority_delta":0}
    command=dict(body,command_id=sha(body))
    pathlib.Path("organ-command.json").write_bytes(canonical(command))
    print("COMMAND_R14_SHA256="+sha(command))
    print("COMMAND_R14_ID="+command["command_id"])
    print("COMMAND_R14_SOURCE_COMMIT="+body["source_commit"])
    print("COMMAND_R14_TARGET="+body["destination_repo"])
if __name__=="__main__":main()
