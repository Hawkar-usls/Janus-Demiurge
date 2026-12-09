"""Demiurge owns bounded research assignments, not unrestricted remote execution."""
import json, os, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from native_agent_continuity_r11 import JanusAgent, capture, canonical, sha
from universal_agent_genome_r2 import genome, verify
ROUTES = {
 "SWARM": ("Hawkar-usls/janus-distributed-ai-swarm", "SPIRAL_LINEAGE_RESEARCH"),
 "GENESIS": ("Hawkar-usls/Janus_Genesis", "NATIVE_SUPERVISOR_RESEARCH"),
}
def main():
    seen=set()
    for index,(organ,(destination,mission)) in enumerate(ROUTES.items()):
        random.seed(1210+index)
        agent=JanusAgent(dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.))
        assert agent.id not in seen
        seen.add(agent.id)
        g=genome(capture(agent),0)
        verify(g)
        packet={"schema":"janus.organ.emigration.r1","origin_repo":"Hawkar-usls/Janus-Demiurge",
        "origin_run":os.environ["GITHUB_RUN_ID"],"origin_commit":os.environ["GITHUB_SHA"],
        "destination_repo":destination,"mission":mission,"synthetic":True,"authority_delta":0,
        "genome_sha256":sha(canonical(g)),"genome":g}
        raw=canonical(packet)
        pathlib.Path(f"{organ}-emigrant.json").write_bytes(raw)
        print(f"{organ}_EMIGRANT_SHA256="+sha(raw))
        print(f"{organ}_PUBLIC_SYNTHETIC_EMIGRANT="+raw.decode())
if __name__=="__main__":main()
