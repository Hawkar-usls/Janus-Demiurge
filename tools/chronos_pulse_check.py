"""Read only actual main execution records. No fabricated observations."""
import json
from datetime import datetime, timezone
from pathlib import Path
from tools.be_my_baby import github, clock_learning, timing_packet, require, sha256, iso
from tools.essence_v23_continuous_pulse import LANES, history_sample


def main():
    now=datetime.now(timezone.utc)
    result={}
    for lane in LANES:
        runs=json.loads(github("workflows/"+lane.workflow+"/runs?branch=main&event=workflow_dispatch&per_page=100"))
        samples=history_sample(lane,runs["workflow_runs"],now)
        state={}
        cutoff=None
        for s in sorted(samples,key=lambda x:x["id"]):
            state=clock_learning(state,[s],cutoff)
            state["cursor"]=s["id"]
            cutoff=max([s["finished"],cutoff] if cutoff else [s["finished"]])
        require(state==clock_learning(state,samples,cutoff)|{"cursor":state["cursor"]} if state else not samples)
        result[lane.name]=dict(samples=samples,state=state,packet=timing_packet(state) if state else None)
    require(any(x["samples"] for x in result.values()))
    receipt=dict(schema="chronos.internal.r33",source="main.workflow_dispatch",authority=False,
                 cutoff=now.isoformat(),lanes=result)
    receipt["sha256"]=sha256(receipt)
    Path("gravity-r32/internal.json").write_text(json.dumps(receipt))
    print("R33_PULSE",json.dumps({k:[len(v["samples"]),v["state"].get("timing",{}).get("scored",0)]
                                for k,v in result.items()}),receipt["sha256"])


if __name__=="__main__":
    main()
