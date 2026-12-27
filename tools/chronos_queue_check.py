"""Only measured Actions runs. Diagnostic loss never seeds live admission."""
import json, os
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
from tools import be_my_baby as b
from tools.essence_v23_continuous_pulse import history_sample
from tools.chronos_queue import estimates, confirm


def main():
    parent=b.restore(os.environ["GITHUB_RUN_ID"])
    b.require(parent)
    now=datetime.now(timezone.utc)
    details={}
    summary={}
    for lane in b.LANES:
        name=lane.name
        runs=json.loads(b.github("workflows/"+lane.workflow+"/runs?branch=main&event=workflow_dispatch&per_page=100"))
        samples=history_sample(lane,runs["workflow_runs"],now)
        state={}
        cutoff=None
        scores=[]
        for s in sorted(samples,key=lambda x:x["id"]):
            prediction=estimates(state,b.iso(s["created"]))
            if prediction and s["outcome"]=="success" and b.iso(s["created"])>b.iso(cutoff):
                scores.append(dict(id=s["id"],prediction=prediction,actual=s["seconds"],
                                   errors=[abs(v-s["seconds"]) for v in prediction]))
            state=b.update_lane(state,[s],cutoff)
            cutoff=max(cutoff or s["finished"],s["finished"])
        if state:
            again=b.update_lane(state,samples,cutoff)
            b.require(not again["added"] and again["timing"]==state["timing"])
        live=parent["state"].get(name,{})
        summary[name]=dict(n=len(samples),success=sum(s["outcome"]=="success" for s in samples),
                           live=len(live.get("timeline",[])),scored=len(scores),
                           mae=[mean(s["errors"][i] for s in scores) for i in range(2)] if scores else None,
                           median=b.median(s["seconds"] for s in samples) if samples else None)
        details[name]=dict(samples=samples,scores=scores)
    b.require(any(v["scored"] for v in summary.values()))
    prior={k:v for k,v in parent.items() if k!="state"}
    # Re-read each paired support block from the verified parent only.
    gates={a+"/"+bname:[len(rows),confirm(rows)] for a,s in parent["state"].items()
           for bname,rows in s.get("r34",{}).get("pairs",{}).items()}
    result=dict(schema="chronos.queue.check.r34",cutoff=now.isoformat(),parent=prior,
                summary=summary,gates=gates,admission_from_replay=False)
    record=dict(result=result,details=details)
    result_hash=b.sha256(record)
    Path("chronos-r34.json").write_bytes(b.canonical(dict(record,sha256=result_hash)))
    print("R34_AUDIT",json.dumps(result),result_hash)


if __name__=="__main__":
    main()
