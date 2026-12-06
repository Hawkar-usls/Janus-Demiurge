"""Bind real native training receipts to an independent logical timeline.
Each training attempt has its own DAG; unrelated attempts are not fabricated parents.
CHRONOS observes wall time separately. No model admission authority.
"""
import argparse,json,re,datetime,hashlib
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions import native_continuity as c
from janus_model.extensions import native_portable as p
SCHEMA="janus.living.timeline.v1"
def read_json(path,limit=16_000_000):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError("FILE_BOUND")
    return json.loads(path.read_bytes())
def write(path,x):c.atomic(path,t.canonical(x)+b"\n")
def clock(path):
    write(path,{"schema":"janus.chronos.observation.v1","observed_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"source":"RUNNER_SYSTEM_CLOCK","independently_verified":False})
def snapshot(root,receipt_name="latest-receipt.json",payload_name="latest.json"):
    r=read_json(root/receipt_name);w=read_json(root/payload_name);m=w["manifest"]
    ref=t.checkpoint_reference(r,r["sha256"])
    if not p.verify(m) or m["sha256"]!=r["manifest_sha256"] or m["payload_sha256"]!=r["payload_sha256"] or m["step"]!=r["step"] or m["identity"]["steps"]!=r["target"] or p.digest(p.canonical(m["identity"]))!=r["identity_sha256"]:raise ValueError("SNAPSHOT_BINDING")
    # read uses the real bounded typed decoder. Both input snapshots are actually present.
    s,_=c.read(root,m["identity"],m["sha256"])
    if p.digest(p.canonical(s["trace"]))!=r["trace_sha256"]:raise ValueError("TRACE_BINDING")
    return r,m,s["trace"],ref
def build(first,final,training,run,attempt):
    if not re.fullmatch("[0-9]{1,20}",run) or not re.fullmatch("[0-9]{1,10}",attempt):raise ValueError("RUN_ID")
    a,am,at,ar=snapshot(first);b,bm,bt,br=snapshot(final)
    tr=read_json(training,2_000_000);cont=tr.get("continuity") or {}
    if am["identity"]!=bm["identity"] or a["identity_sha256"]!=b["identity_sha256"] or not 0<a["step"]<b["step"]==b["target"] or at!=bt[:len(at)]:raise ValueError("LINEAGE_PREFIX")
    if cont.get("receipt")!=b or cont.get("resumed_from_step")!=a["step"] or cont.get("new_steps")!=b["step"]-a["step"] or tr.get("steps")!=b["target"] or tr.get("parent_checkpoint_sha256")!=bm["identity"]["parent"] or tr.get("status") not in ("PROMOTED","REJECTED"):raise ValueError("TRAINING_BINDING")
    origin=f"native/{run}/{attempt}"
    l=t.Ledger()
    x=l.append("GENESIS",origin+"/saved",{**ar,"parents":[]})
    evidence=t.seal({"schema":"janus.temporal.resume.observation.v1","first_receipt":a["sha256"],"final_receipt":b["sha256"],"training_receipt_sha256":c.filehash(training),"resumed_from":a["step"],"new_steps":cont["new_steps"],"gate":tr["status"],"promotion_authority":False})
    y=l.append("FORK",origin+"/restored",{"parents":[x["id"]],"checkpoint_sha256":a["manifest_sha256"],"evidence_sha256":evidence["sha256"],"outcome":"OBSERVED"})
    z=l.append("ADVANCE",origin+"/completed",{**br,"parents":[y["id"]]})
    return l.document(),t.seal({"schema":SCHEMA,"run":run,"attempt":attempt,"journal_tip":l.tip,"first":x["id"],"restored":y["id"],"final":z["id"],"epoch":z["value"]["epoch"],"first_receipt":a,"final_receipt":b,"resume":evidence,"parent_checkpoint_sha256":bm["identity"]["parent"],"prefix_exact":True,"payloads_verified":2,"promotion_authority":False,"scope":"SINGLE_NATIVE_TRAINING_ATTEMPT"})
def bundle(first,final,training,run,attempt,out,clock_first,clock_final):
    graph,receipt=build(first,final,training,run,attempt);out.mkdir(parents=True,exist_ok=True)
    clocks=[read_json(clock_first,4096),read_json(clock_final,4096)]
    for v in clocks:
        if v.get("schema")!="janus.chronos.observation.v1" or v.get("source")!="RUNNER_SYSTEM_CLOCK" or v.get("independently_verified") is not False:raise ValueError("CLOCK_SCHEMA")
        dt=datetime.datetime.fromisoformat(v["observed_utc"])
        if dt.utcoffset()!=datetime.timedelta(0):raise ValueError("CLOCK_OFFSET")
    side=t.seal({"schema":"janus.chronos.timeline.sidecar.v1","observations":[{"state":receipt["first"],**clocks[0]},{"state":receipt["final"],**clocks[1]}],"clock_order_valid":clocks[0]["observed_utc"]<=clocks[1]["observed_utc"],"logical_id_depends_on_clock":False})
    write(out/"journal.json",graph);write(out/"receipt.json",receipt);write(out/"chronos.json",side)
    print("LIVING_TIMELINE="+t.canonical(receipt).decode(),flush=True)
def verify_bundle(out):
    r=read_json(out/"receipt.json");s=read_json(out/"chronos.json");l=t.load(out/"journal.json",r["journal_tip"])
    if not t.verified(r) or not t.verified(s) or r["schema"]!=SCHEMA or r["promotion_authority"] is not False or len(l.states)!=3 or l.states[r["final"]]["epoch"]!=r["epoch"] or set(l.experience(r["final"]))!={r["first"],r["restored"],r["final"]} or [v["state"] for v in s["observations"]]!=[r["first"],r["final"]]:raise ValueError("BUNDLE")
    return r
def main():
    a=argparse.ArgumentParser();sub=a.add_subparsers(dest="mode",required=True)
    x=sub.add_parser("clock");x.add_argument("out",type=Path)
    x=sub.add_parser("build")
    for k in ("first","final","training","out","clock-first","clock-final"):x.add_argument("--"+k,type=Path,required=True)
    for k in ("run","attempt"):x.add_argument("--"+k,required=True)
    x=sub.add_parser("verify");x.add_argument("out",type=Path)
    v=a.parse_args()
    if v.mode=="clock":clock(v.out)
    elif v.mode=="build":bundle(v.first,v.final,v.training,v.run,v.attempt,v.out,v.clock_first,v.clock_final)
    else:print("LIVING_TIMELINE_VERIFIED="+t.canonical(verify_bundle(v.out)).decode(),flush=True)
if __name__=="__main__":main()
