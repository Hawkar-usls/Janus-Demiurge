"""Federated index of verified per-attempt temporal graphs.
No global wall-clock ordering, promotion, dispatch, or neural-weight fusion.
"""
import argparse,collections,json,re,subprocess
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions import living_timeline as l
from janus_model.extensions import native_continuity as c
SCHEMA="janus.temporal.omnipresence.v1"
MAX_ATTEMPTS=4096
MAX_INDEX=24_000_000
PAIR_FILES={"first/latest.json","first/latest-receipt.json","final/latest.json","final/latest-receipt.json"}
def exact_git_file(repo,commit,path,expected):
    if not isinstance(commit,str) or not re.fullmatch("[0-9a-f]{40}",commit):return False
    try:
        spec=commit+":"+path
        size=int(subprocess.check_output(["git","-C",str(repo),"cat-file","-s",spec],stderr=subprocess.DEVNULL))
        if not 0<size<=16_000_000:return False
        raw=subprocess.check_output(["git","-C",str(repo),"show",spec],stderr=subprocess.DEVNULL)
        return len(raw)==size and __import__("hashlib").sha256(raw).hexdigest()==expected
    except (OSError,ValueError,subprocess.CalledProcessError):return False
def read_attempt(path,scope,repo):
    if scope not in ("LIVE_ARCHIVE","HISTORICAL_EXAM"):raise ValueError("SCOPE")
    r=l.verify_bundle(path);graph=t.load(path/"journal.json",r["journal_tip"])
    if path.parent.name!=r["run"] or path.name!=r["attempt"] or not re.fullmatch("[0-9]{1,20}",r["run"]) or not re.fullmatch("[0-9]{1,10}",r["attempt"]):raise ValueError("ATTEMPT_PATH")
    a=r["first_receipt"];b=r["final_receipt"];resume=r["resume"]
    ar=t.checkpoint_reference(a,a["sha256"]);br=t.checkpoint_reference(b,b["sha256"])
    if not t.verified(resume) or a["identity_sha256"]!=b["identity_sha256"] or not 0<a["step"]<b["step"]==b["target"] or resume["first_receipt"]!=a["sha256"] or resume["final_receipt"]!=b["sha256"] or resume["resumed_from"]!=a["step"] or resume["new_steps"]!=b["step"]-a["step"] or resume["gate"] not in ("PROMOTED","REJECTED"):raise ValueError("RECEIPT_LINEAGE")
    x,y,z=[graph.by_id[r[k]] for k in ("first","restored","final")]
    origin=f"native/{r['run']}/{r['attempt']}"
    if [(v["op"],v["key"]) for v in (x,y,z)]!=[("GENESIS",origin+"/saved"),("FORK",origin+"/restored"),("ADVANCE",origin+"/completed")]:raise ValueError("GRAPH_BINDING")
    if x["data"]!={**ar,"parents":[]} or y["data"]!={"parents":[x["id"]],"checkpoint_sha256":a["manifest_sha256"],"evidence_sha256":resume["sha256"],"outcome":"OBSERVED"} or z["data"]!={**br,"parents":[y["id"]]}:raise ValueError("GRAPH_DATA")
    payload="RECEIPT_ONLY"
    if (path/"payload-pair.json").exists():
        pair=l.read_json(path/"payload-pair.json")
        if not t.verified(pair) or pair.get("schema")!="janus.temporal.payload.pair.v1" or set(pair["files"])!=PAIR_FILES:raise ValueError("PAIR")
        for name,digest in pair["files"].items():
            f=path/name
            if f.is_symlink() or not f.is_file() or c.filehash(f)!=digest:raise ValueError("PAIR_HASH")
        ra,ma,ta,_=l.snapshot(path/"first");rb,mb,tb,_=l.snapshot(path/"final")
        if ra!=a or rb!=b or ma["identity"]!=mb["identity"] or ta!=tb[:len(ta)]:raise ValueError("PAIR_PREFIX")
        payload="VERIFIED_PAYLOAD_PAIR"
    parent=r["parent_checkpoint_sha256"]
    if parent is not None:t.sha(parent)
    promotion=None;claim="NOT_ESTABLISHED"
    training=path/"training.json"
    if training.exists():
        tr=l.read_json(training,2_000_000)
        if c.filehash(training)!=resume["training_receipt_sha256"] or tr.get("status")!=resume["gate"] or tr.get("parent_checkpoint_sha256")!=parent or (tr.get("continuity") or {}).get("receipt")!=b:raise ValueError("TRAINING_RECEIPT")
        if tr["status"]=="PROMOTED":
            promotion=t.sha(tr["candidate_checkpoint_sha256"]);claim="REPORTED_PROMOTED"
            if scope=="LIVE_ARCHIVE" and (path/"persist-guard.json").exists():
                g=l.read_json(path/"persist-guard.json",65536)
                commit=g.get("persisted_head")
                if g.get("status")=="TRAINING_LINEAGE_PERSISTED" and g.get("training_lineage_persisted") is True and exact_git_file(repo,commit,f"janus_model/receipts/training-{r['run']}.json",resume["training_receipt_sha256"]) and exact_git_file(repo,commit,"janus_model/checkpoints/promoted.pt",promotion):claim="GIT_VERIFIED_PROMOTED"
    return {"run":r["run"],"attempt":r["attempt"],"scope":scope,"journal_tip":graph.tip,"receipt_sha256":r["sha256"],"parent_checkpoint_sha256":parent,"candidate_checkpoint_sha256":promotion,"promotion_evidence":claim,"gate":resume["gate"],"payload":payload,"steps":b["step"],"resumed_from":a["step"],"states":[{"id":v["id"],"epoch":v["value"]["epoch"],"branch":v["value"]["branch"],"parents":v["value"]["parents"],"checkpoint_sha256":v["value"]["checkpoint_sha256"],"evidence_sha256":v["value"]["evidence_sha256"]} for v in (x,y,z)],"activation_authority":False}
def index(rows,source_commit):
    if len(rows)>MAX_ATTEMPTS:raise ValueError("SEGMENT_REQUIRED")
    attempts={};states={};groups=collections.defaultdict(list);outputs=collections.defaultdict(list)
    for a in rows:
        k=a["run"]+"/"+a["attempt"]
        if k in attempts:
            if attempts[k]!=a:raise ValueError("ATTEMPT_CONFLICT")
            continue
        attempts[k]=a
        for s in a["states"]:
            if s["id"] in states:raise ValueError("STATE_COLLISION")
            states[s["id"]]={"attempt":k,**s}
        if a["parent_checkpoint_sha256"]:groups[a["parent_checkpoint_sha256"]].append(k)
        if a["promotion_evidence"]=="GIT_VERIFIED_PROMOTED":outputs[a["candidate_checkpoint_sha256"]].append(k)
    related=[];matches=[]
    for parent,keys in sorted(groups.items()):
        if len(keys)>1:related.append({"checkpoint_sha256":parent,"attempts":sorted(keys),"relation":"SHARED_INPUT_WEIGHTS_NOT_CAUSAL_ORDER"})
        for dst in sorted(keys):
            for src in sorted(outputs.get(parent,[])):
                if src!=dst:matches.append({"from":src,"to":dst,"checkpoint_sha256":parent,"relation":"EXACT_PROMOTED_WEIGHT_IDENTITY_MATCH_NOT_FULL_STATE_CAUSAL_PROOF"})
    summary={"attempts":len(attempts),"live_attempts":sum(a["scope"]=="LIVE_ARCHIVE" for a in attempts.values()),"exam_attempts":sum(a["scope"]=="HISTORICAL_EXAM" for a in attempts.values()),"states":len(states),"verified_payload_pairs":sum(a["payload"]=="VERIFIED_PAYLOAD_PAIR" for a in attempts.values()),"rejected_attempts":sum(a["gate"]=="REJECTED" for a in attempts.values()),"shared_parent_groups":len(related),"weight_identity_matches":len(matches),"verified_promotions":sum(a["promotion_evidence"]=="GIT_VERIFIED_PROMOTED" for a in attempts.values()),"global_epoch_claim":False,"activation_authority":False}
    return t.seal({"schema":SCHEMA,"source_commit":source_commit,"summary":summary,"attempts":attempts,"states":states,"shared_parent_groups":related,"weight_identity_matches":matches})
def collect(root,scope,repo):
    if not root.exists():return []
    if root.is_symlink():raise ValueError("ROOT_SYMLINK")
    out=[]
    for run in sorted(root.iterdir()):
        if not run.is_dir() or run.is_symlink() or not re.fullmatch("[0-9]{1,20}",run.name):continue
        for a in sorted(run.iterdir()):
            if not a.is_dir() or a.is_symlink() or not re.fullmatch("[0-9]{1,10}",a.name):continue
            out.append(read_attempt(a,scope,repo))
            if len(out)>MAX_ATTEMPTS:raise ValueError("SEGMENT_REQUIRED")
    return out
def locate(doc,state):
    t.sha(state)
    if not t.verified(doc) or doc.get("schema")!=SCHEMA:raise ValueError("INDEX_SEAL")
    s=doc["states"][state];a=doc["attempts"][s["attempt"]]
    # Both saved and restored address refer to the first checkpoint; final to final.
    role="final" if state==a["states"][-1]["id"] else "first"
    return {"state":s,"scope":a["scope"],"attempt":s["attempt"],"role":role,"availability":a["payload"],"restore_authority":False,"runtime_compatibility":"NOT_EVALUATED"}
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="mode",required=True)
    x=sub.add_parser("build");x.add_argument("--archive",type=Path,required=True);x.add_argument("--exam",type=Path);x.add_argument("--repo",type=Path,default=Path("."));x.add_argument("--source-commit",required=True);x.add_argument("--out",type=Path,required=True)
    x=sub.add_parser("locate");x.add_argument("--index",type=Path,required=True);x.add_argument("--state",required=True)
    a=ap.parse_args()
    if a.mode=="locate":print(t.canonical(locate(l.read_json(a.index,MAX_INDEX),a.state)).decode());return
    rows=collect(a.archive,"LIVE_ARCHIVE",a.repo)
    if a.exam:rows+=collect(a.exam,"HISTORICAL_EXAM",a.repo)
    doc=index(rows,a.source_commit)
    if len(t.canonical(doc))>MAX_INDEX:raise ValueError("INDEX_BOUND")
    l.write(a.out,doc);print("TEMPORAL_OMNIPRESENCE="+t.canonical({"seal":doc["sha256"],**doc["summary"]}).decode(),flush=True)
if __name__=="__main__":main()
