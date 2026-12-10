"""GRAF R1.2: real addressed BEETLE queue forecasting and bounded receiver packets.
Forecasts concern published routing, not latent cognition or proven runtime consumption.
"""
import argparse, collections, hashlib, importlib.util, json, math, os, pathlib, re, time
from datetime import datetime, timezone
from tools.conductor_organism_observation import gh_read
from janus_model.extensions.temporal_address import seal, verified
from daddy_keymaster import broker

SOURCE="Hawkar-usls/janus-lapis"
PIN="902a781c56e7c4129bd21bdb41d41eb47c7cb774"
RECEIVERS=("Hawkar-usls/Demi_Head","Hawkar-usls/Janus_Genesis","Hawkar-usls/Janus-Demiurge","Hawkar-usls/janus-lapis")
ACK_PINS=("73c3f2ba2cca3624aa55ad3666d70f794dc6fc6d","dbc82ac4f5b3ecdb5ba66e26fd8c8232210bd3dd","c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f","5dc0fb75e59ad1397c6e32312d12fc9df70d6eaa")
BLOBS=("f6fb8a789bc589038300ff93359d86b422300a35","febbd72954f1b030bc5fe60e1c09f28ad4a39be1","427e0528493b6a91a711398d4606bb41dcad6914","d29c19264197374ba1093c3c411622e93342a0dd")
BASE="https://raw.githubusercontent.com/"+SOURCE+"/"+PIN+"/data/beetle-state/mirrors"
def req(x,why):
    if not x:raise ValueError(why)
def epoch(x):return datetime.fromisoformat(x.replace("Z","+00:00")).timestamp()
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
def load_original(path):
    s=importlib.util.spec_from_file_location("original_beetle_receiver",path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def fetch_queues(m):
    data=[];groups=collections.defaultdict(set)
    for i,repo in enumerate(RECEIVERS):
        raw=m.fetch_url(BASE+"/"+repo.replace("/","__")+"/delivery.json",m.MAX_QUEUE_BYTES)
        req(blob(raw)==BLOBS[i],"QUEUE_BLOB")
        q=json.loads(raw);entries=q["entries"]
        req(q["schema"]=="janus.beetle.delivery_queue.v1" and q["target_repository"]==repo and q["next_sequence"]==len(entries)+1,"QUEUE_BINDING")
        times=[]
        for j,row in enumerate(entries,1):
            req(row["sequence"]==j and re.fullmatch("[0-9a-f]{20}",row["batch_id"]) and re.fullmatch("[0-9a-f]{64}",row["sha256"]),"ENTRY_BINDING")
            t=epoch(row["created_at"]);times.append(t)
            req(i not in groups[t],"DUPLICATE_RECEIVER_AT_EPOCH")
            groups[t].add(i)
        req(times==sorted(times) and len(set(times))==len(times),"QUEUE_ORDER")
        data.append(q)
    rows=[{"t":t,"y":[int(i in groups[t]) for i in range(len(RECEIVERS))]} for t in sorted(groups)]
    return data,rows
def features(prefix):
    req(len(prefix)>=5,"HISTORY_BOUND")
    last=prefix[-1];tail=prefix[-10:]
    return last["y"]+[sum(x["y"][i] for x in tail)/len(tail) for i in range(4)]+[min(7*86400,last["t"]-prefix[-2]["t"])/(7*86400)]
def metrics(truth,pred):
    n=len(truth);tp=fp=fn=0;exact=0;loss=0.
    for y,p in zip(truth,pred):
        z=[int(v>=.5) for v in p];exact+=int(y==z)
        for a,b,v in zip(y,z,p):
            tp+=a*b;fp+=(1-a)*b;fn+=a*(1-b);loss+=(a-v)**2
    return {"events":n,"exact":exact,"true_deliveries":tp,"unnecessary_deliveries":fp,"missed_deliveries":fn,"brier":loss/(4*n),
        "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None}
def learn(rows,out):
    import numpy as np
    from tachyon_engine import TachyonEngine
    xs=[(features(rows[:i]),rows[i]["y"]) for i in range(5,len(rows))]
    cut=int(len(xs)*.7);train=xs[:cut];test=xs[cut:]
    req(len(train)>=50 and len(test)>=12,"INSUFFICIENT_REAL_EVENTS")
    freq=[sum(y[i] for _,y in train)/len(train) for i in range(4)]
    truth=[y for _,y in test]
    last=metrics(truth,[x[:4] for x,_ in test]);frequency=metrics(truth,[freq]*len(test));broadcast=metrics(truth,[[1.]*4]*len(test))
    # Original multi-output MLP with a domain-specific input adapter.
    # Do not load arbitrary historical pickles, or use random untrained action scores.
    engine=TachyonEngine.__new__(TachyonEngine)
    engine.dataset=[(np.asarray(x,dtype=float),np.asarray(y,dtype=float)) for x,y in train]
    engine.model_path=str(out/"local-only.pkl");engine.model=None;engine.trained=False
    req(engine.train() is True,"TACHYON_TRAIN")
    def predict(x):
        raw=engine.model.predict(np.asarray([x],dtype=float))[0]
        req(len(raw)==4 and all(math.isfinite(float(v)) for v in raw),"PREDICTION")
        return [min(1.,max(0.,float(v))) for v in raw]
    model=metrics(truth,[predict(x) for x,_ in test])
    weights=[{"coefs":[v.tolist() for v in e.coefs_],"intercepts":[v.tolist() for v in e.intercepts_]} for e in engine.model.estimators_]
    write(out/"weights.json",weights)
    pathlib.Path(engine.model_path).unlink()
    # Compare with two nontrivial baselines; broadcast recall is a separate upper bound.
    qualified=model["brier"]<min(last["brier"],frequency["brier"]) and model["missed_deliveries"]<=min(last["missed_deliveries"],frequency["missed_deliveries"]) and model["unnecessary_deliveries"]<broadcast["unnecessary_deliveries"]
    scores=predict(features(rows))
    return {"train":len(train),"test":len(test),"train_last_epoch":rows[cut+4]["t"],"test_first_epoch":rows[cut+5]["t"],
      "model":model,"last_baseline":last,"frequency_baseline":frequency,"broadcast_baseline":broadcast,
      "retrospective_qualified":qualified,"scores_uncalibrated":dict(zip(RECEIVERS,scores)),
      "predicted_receivers":[r for r,s in zip(RECEIVERS,scores) if s>=.5],
      "weights_sha256":sha((out/"weights.json").read_bytes()),"original_tachyon_sha256":sha(pathlib.Path("tachyon_engine.py").read_bytes())}
def prepare(m,queues,out):
    packets=[]
    for repo,ref,q in zip(RECEIVERS,ACK_PINS,queues):
        base="https://raw.githubusercontent.com/"+repo+"/"+ref+"/data/beetle-inbox"
        ack=m.fetch_url(base+"/ACK.json",65536);obj=json.loads(ack)
        current=obj["last_sequence"];entries=q["entries"]
        req(type(current) is int and 0<current<=len(entries),"ACK_RANGE")
        prev=entries[current-1]
        req(obj["target_repository"]==repo and obj["batch_id"]==prev["batch_id"] and obj["sha256"]==prev["sha256"],"ACK_BINDING")
        if current==len(entries):
            packets.append({"receiver":repo,"status":"NO_PENDING_PACKET_AT_SNAPSHOT","ack_sequence":current,"queue_length":len(entries)})
            continue
        inbox=out/"addressed"/repo.split("/")[1]
        old=m.fetch_url(base+"/batches/"+prev["batch_id"]+".json",m.MAX_BATCH_BYTES)
        req(sha(old)==prev["sha256"],"ACK_PAYLOAD")
        m.atomic_bytes(inbox/"ACK.json",ack)
        m.atomic_bytes(inbox/"batches"/(prev["batch_id"]+".json"),old)
        t=time.perf_counter_ns()
        result=m.stage(inbox,repo,max_batches=4,source=BASE)
        elapsed=time.perf_counter_ns()-t
        req(result["status"]=="STAGED_NOT_YET_PUSHED" and 0<result["new_batches"]<=4,"STAGE")
        new=json.loads((inbox/"ACK.json").read_bytes());entry=entries[new["last_sequence"]-1]
        raw=(inbox/"batches"/(entry["batch_id"]+".json")).read_bytes()
        req(sha(raw)==entry["sha256"] and json.loads(raw)["target_repository"]==repo,"ADDRESSED_PACKET")
        # Never publish a false durable ACK. Output only validated bytes and a preparation receipt.
        (inbox/"ACK.json").unlink();(inbox/"LATEST.json").unlink()
        (inbox/"batches"/(prev["batch_id"]+".json")).unlink()
        for f in inbox.glob("README.md"):f.unlink()
        packets.append({"receiver":repo,"status":"HISTORICAL_ADDRESSED_PACKET_PREPARED_NOT_DELIVERED","ack_pin":ref,"previous_sequence":current,"new_batches":result["new_batches"],"last_sequence":new["last_sequence"],"packet_sha256":entry["sha256"],"bytes":len(raw),"preparation_ns":elapsed})
    return packets
def main():
    a=argparse.ArgumentParser();a.add_argument("--receiver",type=pathlib.Path,required=True);a.add_argument("--out",type=pathlib.Path,required=True);v=a.parse_args()
    v.out.mkdir(parents=True,exist_ok=True)
    policy=broker.check_policy(broker.load(pathlib.Path("daddy_keymaster/POLICY.json")))
    req(policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True,"KEY")
    m=load_original(v.receiver)
    queues,rows=fetch_queues(m)
    model=learn(rows,v.out)
    # Snapshot ACK is historical: do not write recipient state or claim live delivery.
    packets=prepare(m,queues,v.out)
    head=gh_read("repos/"+SOURCE+"/commits/beetle-state")
    current=isinstance(head,dict) and head.get("sha")==PIN
    report=seal({"schema":"janus.graf.r12.predictive_circulation.v1","issued_at":datetime.now(timezone.utc).isoformat(),
      "forecast_run_id":os.environ["GITHUB_RUN_ID"],"source_pin":PIN,"source_is_current_at_issue":current,"queue_entries":sum(len(x["entries"]) for x in queues),"routing_epochs":len(rows),
      "queue_blobs":dict(zip(RECEIVERS,BLOBS)),"history_sha256":sha(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()),
      "tachyon":model,"prepared_packets":packets,
      "forecast_target":"first new BEETLE publication epoch after artifact publication; grouped addressed recipients",
      "future_resolution":"PENDING" if current else "HOLD_SOURCE_ADVANCED_BEFORE_ISSUE",
      "receiver_cache_delivery":False,"runtime_consumption":False,"production_admitted":False,"authority_delta":0,"paid_calls":0,"gs_delta":0})
    req(verified(report),"REPORT_SEAL")
    write(v.out/"report.json",report)
    print("GRAF_R12_CIRCULATION",json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
