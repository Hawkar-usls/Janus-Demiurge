"""MAGIC KEY R2 paired temporal ablation; actual immutable G67 and existing AURA/CHRONOS.
Research only. The adapter is a preregistered hypothesis, not production functionality.
"""
import argparse
import base64
import json
import math
import secrets
import subprocess
import sys
import time
import hashlib
from pathlib import Path
from tools.magic_key_r2_native_blind_pilot import sha, write, read, fetch, endpoint_score

ROOT = Path("runtime/magic-key-r2-temporal")
EXPECTED = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
ARMS = ("native", "aura", "chronos", "both")
PERIOD_NS = 200_000_000
JITTER_NS = 100_000_000
AURA_FILES = {"aura_5d_spiral_v2.py":"ae691a59d95e5b69a1d6f21e59b5b40d6593c9cd",
              "aura_semantic_predictive_core_v2.py":"9993659b1cab5878cc9da3769bd87e23068dc65f"}
CHRONOS_BLOB = "6d12bbbff828419f7cd874686ed61d93b99afc7d"

def blob(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()

def order(n,k):
    if k==0: return list(range(n))
    if k==1: return list(range(n-1,-1,-1))
    if k!=2: raise ValueError("INVALID_KEY")
    mid=(n-1)//2
    p=[mid]
    for d in range(1,n):
        if mid+d<n:p.append(mid+d)
        if mid-d>=0:p.append(mid-d)
    if len(p)!=n or len(set(p))!=n:raise RuntimeError("CENTER_ORDER_HOLD")
    return p

def encode(data,k):
    return bytes(data[i] for i in order(len(data),k))

def decode(data,k):
    out=bytearray(len(data))
    for i,v in zip(order(len(data),k),data):out[i]=v
    return bytes(out)

def prepare(args):
    b=fetch(args.manifest_url)
    if sha(b)!=args.manifest_sha:raise RuntimeError("MANIFEST_SHA_HOLD")
    m=json.loads(b)
    rows=m["source_selection"]["rows"]
    if len(rows)!=12 or m["checkpoint"]["sha256"]!=EXPECTED:raise RuntimeError("MANIFEST_BINDING_HOLD")
    rng=secrets.SystemRandom()
    keys=[0]*4+[1]*4+[2]*4
    rng.shuffle(keys)
    visible=[];labels=[]
    for row,k in zip(rows,keys):
        if row["published"]<=m["source_selection"]["cutoff"] or not row["exact"]:raise RuntimeError("SOURCE_CUTOFF_HOLD")
        data=json.loads(subprocess.check_output(["gh","api","repos/"+row["repo"]+"/commits/"+row["commit"]],timeout=45))
        if data["sha"]!=row["commit"]:raise RuntimeError("SOURCE_COMMIT_HOLD")
        text=data["commit"]["message"].split("\n\n")[row["paragraph"]]
        original=text.encode("ascii")
        if len(original)!=row["bytes"] or sha(original)!=row["excerpt_sha256"]:raise RuntimeError("SOURCE_EXCERPT_SHA_HOLD")
        coded=encode(original,k)
        if decode(coded,k)!=original or len({decode(coded,j) for j in range(3)})!=3:raise RuntimeError("ROUNDTRIP_OR_AMBIGUITY_HOLD")
        ident=secrets.token_hex(16)
        visible.append({"id":ident,"payload":base64.b64encode(coded).decode("ascii")})
        labels.append({"id":ident,"key":k,"source":row,"original_sha256":sha(original)})
    rng.shuffle(visible);rng.shuffle(labels)
    write(ROOT/"visible/input.json",{"cases":visible})
    input_sha=sha((ROOT/"visible/input.json").read_bytes())
    write(ROOT/"sealed/labels.json",{"nonce":secrets.token_hex(32),"input_sha256":input_sha,
          "manifest_sha256":args.manifest_sha,"labels":labels})
    write(ROOT/"visible/commitment.json",{"input_sha256":input_sha,"labels_sha256":sha((ROOT/"sealed/labels.json").read_bytes()),"n":len(visible)})
    print("TEMPORAL_SOURCE_AND_LABEL_COMMITMENT",input_sha)

def choose(v):
    ranks=sorted(range(len(v)),key=lambda i:v[i])
    return None if abs(v[ranks[1]]-v[ranks[0]])<=1e-12 else ranks[0]

def select(args):
    import torch
    from janus_model.checkpoint_admission import preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    from tools import chronos_inversions as chronos
    if (ROOT/"sealed").exists():raise RuntimeError("LABEL_BOUNDARY_HOLD")
    if blob(Path("tools/chronos_inversions.py"))!=CHRONOS_BLOB or chronos.W!=12:raise RuntimeError("CHRONOS_IDENTITY_HOLD")
    for f,h in AURA_FILES.items():
        if blob(args.aura_dir/f)!=h:raise RuntimeError("AURA_IDENTITY_HOLD")
    sys.path.insert(0,str(args.aura_dir.resolve()))
    import aura_5d_spiral_v2 as aura
    before=preflight(args.checkpoint,expected_sha256=EXPECTED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model,_=load_checkpoint(args.checkpoint,expected_sha256=EXPECTED)
    model.eval()
    span=model.config.context_length
    cp=read(ROOT/"visible/commitment.json")
    b=(ROOT/"visible/input.json").read_bytes()
    if sha(b)!=cp["input_sha256"]:raise RuntimeError("INPUT_BINDING_HOLD")
    cases=json.loads(b)["cases"]
    if len(cases)!=12 or cp["n"]!=12:raise RuntimeError("CASE_COUNT_HOLD")

    def nll(data):
        tokens=[ByteTokenizer.BOS]+list(data)
        total=0.;count=0
        with torch.inference_mode():
            for i in range(0,len(data),span):
                x=torch.tensor([tokens[i:i+span]],dtype=torch.long)
                y=torch.tensor([tokens[i+1:i+span+1]],dtype=torch.long)
                _,loss=model(x[:,:y.shape[1]],y)
                if loss is None or not math.isfinite(loss.item()):raise RuntimeError("NLL_HOLD")
                total+=loss.item()*y.numel();count+=y.numel()
        if count!=len(data) or not count:raise RuntimeError("TOKEN_COUNT_HOLD")
        return total/count

    def aura_score(data):
        packet=aura.run({"text":data.decode("ascii"),"generation":67},db_path=None)
        axes=packet["axes"]
        graph=axes["D3_HRAIN_STRUCTURAL"]["graph"]
        by_id={x["id"]:x for x in graph["nodes"]}
        segments=[by_id[i]["label"].encode("ascii") for i in axes["D1_FORWARD"]["segment_order"]]
        if not segments or any(not v for v in segments):raise RuntimeError("AURA_SOURCE_SEGMENT_HOLD")
        score=sum(nll(v)*len(v) for v in segments)/sum(map(len,segments))
        return score,{"segments":len(segments),"tokens":sum(map(len,segments)),
                      "recovered":axes["D2_REVERSE"]["recovered_count"],
                      "advanced":axes["D5_SPIRAL_ABSTRACTION"]["advanced"],
                      "packet_sha256":sha(json.dumps(packet,sort_keys=True,ensure_ascii=True).encode())}

    def gate(history,scores,k):
        pick=choose(scores)
        if pick is None:return None,False,[],False
        flags=[]
        for peer in range(3):
            if peer==pick:continue
            d=chronos.describe(history,pick,peer,k)
            flags.append({"own":pick,"peer":peer,"descriptor":d})
        active=all(x["descriptor"] is not None for x in flags)
        alarm=active and any(x["descriptor"]["flip"] or x["descriptor"]["turn"] or x["descriptor"]["polarity"] for x in flags)
        return (None if alarm else pick),active,flags,alarm

    all_cases=[]
    for case in cases:
        if set(case)!={"id","payload"}:raise RuntimeError("SELECTOR_FIELD_HOLD")
        coded=base64.b64decode(case["payload"],validate=True)
        candidates=[decode(coded,k) for k in range(3)]
        histories=[{k:{} for k in range(3)} for _ in range(3)] # raw NLL, AURA NLL, actual raw compute nanoseconds
        ticks=[];start=time.perf_counter_ns()
        for tick in range(51):
            target=start+tick*PERIOD_NS
            remaining=target-time.perf_counter_ns()
            if remaining>0:time.sleep(remaining/1e9)
            actual=time.perf_counter_ns()
            if actual-target>JITTER_NS:
                ticks.append({"tick":tick,"actual_start_ns":actual-start,"skipped":True,"late_ns":actual-target})
                continue
            wall=time.time_ns()
            raw=[];aug=[];raw_ns=[];aura_ns=[];aura_packet=[]
            # Paired computations, same frozen checkpoint and encoded bytes.
            for k,data in enumerate(candidates):
                t=time.perf_counter_ns();r=nll(data);raw_ns.append(time.perf_counter_ns()-t)
                t=time.perf_counter_ns();a,d=aura_score(data);aura_ns.append(time.perf_counter_ns()-t)
                raw.append(r);aug.append(.5*r+.5*a);aura_packet.append(d)
                histories[0][k][tick]=r;histories[1][k][tick]=aug[-1];histories[2][k][tick]=raw_ns[-1]
            t=time.perf_counter_ns();c,ca,cf,cal=gate(histories[0],raw,tick);c_ns=time.perf_counter_ns()-t
            t=time.perf_counter_ns();both,ba,bf,bal=gate(histories[1],aug,tick);b_ns=time.perf_counter_ns()-t
            p=choose(raw)
            latency_descriptors=[] if p is None else [{"own":p,"peer":q,"descriptor":chronos.describe(histories[2],p,q,tick)} for q in range(3) if q!=p]
            ticks.append({"tick":tick,"actual_start_ns":actual-start,"actual_end_ns":time.perf_counter_ns()-start,
                "wall_unix_ns":wall,"skipped":False,"raw_nll":raw,"aura_nll":aug,
                "raw_compute_ns":raw_ns,"aura_extra_compute_ns":aura_ns,"aura_packets":aura_packet,
                "chronos_compute_ns":c_ns,"both_gate_compute_ns":b_ns,
                "chronos_active":ca,"both_active":ba,"chronos_alarm":cal,"both_alarm":bal,
                "chronos_descriptors":cf,"both_descriptors":bf,"latency_descriptors":latency_descriptors,
                "choices":{"native":p,"aura":choose(aug),"chronos":c,"both":both}})
        ep=[endpoint_score(data) for data in candidates]
        all_cases.append({"id":case["id"],"input_bytes":len(coded),
            "payload_sha256":sha(coded),"endpoint_key":max(range(3),key=lambda k:ep[k]),"ticks":ticks})
        print("CASE_COMPLETE",case["id"],sum(not t["skipped"] for t in ticks),flush=True)
    after=preflight(args.checkpoint,expected_sha256=EXPECTED)
    if before!=after:raise RuntimeError("CHECKPOINT_MUTATION_HOLD")
    write(ROOT/"predictions/predictions.json",{"checkpoint_sha256":before,"input_sha256":sha(b),
          "labels_commitment_sha256":cp["labels_sha256"],"aura_blobs":AURA_FILES,"chronos_blob":CHRONOS_BLOB,
          "torch_version":str(torch.__version__),"python_version":sys.version.split()[0],
          "native_training":False,"cases":all_cases})
    print("TEMPORAL_PREDICTIONS_FROZEN",sha((ROOT/"predictions/predictions.json").read_bytes()))

def score(_args):
    ib=(ROOT/"visible/input.json").read_bytes();lb=(ROOT/"sealed/labels.json").read_bytes();pb=(ROOT/"predictions/predictions.json").read_bytes()
    cp=read(ROOT/"visible/commitment.json");L=json.loads(lb);P=json.loads(pb);I=json.loads(ib)
    if not (sha(ib)==cp["input_sha256"]==L["input_sha256"]==P["input_sha256"] and
        sha(lb)==cp["labels_sha256"]==P["labels_commitment_sha256"] and P["checkpoint_sha256"]==EXPECTED):
        raise RuntimeError("COMMITMENT_CHAIN_HOLD")
    inputs={x["id"]:x for x in I["cases"]};labels={x["id"]:x for x in L["labels"]};pred={x["id"]:x for x in P["cases"]}
    if len(inputs)!=12 or set(inputs)!=set(labels) or set(labels)!=set(pred) or [sum(v["key"]==k for v in labels.values()) for k in range(3)]!=[4]*3:raise RuntimeError("COVERAGE_HOLD")
    def empty():return {a:{"correct":0,"wrong":0,"abstain":0,"n":0} for a in ARMS}
    seconds={str(s):empty() for s in range(11)};active=empty();active_ticks=0;all_ticks=0;skipped=0;jitter=[];alarms={"chronos":0,"both":0};timing=[];endpoint=0;cases=[]
    nll_drift={"raw":0.,"aura":0.}
    for ident,e in pred.items():
        coded=base64.b64decode(inputs[ident]["payload"],validate=True);label=labels[ident];key=label["key"]
        if sha(coded)!=e["payload_sha256"] or sha(decode(coded,key))!=label["original_sha256"] or label["original_sha256"]!=label["source"]["excerpt_sha256"]:raise RuntimeError("ORACLE_ROUNDTRIP_HOLD")
        def good(k):return k is not None and sha(decode(coded,k))==label["original_sha256"]
        endpoint+=good(e["endpoint_key"])
        def count(dst,t):
            for a in ARMS:
                q=t["choices"][a];x=dst[a];x["n"]+=1
                x["abstain" if q is None else "correct" if good(q) else "wrong"]+=1
        if [t["tick"] for t in e["ticks"]]!=list(range(51)):raise RuntimeError("TICK_COVERAGE_HOLD")
        head=None
        for t in e["ticks"]:
            k=t["tick"];jitter.append(abs(t["actual_start_ns"]-k*PERIOD_NS))
            if t["skipped"]:skipped+=1;continue
            all_ticks+=1
            if head is None:head=t
            for name,field in [("raw","raw_nll"),("aura","aura_nll")]:
                nll_drift[name]=max(nll_drift[name],max(abs(a-b) for a,b in zip(t[field],head[field])))
            if k%5==0:count(seconds[str(k//5)],t)
            if t["chronos_active"] and t["both_active"]:active_ticks+=1;count(active,t)
            for a in alarms:alarms[a]+=int(t[a+"_alarm"])
            timing.append({"raw_ns":sum(t["raw_compute_ns"]),"aura_extra_ns":sum(t["aura_extra_compute_ns"]),
                           "chronos_ns":t["chronos_compute_ns"],"both_gate_ns":t["both_gate_compute_ns"]})
        ends={}
        for idx in (0,50):
            t=e["ticks"][idx]
            ends[str(idx//5)]={"skipped":t["skipped"],"actual_start_ns":t["actual_start_ns"]}
            if not t["skipped"]:ends[str(idx//5)].update(choices=t["choices"],correct={a:good(t["choices"][a]) for a in ARMS})
        cases.append({"id":ident,"family":label["source"]["repo"],"key":key,"ends":ends,
             "observed_ticks":sum(not t["skipped"] for t in e["ticks"])})
    from statistics import median
    result={"schema":"JANUS/MAGIC_KEY/R2_G67_AURA_CHRONOS_TEMPORAL_READBACK/v1","status":"MEASURED_RESEARCH_ONLY_FULL_R2_HOLD",
        "n_cases":12,"checkpoint_sha256":EXPECTED,"input_sha256":sha(ib),"labels_sha256":sha(lb),"predictions_sha256":sha(pb),
        "manifest_sha256":L["manifest_sha256"],"seconds":seconds,"active_observations":active,"active_ticks":active_ticks,
        "observed_ticks":all_ticks,"skipped_ticks":skipped,"max_start_jitter_ns":max(jitter),
        "max_nll_drift":nll_drift,"alarms":alarms,"median_component_ns":{k:median([t[k] for t in timing]) for k in timing[0]},
        "fixed_identity_correct":4,"random_expected_correct":4,"endpoint_correct":endpoint,"known_key_correct":12,
        "cases":cases,"torch_version":P["torch_version"],"python_version":P["python_version"],
        "aura_blobs":P["aura_blobs"],"chronos_blob":P["chronos_blob"],
        "native_training":False,"promotion":False,"ocean":"HOLD","survive":"UNCHANGED","maat":"UNCHANGED"}
    write(ROOT/"receipt/receipt.json",result)
    print("TEMPORAL_READBACK",json.dumps({k:v for k,v in result.items() if k!="cases"},sort_keys=True))

def main():
    p=argparse.ArgumentParser();m=p.add_subparsers(dest="mode",required=True)
    x=m.add_parser("prepare");x.add_argument("--manifest-url",required=True);x.add_argument("--manifest-sha",required=True)
    x=m.add_parser("select");x.add_argument("--checkpoint",type=Path,required=True);x.add_argument("--aura-dir",type=Path,required=True)
    m.add_parser("score");a=p.parse_args()
    {"prepare":prepare,"select":select,"score":score}[a.mode](a)

if __name__=="__main__":main()
