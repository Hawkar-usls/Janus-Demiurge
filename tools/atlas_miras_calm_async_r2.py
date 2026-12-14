"""Bounded native pilot. R1 is the only source of inherited memory."""
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

import torch
from tools import atlas_arcus_graf_swarm_r1 as old
from tools.atlas_arcus_graf_swarm_r1 import (
    AGENTS, T, WIDTH, check, continuity, digest, losses, native, scout,
    seal, swarm, verified,
)

SPEC = json.loads(Path("protocol/ATLAS_MIRAS_CALM_ASYNC_R2.json").read_bytes())
ROOT = Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_MIRAS_CALM_ASYNC_R2")
RUN = os.environ["GITHUB_RUN_ID"]
COMMIT = os.environ["GITHUB_SHA"]
PARENT = old.ROOT / SPEC["parent_run"]
TMP = Path("runtime/atlas-miras")
TTL = 1200


def read(path):
    item = json.loads(path.read_bytes())
    check(verified(item) and item["authority"] is False, "SEAL")
    return item


def save(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(seal(dict(**fields, authority=False)), f, sort_keys=True, allow_nan=False, indent=2)
    return read(path)


def parent(a):
    receipt = read(PARENT/"result.json")
    record = receipt["peers"][a]
    data = (PARENT/(a+".f32")).read_bytes()
    check(receipt["sha256"] == SPEC["parent_seal"] and receipt["run"] == SPEC["parent_run"]
          and receipt["protocol"] == digest(old.SPEC) and verified(record)
          and record["base"] == SPEC["checkpoint"] and record["agent"] == a
          and swarm.sha(data) == record["payload"], "ANCESTRY")
    return old.unpack(data), record["payload"]


def raw(tensor):
    return bytes(tensor.contiguous().view(torch.uint8).flatten().tolist())


def peer(a):
    return next(n for n in AGENTS if n != a)


def binding(a, kind):
    return dict(sender=a, recipient=peer(a), kind=kind, run=RUN, commit=COMMIT,
                protocol=digest(SPEC), base=SPEC["checkpoint"], source=SPEC["parent_seal"])


def send(a, kind, **fields):
    now = int(time.time())
    return save(TMP/kind/"record.json", **binding(a,kind), issued=now,
                expires=now+TTL, host=swarm.sha(Path("/proc/sys/kernel/random/boot_id").read_bytes()), **fields)


def accept(r, a, kind, seen, now):
    check(verified(r) and r["authority"] is False and
          all(r.get(k) == v for k,v in binding(a,kind).items()), "BIND")
    check(r["issued"] <= now+5 and now < r["expires"] == r["issued"]+TTL, "EXPIRED")
    check(r["sha256"] not in seen, "REPLAY")
    seen.add(r["sha256"])


def receive(a, kind):
    r = read(TMP/("in-"+kind)/"record.json")
    seen = set()
    now = int(time.time())
    accept(r, peer(a), kind, seen, now)
    for t,s,reason in [(now,seen,"REPLAY"), (r["expires"],set(),"EXPIRED")]:
        try:
            accept(r, peer(a), kind, s, t)
        except ValueError as exc:
            check(str(exc)==reason, "REJECTION")
        else:
            raise ValueError("ADMISSION")
    return r


def cols(groups):
    check(len(groups)==len(set(groups))==4 and
          all(type(i) is int and 0 <= i < 16 for i in groups), "GROUPS")
    return [i*16+j for i in groups for j in range(16)]


def windows(agent):
    streams, meta = scout.build(agent)
    check(all(meta[k]==v for k,v in SPEC["corpora"][agent].items()), "CORPUS")
    rows = meta["records"]
    train, held = old.batches(streams[0],176), old.batches(streams[1],144)
    return train, held, rows


def cut(pair, start, end):
    return tuple(t[start:end] for t in pair)


def observe(model, pair):
    x,y = pair
    h = old.front(model,x)
    z,k = old.path(model,h)
    return h,z,k,y


def robust(w, k, v):
    velocity = torch.zeros_like(w)
    for key, value in zip(k,v,strict=True):
        error = value - key@w
        decay = .001*error.norm(dim=1).mean().clamp(0,1)
        velocity = .8*velocity + .01*(key.T@error.clamp(-.25,.25))
        w = (1-decay)*w + velocity
    return w


def fit(model, train, initial):
    out = {"inherited":initial}
    for domain, pair in [("private",cut(train,96,128)), ("graf",old.graf())]:
        _,z,k,y = observe(model,pair)
        v = old.targets(z,y)
        check(k.shape == (32,T,T), "WRITE_BUDGET")
        out[domain] = old.update(initial,torch.zeros_like(initial),k,v)[0]
        out[domain+"_huber"] = robust(initial,k,v)
    check(all(torch.isfinite(w).all().item() for w in out.values()), "WRITES")
    return out


def request(model,a):
    train,_,_ = windows(a)
    (initial,_,_,rule), src = parent(a)
    weights = fit(model,train,initial)
    payload = old.pack([weights[k] for k in ("private","private_huber","graf_huber")]+[rule])
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP/"candidate.f32").write_bytes(payload)
    _,z,k,y = observe(model,cut(train,128,144))
    err = losses(z+k@weights["private"],y)
    need = [float(err[(y//16)==i].sum()) for i in range(16)]
    groups = sorted(range(16), key=lambda i:(-need[i],i))[:4]
    send(a,"request", groups=groups, parent=src, candidate=swarm.sha(payload),
         written_tokens_per_arm=32*T, request_tokens=y.numel())


def answer(a):
    r = receive(a,"request")
    own = read(TMP/"request"/"record.json")
    check(r["host"] != own["host"] and r["parent"]==parent(peer(a))[1], "ORIGIN")
    payload = (TMP/"candidate.f32").read_bytes()
    check(swarm.sha(payload)==own["candidate"], "STATE")
    portion = raw(old.unpack(payload)[0][:,cols(r["groups"])])
    send(a,"reply", request=r["sha256"], groups=r["groups"], candidate=own["candidate"],
         data_sha256=swarm.sha(portion), data_bytes=len(portion))
    (TMP/"reply"/"part.f32").write_bytes(portion)


def blend(a, w, req):
    if not (TMP/"in-reply"/"record.json").exists():
        return w.clone(), None
    r = receive(a,"reply")
    data = (TMP/"in-reply"/"part.f32").read_bytes()
    check(r["request"]==req["sha256"] and r["groups"]==req["groups"]
          and r["host"]!=req["host"] and r["data_sha256"]==swarm.sha(data)
          and len(data)==r["data_bytes"]==T*64*4, "RESPONSE")
    v = torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(T,64)
    check(torch.isfinite(v).all().item(), "VALUES")
    result = w.clone()
    ids = cols(req["groups"])
    result[:,ids] = .5*(w[:,ids]+v)
    return result,r


def gap(z):
    p = z.softmax(-1).topk(2).values
    return p[:,:,0]-p[:,:,1]


def calibrate(model, cal, w, mixed):
    x,y = cal
    h,z,k,_ = observe(model,cal)
    early = model.lm_head(model.norm(h))
    confidence = gap(early)
    delta = losses(early,y)-losses(z,y)
    disagree = (early.argmax(-1)!=z.argmax(-1)).float()
    choices = []
    for t in [2.,.99,.95,.9,.8,.7,.6,.5,.4,.3,.2,.1,.05,0.]:
        mask = confidence>=t
        cost = float((delta*mask).mean())
        mismatch = float((disagree*mask).mean())
        if cost<=.002 and mismatch<=.005:
            choices.append((int(mask.sum()),t,cost,mismatch))
    count,t,cost,mismatch = max(choices)
    improvement = losses(z+k@w,y)-losses(z+k@mixed,y)
    buckets = x//16
    gates = []
    for i in range(17):
        selected = buckets==i
        gates.append(int(selected.sum())>=32 and float(improvement[selected].mean())>0)
    return dict(threshold=t, train_skip=count, train_nll_cost=cost, train_disagree=mismatch,
                fraction=count/y.numel(), gates=gates)


def decide(model,h,policy,mode):
    if mode=="fixed":
        # Deterministic online cadence chosen on calibration only.
        n = torch.arange(h.shape[1])
        f = policy["fraction"]
        skip = ((n+1)*f).floor()>(n*f).floor()
        return skip[None].expand(h.shape[0],-1)
    if mode=="calm" and policy["threshold"]>1:
        return None
    threshold = policy["threshold"] if mode=="calm" else .5
    return gap(model.lm_head(model.norm(h)))>=threshold


def forward(model,x,policy,mode):
    h = old.front(model,x)
    skip = None if mode=="dense" else decide(model,h,policy,mode)
    if skip is None:
        return (*old.path(model,h), torch.zeros_like(x,dtype=torch.bool))
    return (*old.path(model,h,~skip),skip)


def borrow(x,z,k,w,mixed,policy):
    use = torch.tensor(policy["gates"],dtype=torch.bool)[x//16]
    return z+torch.where(use[:,:,None],k@mixed,k@w),use


def nll(z,y):
    check(torch.isfinite(z).all().item(), "NONFINITE")
    return float(losses(z,y).mean())


def compare(model,pair,weights,mixed,policy):
    x,y = pair
    z,k,_ = forward(model,x,policy,"dense")
    scores = {name:nll(z+k@matrix,y) for name,matrix in weights.items()}
    scores["dense"] = nll(z,y)
    scores["partial"] = nll(z+k@mixed,y)
    selective,use = borrow(x,z,k,weights["private"],mixed,policy)
    scores["selective"] = nll(selective,y)
    cz,ck,_ = forward(model,x,policy,"calm")
    scores["combined"] = nll(borrow(x,cz,ck,weights["private"],mixed,policy)[0],y)
    return dict(nll=scores, tokens=y.numel(), consulted=int(use.sum()),
                changed=int(((selective-(z+k@weights["private"])).abs().amax(-1)>1e-7).sum()))

def benchmark(model,pair,policy):
    x,y = pair
    modes = ["dense","fixed","forced","calm"]
    base = forward(model,x,policy,"dense")[0]
    check((base-model(x)[0]).abs().max().item()<1e-4, "DENSE")
    records = {}
    for mode in modes:
        pred,_,skip = forward(model,x,policy,mode)
        records[mode] = dict(nll=nll(pred,y), bypass=int(skip.sum()), cpu_ns=[],
                             disagreement=float((pred.argmax(-1)!=base.argmax(-1)).float().mean()))
        if mode=="calm":
            for n in (1,17,64,101,127):
                p,_,s = forward(model,x[:4,:n],policy,mode)
                check(torch.equal(skip[:4,:n],s) and
                      float((p-pred[:4,:n]).abs().max())<1e-4, "PREFIX")
    for turn in range(5):
        offset = turn%len(modes)
        for mode in modes[offset:]+modes[:offset]:
            start = time.process_time_ns()
            forward(model,x,policy,mode)
            records[mode]["cpu_ns"].append(time.process_time_ns()-start)
    for row in records.values():
        row["median_cpu_ns"] = statistics.median(row["cpu_ns"])
    return records


def evaluate(model,a):
    req = read(TMP/"request"/"record.json")
    train,held,_ = windows(a)
    (initial,_,_,rule), src = parent(a)
    weights = fit(model,train,initial)
    w = weights["private"]
    mix,reply = blend(a,w,req)
    policy = calibrate(model,cut(train,144,176),w,mix)
    dest = TMP/"evidence"
    dest.mkdir(parents=True,exist_ok=False)
    locked = save(dest/"policy.json", request=req, response=reply, policy=policy,
                  mixed_sha256=swarm.sha(raw(mix)), parent=src, locked_ns=time.time_ns())
    early = compare(model,cut(train,0,16),weights,mix,policy)
    tests = cut(held,96,144)
    result = compare(model,tests,weights,mix,policy)
    times = benchmark(model,tests,policy)
    payload = old.pack([w,weights["private_huber"],weights["graf_huber"],rule])
    check(swarm.sha(payload)==req["candidate"] and src==parent(a)[1]
          and swarm.sha(raw(mix))==locked["mixed_sha256"], "FROZEN")
    (dest/"candidate.f32").write_bytes(payload)
    save(dest/"scores.json", agent=a, locked=locked["sha256"], retention=early,
         held=result, routing=times, reply_verified=reply is not None,
         latency_ns=locked["locked_ns"]-req["issued"]*10**9,
         prefix_lengths=5, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         receipt_status="REPLY" if reply else "LOCAL_ONLY", replay_and_expiry_checked=bool(reply))
    print("R2_SCORES",a,result,times["calm"])


def audit(model):
    out = ROOT/RUN
    out.mkdir(parents=True,exist_ok=False)
    packets, matrices, answers = {},{},{}
    records = []
    for a in AGENTS:
        folder = Path("incoming")/("evidence-"+a)
        lock = read(folder/"policy.json")
        s = read(folder/"scores.json")
        data = (folder/"candidate.f32").read_bytes()
        req = lock["request"]
        check(s["agent"]==a and s["locked"]==lock["sha256"] and verified(req)
              and all(req[k]==v for k,v in binding(a,"request").items())
              and lock["parent"]==req["parent"]==parent(a)[1]
              and swarm.sha(data)==req["candidate"], "AUDIT_BIND")
        packets[a] = (lock,s)
        matrices[a] = old.unpack(data)[0]
        (out/(a+".f32")).write_bytes(data)
    hosts = {lock["request"]["host"] for lock,s in packets.values()}
    check(len(hosts)==2, "HOSTS")
    for a in AGENTS:
        lock,s = packets[a]
        req = lock["request"]
        response = lock["response"]
        other = packets[peer(a)][0]["request"]
        w,donor = matrices[a],matrices[peer(a)]
        mixed = w.clone()
        if response:
            columns = cols(req["groups"])
            check(verified(response) and response["candidate"]==other["candidate"]
                  and response["host"]==other["host"] and response["request"]==req["sha256"]
                  and response["data_sha256"]==swarm.sha(raw(donor[:,columns])), "DONOR")
            mixed[:,columns] = .5*(w[:,columns]+donor[:,columns])
        check(swarm.sha(raw(mixed))==lock["mixed_sha256"], "MIX_HASH")
        train, held, rows = windows(a)
        records.extend(rows)
        tests = cut(held,96,144)
        _,z,k,y = observe(model,tests)
        private = nll(z+k@w,y)
        avg = nll(z+k@((w+donor)*.5),y)
        selective = nll(borrow(tests[0],z,k,w,mixed,lock["policy"])[0],y)
        check(abs(private-s["held"]["nll"]["private"])<1e-5 and
              abs(selective-s["held"]["nll"]["selective"])<1e-5, "AUDIT_REPLAY")
        prior = {swarm.sha(raw(v)) for v in torch.cat((train[1],held[1][:96],old.graf()[1]))}
        repeated = [i for i,v in enumerate(y) if swarm.sha(raw(v)) in prior]
        answers[a] = dict(policy=lock, scores=s, full_mean_nll=avg, offline_selective_nll=selective,
                          offline_private_nll=private, repeated_target_blocks=repeated)
    hashes = [{row["clean_sha256"] for row in records if row["split"]==s} for s in ("train","holdout")]
    check(hashes[0] and hashes[1] and not hashes[0]&hashes[1], "EXACT_DOCUMENT_OVERLAP")
    count = sum(s["reply_verified"] for lock,s in packets.values())
    save(out/"result.json", schema="janus.atlas.miras_calm_async.r2.result", run=RUN, commit=COMMIT,
         parent=SPEC["parent_seal"], protocol=digest(SPEC), domains=answers,
         verified_replies=count, distinct_boot_ids=len(hosts), full_payload_bytes=T*WIDTH*4,
         status="HISTORICAL_COMPLETE" if count==2 else "ASYNC_PARTIAL_HOLD",
         production_promotion=False, independent_exam=False, gs_delta=0)
    for a in AGENTS:
        check(swarm.sha((out/(a+".f32")).read_bytes())==packets[a][0]["request"]["candidate"], "READBACK")


@torch.no_grad()
def main(mode,a=None):
    check(os.environ["GITHUB_REPOSITORY"]==swarm.SOURCE and os.environ["GITHUB_REF"]=="refs/heads/main"
          and os.environ["GITHUB_RUN_ATTEMPT"]=="1" and (a in AGENTS or mode=="audit"), "SCOPE")
    check(SPEC["checkpoint"]==old.SPEC["checkpoint"] and SPEC["corpora"]==old.SPEC["corpora"], "SPEC")
    scout.OUT.mkdir(parents=True,exist_ok=True)
    continuity.configure()
    if mode=="answer":
        answer(a)
        return
    model,_ = native.load_checkpoint(scout.PARENT,expected_sha256=SPEC["checkpoint"])
    model.eval()
    plan = old.arcus.plan_context(T,[T]*48,attention_pairs=T*T,checkpoint_limit=model.config.context_length)
    check(plan["chosen"]==T==model.config.context_length, "CONTEXT")
    if mode=="audit":
        audit(model)
    elif mode=="request":
        request(model,a)
    elif mode=="evaluate":
        evaluate(model,a)
    else:
        raise ValueError("MODE")
    check(continuity.filehash(scout.PARENT)==SPEC["checkpoint"], "BASE")


if __name__=="__main__":
    main(*sys.argv[1:])
