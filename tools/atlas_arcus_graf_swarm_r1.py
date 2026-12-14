"""Historical JANUS atlas pilot. Frozen base and read-only evaluation."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import torch
from torch.nn import functional as F

from janus_model import train_registry as native
from janus_model.extensions import native_continuity as continuity
from janus_model.extensions.temporal_address import seal, verified, digest
from tools import arcus_elastic_context as arcus
from tools import demiurge_agent_r52a as scout
from tools import nimb_swarm_r2c_successor as swarm

SPEC = json.loads(Path("protocol/ATLAS_ARCUS_GRAF_SWARM_R1.json").read_bytes())
AGENTS = tuple(SPEC["corpora"])
ROOT = Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_ARCUS_GRAF_SWARM_R1")
T = 128
BLOCKS = 96
TTL = 3600
WIDTH = 258
SHAPES = ((T, WIDTH), (T, WIDTH), (T, WIDTH), (T,))
SIZE = (3*T*WIDTH+T)*4


def check(condition, message):
    if not condition:
        raise ValueError(message)


def graf():
    packet = {}
    data = []
    for name, path, blob in SPEC["graf"]["files"]:
        raw = (Path("graf-input") / path).read_bytes()
        check(0 < len(raw) <= 2*1024**2 and
              hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == blob, "GRAF_BLOB")
        packet[name] = json.loads(raw)
        data.append(raw)
    s, r, m = (packet[k+".json"] for k in ("state", "receipt", "model"))
    canonical = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    check(s["last_receipt_sha256"] == swarm.sha(canonical) and s["last_cycle_id"] == r["cycle_id"]
          and r["repository"] == swarm.SOURCE and s["last_final_phase"] == r["final_phase"] == "COMPLETE"
          and r["authority_delta"] == s["authority_delta"] == 0
          and r["native_checkpoint_sha256"] == m["checkpoint_sha256"], "GRAF_BIND")
    check([c["phase"] for c in r["child_runs"]] == ["SENSE","THINK","VERIFY","REMEMBER"]
          and all(c["conclusion"] == "success" for c in r["child_runs"]), "GRAF_PHASES")
    # Uniformly sample the actual packet, including the model history.
    stream = torch.tensor(list(b"\n".join(data)), dtype=torch.long)
    return batches(stream, 32, spread=True)


def batches(stream, count, spread=False):
    total = (len(stream)-1)//T
    check(total >= count, "SHORT_STREAM")
    ix = torch.arange(count)
    if spread:
        ix = ix*(total-1)//(count-1)
    z = stream.unfold(0, T+1, T)[ix]
    return z[:, :-1], z[:, 1:]


def corpus(agent, split):
    streams, meta = scout.build(agent)
    check(all(meta[k] == v for k,v in SPEC["corpora"][agent].items()), "CORPUS")
    return batches(streams[split], BLOCKS), meta["records"]


def front(model, x):
    t = x.shape[1]
    mask = torch.full((t,t), -torch.inf).triu(1)
    h = model.token(x) + model.pos(torch.arange(t))[None]
    first, last = model.blocks.layers
    h = first(h, src_mask=mask)
    q = last.norm1(h)
    return h + last.self_attn(q,q,q,attn_mask=mask,need_weights=False)[0]


def path(model, h, route=None):
    last = model.blocks.layers[-1]
    if route is None:
        z = h
    else:
        z = h[route]
    ff = last.linear2(last.activation(last.linear1(last.norm2(z))))
    if route is None:
        out = h + ff
    else:
        out = h.clone()
        out[route] += ff
    hidden = model.norm(out)
    return model.lm_head(hidden), F.normalize(hidden, dim=-1)


def routing(h, rule):
    first = F.normalize(h[:,::2], dim=-1)
    choice = (first @ rule >= 0) if isinstance(rule, torch.Tensor) else torch.full(
        first.shape[:2], rule == "even", dtype=torch.bool)
    return torch.stack((choice, ~choice), dim=-1).flatten(1)[:,:h.shape[1]]


def losses(logits, y):
    return F.cross_entropy(logits.flatten(0,1), y.flatten(), reduction="none").view_as(y)


def targets(logits, y):
    return F.one_hot(y, WIDTH).float() - logits.softmax(-1)


def learn_router(model, h, logits, y):
    skip = model.lm_head(model.norm(h))
    gain = losses(skip,y) - losses(logits,y)
    # Training may observe both outcomes. Inference reads only the first prefix.
    label = (gain[:,::2]-gain[:,1::2]).flatten()
    x = F.normalize(h[:,::2], dim=-1).reshape(-1,T)
    return torch.linalg.solve(x.T@x + torch.eye(T), x.T@label)


def update(w, momentum, keys, values):
    for k,v in zip(keys, values, strict=True):
        error = v - k@w
        momentum = .8*momentum + .01*(k.T@error)
        w = .999*w + momentum
        check(torch.isfinite(w).all().item(), "MEMORY_NONFINITE")
    return w, momentum


def binding(agent):
    return dict(agent=agent, run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                protocol=digest(SPEC), base=SPEC["checkpoint"], tokens=(BLOCKS+32)*T,
                schema="janus.atlas.memory.peer.r1", authority=False)


def pack(parts):
    check(tuple(tuple(x.shape) for x in parts) == SHAPES, "TENSOR_SET")
    return b"".join(bytes(x.contiguous().view(torch.uint8).flatten().tolist()) for x in parts)


def unpack(raw):
    check(len(raw) == SIZE, "PAYLOAD_LENGTH")
    arr = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    check(torch.isfinite(arr).all().item(), "PAYLOAD_FINITE")
    return list(arr[:-T].reshape(3,T,WIDTH).unbind()) + [arr[-T:]]


def produce(model, agent):
    (x,y), _ = corpus(agent,0)
    h = front(model,x)
    logits, keys = path(model,h)
    rule = learn_router(model,h,logits,y)
    w = torch.zeros(T,WIDTH)
    own, mom = update(w, w.clone(), keys, targets(logits,y))
    gx, gy = graf()
    gl, gk = path(model,front(model,gx))
    final, velocity = update(own,mom,gk,targets(gl,gy))
    check(not torch.equal(own, final), "NO_GRAF_WRITE")
    raw = pack([own,final,velocity,rule])
    check(pack(unpack(raw)) == raw, "LOCAL_ROUNDTRIP")
    # Interleave both halves, then pad to the native NIMB stripe width.
    a,b = (raw[i::2].ljust(swarm.CHUNK,b"\0") for i in range(2))
    shards = [a,b,swarm.xor(a,b)]
    dest = Path("exchange")/agent
    dest.mkdir(parents=True, exist_ok=False)
    for i,piece in enumerate(shards):
        (dest/f"{i}.bin").write_bytes(piece)
    now = int(time.time())
    record = seal(dict(**binding(agent), issued=now, expires=now+TTL, payload=swarm.sha(raw),
                       host=swarm.sha(Path("/proc/sys/kernel/random/boot_id").read_bytes()),
                       shards=[swarm.sha(v) for v in shards], train_blocks=BLOCKS, graf_blocks=32,
                       cpu_s=time.process_time(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    (dest/"record.json").write_text(json.dumps(record,allow_nan=False))


def admit(r, agent, now, seen):
    check(verified(r) and all(r.get(k)==v for k,v in binding(agent).items()), "PEER_BIND")
    check(r["issued"] <= now < r["expires"] == r["issued"]+TTL, "STALE")
    check(agent not in seen, "REPLAY")
    seen.add(agent)


def restore(folder, r, missing):
    pieces = {}
    for i in range(3):
        if i == missing:
            continue
        p = folder/f"{i}.bin"
        check(p.stat().st_size==swarm.CHUNK, "SHARD_SIZE")
        pieces[i] = p.read_bytes()
        check(swarm.sha(pieces[i])==r["shards"][i], "SHARD_HASH")
    pieces[missing] = swarm.xor(*pieces.values())
    check(swarm.sha(pieces[missing])==r["shards"][missing], "PARITY")
    raw = bytearray(SIZE)
    for i in range(2):
        raw[i::2] = pieces[i][:SIZE//2]
    check(swarm.sha(raw)==r["payload"], "OBJECT_HASH")
    return bytes(raw)

def verify_peer(agent, seen):
    folder = Path("exchange")/agent
    r = json.loads((folder/"record.json").read_bytes())
    now = int(time.time())
    admit(r, agent, now, seen)
    for instant, prior, reason in [(now, seen.copy(), "REPLAY"), (r["expires"], set(), "STALE")]:
        try:
            admit(r, agent, instant, prior)
        except ValueError as exc:
            check(str(exc)==reason, "WRONG_REJECTION")
        else:
            raise ValueError("ADMISSION_GAP")
    raw = restore(folder, r, 0)
    for i in (1,2):
        check(restore(folder,r,i)==raw, "PAIR_MISMATCH")
    parts = unpack(raw)
    check(pack(parts)==raw, "RESTORE")
    return r, parts


def examine(model, x, y, parts, shared, bank):
    own, local, _, rule = parts
    gz, gv = bank
    h = front(model,x)
    logits, _ = path(model,h)
    diff = float((logits-model(x)[0]).abs().max())
    check(diff < 1e-4, "DENSE_EQUIVALENCE")
    route = routing(h,rule)
    check((route.sum(1)==T//2).all().item(), "BUDGET")
    sparse = path(model,h,route)[0]
    prefix_max = 0.
    for n in (1, 17, 64, 101, 127):
        ph = front(model,x[:4,:n])
        pr = routing(ph,rule)
        check(torch.equal(route[:4,:n],pr), "PREFIX_CHOICE")
        delta = (path(model,ph,pr)[0]-sparse[:4,:n]).abs().max().item()
        prefix_max = max(delta,prefix_max)
        check(delta<1e-4, "PREFIX_LOGITS")

    def predict(arm):
        z = front(model,x)
        select = None
        if arm in ("even","odd"):
            select = routing(z,arm)
        if arm in ("adaptive","combined"):
            select = routing(z,rule)
        out,k = path(model,z,select)
        if arm == "retrieval":
            out += gv[(k@gz.T).argmax(-1)]
        elif arm in ("own","local","shared","combined"):
            out += k@{"own":own,"local":local,"shared":shared,"combined":shared}[arm]
        return out

    names = ["dense","even","odd","adaptive","retrieval","own","local","shared","combined"]
    metrics = {}
    for arm in names:
        pred = predict(arm)
        check(torch.isfinite(pred).all().item(), "PREDICTION")
        metrics[arm] = dict(nll=losses(pred,y).mean().item(), cpu_ns=[])
    for turn in range(3):
        for arm in names[turn:]+names[:turn]:
            start = time.process_time_ns()
            predict(arm)
            metrics[arm]["cpu_ns"].append(time.process_time_ns()-start)
    for row in metrics.values():
        row["median_cpu_ns"] = sorted(row["cpu_ns"])[1]
    def score(k):
        return metrics[k]["nll"]
    return dict(metrics=metrics, evaluated_tokens=y.numel(), last_ffn_adaptive=int(route.sum()),
                first_fraction=float(route[:,::2].float().mean()), dense_max_error=diff,
                prefix_max_error=prefix_max, prefix_lengths=5,
                routing_gain_vs_best_fixed=min(score("even"),score("odd"))-score("adaptive"),
                graf_gain_vs_own=score("own")-score("local"),
                graf_gain_vs_retrieval=score("retrieval")-score("local"),
                exchange_gain=score("local")-score("shared"),
                combined_gain=score("dense")-score("combined"))


def reduce_peers(model):
    seen, peers, parts = set(), {}, {}
    for a in AGENTS:
        peers[a], parts[a] = verify_peer(a,seen)
    check(len(seen)==len({p["host"] for p in peers.values()})==2, "DISTINCT_WORKERS")
    count = sum(p["tokens"] for p in peers.values())
    shared = sum(parts[a][1]*(peers[a]["tokens"]/count) for a in AGENTS)
    gx,gy = graf()
    gl,gk = path(model,front(model,gx))
    bank = gk.reshape(-1,T)[-512:], targets(gl,gy).reshape(-1,WIDTH)[-512:]
    tests, docs = {}, []
    for a in AGENTS:
        tests[a], records = corpus(a,1)
        docs.extend(records)
    train, held = [{r["clean_sha256"] for r in docs if r["split"]==s} for s in ("train","holdout")]
    check(train and held and not train & held, "LEAKAGE")
    results = {a:examine(model,*tests[a],parts[a],shared,bank) for a in AGENTS}
    check(all(swarm.sha(pack(parts[a])) == peers[a]["payload"] for a in AGENTS), "HOLDOUT_WRITE")
    dest = ROOT/os.environ["GITHUB_RUN_ID"]
    dest.mkdir(parents=True,exist_ok=False)
    for a in AGENTS:
        path_out = dest/(a+".f32")
        path_out.write_bytes(pack(parts[a]))
        check(swarm.sha(path_out.read_bytes())==peers[a]["payload"], "PERSISTENCE")
    result = seal(dict(schema="janus.atlas.arcus_graf_swarm.result.r1", peers=peers, domains=results,
                       protocol=digest(SPEC), run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                       shard_pairs_checked=6, duplicate_and_expiry_rejected=True, distinct_boot_ids=2,
                       payload_bytes_per_peer=SIZE, shard_bytes_per_peer=3*swarm.CHUNK,
                       shared_sha256=swarm.sha(bytes(shared.contiguous().view(torch.uint8).flatten().tolist())),
                       rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       status="HISTORICAL_ABLATION_ONLY", independent_exam=False, authority=False,
                       production_promotion=False, gs_delta=0))
    output = dest/"result.json"
    output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    check(verified(json.loads(output.read_bytes())), "RESULT")
    print("ATLAS_RESULTS", json.dumps(results,sort_keys=True))


@torch.no_grad()
def main(mode):
    check(os.environ["GITHUB_REPOSITORY"]==swarm.SOURCE and os.environ["GITHUB_REF"]=="refs/heads/main"
          and os.environ["GITHUB_RUN_ATTEMPT"]=="1" and mode in (*AGENTS,"reduce"), "SCOPE")
    scout.OUT.mkdir(parents=True,exist_ok=True)
    continuity.configure()
    model,_ = native.load_checkpoint(scout.PARENT,expected_sha256=SPEC["checkpoint"])
    model.eval()
    ctx = model.config.context_length
    plan = arcus.plan_context(ctx, [T]*BLOCKS, attention_pairs=T*T, checkpoint_limit=ctx)
    check(plan["chosen"]==T==ctx and model.config.d_model==T and model.config.vocab_size==WIDTH, "ARCUS")
    if mode == "reduce":
        reduce_peers(model)
    else:
        produce(model,mode)
    check(continuity.filehash(scout.PARENT)==SPEC["checkpoint"], "CHECKPOINT")


if __name__=="__main__":
    main(sys.argv[1])
