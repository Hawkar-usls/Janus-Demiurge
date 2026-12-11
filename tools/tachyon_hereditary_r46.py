"""R4.6 frozen cross-run policy, shadow probes only. No checkpoint export."""
import json, os, sys, copy, statistics, subprocess
from pathlib import Path
import torch
from janus_model import corpus, train_registry as n
from janus_model.extensions.nimb_river_custody import canonical, digest, only, require
from janus_model.extensions.native_continuity import batch_digest
from tools.tachyon_paired_r45 import choose, STEPS
from tools.tachyon_native_memory_r44 import sha, read_rows

OUT = Path("runtime/r46")
REG = Path("runtime/meta-registry")
PARENT = Path("janus_model/checkpoints/promoted.pt")
ARMS = "ABCL"


def freeze():
    old = Path("runtime/prior")
    prior = json.loads(only(old,"paired-r45.json").read_bytes())
    manifest = json.loads(only(old,"corpus_manifest.json").read_bytes())
    _, scope, _, _ = read_rows(Path.cwd())
    require(prior["commit"] == "31d32749ed9966feacf4afb1702bb412f7543f9b" and
            prior["schema"] == "janus.tachyon.paired.r45.pilot" and
            prior["corpus"] == manifest["source_digest"] and
            prior["parent"] == scope[0] == sha(PARENT.read_bytes()) and
            prior["contract"] == scope[2] and prior["steps"] == STEPS, "PRIOR_SCOPE")
    history = prior["trials"]
    require(len(history)==len({t["seed"] for t in history})==12, "HISTORY")
    for t in history:
        for k in "ABC":
            arm = t["arms"][k]
            require(arm["risk"] == max(arm[key]/prior["base"][i]-1
                    for i,key in enumerate(("adaptive","anchor"))), "RISK")
    best, forecasts = choose(history)
    decision = best if forecasts[best]<0 and all(t["arms"][best]["gate"]["promote"]
                                               for t in history[-4:]) else "KEEP"
    policy = dict(prior_run=48875776493, prior=digest(prior), parent=scope[0],
                  contract=scope[2], forecasts=forecasts, best=best, decision=decision,
                  exclude_hash=sorted({r["sha256"] for r in manifest["records"]}),
                  exclude_path=sorted({r["path"] for r in manifest["records"]}),
                  commit=os.environ["GITHUB_SHA"], run=os.environ["GITHUB_RUN_ID"])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"policy.json").write_bytes(canonical(policy))
    print("R46_FREEZE", decision, best, forecasts, flush=True)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:
        print("seal="+digest(policy),file=f)


def streams(policy, shard):
    # Registry records only. Exclude old paths and content before sampling.
    blocked, paths = set(policy["exclude_hash"]), set(policy["exclude_path"])
    buckets = [bytearray(),bytearray()]
    ids = [[],[]]
    caps = (600000,120000)
    for p in corpus.iter_source_files(REG):
        rel = p.relative_to(REG).as_posix()
        if p.is_symlink() or rel in paths or p.stat().st_size>2_000_000:
            continue
        raw = p.read_bytes()
        h = sha(raw)
        if h in blocked or int(h[8:10],16)%2 != shard:
            continue
        idx = int(int(h[:8],16)%10==0)
        remaining = caps[idx]-len(buckets[idx])
        if remaining<=0 or not raw:
            continue
        clean = corpus.scrub(raw.decode("utf-8",errors="replace"))
        envelope = f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={h} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{clean}\n</JANUS_REGISTRY_RECORD>\n'
        buckets[idx].extend(envelope.encode()[:remaining])
        ids[idx].append(h)
        blocked.add(h)
        if all(len(b)==c for b,c in zip(buckets,caps)):
            break
    result = []
    for i,b in enumerate(buckets):
        require(len(b)>=(50000,10000)[i],"HOLD_SMALL_CORPUS")
        path = Path(f"runtime/probe-{shard}-{i}.txt")
        path.write_bytes(b)
        result.append(n.tokens(path))
    return result, ids, [sha(b) for b in buckets]


def probe():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    policy = json.loads((OUT/"policy.json").read_bytes())
    require(digest(policy)==os.environ["SEAL"] and policy["commit"]==os.environ["GITHUB_SHA"]
            and policy["run"]==os.environ["GITHUB_RUN_ID"],"POLICY_SEAL")
    parent,_ = n.load_checkpoint(PARENT,expected_sha256=policy["parent"])
    contract = n.contract_identity(Path(n.DEFAULT_ANCHOR))
    require(contract["contract_sha256"]==policy["contract"],"CONTRACT")
    anchor = n.tokens(n.DEFAULT_ANCHOR)
    results = []
    for shard in range(2):
        (train,hold), ids, hashes = streams(policy,shard)
        @torch.no_grad()
        def evaluate(model):
            return [n.eval_loss(model,s,n.EVAL_BATCHES,n.EVAL_BATCH_SIZE,seed)
                    for s,seed in [(hold,int(contract["adaptive"]["seed"])),
                                   (anchor,int(contract["anchor"]["seed"])),(train,19317)]]
        base = evaluate(parent)
        trials = []
        for seed in [46001,46002,46003]:
            arms = {}
            for k in ARMS:
                n.seed_everything(seed)
                model = copy.deepcopy(parent).train()
                g = torch.Generator().manual_seed(seed+1)
                lr = 0.0003*dict(A=1,B=.92,C=1,L=.1)[k]
                opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
                losses, batches, rates = [], [], []
                for i in range(STEPS):
                    if k=="C" and i>=8 and i%4==0 and statistics.mean(losses[-4:])>statistics.mean(losses[-8:-4]):
                        opt.param_groups[0]["lr"] *= .88
                    rates.append(opt.param_groups[0]["lr"])
                    x,y = n.batch_from(train,12,model.config.context_length,g)
                    batches.append(batch_digest(x,y))
                    logits,loss = model(x,y)
                    losses.append(n.maat_guarded_step(model,opt,logits,loss,i+1))
                if k=="A":
                    reference = batches
                require(batches==reference,"BATCH_MISMATCH")
                values = evaluate(model)
                delta = [v/b-1 for v,b in zip(values,base)]
                gate = n.promotion_gate(candidate_loss=values[0],incumbent_loss=base[0],
                            candidate_anchor_loss=values[1],incumbent_anchor_loss=base[1])
                arms[k] = dict(values=values,delta=delta,rates=rates,gate=gate)
            trials.append(dict(seed=seed,arms=arms,batches=reference))
        summary = {k:dict(delta=[statistics.mean(t["arms"][k]["delta"][i] for t in trials)
                                  for i in range(3)],
                          passes=sum(t["arms"][k]["gate"]["promote"] for t in trials),
                          worse_both=sum(min(t["arms"][k]["delta"][:2])>0 for t in trials))
                   for k in ARMS}
        print("R46_SHARD",shard,json.dumps(summary),flush=True)
        results.append(dict(ids=ids,hashes=hashes,base=base,trials=trials,summary=summary))
    require(not set(sum(results[0]["ids"],[])).intersection(sum(results[1]["ids"],[])),"OVERLAP")
    report = dict(schema="janus.river.r46",policy=digest(policy),registry=subprocess.check_output(
        ["git","-C",str(REG),"rev-parse","HEAD"],text=True).strip(),shards=results,
        order=["adaptive","anchor","train"],decision=policy["decision"],production_authority=False,gs_delta=0)
    (OUT/"report.json").write_bytes(canonical(report))
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:
        print("seal="+digest(report),file=f)


if __name__=="__main__":
    {"freeze":freeze,"probe":probe}[sys.argv[1]]()
