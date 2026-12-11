"""Read-only R4.5 pilot. Paired seed replication on one real corpus.
The shadow selector can only reuse completed earlier trials. No promotion.
"""
import copy
import json
import os
from pathlib import Path
from statistics import mean
import torch
from janus_model import train_registry as native
from janus_model.extensions.native_continuity import batch_digest
from tools import tachyon_native_memory_r44 as memory

ARMS = "ABC"
STEPS = 24
ROOT = Path("runtime/corpus")
OUT = Path("runtime/river/paired-r45.json")


def choose(history):
    # Forecast each arm's worst relative regression from its previous four.
    # Fixed regularization; no tuning on the scored seed.
    forecasts = {}
    for arm in ARMS:
        series = [r["arms"][arm]["risk"] for r in history]
        if len(series) < 8:
            forecasts[arm] = mean(series)
        else:
            fit = memory.fit(memory.pairs(series, 1, 0, len(series)), 10.)
            forecasts[arm] = memory.predict(fit, mean(series[-4:]))
    return min(forecasts, key=forecasts.get), forecasts


def train(parent, stream, seed, arm):
    native.seed_everything(seed)
    model = copy.deepcopy(parent).train()
    lr = 0.0003 * (0.92 if arm == "B" else 1.)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 1)
    losses, batches, rates = [], [], []
    for i in range(STEPS):
        # C is a divergence-only proxy for JGPT, with disjoint four-step blocks.
        if arm == "C" and i >= 8 and i % 4 == 0 and mean(losses[-4:]) > mean(losses[-8:-4]):
            opt.param_groups[0]["lr"] *= 0.88
        rates.append(opt.param_groups[0]["lr"])
        x, y = native.batch_from(stream, 12, model.config.context_length, generator)
        batches.append(batch_digest(x, y))
        logits, loss = model(x, y)
        losses.append(native.maat_guarded_step(model, opt, logits, loss, i+1))
    return model, batches, rates


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows, scope, state, _ = memory.read_rows(Path.cwd())
    memory.require(len(rows) >= memory.MIN, "HOLD_HISTORY")
    manifest = json.loads((ROOT/"corpus_manifest.json").read_text())
    contract = native.contract_identity(Path(native.DEFAULT_ANCHOR))
    memory.require(manifest["anchor_is_training_source"] is False and
                   manifest["evaluation_contract_sha256"] == contract["contract_sha256"] == scope[2]
                   and contract["anchor"]["sha256"] == scope[1], "CONTRACT")
    parent, _ = native.load_checkpoint("janus_model/checkpoints/promoted.pt", expected_sha256=scope[0])
    stream = native.tokens(ROOT/"train.txt")
    sets = [native.tokens(ROOT/"holdout.txt"), native.tokens(native.DEFAULT_ANCHOR)]

    @torch.no_grad()
    def evaluate(model):
        return [native.eval_loss(model, data, native.EVAL_BATCHES, native.EVAL_BATCH_SIZE,
                                 int(contract[key]["seed"])) for key, data in zip(("adaptive","anchor"), sets)]

    base = evaluate(parent)
    history = []
    report = dict(schema="janus.tachyon.paired.r45.pilot", commit=os.environ["GITHUB_SHA"],
                  state_sha256=state, parent=scope[0], contract=scope[2], corpus=manifest["source_digest"],
                  base=base, steps=STEPS, trials=history, production_authority=False,
                  gs_delta=0, status="HOLD_SINGLE_CORPUS", warmup=4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for row in rows[-12:]:
        seed = int(row["run_id"]) % (2**31-1)
        memory.require(all(t["seed"] != seed for t in history), "SEED_COLLISION")
        selected, forecast = choose(history) if len(history)>=4 else (None, {})
        print("R45_PRECOMMIT", seed, selected, forecast, flush=True)
        arms = {}
        for arm in ARMS:
            model, batches, rates = train(parent, stream, seed, arm)
            if arm == "A":
                reference = batches
            memory.require(reference == batches, "UNPAIRED")
            a, b = evaluate(model)
            gate = native.promotion_gate(candidate_loss=a, incumbent_loss=base[0],
                                         candidate_anchor_loss=b, incumbent_anchor_loss=base[1])
            arms[arm] = dict(adaptive=a, anchor=b, rates=rates, gate=gate,
                             risk=max(a/base[0]-1, b/base[1]-1))
        history.append(dict(seed=seed, receipt=row["receipt_sha256"], forecasts=forecast,
                            selected=selected, arms=arms, batches=reference))
        OUT.write_text(json.dumps(report, allow_nan=False))
    scored = history[4:]
    scores = {k:mean(t["arms"][t["selected"] if k=="D" else k]["risk"] for t in scored)
              for k in "ABCD"}
    report["mean_worst_relative_regression"] = scores
    report["choices"] = [t["selected"] for t in scored]
    report["gate_passes"] = {k:sum(t["arms"][t["selected"] if k=="D" else k]["gate"]["promote"]
                                for t in scored) for k in "ABCD"}
    OUT.write_text(json.dumps(report, allow_nan=False))
    print("R45_RESULT", scores, report["choices"], report["gate_passes"])


if __name__ == "__main__":
    main()
