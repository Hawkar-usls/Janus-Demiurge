"""Context evolution R1: isolated native-weight candidate; never promotes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from janus_model.model import JanusModelConfig, JanusTinyTransformer
from janus_model.train_registry import batch_from, load_checkpoint, save_checkpoint, tokens
from janus_model.checkpoint_admission import PROMOTED, checked_config, sha256_file

# Resource/security boundary in existing checkpoint admission, not a roadmap ceiling.
MAX_CONTEXT = 8192

def next_context(current):
    if type(current) is not int or current < 32 or current >= MAX_CONTEXT:
        raise ValueError("CONTEXT_RESOURCE_REVIEW_REQUIRED")
    return min(current * 2, MAX_CONTEXT)

def expand(base):
    old = base.config.context_length
    new = next_context(old)
    cfg = JanusModelConfig.from_dict(checked_config({**base.config.to_dict(), "context_length": new}))
    candidate = JanusTinyTransformer(cfg)
    state = candidate.state_dict()
    with torch.no_grad():
        for k, v in base.state_dict().items():
            if k == "pos.weight":
                state[k][:old].copy_(v)
                # A seed, not a trained positional extrapolation.
                state[k][old:].copy_(v[torch.arange(new-old) % old])
            else:
                state[k].copy_(v)
    candidate.load_state_dict(state, strict=True)
    return candidate

@torch.no_grad()
def score(base, candidate, stream, seed=21481, batches=24):
    """Compare identical final next-token targets, not unequal whole-window losses."""
    base.eval()
    candidate.eval()
    short = base.config.context_length
    long = candidate.config.context_length
    g = torch.Generator().manual_seed(seed)
    results = [0., 0., 0.]
    short_delta = 0.
    for _ in range(batches):
        x, y = batch_from(stream, 2, long, g)
        sx, sy = x[:, -short:], y[:, -short:]
        b, _ = base(sx)
        c, _ = candidate(sx)
        l, _ = candidate(x)
        def nll(logits):
            return float(F.cross_entropy(logits[:, -16:].reshape(-1, logits.shape[-1]), y[:, -16:].reshape(-1)))
        results[0] += nll(b)
        results[1] += nll(c)
        results[2] += nll(l)
        short_delta += float(F.cross_entropy(c.flatten(0,1), sy.flatten()) - F.cross_entropy(b.flatten(0,1), sy.flatten()))
    return {"incumbent_tail_nll": results[0]/batches, "candidate_tail_nll": results[1]/batches,
            "candidate_full_nll": results[2]/batches, "short_replay_delta_nll": short_delta/batches,
            "heldout_batches": batches, "target_tokens_per_batch": 32}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()
    if not 1 <= args.steps <= 240 or args.out.exists():
        raise ValueError("BOUNDED_NEW_EXPERIMENT_REQUIRED")
    if args.train.resolve() == args.holdout.resolve() or sha256_file(args.train) == sha256_file(args.holdout):
        raise ValueError("HOLDOUT_NOT_SEPARATE")
    torch.set_num_threads(2)
    torch.manual_seed(39891)
    parent_sha = sha256_file(PROMOTED)
    base, _ = load_checkpoint(PROMOTED, expected_sha256=parent_sha)
    candidate = expand(base)
    old, new = base.config.context_length, candidate.config.context_length
    train, heldout = tokens(args.train), tokens(args.holdout)
    # Stop before large allocations; longer stages require explicit CPU capacity review.
    if new > 1024:
        raise RuntimeError("R1_CPU_PROFILE_REVIEW_REQUIRED")
    before = score(base, candidate, heldout)
    g = torch.Generator().manual_seed(12931)
    opt = torch.optim.AdamW(candidate.parameters(), lr=1e-4)
    candidate.train()
    for step in range(args.steps):
        length = old if step % 2 == 0 else new
        x, y = batch_from(train, 2, length, g)
        opt.zero_grad(set_to_none=True)
        _, loss = candidate(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("NONFINITE_LOSS")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    after = score(base, candidate, heldout)
    finite = all(bool(torch.isfinite(t).all()) for t in candidate.state_dict().values())
    passed = (finite and all(math.isfinite(v) for v in after.values())
              and after["short_replay_delta_nll"] <= 0.03
              and after["candidate_full_nll"] < after["incumbent_tail_nll"]
              and after["candidate_full_nll"] < after["candidate_tail_nll"] - 0.01)
    if sha256_file(PROMOTED) != parent_sha:
        raise RuntimeError("PARENT_CHANGED")
    args.out.mkdir(parents=True)
    receipt = {"schema":"janus.context_evolution.r1", "parent_sha256":parent_sha,
               "old_context":old, "candidate_context":new, "steps":args.steps,
               "train_sha256":sha256_file(args.train), "holdout_sha256":sha256_file(args.holdout),
               "before":before, "after":after, "finite":finite,
               "status":"NLL_SCREEN_PASS_REQUIRES_INDEPENDENT_EXAM" if passed else "HOLD",
               "promoted":False, "semantic_long_context_verified":False}
    if finite:
        path = args.out / "candidate.pt"
        save_checkpoint(path, candidate, {"parent_sha256":parent_sha, "context_evolution":"R1_SHADOW"})
        receipt["candidate_sha256"] = sha256_file(path)
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    print(json.dumps(receipt, sort_keys=True))

if __name__ == "__main__":
    main()
