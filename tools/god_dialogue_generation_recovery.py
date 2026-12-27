"""One frozen native checkpoint; bounded real decoding comparisons. No gradients."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint, sha256_file
from janus_model.god_dialogue_continuity import load_history
from janus_model.god_dialogue_evidence import canonical, sha
from janus_model.god_dialogue_output_quality import screen
from tools.temporal_adaptive_context_r311u import BUDGETS
from tools.god_dialogue_context_budget import plan_context, cycle_decision

SEED=20260901
MAX_NEW=120

def weights_digest(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(canonical([name,str(t.dtype),list(t.shape)]))
        h.update(bytes(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()

@torch.no_grad()
def decode(model, prefix, policy, budget):
    model.eval()
    torch.manual_seed(SEED)
    if policy in ("sliding_baseline", "sliding_greedy"):
        if budget != model.config.context_length:
            raise ValueError("BASELINE_WINDOW_MISMATCH")
        out=model.generate(torch.tensor([prefix],dtype=torch.long), max_new_tokens=MAX_NEW,
                           temperature=.75, top_k=40 if policy=="sliding_baseline" else 1)[0].tolist()
        return out[len(prefix):], False
    if policy != "pinned_history":
        raise ValueError("DECODER_POLICY_UNKNOWN")
    generated=[]
    tail=budget-len(prefix)
    if tail < 20:
        raise ValueError("PINNED_PREFIX_OVERFLOW")
    for _ in range(MAX_NEW):
        ids=prefix+generated[-tail:]
        if len(ids)>budget or ids[:len(prefix)]!=prefix:
            raise ValueError("PINNED_CONTEXT_EVICTION")
        logits,_=model(torch.tensor([ids],dtype=torch.long))
        logits=logits[:,-1,:]/.75
        v,_=torch.topk(logits,min(40,logits.size(-1)))
        logits=torch.where(logits<v[:,[-1]],torch.full_like(logits,float("-inf")),logits)
        token=int(torch.multinomial(torch.softmax(logits,dim=-1),1).item())
        generated.append(token)
        if token==ByteTokenizer.EOS:
            break
    return generated, True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--registry-head",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_text())
    path=Path("janus_model/checkpoints/promoted.pt")
    checkpoint=state["checkpoint_sha256"]
    if sha256_file(path)!=checkpoint:
        raise ValueError("DIAGNOSTIC_CHECKPOINT_MISMATCH")
    model,_=load_checkpoint(path,expected_sha256=checkpoint)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    torch.set_num_threads(2)
    history=load_history(a.registry/"EYE/generated/GOD_DIALOGUES/reflection-raw")
    plan=plan_context(history, model.config.context_length, BUDGETS)
    prefix=ByteTokenizer.encode(plan["packed"],bos=True)
    if len(prefix)!=plan["prefix_tokens"]:
        raise ValueError("DIAGNOSTIC_TOKEN_COUNT_MISMATCH")
    before=weights_digest(model)
    rows=[]
    for policy in ("sliding_baseline","sliding_greedy","pinned_history"):
        if policy.startswith("sliding") and plan["budget"]!=model.config.context_length:
            raise ValueError("DIAGNOSTIC_BASELINE_WINDOW_MISMATCH")
        generated,preserved=decode(model,prefix,policy,plan["budget"])
        text=ByteTokenizer.decode(prefix+generated)+"\n"
        quality=screen(text,plan["prompt"],str(os.environ["GITHUB_RUN_ID"]))
        rows.append({"policy":policy,"seed":SEED,"max_new_tokens":MAX_NEW,
                     "native_generated_token_ids":generated,"native_printed_output":text,
                     "source_output_sha256":sha(text.encode("utf-8")),
                     "prefix_pinned_every_step":preserved,"quality":quality})
    after=weights_digest(model)
    if before!=after or sha256_file(path)!=checkpoint or any(p.grad is not None for p in model.parameters()):
        raise ValueError("DIAGNOSTIC_MODEL_MUTATED")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report={"schema":"janus.god_dialogue.generation_recovery_probe.v1",
            "workflow_run_id":str(os.environ["GITHUB_RUN_ID"]), "registry_head":a.registry_head,
            "checkpoint_sha256":checkpoint,"context_length":model.config.context_length,
            "weights_before_sha256":before,"weights_after_sha256":after,"gradient_updates":0,
            "training_allowed":False,"promotion_allowed":False,
            "native_model_only":True,"context_plan":plan,"results":rows,"decision":cycle_decision(rows),
            "scope":"Three actual decoding policies on the same distinct condensed follow-up; heuristic only, not general language recovery or MAAT."}
    report["report_sha256"]=sha(canonical(report))
    with a.out.open("xb") as h:
        h.write(canonical(report)+b"\n")
    print("DIALOGUE_RECOVERY_PROBE",report["report_sha256"],report["decision"]["status"],
          [(r["policy"],r["quality"]["status"],r["quality"]["word_count"]) for r in rows])

if __name__=="__main__":
    main()
