"""Frozen G66 Quicknet binary next-token diagnostic; no future outcomes accessed."""
import hashlib,json,os
from pathlib import Path
import torch
from tools import janus_r3s_frozen_prefix_exam as s
from janus_model.extensions import generation67_proof as g67
from tools import registry_assimilation_r1 as custody
from janus_model import train_registry as native
from tools.future_entropy_candidate_grant_r1 import CHAIN,GENESIS

def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def main():
    assert os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("GITHUB_REF")=="refs/heads/main"
    path=Path("runtime/future-entropy/rounds.json")
    obj=json.loads(path.read_text());p=obj["payload"]
    assert sha(canonical(p))==obj["sha256"]
    rounds=p["target_rounds"]
    assert len(rounds)==128 and all(rounds[i]-rounds[i-1]==20 for i in range(1,128))
    assert p["quicknet_hash"]==CHAIN and p["quicknet_genesis_unix"]==GENESIS
    assert p["future_results_seen"] is False and p["model_predictions_frozen"] is False
    baseline=g67.load_protocol()["baseline"]
    ckpt=Path(baseline["checkpoint_path"])
    assert custody.custody.filehash(ckpt)==baseline["checkpoint_sha256"]==s.PARENT
    model,opt,_=s.h.recover_parent()
    model.eval();model.requires_grad_(False)
    assert model.config.context_length==128
    optimizer_before=custody.custody.bind(opt.state_dict())
    state_before=s.state_digest(model)
    torch.set_num_threads(1)
    probs=[]
    with torch.inference_mode():
        for i,r in enumerate(rounds):
            prompt=f"Quicknet round {r} bit: ".encode()
            assert len(prompt)<128
            logits,_=model(torch.tensor(list(prompt),dtype=torch.long)[None,:])
            pair=torch.log_softmax(logits[0,-1,[48,49]].float(),dim=-1)
            probs.append(round(float(pair[1].exp()),8))
    assert s.state_digest(model)==state_before and custody.custody.bind(opt.state_dict())==optimizer_before
    assert custody.custody.filehash(ckpt)==s.PARENT
    assert all(0<=x<=1 for x in probs)
    out={"schema":"janus.future_entropy.g66.frozen_forecast.r1",
      "status":"G66_128_FROZEN_BINARY_TOKEN_PROBABILITIES",
      "source_cohort_sha256":obj["sha256"],"target_rounds":rounds,
      "checkpoint_sha256":s.PARENT,"state_sha256_before":state_before,
      "state_sha256_after":s.state_digest(model),"optimizer_steps":0,
      "training_executed":False,"prompt_template":"Quicknet round {round} bit: ",
      "probability_1":probs,"bits":["1" if x>=0.5 else "0" for x in probs],
      "forecast_only":True,"future_beacons_fetched":False,
      "candidate_grant_authorized":False,"production_authorized":False,
      "inheritance_authorized":False,"run":os.environ["GITHUB_RUN_ID"],"code":os.environ["GITHUB_SHA"]}
    out["sha256"]=sha(canonical(out))
    dest=Path("runtime/future-entropy/g66-frozen-forecast.json")
    with dest.open("x") as f:f.write(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"status":out["status"],"sha256":out["sha256"],"checkpoint_sha256":s.PARENT}))
if __name__=="__main__":main()
