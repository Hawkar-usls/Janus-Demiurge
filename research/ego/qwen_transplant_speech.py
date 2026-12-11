"""R1.4J native bilingual shadow runtime. No GGUF, remote model, or API.
Requires exact native parent and an explicitly SHA-pinned candidate.
No production admission, action authority, or claim of general competence.
"""
import argparse,json,pathlib
import torch
import evolution as e
from qwen_neural_transplant import Speech,PRIOR,HEADER

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",type=pathlib.Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--prompt",required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    if e.sha(a.candidate)!=a.sha256:raise ValueError("candidate digest mismatch")
    obj=torch.load(a.candidate,map_location="cpu",weights_only=True)
    if obj["base"]!=e.WEIGHTS or obj["prior"] not in PRIOR.values() or obj["source_header"]!=HEADER or obj["production_admission"] is not False:
        raise ValueError("candidate lineage mismatch")
    parent,_=e.load_checkpoint(pathlib.Path("janus_model/checkpoints/promoted.pt"),expected_sha256=e.WEIGHTS)
    model=Speech(parent)
    state=obj["state"]
    if set(state)!={k for k in model.state_dict() if not k.startswith("parent.")}:raise ValueError("candidate schema mismatch")
    model.load_state_dict({**{"parent."+k:v for k,v in parent.state_dict().items()},**state},strict=True)
    text,tokens=model.answer(a.prompt.strip()+"\nJANUS:")
    print(json.dumps({"raw":text,"tokens":tokens,"eos":bool(tokens and tokens[-1]==257),
      "candidate_sha256":a.sha256,"arm":obj["arm"],"runtime_donor_required":False,
      "production_admission":False,"authority":"text_only_shadow"},ensure_ascii=True))
if __name__=="__main__":main()
