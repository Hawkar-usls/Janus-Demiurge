"""CHOICE R1: fail-closed real organ contract audit; no model inference or outcome exposure."""
import ast, hashlib, json, os
from pathlib import Path
from janus_model.extensions.temporal_address import canonical, seal, verified

SOURCES = {
 "OBSERVER": ("tools/observer_r4_evidence.py", ("acquire","predict","grade")),
 "PRISM_CHRONOS": ("tools/observer_r3_prism_chronos.py", ("prism","play","predict","grade")),
 "AURA": ("janus_model/logical_cortex.py", ("combine","choose")),
 "CHOSEN_ONE": ("tools/chosen_one_path_r1.py", ("prepare","prompt")),
 "FROZEN_NATIVE": ("tools/chosen_one_frame_r1.py", ("predict","grade")),
}
def main():
 assert os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
 assert os.getenv("GITHUB_REF")=="refs/heads/main" and os.getenv("GITHUB_EVENT_NAME")=="push"
 assert os.getenv("GITHUB_RUN_ATTEMPT")=="1"
 organs={}
 for name,(path,required) in SOURCES.items():
  raw=Path(path).read_bytes()
  tree=ast.parse(raw,filename=path)
  funcs={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
  missing=set(required)-funcs
  if missing: raise RuntimeError(f"{name}: missing {sorted(missing)}")
  organs[name]={"source":path,"sha256":hashlib.sha256(raw).hexdigest(),"entrypoints":list(required),"contract":"SOURCE_VERIFIED_ONLY_NOT_CALLED"}
 receipt={"schema":"janus.choice.r1.organ.contract.preflight.v1","commit":os.environ["GITHUB_SHA"],"run":os.environ["GITHUB_RUN_ID"],"organs":organs,"status":"ORGAN_SOURCE_CONTRACT_PASS__NATIVE_INFERENCE_NOT_EXECUTED","real_outcomes":0,"decisions":0,"gradient_updates":0,"ocean":"HOLD","survive":"UNCHANGED","maat":"UNCHANGED","training":False}
 sealed=seal(receipt)
 assert verified(sealed)
 dest=Path("runtime/choice-r1/organ-contract-receipt.json")
 dest.parent.mkdir(parents=True,exist_ok=True)
 with dest.open("xb") as f:f.write(canonical(sealed)+b"\n")
 print("CHOICE_R1_ORGAN_CONTRACT",json.dumps(sealed,sort_keys=True))
if __name__=="__main__":main()
