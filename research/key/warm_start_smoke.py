"""KEY WARM START: deterministic CPU environment/model smoke witness."""
import hashlib, importlib.metadata as md, json, os, pathlib, platform, subprocess, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL="Qwen/Qwen2.5-0.5B-Instruct"
REV="7ae557604adf67be50417f59c2c2f167def9a775"
start=time.monotonic()
torch.set_num_threads(2)
torch.manual_seed(921)
local=os.environ.get("HF_HUB_OFFLINE")=="1"
tk=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=local,trust_remote_code=False)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=local,trust_remote_code=False).eval()
ids=tk("The capital of France is",return_tensors="pt")
with torch.inference_mode(): out=model.generate(**ids,max_new_tokens=8,do_sample=False,pad_token_id=tk.eos_token_id)
# Full digest of content-addressed snapshot blobs (no credentials in receipt).
root=pathlib.Path(os.environ["HF_HOME"])/"hub"/"models--Qwen--Qwen2.5-0.5B-Instruct"/"snapshots"/REV
assert root.is_dir()
files={}
for p in sorted(root.rglob("*")):
    if p.is_file():
        with p.open("rb") as f:files[str(p.relative_to(root))]=hashlib.file_digest(f,"sha256").hexdigest()
assert any(k.endswith(".safetensors") for k in files)
packages=sorted((d.metadata["Name"].lower(),d.version) for d in md.distributions() if d.metadata["Name"])
assert torch.__version__.startswith("2.5.1") and md.version("transformers")=="4.48.3" and md.version("peft")=="0.13.2" and md.version("safetensors")=="0.5.3"
fingerprint={"python":platform.python_version(),"machine":platform.machine(),"packages":packages,"model":MODEL,"revision":REV,"files":files,"tokens":out[0].tolist()}
receipt={"fingerprint":fingerprint,"sha256":hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest(),"smoke_seconds":time.monotonic()-start,"offline":local}
pathlib.Path(sys.argv[1]).write_text(json.dumps(receipt,indent=2))
print("KEY_SMOKE",json.dumps({k:v for k,v in receipt.items() if k!="fingerprint"}),flush=True)
