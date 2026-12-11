"""Read durable TERMINAL observation into original TACHYON, on a separate runner."""
import json,os,re
from pathlib import Path
from tools.tachyon_organic_observation_r36 import read,file
from janus_model.extensions import tachyon_memory_value as tachyon
from janus_model.extensions import temporal_address as t
REG="Hawkar-usls/janus-meta-registry"
def main():
    head=read(f"repos/{REG}/commits/main")["sha"]
    root="data/terminal-adaptive-attention/r40/"
    d=file(REG,root+"latest.json",head)
    run,attempt=d["registry_run"],d["registry_attempt"]
    if not re.fullmatch(r"\d{1,20}",run) or not re.fullmatch(r"\d{1,5}",attempt):raise ValueError("ATTENTION_ID")
    archived=file(REG,root+run+"-"+attempt+".json",head)
    if archived!=d:raise ValueError("ATTENTION_ARCHIVE_MISMATCH")
    r=read(f"repos/{REG}/actions/runs/{run}")
    if r.get("status")!="completed" or r.get("conclusion")!="success" or str(r.get("run_attempt"))!=attempt or r.get("head_branch")!="main":
        raise ValueError("ATTENTION_WRITER_NOT_ATTESTED")
    result=tachyon.terminal_attention_observation_r40(d)
    receipt=t.seal({"schema":"janus.tachyon.terminal_attention.intake.r40.v1","registry_commit":head,
        "registry_path":root+run+"-"+attempt+".json","writer_run":run,"writer_head":r["head_sha"],
        "consumer_run":os.environ["GITHUB_RUN_ID"],"observation":result,
        "training_admission":False,"authority_delta":0})
    path=Path(os.environ["RUNNER_TEMP"])/"terminal-attention-intake.json"
    path.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("TACHYON_TERMINAL_R40",json.dumps({"receipt_sha":receipt["sha256"],"packet_sha":d["sha256"],
        "registry_commit":head,"samples":result["validated_historical_samples"],"fit_exam":result["fit_exam"],
        "training_admission":False}))
if __name__=="__main__":main()
