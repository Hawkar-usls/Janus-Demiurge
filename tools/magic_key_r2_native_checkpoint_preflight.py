#!/usr/bin/env python3
"""R2 read-only native checkpoint preflight; no exam labels, training or promotion."""
import hashlib,json,pathlib,sys
from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, preflight
from janus_model.train_registry import load_checkpoint
from janus_model.model import ByteTokenizer
def main():
    root=pathlib.Path(__file__).resolve().parents[1]
    out=root/"runtime/magic-key-r2-native-preflight.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    receipt={"schema":"JANUS/MAGIC_KEY/R2_NATIVE_CHECKPOINT_PREFLIGHT/v1","status":"HOLD","native_training":False,"promotion":False,"ocean":"HOLD","maat":"UNCHANGED","survive":"UNCHANGED"}
    try:
        state=json.loads(PROMOTED_STATE.read_text())
        sha=preflight(PROMOTED,expected_sha256=state["checkpoint_sha256"])
        model,other=load_checkpoint(PROMOTED)
        model.eval()
        receipt.update(status="CHECKPOINT_PREFLIGHT_PASS_NATIVE_EXAM_NOT_RUN",checkpoint_sha256=sha,context_length=model.config.context_length,vocab_size=ByteTokenizer.vocab_size,model_type=type(model).__name__,source_state_sha256=hashlib.sha256(PROMOTED_STATE.read_bytes()).hexdigest())
    except Exception as exc:
        receipt.update(status="CHECKPOINT_PREFLIGHT_HOLD",error_type=type(exc).__name__,reason=str(exc)[:300])
    out.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps(receipt,sort_keys=True))
    if receipt["status"]!="CHECKPOINT_PREFLIGHT_PASS_NATIVE_EXAM_NOT_RUN":sys.exit(1)
if __name__=="__main__":main()
