"""NIMB VOICE R2.9 rejected-candidate custody; never an inheritable model.
Reuse existing population archive and its byte ceiling, validate exact raw evidence.
"""
import argparse, hashlib, json, math, shutil, subprocess
from pathlib import Path
from janus_model.extensions.native_continuity import filehash
from janus_model.extensions.nimb_river_custody import BUDGET, MAX_FILE, require

RUN="48787906336"
PLAN="346485ab8c9690a7913c9a7097c846929dc86b6063dc65b70ab011dd8ace6157"
RESULT="2536e451a32dc7baa6a4ba63c5d6868d318375cf03b7d69d4fdfd99c449e2907"
WEIGHTS="254aad0f57590111d850b2e0c17ac61b4960a3b0459ff2128f0fc70be0e6ce49"
TENSOR="78d38ed42209f27f950257294e28023c082fd629a585d5283f87ecdf0336789d"
PARENT="7f1fc9b023975542a78ef5b5059b9966a4bc04a68aaee64d364b031af986b296"
POOL=(1173,1172,1169,1167,1148,1147)
NAMES=("control/adapter_model.safetensors","learned/adapter_model.safetensors","plan.json","report.json")+tuple(f"source-{n}.json" for n in POOL)

def canonical(x):return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def sealed(path,expected):
    obj=json.loads(path.read_bytes())
    require(obj["sha256"]==expected==digest({k:v for k,v in obj.items() if k!="sha256"}),"RECEIPT_DIGEST")
    return obj
def bounded(path):
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=MAX_FILE,"FILE_BOUND")
    return path
def tensor_hash(s):
    import torch
    h=hashlib.sha256()
    for k,v in sorted(s.items()):
        h.update(canonical([k,str(v.dtype),list(v.shape)]))
        h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def verify(root,model_root,cold=False):
    import torch
    from safetensors.torch import load_file
    files={n:bounded(root/n) for n in NAMES}
    p=sealed(files["plan.json"],PLAN);r=sealed(files["report.json"],RESULT)
    require(p["run"]==r["run"]==RUN and r["plan_sha256"]==PLAN and p["conductor"]==r["conductor"],"RUN_BINDING")
    require(p["candidate_file_sha256"]==r["candidate_file_sha256"]==WEIGHTS==filehash(files["learned/adapter_model.safetensors"]),"WEIGHT_BYTES")
    require(p["candidate_tensor_sha256"]==r["candidate_tensor_sha256"]==TENSOR and p["initial_tensor_sha256"]==PARENT,"TENSOR_BIND")
    require(p["parent_restored"] and p["reload_exact"] and not p["production_admission"] and not r["production_admission"] and r["gs_delta"]==0,"ADMISSION")
    require(len(p["losses"])==10 and r["steps"]==20 and len(r["rows"])==6 and r["local_diagnostic_gain"] is False,"EXPERIMENT_SCOPE")
    for n,row in zip(POOL,r["rows"]):
        raw=files[f"source-{n}.json"].read_bytes();o=json.loads(raw)
        require(row["pr"]==o["number"]==n and row["status"]=="OBSERVED" and type(o["merged"]) is bool and int(o["merged"])==row["value"] and filehash(files[f"source-{n}.json"])==row["source"]["raw_sha256"],"OBSERVATION")
    scores={}
    for arm in ("frozen","control","learned","empirical"):
        probs=[x["p"] for x in p[arm]] if arm!="empirical" else [p["empirical_prior"]]*6
        require(all(math.isfinite(x) and 0<=x<=1 for x in probs),"PROBABILITY")
        scores[arm]=sum((q-row["value"])**2 for q,row in zip(probs,r["rows"]))/6
        require(scores[arm]==r["scores"][arm]["brier"],"SCORE_REPLAY")
    require(all(scores[x]>max(scores["frozen"],scores["empirical"]) for x in ("control","learned")),"REJECTION_REQUIRED")
    tensors=load_file(str(files["learned/adapter_model.safetensors"]))
    require(tensor_hash(tensors)==TENSOR and all(bool(torch.isfinite(v).all()) for v in tensors.values()),"TENSOR_IDENTITY")
    control=load_file(str(files["control/adapter_model.safetensors"]))
    cr=p["arm_receipts"]["control"]
    require(cr["reload_exact"] and filehash(files["control/adapter_model.safetensors"])==cr["file_sha256"] and tensor_hash(control)==cr["tensor_sha256"] and all(bool(torch.isfinite(v).all()) for v in control.values()),"CONTROL_IDENTITY")
    manifest={"schema":"janus.nimb.voice.rejected_research_custody.v1","run":RUN,"plan_sha256":PLAN,"result_sha256":RESULT,"parent_tensor_sha256":PARENT,"candidate_tensor_sha256":TENSOR,"control_tensor_sha256":cr["tensor_sha256"],"scores":scores,"files":{n:{"sha256":filehash(f),"bytes":f.stat().st_size} for n,f in sorted(files.items())},"decision":"REJECTED_NO_INHERITANCE","production_promotion":False,"independent_ego":False,"gs_delta":0}
    if cold:
        from tools import essence_v46_oracle_descendant as base
        from tools import essence_v48_recurrent_state as lineage
        from peft import PeftModel
        from peft.utils import get_peft_model_state_dict,set_peft_model_state_dict
        import torch.nn.functional as F
        lineage.check_model(model_root,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
        tk,parent=base.tokenizer_and_base({})
        model=PeftModel.from_pretrained(parent,str(model_root),is_trainable=False).to("cpu").eval()
        def state():return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
        initial=state()
        require(tensor_hash(initial)==PARENT and set(initial)==set(tensors) and all(initial[k].shape==v.shape and initial[k].dtype==v.dtype for k,v in tensors.items()),"PARENT_OR_LAYOUT")
        labels=[tk.encode(t,add_special_tokens=False) for t in ("NO","YES")]
        require(all(len(x)==1 for x in labels),"LABEL_IDS")
        ids=[x[0] for x in labels]
        with torch.inference_mode():
            for arm in ("frozen","control","learned"):
                if arm!="frozen":
                    weights=control if arm=="control" else tensors
                    require(set(initial)==set(weights) and all(initial[k].shape==v.shape and initial[k].dtype==v.dtype for k,v in weights.items()),"LAYOUT")
                    set_peft_model_state_dict(model,weights)
                    require(tensor_hash(state())==p["arm_receipts"][arm]["tensor_sha256"],"COLD_LOAD")
                for row in p[arm]:
                    x=torch.tensor([row["input_ids"]],dtype=torch.long)
                    z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[:,-1,:].float()
                    prob=float(F.softmax(z[:,ids],-1)[0,1]);mass=float(F.softmax(z,-1)[0,ids].sum())
                    require(abs(prob-row["p"])<=1e-5 and abs(mass-row["label_mass"])<=1e-5,"COLD_FORECAST_REPLAY")
        set_peft_model_state_dict(model,initial);require(tensor_hash(state())==PARENT,"PARENT_RESTORE")
        lineage.check_model(model_root,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
        print("NIMB_VOICE_COLD_RESTORE=PASS 18/18",flush=True)
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path);p.add_argument("--root",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--verify-only",action="store_true");a=p.parse_args()
    dest=a.root/"voice-r29-rejected"/RUN
    if a.verify_only:
        m=verify(dest,a.model)
        require((dest/"manifest.json").read_bytes()==canonical(m)+b"\n","MANIFEST_READBACK")
        print("NIMB_VOICE_REMOTE_BYTES=PASS",flush=True)
    else:
        require(a.input is not None,"INPUT")
        m=verify(a.input,a.model,cold=True)
        raw=canonical(m)+b"\n"
        if dest.exists():
            require((dest/"manifest.json").read_bytes()==raw and verify(dest,a.model)==m,"IMMUTABLE")
        else:
            used=0
            for f in a.root.rglob("*"):
                require(not f.is_symlink(),"SYMLINK")
                if f.is_file():used+=f.stat().st_size
            require(used+sum(x["bytes"] for x in m["files"].values())+len(raw)<=BUDGET,"HOLD_BYTE_BUDGET")
            dest.mkdir(parents=True)
            for n in NAMES:
                (dest/n).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(a.input/n,dest/n)
            require(verify(dest,a.model)==m,"COPY_VERIFY")
            (dest/"manifest.json").write_bytes(raw)
    print("NIMB_VOICE_CUSTODY="+canonical(m).decode(),flush=True)
if __name__=="__main__":main()
