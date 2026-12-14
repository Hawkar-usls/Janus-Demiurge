"""Reopen 67 preserved research-agent candidates without changing current residents.
Exact archive reconstruction and bounded native inference, not new births or admission.
"""
import hashlib,json,os,re,subprocess,tempfile,time
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1

SPEC=Path("protocol/ATLAS_R9_NIMB_POPULATION_67_R1.json")
SPEC_BLOB="dfa2eb074d663d739e06c1cea1acec82bc9c1cd6"
REF="99418de614f77b3c064ed8d4a117c82964ce583b"
ROOT="research/nimb_neural_population/r12-48502342319"
PARENT_REF="713b35a3e55b3aa01ae9a1bd2df8afc40f5a4efc"
PARENT_ROOT="research/nimb_neural_population/48500713221"
BASE_REF="226984c249c23d44d31557bd8cff51a959a21fd8"
DEST=lane.STATE/"ATLAS_R9_NIMB_POPULATION_67_R1"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def git(*args,timeout=20):
    return subprocess.check_output(["git",*args],timeout=timeout,stderr=subprocess.DEVNULL)
def available(ref):
    try:git("cat-file","-e",ref+"^{commit}")
    except subprocess.CalledProcessError:git("fetch","--no-tags","--depth=1","origin",ref,timeout=40)
def read(ref,path,cap,blob=None):
    key=ref+":"+path
    if blob is not None:need(git("rev-parse",key).decode().strip()==blob,"P67_BLOB")
    size=int(git("cat-file","-s",key))
    need(0<size<=cap,"P67_SIZE")
    raw=git("show",key);need(len(raw)==size,"P67_BYTES");return raw

def run(result,plan):
    import torch
    from janus_model import train_registry as native
    target=DEST/(result["sha256"]+".json")
    if target.is_file():
        r=lane.published(target);lane.verify(r)
        need(r["parent_g1_reference"]==result["sha256"] and r["target"]==67 and r["authority"] is False,"P67_PREVIOUS")
        return
    need(os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","P67_SCOPE")
    spec=json.loads(read("HEAD",str(SPEC),65536,SPEC_BLOB))
    need(spec["target"]==67 and len(spec["agents"])==67 and len({r["id"] for r in spec["agents"]})==67
         and spec["archive_commit"]==REF and spec["historical_full_checkpoint_commit"]==PARENT_REF,"P67_SPEC")
    for ref in (REF,PARENT_REF,BASE_REF):available(ref)
    manifest=json.loads(read(REF,ROOT+"/archive-manifest.json",65536,"62e2e272f65c0365cd62f56b59bf0619fb1f9bd0"))
    old=json.loads(read(PARENT_REF,PARENT_ROOT+"/manifest.json",65536,"53a6623f734c0f18cfe3bb57ee630b8f89111e44"))
    need(old["manifest_sha256"]=="1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054"
         and sha(canonical({k:v for k,v in old.items() if k!="manifest_sha256"}))==old["manifest_sha256"]
         and len(old["entries"])==17,"P67_PARENT_MANIFEST")
    files=sorted(p for p in manifest if p.startswith("adapters/"))
    scouts=[p for p in files if p.startswith("adapters/SCOUT_")]
    other=[p for p in files if p not in scouts]
    need(len(files)==256 and len(scouts)==17 and len(other)==239
         and [r["adapter_path"] for r in spec["agents"]]==scouts+other[:50],"P67_SELECTION")
    adapters=[]
    for r in spec["agents"]:
        p=r["adapter_path"]
        need(re.fullmatch(r"adapters/[A-Za-z0-9_-]+\.json",p) and p=="adapters/"+r["id"]+".json","P67_ID")
        raw=read(REF,ROOT+"/"+p,16384)
        need(sha(raw)==manifest[p]==r["adapter_file_sha256"],"P67_ADAPTER_BYTES")
        a=json.loads(raw)
        need(a["agent_id"]==r["id"]==a["spec"]["agent_id"] and a["production_admitted"] is False
             and a["native_gate"]["promote"] is False and a["gs"] is None and a["train_steps"]==2
             and set(a["adapter"])=={"norm.bias","norm.weight"} and sha(canonical(a["adapter"]))==a["adapter_sha256"],"P67_ADAPTER")
        e=old["entries"][a["spec"]["parent_scout_id"]]
        expected=e["sha256"] if e["native_gate"] else old["parent_checkpoint_sha256"]
        need(a["parent_sha"]==expected==a["spec"]["parent_sha"],"P67_PARENT_BIND")
        adapters.append(a)
    probes=plan["held"]
    need(len(probes)==4 and len({r["root"] for r in probes})==4,"P67_PROBE")
    # Same original tensor-digest convention, without making new identities.
    def raw_bytes(value):
        # PyTorch CPU uint8 view preserves exact storage-order bytes.
        # No NumPy dependency, dtype conversion or float round trip.
        return bytes(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist())

    def tensor(model):
        h=hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):
            h.update(k.encode()+b"\0")
            h.update(raw_bytes(v))
        return h.hexdigest()
    start=time.monotonic();rows={}
    with tempfile.TemporaryDirectory(prefix="nimb-67-") as tmp,torch.no_grad():
        for parent_sha in sorted({a["parent_sha"] for a in adapters}):
            need(time.monotonic()-start<150,"P67_WALL")
            candidates=[a for a in adapters if a["parent_sha"]==parent_sha]
            if parent_sha==old["parent_checkpoint_sha256"]:
                payload=read(BASE_REF,"janus_model/checkpoints/promoted.pt",4*1024*1024)
            else:
                matching=[e for e in old["entries"].values() if e["sha256"]==parent_sha]
                need(len(matching)==1,"P67_PARENT_UNIQUE")
                payload=read(PARENT_REF,PARENT_ROOT+"/"+matching[0]["path"],4*1024*1024)
            need(sha(payload)==parent_sha,"P67_PARENT_BYTES")
            p=Path(tmp)/"parent.pt";p.write_bytes(payload);del payload
            model,_=native.load_checkpoint(p,expected_sha256=parent_sha);model.eval()
            params=dict(model.named_parameters())
            need({"norm.bias","norm.weight"}<=set(params),"P67_NORM")
            saved={k:params[k].detach().clone() for k in ("norm.bias","norm.weight")}
            original=tensor(model)
            for a in candidates:
                need(time.monotonic()-start<150,"P67_WALL")
                need(a["parent_tensor_sha256"]==original,"P67_PARENT_TENSOR")
                for k in saved:
                    value=torch.tensor(a["adapter"][k],dtype=params[k].dtype)
                    need(value.shape==params[k].shape and bool(torch.isfinite(value).all()),"P67_SHAPE")
                    params[k].copy_(value)
                digest=tensor(model)
                need(digest==a["candidate_tensor_sha256"],"P67_EXACT_TENSOR")
                cpu=time.process_time_ns();outputs=[]
                for r in probes:
                    ids=r["feature"]
                    need(0<len(ids)<=model.config.context_length,"P67_CONTEXT")
                    z,_=model(torch.tensor([ids],dtype=torch.long))
                    logits=z[0,-1].detach().cpu().contiguous()
                    need(bool(torch.isfinite(logits).all()),"P67_INFERENCE")
                    outputs.append(sha(raw_bytes(logits)))
                rows[a["agent_id"]]={"tensor":digest,"parent":parent_sha,"adapter":a["adapter_sha256"],
                    "actual_forward_calls":len(outputs),"logit_sha256":outputs,
                    "cpu_ns":max(1,time.process_time_ns()-cpu),"historical_native_gate":False,
                    "optimizer_restored":False,"production_admitted":False}
                for k in saved:params[k].copy_(saved[k])
                need(tensor(model)==original,"P67_PARENT_MUTATION")
            del model,params,saved
    need(len(rows)==67 and len({v["tensor"] for v in rows.values()})==67,"P67_COUNT_OR_COLLAPSE")
    DEST.mkdir(parents=True,exist_ok=True)
    g1.save_json(target,{"schema":"janus.atlas.r9.nimb.population.67.result.v1",
        "run":os.environ["GITHUB_RUN_ID"],"parent_g1_reference":result["sha256"],"target":67,
        "source":REF,"protocol_blob":SPEC_BLOB,"agents":rows,"exact_reconstructed":len(rows),
        "actual_forward_calls":sum(v["actual_forward_calls"] for v in rows.values()),
        "wall_seconds":time.monotonic()-start,"scope":"HISTORICAL_RESEARCH_REACTIVATION__SERIAL_FROZEN_INFERENCE_NOT_LIVE_RESIDENCY",
        "simultaneous_agents_proven":False,"new_births":0,"gradient_updates_new":0,
        "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
    print("ATLAS_POPULATION_67 COMPLETE",len(rows),flush=True)
