"""R3.11Q: exact custody of rejected task-learning experiment, not skill admission."""
import argparse,hashlib,json,shutil,subprocess,tempfile,zipfile
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions.nimb_river_custody import BUDGET,MAX_FILE,require
from janus_model.train_registry import load_checkpoint
from tools.temporal_potentiality_r311 import score
RUN="48963825722"
HEAD="e3c3ae5040d3b670df30f899543f54c8d2901980"
PLAN="7b1fdea938f9d0fe827ee81c14610713760f28276656921e9be59f1af6cae53d"
OUT="3672d67f05452c691b8ae5bff831f08a97337f6c7f3c5f9d3a14053ed03fbb2f"
PARENT="a3c65fdefddc34333ebc4f0c6c878d3d7fe7f8f0ec98b4e47d1fb11d7715b6b7"
PINS={"plan":(16612326227,4458,"a25ce0dc259048a17dcae37fcd31ce5453efabf686f66fafd078eb68ec6a1501"),"outcome":(16611539852,4986414,"7393350a593ce4228723fd2a69750241a21bc34415128a36dc9b14ef8d84171b")}
ARMS=("RULE","SHAM","CONTROL")
NAMES={"plan.json","observation.json"}|{a.lower()+s for a in ARMS for s in ("-candidate.pt","-receipt.json")}
DEST=Path("transduction-r311p")/RUN
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(p):return json.loads(p.read_bytes())
def decode_zip(path,kind):
    _,size,digest=PINS[kind]
    raw=path.read_bytes()
    require(len(raw)==size and sha(raw)==digest,"PINNED_ZIP_BYTES")
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(raw)) as z:
        infos=z.infolist()
        require(0<len(infos)<=32 and sum(i.file_size for i in infos)<=32*1024*1024,"ZIP_BUDGET")
        files={}
        for i in infos:
            p=Path(i.filename)
            require(not p.is_absolute() and ".." not in p.parts and chr(92) not in i.filename and (i.external_attr>>16)&0o170000!=0o120000,"ZIP_PATH")
            if i.is_dir():continue
            require(p.name in NAMES and p.name not in files and 0<i.file_size<=MAX_FILE,"ZIP_MEMBER")
            files[p.name]=z.read(i)
        require(set(files)==({"plan.json"} if kind=="plan" else NAMES),"ZIP_LAYOUT")
        return files
def validate(root):
    p=read(root/"plan.json");o=read(root/"observation.json")
    require(t.verified(p) and t.verified(o) and p["sha256"]==PLAN and o["sha256"]==OUT and o["plan_sha256"]==PLAN,"SEALED_SOURCE")
    require(p["run"]==o["run"]==RUN and p["attempt"]==o["attempt"]=="1" and p["parent"]==o["parent"]==PARENT,"SOURCE_SCOPE")
    require(p["authority"] is False and o["authority"] is False and o["independent_admission"] is False and o["gradient_updates"]==24 and p["steps_per_arm"]==8,"AUTHORITY")
    require(len(p["test"])==26 and o["baseline_without_context"]["strict_correct"]==0 and set(o["arms"])==set(ARMS),"EXAM")
    require(sha((root/"parent.pt").read_bytes())==PARENT,"PARENT")
    for arm in ARMS:
        q=read(root/(arm.lower()+"-receipt.json"));r=o["arms"][arm]
        require(t.verified(q) and q["run"]==RUN and q["attempt"]=="1" and q["plan_sha256"]==PLAN and q["arm"]==arm and q["result"]==r and q["authority"] is False,"ARM_BIND")
        require(r["steps"]==8 and r["test_without_context"]["strict_correct"]==0 and r["original_maat_gate"]["promote"] is True,"NEGATIVE_EXAM")
        require(sha((root/(arm.lower()+"-candidate.pt")).read_bytes())==r["candidate_sha256"],"CANDIDATE_BYTES")
    return p,o
def examine(root):
    import torch
    torch.set_num_threads(2)
    p,o=validate(root)
    expected={"PARENT":o["baseline_without_context"]}|{a:o["arms"][a]["test_without_context"] for a in ARMS}
    restored={}
    for a in expected:
        file=root/("parent.pt" if a=="PARENT" else a.lower()+"-candidate.pt")
        digest=PARENT if a=="PARENT" else o["arms"][a]["candidate_sha256"]
        model,_=load_checkpoint(file,expected_sha256=digest)
        rows=score(model,p["test"])
        old=expected[a]["rows"]
        require(len(rows)==len(old)==26 and all(x["id"]==y["id"] for x,y in zip(rows,old)),"TASK_ID")
        strict=sum(x["exact_both_orders"] for x in rows)
        margin=sum(sum(x["correct_logit_margins"])>0 for x in rows)
        max_error=max(abs(m-n) for x,y in zip(rows,old) for m,n in zip(x["correct_logit_margins"],y["correct_logit_margins"]))
        restored[a]={"sha256":digest,"strict_correct":strict,"paired_margin_correct":margin,"always_A":sum(x["predictions"]==["A","A"] for x in rows),"original_strict":expected[a]["strict_correct"],"original_paired_margin":expected[a]["paired_margin_correct"],"same_order_predictions":all(x["predictions"]==y["predictions"] for x,y in zip(rows,old)),"max_abs_margin_difference":max_error}
    return t.seal({"schema":"janus.nimb.transduction.restore.r311q.v1","source_run":RUN,"plan_sha256":PLAN,"observation_sha256":OUT,"restored":restored,"forward_passes":208,"gradient_updates":0,"source_prefix_removed":True,"prediction_reproduction":all(x["same_order_predictions"] for x in restored.values()),"confirmed_autonomy":None,"independent_capability":None,"authority":False,"gs_delta":0,"scope":"cold restoration of original negative research result on same public heldout tasks; not novel-task transfer"})
def stage(download,root):
    require(root.is_dir() and not root.is_symlink(),"EXISTING_NIMB_ARCHIVE")
    data=decode_zip(download/"outcome.zip","outcome")
    require(decode_zip(download/"plan.zip","plan")["plan.json"]==data["plan.json"],"PRECOMMIT_PLAN")
    parent=subprocess.check_output(["git","show",HEAD+":janus_model/checkpoints/promoted.pt"],timeout=30)
    require(sha(parent)==PARENT,"PARENT_SOURCE")
    data["parent.pt"]=parent
    require(all(0<len(x)<=MAX_FILE for x in data.values()),"FILE_BOUND")
    dest=root/DEST
    if dest.exists():
        require(set(x.name for x in dest.iterdir())==set(data)|{"manifest.json"} and all((dest/n).read_bytes()==v for n,v in data.items()),"IMMUTABLE")
        validate(dest);return
    used=0
    for f in root.rglob("*"):
        require(not f.is_symlink(),"SYMLINK")
        if f.is_file():used+=f.stat().st_size
    manifest=t.seal({"schema":"janus.nimb.transduction.custody.r311q.v1","run":RUN,"plan_sha256":PLAN,"observation_sha256":OUT,"files":{n:{"bytes":len(v),"sha256":sha(v)} for n,v in data.items()},"source_artifacts":{k:{"id":v[0],"size":v[1],"sha256":v[2]} for k,v in PINS.items()},"scope":"quarantined negative experiment; no production admission","authority":False,"gs_delta":0})
    encoded=t.canonical(manifest)+b"\n"
    require(used+sum(len(x) for x in data.values())+len(encoded)<=BUDGET,"HOLD_BYTE_BUDGET")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp=Path(td)/"payload";tmp.mkdir()
        for n,v in data.items():(tmp/n).write_bytes(v)
        validate(tmp)
        (tmp/"manifest.json").write_bytes(encoded)
        require(not dest.exists(),"IMMUTABLE_RACE")
        tmp.rename(dest)
def verify(root):
    dest=root/DEST
    m=read(dest/"manifest.json")
    require(t.verified(m) and m["run"]==RUN and m["plan_sha256"]==PLAN and m["observation_sha256"]==OUT and m["authority"] is False,"MANIFEST")
    require(set(m["files"])==NAMES|{"parent.pt"},"MANIFEST_LAYOUT")
    for name,v in m["files"].items():
        path=dest/name
        require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size==v["bytes"]<=MAX_FILE and sha(path.read_bytes())==v["sha256"],"ARCHIVE_BYTES")
    return examine(dest)
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--download",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.download:stage(a.download,a.root)
    result=verify(a.root)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_bytes(t.canonical(result)+b"\n")
    print("R311Q_RESTORE",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":main()
