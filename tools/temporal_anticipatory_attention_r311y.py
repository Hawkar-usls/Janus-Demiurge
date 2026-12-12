"""R3.11Y: shadow forecasts of marginal context benefit.
Historical development only. The frozen predictor is not a routing policy.
"""
import hashlib,io,json,os,random,sys,time,zipfile
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from janus_model.extensions import temporal_address as t
from janus_model import train_registry as native
from tools import temporal_adaptive_causal_attention_r311x as x
from tools import temporal_adaptive_context_r311u as u
from tools import temporal_contextual_intelligence_r311v as v
from tools import json_structural_intelligence_r12 as orig
ROOT=Path("runtime/anticipatory-attention-r311y")
XPLAN="6e610e1273e0c7a4098d138d8f04a65f7a0298cade9589b61f6bdf453f03275b"
XOBS="c5ac0de5835535c774f6d9512cf2526bdf25aaa993a35bf8ae1f9495fd2cfcbe"
XZIP="6c548a40fe0c99996a2d6b87d77b5bea2fa85aabda7d7aaf023919349aa58953"
ARMS=("CE","CLASS_BALANCED")
FIT=("AGAPE","TOPA","OSIRIS")
DEV=("HRAIN","G3")
SEED=31119
STEPS=12
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_bytes())
def write(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_bytes(t.canonical(obj)+b"\n")
def source(path):
    raw=path.read_bytes()
    need(len(raw)==50314 and hashlib.sha256(raw).hexdigest()==XZIP,"ZIP")
    files={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            p=Path(info.filename)
            need(not p.is_absolute() and ".." not in p.parts and chr(92) not in info.filename and (info.external_attr>>16)&0o170000!=0o120000,"ZIP_PATH")
            if info.is_dir():continue
            need(p.name in ("plan.json","observation.json") and p.name not in files and 0<info.file_size<=16_000_000,"ZIP_MEMBER")
            files[p.name]=json.loads(z.read(info))
    p,o=files["plan.json"],files["observation.json"]
    need(t.verified(p) and t.verified(o) and p["sha256"]==XPLAN and o["sha256"]==XOBS and o["plan_sha256"]==XPLAN and p["run"]==o["run"]=="48968568882" and p["parent"]==u.PARENT_SHA and o["gradient_updates"]==0 and p["authority"] is False and o["authority"] is False,"X_BIND")
    return p,o
def feature(row,arm,bmin,bmax):
    # No target type, value, correctness, document name or later outcome.
    return u.features(row)+[float(arm=="CE"),float(arm=="CLASS_BALANCED"),bmin/128,bmax/128]
def prepare(archive,registry,boundary):
    p,o=source(archive)
    t.sha(boundary) if len(boundary)==64 else need(len(boundary)==40 and all(c in "0123456789abcdef" for c in boundary),"REGISTRY_BOUNDARY")
    actual={}
    for family,(path,blob) in x.PINS.items():
        raw=(registry/path).read_bytes();need(orig.blob(raw)==blob,"SOURCE_PIN")
        doc=orig.parse(raw)
        for row in orig.fields(doc):
            row["document"]=path
            need(orig.kind(orig.resolve(doc,row["pointer"]))==row["type"],"POINTER")
            actual[(path,row["pointer"])]=(family,row)
    data=[]
    for arm in ARMS:
        seen=set()
        for q in o["arms"][arm]["rows"]:
            key=(q["document"],q["pointer"]);need(key not in seen,"REPLAY");seen.add(key)
            family,row=actual[key];valid=v.evidence_floor(row,64)["admissible"]
            need(q["family"]==family and valid and q["min_budget"]==valid[0] and q["max_budget"]==valid[-1],"ROUTE_BIND")
            need(type(q["correct_before"]) is bool and type(q["correct_after"]) is bool,"LABEL")
            y=float(q["nll_improvement"]);need(torch.isfinite(torch.tensor(y)).item(),"FINITE")
            if valid[0]==valid[-1]:
                need(abs(y)<1e-6 and q["correct_before"]==q["correct_after"],"NO_EXPANSION")
                continue
            data.append({"family":family,"document":key[0],"pointer":key[1],"arm":arm,"x":feature(row,arm,valid[0],valid[-1]),"y":[y,int(q["correct_after"])-int(q["correct_before"])],"extra_tokens":valid[-1]-valid[0]})
        need(len(seen)==o["eligible_fields"],"ROW_COUNT")
    need({q["family"] for q in data}==set(FIT+DEV),"GROUP_SUPPORT")
    plan=t.seal({"schema":"janus.anticipatory_attention.r311y.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source_plan":XPLAN,"source_observation":XOBS,"source_registry":x.REG,"future_registry_boundary":boundary,"parent":u.PARENT_SHA,"head_source":x.OBS,"dataset_sha256":t.digest(data),"fit_families":list(FIT),"development_families":list(DEV),"steps":STEPS,"seed":SEED,"scope":"historical opened groups, not a prospective task exam; future forecast must precede source arrival; no policy authority","authority":False})
    write("plan.json",plan);write("data.json",data)
    print("R311Y_FROZEN_PLAN",plan["sha256"],flush=True)
def model():return nn.Sequential(nn.Linear(10,8),nn.Tanh(),nn.Linear(8,2))
def train():
    p=read(ROOT/"plan.json");data=read(ROOT/"data.json")
    need(t.verified(p) and p["dataset_sha256"]==t.digest(data) and p["run"]==os.environ["GITHUB_RUN_ID"] and p["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and p["steps"]==STEPS and p["fit_families"]==list(FIT) and p["development_families"]==list(DEV),"PLAN")
    torch.set_num_threads(2);torch.manual_seed(SEED);rng=random.Random(SEED)
    tr=[q for q in data if q["family"] in FIT];de=[q for q in data if q["family"] in DEV]
    # Equal family sampling, never mix held document fields into optimization.
    groups={f:[q for q in tr if q["family"]==f] for f in FIT}
    m=model();opt=torch.optim.AdamW(m.parameters(),lr=.01)
    loss_values=[];start=time.monotonic_ns()
    for step in range(STEPS):
        batch=[rng.choice(groups[family]) for family in FIT for _ in range(16)]
        z=m(torch.tensor([q["x"] for q in batch],dtype=torch.float32))
        target=torch.tensor([q["y"] for q in batch],dtype=torch.float32)
        loss=F.smooth_l1_loss(z,target)
        native.maat_guarded_step(m,opt,z,loss,step+1)
        loss_values.append(float(loss.detach()))
    wall=time.monotonic_ns()-start
    baseline={arm:[sum(sum(q["y"][i] for q in groups[f] if q["arm"]==arm)/sum(q["arm"]==arm for q in groups[f]) for f in FIT)/len(FIT) for i in range(2)] for arm in ARMS}
    # Freeze coefficients and baseline before scoring historical development.
    weights={k:w.detach().tolist() for k,w in m.state_dict().items()}
    need(all(torch.isfinite(w).all().item() for w in m.state_dict().values()),"WEIGHTS")
    f=t.seal({"schema":"janus.anticipatory_attention.r311y.forecast.v1","run":p["run"],"attempt":p["attempt"],"plan_sha256":p["sha256"],"future_registry_boundary":p["future_registry_boundary"],"parent":p["parent"],"head_source":p["head_source"],"weights":weights,"baseline":baseline,"fit_families":list(FIT),"excluded_development_families":list(DEV),"source_observation":XOBS,"targets":["marginal_NLL_improvement","net_correctness_change"],"parameters":sum(w.numel() for w in m.parameters()),"optimizer_updates":len(loss_values),"risk_calibration":None,"future_source":None,"future_task_benefit":None,"status":"SHADOW_FROZEN__PROSPECTIVE_RESOLUTION_REQUIRED","authority":False,"gs_delta":0})
    write("forecast.json",f)
    m.eval();metrics={}
    with torch.inference_mode():
        for family in DEV:
            rows=[q for q in de if q["family"]==family]
            y=torch.tensor([q["y"] for q in rows]);pr=m(torch.tensor([q["x"] for q in rows]));b=torch.tensor([baseline[q["arm"]] for q in rows])
            metrics[family]={"rows":len(rows),"neural_mae":(pr-y).abs().mean(0).tolist(),"mean_mae":(b-y).abs().mean(0).tolist(),"scope":"opened historical development, not independent"}
    o=t.seal({"schema":"janus.anticipatory_attention.r311y.observation.v1","run":p["run"],"attempt":p["attempt"],"forecast_sha256":f["sha256"],"plan_sha256":p["sha256"],"fit_rows":len(tr),"development_rows":len(de),"fit_families":list(FIT),"development_families":list(DEV),"metrics":metrics,"optimizer_updates":len(loss_values),"optimizer_loss":loss_values,"fit_wall_ns":wall,"actual_future_task":None,"actual_knowledge_delivery":None,"policy_authority":False,"authority":False,"gs_delta":0})
    write("observation.json",o)
    print("R311Y_RESULT",json.dumps(o,sort_keys=True),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
    elif sys.argv[1]=="train":train()
    else:raise ValueError("MODE")
