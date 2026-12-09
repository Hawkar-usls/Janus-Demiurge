"""Native restored-state experiment, no promotion. Origin: verified GENESIS cache artifact."""
import hashlib,json,random,sys
from pathlib import Path
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.extensions import native_continuity as c,living_timeline as l
ROOT=Path("nimb-import")
PAIR={"files":{"final/latest-receipt.json":"8247be4b4e8cac611b66841d19f7732853c11f35b55cf79d76e2232b2f269d0e","final/latest.json":"f36c9d4aade6b7e4c4a35b88e1816d286cfbe1cda8287fa7b8650e53110a3792","first/latest-receipt.json":"1bf8409dd75e08de1c54b497cebc04f81691e4e4f08991a30381d89d18e26642","first/latest.json":"653a4671e15c52271ebac79255a73287eb476ae6895bf0f83723d06108eb12bc"},"schema":"janus.temporal.payload.pair.v1","sha256":"efba8db4e35400814c03f8bc876b8a4cce038f7bf400614804c93e78b65f8804"}
def digest(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def req(v,msg):
    if not v:raise ValueError(msg)
def verify(root):
    req(json.loads((root/"payload-pair.json").read_text())==PAIR,"PAIR_MANIFEST")
    req({str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}==set(PAIR["files"])|{"payload-pair.json"},"LAYOUT")
    for name,h in PAIR["files"].items():
        p=root/name;req(not p.is_symlink() and not p.parent.is_symlink() and 0<p.stat().st_size<=16000000 and c.filehash(p)==h,"SHA256")
def load(role):
    root=ROOT/role
    r,m,trace,_=l.snapshot(root)
    state,_=c.read(root,m["identity"],m["sha256"])
    cfg=JanusModelConfig.from_dict(m["identity"]["config"])
    model=JanusTinyTransformer(cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=m["identity"]["lr"],weight_decay=.01)
    gen=torch.Generator()
    c.restore(root,m["identity"],m["sha256"],model,opt,gen)
    return model,opt,gen,state,m,trace
def weights(model):
    return digest(b"".join(bytes(v.detach().contiguous().reshape(-1).view(torch.uint8).tolist()) for k,v in sorted(model.state_dict().items())))
def exercise():
    # Same restored RNG and optimizer on both branches. New local synthetic batch is not historical continuation.
    model,opt,gen,state,m,trace=load("final")
    model.eval()
    x=torch.randint(0,256,(2,32),generator=gen);y=torch.roll(x,-1,1)
    with torch.no_grad():logits,loss=model(x,y)
    before=weights(model)
    model.train();opt.zero_grad();_,train_loss=model(x,y);train_loss.backward();opt.step()
    after=weights(model)
    req(before!=after and torch.isfinite(train_loss),"LEARNING")
    return {"before":before,"after":after,"logits":digest(bytes(logits.detach().contiguous().reshape(-1).view(torch.uint8).tolist())),"eval_loss":float(loss),"training_loss":float(train_loss),"restored_step":m["step"],"parameter_count":sum(p.numel() for p in model.parameters())}
def main():
    c.configure();verify(ROOT)
    a,am,at,_=l.snapshot(ROOT/"first");b,bm,bt,_=l.snapshot(ROOT/"final")
    req(am["identity"]==bm["identity"] and at==bt[:len(at)] and a["step"]<b["step"],"LINEAGE")
    one=exercise();two=exercise();req(one==two,"REPLAY_DIVERGENCE")
    report={"status":"CROSS_ORGAN_NATIVE_RESTORE_AND_UPDATE_PASS","source_repo":"Janus_Genesis","source_run":48325004726,"pair":PAIR["sha256"],"first_step":a["step"],"final_step":b["step"],"experiment":one,"repeat_exact":True,"native_admission":False,"historical_continuation":False,"gs_delta":0}
    Path("nimb-r3-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("NIMB_R3_NATIVE="+json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
