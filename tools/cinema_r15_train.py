"""R1.5 isolated native curriculum, context expansion, retention and generation exam."""
import copy, hashlib, json, os, random, math
from dataclasses import replace
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer as T, JanusTinyTransformer, parameter_count
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.train_registry import load_checkpoint, save_checkpoint, tokens, eval_loss
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.competency_baseline import TASKS
from tools.key_cat_log_daily import sha,write_once
OUT=Path("runtime/cinema-r15")
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prompt(s):return "Q: Return JSON theme for: "+s+"\nJANUS:"
def target(k):return json.dumps({"theme":k},separators=(",",":"))
def make_pair(p,a):
    pids=T.encode(p,bos=True); ids=pids+T.encode(a,eos=True)
    x=torch.tensor(ids[:-1],dtype=torch.long)
    y=torch.tensor(ids[1:],dtype=torch.long);y[:len(pids)-1]=-100
    return x,y
def batch(rows,ctx):
    pairs=[make_pair(p,a) for p,a in rows];n=max(len(x) for x,y in pairs)
    if n>ctx:raise ValueError("context overflow")
    x=torch.full((len(rows),n),T.EOS,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(pairs):x[i,:len(a)]=a;y[i,:len(b)]=b
    return x,y
def expanded(model):
    old=model.config.context_length
    if old!=128:raise ValueError("unexpected original context")
    new=JanusTinyTransformer(replace(model.config,context_length=256))
    s=copy.deepcopy(model.state_dict())
    s["pos.weight"]=torch.cat([s["pos.weight"],s["pos.weight"].clone()],dim=0)
    new.load_state_dict(s,strict=True);new.eval()
    return new
@torch.no_grad()
def reply(m,p,seed):
    ids=T.encode(p,bos=True)
    if len(ids)>m.config.context_length:return None
    torch.manual_seed(seed)
    out=m.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=40,temperature=0.05,top_k=1)
    return T.decode(out[0].tolist()[len(ids):]).strip()
def evaluate(m,rows):
    result=[]
    for i,(ident,s,k) in enumerate(rows):
        out=reply(m,prompt(s),1500+i);format_ok=False;correct=False
        try:
            d=json.loads(out)
            format_ok=isinstance(d,dict) and set(d)=={"theme"} and isinstance(d["theme"],str)
            correct=format_ok and d["theme"]==k
        except (ValueError,TypeError):pass
        result.append({"id":ident,"format":format_ok,"semantic_label":correct,"output_sha256":hashlib.sha256((out or "").encode()).hexdigest(),"output":out})
    return {"n":len(rows),"format":sum(r["format"] for r in result),"semantic":sum(r["semantic_label"] for r in result),"rows":result}
def retention(m):
    return sum(reply(m,"Q: "+p+"\nJANUS:",1700+i)==expected for i,(_,p,expected) in enumerate(TASKS))
def anchor(m):
    # Same original 128-token windows for both architectures.
    stream=tokens(DEFAULT_ANCHOR);g=torch.Generator().manual_seed(1366);scores=[]
    m.eval()
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            from janus_model.train_registry import batch_from
            x,y=batch_from(stream,EVAL_BATCH_SIZE,128,g);_,loss=m(x,y);scores.append(float(loss))
    return sum(scores)/len(scores)
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":raise ValueError("runtime")
    torch.set_num_threads(2);torch.manual_seed(1505);rng=random.Random(1505)
    doc=json.loads(Path("janus_model/curricula/CINEMA_R15.json").read_text());ck=preflight(PROMOTED)
    original,_=load_checkpoint(PROMOTED);original.eval();candidate=expanded(original)
    probe=torch.tensor([T.encode("Q: test\nJANUS:",bos=True)])
    with torch.no_grad():parity=float((original(probe)[0]-candidate(probe)[0]).abs().max())
    if parity>1e-5:raise ValueError("expansion changed old logits")
    train=[(prompt(s),target(k)) for k,ss in doc["train"].items() for s in ss]
    replay=[("Q: "+p+"\nJANUS:",a) for p,a in doc["replay"]]
    test=doc["holdout"]
    if set(s for _,s,_ in test)&{s for ss in doc["train"].values() for s in ss}:raise ValueError("split overlap")
    before=evaluate(original,test);expanded_before=evaluate(candidate,test);base_anchor=anchor(original);base_ret=retention(original)
    optim=torch.optim.AdamW(candidate.parameters(),lr=2e-4,weight_decay=0.01)
    losses=[];candidate.train()
    for i in range(240):
        rows=rng.sample(train,6)+rng.sample(replay,2);x,y=batch(rows,256)
        logits,_=candidate(x);loss=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1),ignore_index=-100)
        # Distill on authored replay prompts, not the frozen evaluation anchor.
        rx,_=batch(rng.sample(replay,3),128)
        with torch.no_grad():teacher=original(rx)[0]
        pred=candidate(rx)[0]
        kl=F.kl_div(F.log_softmax(pred,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1).mean()
        total=loss+0.75*kl
        optim.zero_grad();total.backward();torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.0);optim.step()
        losses.append(float(total.detach()))
    candidate.eval();after=evaluate(candidate,test);cand_anchor=anchor(candidate);cand_ret=retention(candidate)
    # Demonstrate real 256-token forward pass, not long-context understanding.
    with torch.no_grad():long_shape=list(candidate(torch.tensor([[65]*220]))[0].shape)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/"candidate.pt"
    save_checkpoint(path,candidate,{"origin_checkpoint":ck,"experiment":"CINEMA_R15","native_admission":False})
    receipt={"schema":"janus.cinema.r15.training.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"baseline_checkpoint":ck,"candidate_sha256":digest(path),"curriculum_sha256":digest("janus_model/curricula/CINEMA_R15.json"),"failed_receipts":doc["failed_receipts"],"context":{"old":128,"new":256,"short_logits_max_abs_difference":parity,"long_forward_shape":long_shape},"parameters":{"old":parameter_count(original),"new":parameter_count(candidate)},"training":{"steps":len(losses),"examples":len(train),"replay":len(replay),"first_loss":losses[0],"last_loss":losses[-1],"native_gradient_updates":True},"baseline":before,"expanded_untrained":expanded_before,"candidate":after,"retention":{"anchor_sha256":contract_identity()["anchor"]["sha256"],"baseline_loss":base_anchor,"candidate_loss":cand_anchor,"relative_regression":cand_anchor/base_anchor-1,"baseline_fixed_correct":base_ret,"candidate_fixed_correct":cand_ret,"fixed_total":len(TASKS)},"admission":{"status":"HOLD_RESEARCH_CANDIDATE_ONLY","anchor_within_1_percent":cand_anchor<=1.01*base_anchor,"fixed_nonregression":cand_ret>=base_ret,"semantic_gain":after["semantic"]>before["semantic"],"independent_snap":False},"paid_budget":0,"provider_calls":0,"home_admission":False,"gs_delta":None}
    receipt["receipt_sha256"]=sha(receipt);(OUT/"RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("CINEMA_R15",json.dumps({k:v for k,v in receipt.items() if k not in ("baseline","candidate","expanded_untrained")}))
    print("RESULTS",json.dumps({k:{f:receipt[k][f] for f in ("n","format","semantic")} for k in ("baseline","expanded_untrained","candidate")}))
    commit=write_once("metabolism","cinema-r15-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"])
    print("RECEIPT_COMMIT",commit)
if __name__=="__main__":main()
