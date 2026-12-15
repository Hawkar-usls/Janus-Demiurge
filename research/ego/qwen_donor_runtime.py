"""Research-only native speech candidate with dynamic donor lexicon lookup.
Run from the historical native directory. No donor LLM generation, no API,
no model-issued actions. The 128-byte native context and binary training scope
remain limitations. This runtime never claims HOME admission.
"""
import argparse,hashlib,io,json,pathlib,zipfile
import numpy as np
import torch
import evolution as e
from qwen_donor import GGUFDonor,Perception,ARCHIVE,PARENTS

def byte_decoder():
    b=list(range(33,127))+list(range(161,173))+list(range(174,256))
    c=b[:];n=0
    for i in range(256):
        if i not in b:b.append(i);c.append(256+n);n+=1
    return {chr(k):v for k,v in zip(c,b)}

def dynamic_bank(donor,prompt):
    text=prompt.encode("utf-8")
    if len(text)+1>120:raise ValueError("native context: prompt must fit 120 UTF-8 bytes")
    decoded=byte_decoder();enc=donor.tk.encode(prompt)
    recovered=bytearray();ids=[donor.bos]
    for token,tid in zip(enc.tokens,enc.ids):
        chunk=bytes(decoded[c] for c in token)
        recovered.extend(chunk);ids.extend([tid]*len(chunk))
    if bytes(recovered)!=text or len(ids)!=len(text)+1:raise ValueError("BPE byte alignment failed")
    unique=sorted(set(ids));mapping={i:j for j,i in enumerate(unique)}
    bank=torch.from_numpy(np.stack([donor.vector(i) for i in unique]).astype(np.float32))
    if not torch.isfinite(bank).all():raise ValueError("nonfinite donor weights")
    return bank,{prompt:[mapping[i] for i in ids]}

@torch.no_grad()
def generate(parent,history,model,prompt):
    ctx,*_,route=model.perception([{"prompt":prompt}])
    ids=e.ByteTokenizer.encode(prompt,bos=True);gen=[];eos=False
    for _ in range(8):
        x=torch.tensor([ids+gen]);raw,_=parent(x)
        d=torch.tensor([[e.ByteTokenizer.BOS]+gen])
        delta=history.decode(parent.token(d),ctx)
        nxt=int((raw[0,-1]+delta[0,-1]).argmax())
        gen.append(nxt)
        if nxt==e.ByteTokenizer.EOS:eos=True;break
    return {"raw":e.ByteTokenizer.decode(gen),"tokens":gen,"eos":eos,"route_on":bool(route[0]>=0),
            "authority":"research_only","scope":"binary comparison pilot, not general dialogue"}

def main():
    p=argparse.ArgumentParser();p.add_argument("--gguf",type=pathlib.Path,required=True)
    p.add_argument("--archive",type=pathlib.Path,required=True)
    p.add_argument("--candidate",type=pathlib.Path,required=True);p.add_argument("--candidate-sha",required=True)
    p.add_argument("--seed",type=int,choices=sorted(PARENTS),required=True);p.add_argument("--prompt",required=True)
    a=p.parse_args();torch.set_num_threads(2)
    if e.sha(a.archive)!=ARCHIVE or e.sha(a.candidate)!=a.candidate_sha:raise ValueError("file digest mismatch")
    obj=torch.load(a.candidate,map_location="cpu",weights_only=True)
    if obj["production_admission"] is not False or obj["inherited_sha"]!=PARENTS[a.seed]:raise ValueError("candidate metadata mismatch")
    donor=GGUFDonor(a.gguf)
    if obj["source"]["header_sha256"]!=donor.header_sha:raise ValueError("source header mismatch")
    state=obj["state"];permutation=state["permutation"]
    if not torch.equal(permutation,torch.arange(len(permutation))):raise ValueError("only direct donor candidates may be used")
    bank,seq=dynamic_bank(donor,a.prompt)
    for (name,tid),digest in donor.used.items():
        old=obj["source"]["raw_row_sha256"].get(f"{name}:{tid}")
        if old is not None and old!=digest:raise ValueError("known row changed")
    donor.f.close()
    parent,_=e.load_checkpoint(pathlib.Path("janus_model/checkpoints/promoted.pt"),expected_sha256=e.WEIGHTS);parent.eval()
    with zipfile.ZipFile(a.archive) as z:
        raw=z.read(f"{a.seed}-causal_transfer.pt")
    if hashlib.sha256(raw).hexdigest()!=PARENTS[a.seed]:raise ValueError("history mismatch")
    history=e.CausalSpecialist(parent.config.d_model);history.load_state_dict(torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)["state"],strict=True);history.eval()
    model=Perception(parent,history,bank,seq)
    # Dynamic bank differs per prompt, but the trained projection and encoder
    # are recovered exactly. No labels or test mappings are provided.
    missing,unexpected=model.load_state_dict({k:v for k,v in state.items() if k!="permutation"},strict=False)
    if unexpected or any(k not in ("permutation","donor_bank") and not k.startswith(("parent.","history.")) for k in missing):raise ValueError("candidate tensor mismatch")
    model.eval();model.routing=True
    result=generate(parent,history,model,a.prompt)
    result["candidate_sha256"]=a.candidate_sha;result["donor_rows"]=len(bank)
    print(json.dumps(result,ensure_ascii=True))
if __name__=="__main__":main()
