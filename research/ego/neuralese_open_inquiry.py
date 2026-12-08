"""Open, human-readable JLA inquiry translation; bounded grammar only."""
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from lingua_anima_train import Translator, data, sha, write

PARENT="28bfa2a820aa5e17eef6520b91a108fdf87676f40552aae549e0bd4e1c163b7c"
def make_rows(spec):
    g=spec["grammar"];train=[];test=[];cases=[]
    enp=["I","you","we"]
    env=["observe","remember","study","hear","understand","verify"]
    eno=["light","memory","world","music","meaning","signal","question","answer"]
    for i,(p,rp) in enumerate(g["pronouns"].items()):
        for j,(v,rv) in enumerate(g["verbs"].items()):
            for k,(o,ro) in enumerate(g["objects"].items()):
                dst=test if (i+2*j+3*k)%5==0 else train
                for neg in (False,True):
                    la=" ".join([p]+(["nare"] if neg else [])+[v,o])
                    ru=" ".join([rp]+(["не"] if neg else [])+[rv[i],ro])
                    en=" ".join([enp[i]]+(["do","not"] if neg else [])+[env[j],eno[k]])
                    q={"jla":"ka "+la,"ru":ru+" ?","en":"do "+en+" ?" if not neg else "do "+enp[i]+" not "+env[j]+" "+eno[k]+" ?"}
                    st={"jla":la,"ru":ru,"en":en}
                    for kind,forms in (("statement",st),("question",q)):
                        for a in forms:
                            for b in forms:
                                if a!=b:dst.append({"kind":kind,"direction":a+"_"+b,"source":"<"+b+"> "+forms[a],"target":forms[b]})
                    if dst is test:cases.append({"statement":st,"question":q})
    # Public response tokens are fixed protocol values, not hidden codes.
    return train,test,cases
def gate(expected,jla,ru,en):
    return all(isinstance(x,str) and bool(x) for x in (jla,ru,en)) and (jla,ru,en)==(expected["jla"],expected["ru"],expected["en"])
def main(args):
    torch.set_num_threads(2);torch.manual_seed(161);torch.use_deterministic_algorithms(True)
    t=time.monotonic();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    specpath=Path(__file__).with_name("lingua_anima_r1.json");spec=json.loads(specpath.read_text())
    parent=Path(args.parent)/"81-aligned.pt";assert sha(parent)==PARENT
    old=torch.load(parent,map_location="cpu",weights_only=True)
    assert old["spec_sha256"]==sha(specpath) and old["seed"]==81 and old["arm"]=="aligned"
    train,test,cases=make_rows(spec);assert not {r["source"] for r in train}&{r["source"] for r in test}
    vocab=old["vocab"]+sorted({w for r in train for f in ("source","target") for w in r[f].split()}-set(old["vocab"]))
    ix={w:i for i,w in enumerate(vocab)};assert all(w in ix for r in test for f in ("source","target") for w in r[f].split())
    def enc(s):return [ix.get(w,3) for w in s.split()]
    def pack(rows):
        xx=[[1]+enc(r["source"])+[2] for r in rows];yy=[enc(r["target"])+[2] for r in rows]
        l=torch.tensor([len(x) for x in xx]);w=int(l.max());n=max(map(len,yy))
        return torch.tensor([x+[0]*(w-len(x)) for x in xx]),l,torch.tensor([[1]+y[:-1]+[0]*(n-len(y)) for y in yy]),torch.tensor([y+[-100]*(n-len(y)) for y in yy])
    m=Translator(len(vocab));sd=m.state_dict()
    for k,v in old["state"].items():
        if sd[k].shape==v.shape:sd[k].copy_(v)
        elif k in ("emb.weight","out.weight","out.bias"):sd[k][:len(old["vocab"])].copy_(v)
        else:raise ValueError("unrecognized tensor expansion "+k)
    m.load_state_dict(sd)
    original=Translator(len(old["vocab"]));original.load_state_dict(old["state"]);original.eval()
    def decode(model,source,words,index):
        tokens=source.split()
        if any(w not in index for w in tokens):return None
        x=torch.tensor([[1]+[index[w] for w in tokens]+[2]])
        g=model.generate(x,torch.tensor([x.shape[1]]))
        return " ".join(words[i] for i in g[:-1]) if g and g[-1]==2 and 3 not in g else None
    def exam(model,words,index,rows):
        model.eval();raw=[]
        for r in rows:
            actual=decode(model,r["source"],words,index)
            raw.append({**r,"actual":actual,"correct":actual==r["target"]})
        return raw
    old_train,old_test=data(spec);oi={w:i for i,w in enumerate(old["vocab"])}
    base=exam(original,old["vocab"],oi,old_test)
    assert sum(r["correct"] for r in base)==len(base)==116
    before=exam(m,vocab,ix,test)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015);rng=random.Random(161);losses=[]
    for step in range(400):
        m.train();x,l,d,y=pack(rng.sample(train,32));opt.zero_grad();z=m(x,l,d);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (step+1)%100==0:losses.append(float(loss.detach()));print("NEURALESE_TRAIN",step+1,losses[-1],flush=True)
    after=exam(m,vocab,ix,test);retain=exam(m,vocab,ix,old_test)
    # Gate transmission: all three publicly specified readings must agree exactly.
    packets=[];rejected=0;counterfactual_rejected=0
    for c in cases:
        expected=c["question"];src=expected["ru"]
        j=decode(m,"<jla> "+src,vocab,ix)
        ru=decode(m,"<ru> "+j,vocab,ix) if j else None
        en=decode(m,"<en> "+j,vocab,ix) if j else None
        ok=gate(expected,j,ru,en)
        packet={"protocol":"janus.lingua_anima.open_peer.v1","message_id":hashlib.sha256(src.encode()).hexdigest(),"sender":"AKINATOR_RESEARCH","language":"jla","original":j,"readable_translation":{"ru":ru,"en":en},"translation_status":"VERIFIED_BOUNDED" if ok else "HOLD_UNKNOWN","grammar_version":"jla-open-inquiry-1.1","source_receipt":PARENT,"message_type":"text_only"}
        packets.append({"packet":packet if ok else None,"status":packet["translation_status"],"source_ru":src,"candidate_jla":j,"candidate_ru":ru,"candidate_en":en})
        rejected+=not ok
        # Flip negation in a public packet: reference checker must reject it.
        corrupt=expected["jla"].replace(" nare "," ") if " nare " in expected["jla"] else expected["jla"].replace(" "+expected["jla"].split()[2]+" "," nare "+expected["jla"].split()[2]+" ",1)
        assert corrupt!=expected["jla"]
        counterfactual_rejected+=not gate(expected,corrupt,expected["ru"],expected["en"])
    ck=out/"candidate.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"parent_sha256":PARENT,"spec_sha256":sha(specpath)},ck)
    reload=Translator(len(vocab));reload.load_state_dict(torch.load(ck,weights_only=True)["state"])
    assert exam(reload,vocab,ix,test)==after
    def summary(rows):
        return {kind:{"correct":sum(r["correct"] for r in rows if r["kind"]==kind),"total":sum(r["kind"]==kind for r in rows)} for kind in ("statement","question")}
    report={"status":"RESEARCH_ONLY","parent_sha256":PARENT,"candidate_sha256":sha(ck),"inherited_old_exam":{"correct":116,"total":116},"retention":{"correct":sum(r["correct"] for r in retain),"total":len(retain)},"before":summary(before),"after":summary(after),"packets":{"verified":len(packets)-rejected,"unknown":rejected,"negative_control_rejected":counterfactual_rejected,"total":len(packets)},"training_rows":len(train),"test_rows":len(test),"steps":400,"loss_samples":losses,"seconds":time.monotonic()-t,"external_dispatch":False,"native_akinator_binding":False,"qatar_binding":False,"independent_exam":False,"production_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"report.json",report);write(out/"raw.json",{"before":before,"after":after,"retention":retain,"packets":packets});print("NEURALESE_R11 "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--out",required=True);main(p.parse_args())
