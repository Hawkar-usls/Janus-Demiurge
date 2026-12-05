"""R3.1 paired source-grounded decision exam, isolated memory only.
Same frozen checkpoint, questions, permutations and prompt lengths in all arms.
No provider secrets, no active memory writes, no independent SNAP claim.
"""
import hashlib,itertools,json,sys,tempfile,unittest
from pathlib import Path
from janus_model import memory_cortex_growth as g
from tools import key_r29_resource_autonomy as intake
IDS=("2611.05612v2","2611.08461v1")
# Answers are source-specific facts or abstention, not claims of scientific validity.
CASES=[
 ("Whiel","Which proof system?",("Lean","Coq","unknown"),"Lean",0,"Lean-certified reasoning"),
 ("Whiel","Program type?",("imperative","functional","unknown"),"imperative",0,"imperative relational programs"),
 ("Quantum Knowledge Distillation","Transferred output?",("predictions","hardware","unknown"),"predictions",1,"transfers predictions, representations"),
 ("Quantum Knowledge Distillation","Transferred internal information?",("representations","licenses","unknown"),"representations",1,"transfers predictions, representations"),
 ("Whiel","Measured speedup?",("2x","10x","unknown"),"unknown",0,"Lean-certified reasoning"),
 ("Quantum Knowledge Distillation","Measured accuracy gain?",("5%","20%","unknown"),"unknown",1,"transfers predictions, representations")
]
DECOYS=("quantum machine learning","imperative relational programs")
def make_prompt(q,choices,span):
    # 40-byte source field; all arms same prompt byte length for a given permutation.
    if len(span.encode())>40:raise ValueError("evidence bound")
    return "Evidence:"+span.ljust(40)+"\n"+q+" "+" ".join(k+"="+v for k,v in zip("ABC",choices))+"\nAnswer:"
def source_records(history):
    root=Path(history);state=g.new_state();scan=g.read_key_leads(state,root)
    records=[]
    for ident in IDS:
        if "arxiv:"+ident not in state["beetle_queue"]:raise g.Hold("KEY_R31_REQUIRED_LEAD_MISSING")
        item=state["beetle_queue"]["arxiv:"+ident]
        d=json.loads(g.raw_from_tree(root,"key-history/r29/outcomes/"+ident+".json",65536))
        expected=d["result"]
        raw=intake.transport(intake.target_url(ident))
        actual=intake.parse_text(raw,ident,expected["title"],"html")
        if any(actual[k]!=expected[k] for k in ("source","title","abstract_excerpt","abstract_sha256")):raise g.Hold("KEY_R31_PRIMARY_CHANGED")
        records.append({"id":ident,"title":actual["title"],"excerpt":actual["abstract_excerpt"],"abstract_sha256":actual["abstract_sha256"],"origin":item["key_provenance"]})
    return records,scan
def explicit_control(span,q,gold):
    if q=="Which proof system?" and "Lean-certified" in span:return "Lean"
    if q=="Program type?" and "imperative relational" in span:return "imperative"
    if q=="Transferred output?" and "transfers predictions" in span:return "predictions"
    if q=="Transferred internal information?" and "representations" in span:return "representations"
    return "unknown"
def run(history):
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1)
    cp=Path("janus_model/checkpoints/promoted.pt");checksum=hashlib.sha256(cp.read_bytes()).hexdigest()
    model,_=load_checkpoint(cp);model.eval()
    def weight_hash():
        h=hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):
            h.update(k.encode());h.update(bytes(v.detach().cpu().contiguous().clone().untyped_storage()))
        return h.hexdigest()
    weights=weight_hash()
    result={"schema":"janus.key.r31.paired_knowledge_exam.v1","checkpoint_sha256":checksum,"active_memory_modified":False,"training_admitted":False,"paid_provider_calls":0,"independent_snap":False,"gs_delta":None,"cases":[]}
    try:
        records,scan=source_records(history)
        result["source_scan"]=scan
        result["verified_source_ids"]=[r["id"] for r in records]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);state=g.new_state()
            digests=[]
            for r in records:
                raw=(r["title"]+"\n\n"+r["excerpt"]+"\n").encode()
                g.add_text(root,state,raw,{"kind":"ISOLATED_REVALIDATED_ABSTRACT_EXCERPT","primary_id":"arxiv:"+r["id"],"key_provenance":r["origin"]})
                digests.append(g.digest(raw))
            g.publish(root,state,"ISOLATED_KEY_R31_EXAM");g.write_json(root/"STATE.json",g.sealed(state))
            with torch.no_grad():
                for query,q,choices,gold,idx,span in CASES:
                    r=records[idx]
                    found=g.query(root,query)
                    matched=any(c["sha256"]==digests[idx] and c["origin"]["primary_id"]=="arxiv:"+r["id"] for c in found["citations"])
                    if not matched or span not in r["excerpt"]:raise g.Hold("KEY_R31_RETRIEVAL_OR_SPAN_MISMATCH")
                    decoy=DECOYS[idx]
                    if decoy not in records[1-idx]["excerpt"]:raise g.Hold("KEY_R31_DECOY_MISMATCH")
                    row={"question":q,"gold":gold,"source_id":r["id"],"source_sha256":digests[idx],"citation_retrieved":matched,"arms":{}}
                    for arm,evidence in (("without_memory",""),("matched_memory",span),("wrong_source",decoy)):
                        votes=[]
                        for order in itertools.permutations(choices):
                            prompt=make_prompt(q,order,evidence)
                            if len(prompt.encode())+2>model.config.context_length:raise g.Hold("KEY_R31_CONTEXT_TRUNCATION")
                            scores=[continuation_avg_nll(model,prompt,k) for k in "ABC"]
                            votes.append(order[min(range(3),key=lambda j:scores[j])])
                        row["arms"][arm]={"correct":sum(v==gold for v in votes),"total":6,"all_orders_correct":all(v==gold for v in votes),"votes":votes,
                            "deterministic_control":explicit_control(evidence,q,gold),"evidence_authorizes_answer":arm=="matched_memory" and gold!="unknown"}
                    result["cases"].append(row)
        result["metrics"]={}
        for arm in ("without_memory","matched_memory","wrong_source"):
            rs=[r["arms"][arm] for r in result["cases"]]
            result["metrics"][arm]={"native_correct":sum(r["correct"] for r in rs),"native_total":len(rs)*6,"all_orders_correct":sum(r["all_orders_correct"] for r in rs),"cases":len(rs),
                "control_correct":sum(r["deterministic_control"]==c["gold"] for r,c in zip(rs,result["cases"])),"unsupported_native_answers":sum(sum(v!="unknown" for v in r["votes"]) for r,c in zip(rs,result["cases"]) if c["gold"]=="unknown" or arm=="wrong_source")}
        result["status"]="PAIRED_EXAM_OBSERVED"
    except (g.Hold,intake.Hold) as e:result["status"]="HOLD";result["reason"]=str(e)
    result["weights_unchanged"]=weights==weight_hash()
    result["checkpoint_unchanged"]=checksum==hashlib.sha256(cp.read_bytes()).hexdigest()
    result["limitations"]="Six authored source-bound cases; explicit rule is authored control; same checkpoint and equal ASCII prompt lengths; no independent test or active Cortex publication; wrong-source abstention separately measured."
    assert result["weights_unchanged"] and result["checkpoint_unchanged"]
    result=g.sealed(result)
    Path("key-r31-paired.json").write_text(json.dumps(result,indent=2)+"\n")
    print("KEY_R31_PAIRED "+json.dumps(result))
    if result["status"]=="HOLD":raise SystemExit(2)
class Tests(unittest.TestCase):
    def test_prompt_lengths(self):
        for _,q,c,_,_,span in CASES:
            self.assertEqual(len(make_prompt(q,c,span).encode()),len(make_prompt(q,c,"").encode()))
            self.assertLessEqual(len(make_prompt(q,c,span).encode())+2,128)
    def test_control_abstain(self):
        self.assertEqual(explicit_control("","Which proof system?","Lean"),"unknown")
    def test_control_supported(self):
        for _,q,_,gold,_,span in CASES:self.assertEqual(explicit_control(span,q,gold),gold)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:run(sys.argv[1])
