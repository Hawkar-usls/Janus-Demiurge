"""Real bounded worker: reproduce a frozen public research exam, no training."""
import argparse,json,os,sys,time
from pathlib import Path
import research_policy as p
def main():
    a=argparse.ArgumentParser();a.add_argument("--task",choices=p.TASKS,required=True);a.add_argument("--source",type=Path,required=True);a.add_argument("--archive",type=Path,required=True);a.add_argument("--out",type=Path,required=True);args=a.parse_args()
    start=time.monotonic();args.out.mkdir(parents=True,exist_ok=True)
    import torch
    import p01j_numerical_grounding as n
    torch.set_num_threads(1)
    root=args.archive/"research/organism_homeostasis/weight_archive"
    j=root/"exam10/47644846048";i=root/"exam09/47643395736";h=root/"exam08/47642783313"
    parent=args.source/"janus_model/checkpoints/promoted.pt"
    task=args.task
    expected={"base":"77508c06b17a832bfc78281998a2540d9e94144ca17b5afbc57186705cbe2274",
      "byte_control":"4753acc168a916d55e929fa24a39f06f71bff4ed7b58684e876063b1c8d8a525",
      "digit_grounded":"1eab87847ffec5c31b05d3502d80e52494812412935b57e52bf05ce7a0c7d5e9"}
    ref=j/(task+"_exam.json")
    checks={parent:p.BASE,j/"exam.json":p.EXAM,ref:expected[task]}
    if task!="base":
        checks.update({h/"sequence_attention.pt":n.SEQUENCE_PARENT,i/"attention_consolidation.pt":n.COMP_PARENT,
          j/(task+"_mixed.pt"):{"byte_control":"6b71aabf09f7b1eea77d41dd3587f0df32aa12302ceafad5a18ca3843a066617",
            "digit_grounded":"4da2f5c80205bf7f381338040b666ac6da5cc0769b9309c5dad3202987f1b509"}[task]})
    assert all(n.digest(k)==v for k,v in checks.items()),"PINNED_SOURCE_MISMATCH"
    base,_=n.load_checkpoint(parent,expected_sha256=p.BASE);base.eval();model=base
    if task!="base":
        s=torch.load(h/"sequence_attention.pt",map_location="cpu",weights_only=True)
        c=torch.load(i/"attention_consolidation.pt",map_location="cpu",weights_only=True)
        d=torch.load(j/(task+"_mixed.pt"),map_location="cpu",weights_only=True)
        assert s["base_sha256"]==c["base_sha256"]==d["base_sha256"]==p.BASE
        assert d["composition_parent_sha256"]==n.COMP_PARENT and d["numeric"]==(task=="digit_grounded")
        seq=n.Cortex(base,s["adapter"],True);seq.sequence.load_state_dict(s["sequence"],strict=True);seq.eval()
        prior=n.CompositionRoute(seq,True);prior.extra.load_state_dict(c["extra"],strict=True);prior.eval()
        model=n.NumberRoute(prior,task=="digit_grounded");model.extra.load_state_dict(d["extra"],strict=True);model.eval()
    for param in model.parameters():param.requires_grad_(False)
    snap={k:v.detach().clone() for k,v in model.state_dict().items()}
    rows=json.loads((j/"exam.json").read_text());original=json.loads(ref.read_text())
    actual=n.gen_eval(model,rows)
    assert len(actual)==len(original)==128
    fields=("prompt","expected","correct","utf8","termination","blank")
    flags=all(all(a[k]==b[k] for k in fields) for a,b in zip(actual,original))
    raw=all(a["raw"]==b["raw"] for a,b in zip(actual,original))
    assert n.tensors_equal(model,snap) and all(n.digest(k)==v for k,v in checks.items())
    out=args.out/"outputs.json";n.write(out,actual);s=n.stats(actual)
    r=p.seal({"schema":"janus.mcp.worker.r1","batch_id":p.BATCH,"task":task,"run_id":int(os.environ["GITHUB_RUN_ID"]),
       "attempt":int(os.environ["GITHUB_RUN_ATTEMPT"]),"worker_commit":os.environ["WORKER_COMMIT"],"archive_commit":p.ARCHIVE,
       "source_commit":p.SOURCE,"exam_sha256":p.EXAM,"base_sha256":p.BASE,"n":s["n"],"correct":s["correct"],
       "raw_match":raw,"flags_match":flags,"utf8":s["utf8_valid"],"eos":s["eos"],"output_sha256":n.digest(out),
       "duration_ms":int((time.monotonic()-start)*1000),"status":"REPRODUCED" if raw and flags and s["correct"]==p.TASKS[task] else "HOLD",
       "production_authority":False})
    n.write(args.out/"receipt.json",r);print("MCP_WORKER_RECEIPT="+json.dumps(r,sort_keys=True),flush=True)
    if r["status"]!="REPRODUCED":raise SystemExit(1)
if __name__=="__main__":main()
