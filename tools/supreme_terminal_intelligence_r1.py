"""Bounded terminal action selection: actual frozen JANUS, experimental adapters.
Not official Terminal-Bench; not original RUBICON/SWARM/TRIFORCE integration.
No arbitrary shell, credentials, network calls, or hidden-test feedback.
"""
import collections, hashlib, json, os, random, subprocess, sys, tempfile, time
from pathlib import Path
import torch
from janus_model.model import ByteTokenizer as T, JanusModelConfig, JanusTinyTransformer
from janus_model.checkpoint_admission import preflight, checked_config, sha256_file

PIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
MODES=("native_menu","shadow_execution_feedback","shadow_three_views","shadow_combined")
def seal(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def cohort():
    rng=random.Random(20261208)
    rows=[]
    for i in range(4):
        nums=[rng.randrange(11,90) for _ in range(4)]
        text="\n".join(map(str,nums))+"\n"
        fixtures={"data.txt":text,"other.txt":"unrelated\n"}
        specs=[
            ("count","Count lines in data.txt", [["wc","-l","data.txt"],["wc","-w","missing.txt"],["head","-n","1","data.txt"]], f"4 data.txt"),
            ("sort","Sort data.txt numerically", [["sort","-n","data.txt"],["sort","-r","data.txt"],["sort","missing.txt"]], "\n".join(map(str,sorted(nums)))),
            ("first","Show first line of data.txt", [["head","-n","1","data.txt"],["tail","-n","1","data.txt"],["cat","missing.txt"]], str(nums[0])),
            ("last","Show last line of data.txt", [["tail","-n","1","data.txt"],["head","-n","1","data.txt"],["cat","missing.txt"]], str(nums[-1])),
        ]
        for name,goal,opts,gold in specs:
            if name in ("first","last") and nums[0]==nums[-1]:
                continue
            if name=="sort" and sorted(nums)==sorted(nums,reverse=True):
                continue
            rng.shuffle(opts)
            rows.append(dict(id=f"{name}-{i}",goal=goal,options=opts,files=fixtures,expected=gold))
    return rows

def ask(model,task,order,view):
    # No expected output or hidden label enters the prompt.
    goal=task["goal"]
    headings=[goal, "Choose command: "+goal, "Task: "+goal]
    prompt=headings[view]+"\n"+"\n".join(chr(65+j)+": "+" ".join(task["options"][k]) for j,k in enumerate(order))+"\nAnswer:"
    ids=T.encode(prompt,bos=True)
    x=torch.tensor([ids[-model.config.context_length:]],dtype=torch.long)
    with torch.no_grad():
        logits,_=model(x)
        scores=logits[0,-1,[65,66,67]].softmax(0).tolist()
    return {k:scores[j] for j,k in enumerate(order)},len(ids),len(x[0]),hashlib.sha256(prompt.encode()).hexdigest()

def run_command(task,index):
    cmd=task["options"][index]
    # All commands generated from frozen authored menu, never model-supplied argv.
    assert cmd[0] in {"wc","sort","head","tail","cat"}
    with tempfile.TemporaryDirectory() as tmp:
        for name,body in task["files"].items():
            Path(tmp,name).write_text(body,encoding="utf-8")
        r=subprocess.run(cmd,cwd=tmp,env={"PATH":"/usr/bin:/bin","LC_ALL":"C"},capture_output=True,text=True,timeout=2,check=False)
    return {"index":index,"argv":cmd,"returncode":r.returncode,"stdout":r.stdout[:1024],"stderr":r.stderr[:1024]}

def attempt(model,task,mode):
    start=time.monotonic()
    orders=[[0,1,2],[1,2,0],[2,0,1]]
    views=3 if mode in ("shadow_three_views","shadow_combined") else 1
    retry=mode in ("shadow_execution_feedback","shadow_combined")
    sums=collections.Counter(); evidence=[]
    for i in range(views):
        score,n,used,h=ask(model,task,orders[i],i)
        sums.update(score);evidence.append({"order":orders[i],"scores":score,"prompt_bytes":n,"context_bytes":used,"prompt_sha256":h})
    ranking=sorted(sums,key=lambda k:(-sums[k],k))
    calls=[]
    for index in ranking[:3 if retry else 1]:
        calls.append(run_command(task,index))
        if calls[-1]["returncode"]==0: break
    last=calls[-1]
    ok=last["returncode"]==0 and " ".join(last["stdout"].split())==" ".join(task["expected"].split())
    return {"id":task["id"],"pass":ok,"model_calls":views,"forward_context_bytes":sum(x["context_bytes"] for x in evidence),"command_calls":len(calls),"views":evidence,"executions":calls,"elapsed_seconds":time.monotonic()-start}

def main(path):
    torch.set_num_threads(2);torch.manual_seed(1)
    path=Path(path);preflight(path,expected_sha256=PIN)
    obj=torch.load(path,map_location="cpu",weights_only=True)
    model=JanusTinyTransformer(JanusModelConfig.from_dict(checked_config(obj["config"])))
    model.load_state_dict(obj["model_state"],strict=True);model.eval().requires_grad_(False)
    rows=cohort(); result={}
    for mode in MODES:
        traces=[attempt(model,t,mode) for t in rows]
        result[mode]={"correct":sum(t["pass"] for t in traces),"total":len(rows),"model_calls":sum(t["model_calls"] for t in traces),"command_calls":sum(t["command_calls"] for t in traces),"context_bytes":sum(t["forward_context_bytes"] for t in traces),"wall_seconds":sum(t["elapsed_seconds"] for t in traces),"traces":traces}
    comparisons={}
    base=result[MODES[0]]["traces"]
    for mode in MODES[1:]:
        arm=result[mode]["traces"]
        comparisons[mode]={"gained":sum(b["pass"] is False and a["pass"] for b,a in zip(base,arm)),"lost":sum(b["pass"] and a["pass"] is False for b,a in zip(base,arm))}
    assert sha256_file(path)==PIN
    out={"schema":"janus.supreme.terminal-shadow.v1","checkpoint_sha256":PIN,"model_parameters":sum(p.numel() for p in model.parameters()),"source_commit":"cbc87263d318dc944b91de91c2473cc4fe81197e","cohort_sha256":seal(rows),"tasks":rows,"results":result,"paired":comparisons,"paid_api_calls":0,"training_steps":0,"official_terminal_bench_score":None,"gs_delta":0,"status":"AUTHORED_MENU_PILOT_ONLY","original_organ_admission":{"native_free_generation":"HOLD","RUBICON":"HOLD_NO_VERIFIED_TERMINAL_ADAPTER","SWARM_TRIFORCE":"HOLD_NO_VERIFIED_TERMINAL_ADAPTER","full_symbiosis":"HOLD_NO_VERIFIED_TERMINAL_ADAPTER","EGO_SNAP":"HOLD_INDEPENDENT_REVIEW"}}
    out["receipt_sha256"]=seal(out)
    Path("supreme-terminal-shadow.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps({k:{a:b for a,b in v.items() if a!="traces"} for k,v in result.items()},indent=2))
    print("receipt_sha256",out["receipt_sha256"])

if __name__=="__main__":
    main(sys.argv[1])
