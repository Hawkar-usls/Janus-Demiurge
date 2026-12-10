"""R3: measured real-cycle replay; no dispatch, model promotion or production changes."""
import base64, hashlib, json, pathlib, subprocess, time, argparse
from tools.conductor_bell_r12 import ROOT, STATE, verify_cycle
from tools.conductor_organism_observation import gh_read
from tools.demiurge_conductor import canonical_sha, admitted_buttons, native_select, decision_prompt
from janus_model.extensions.temporal_address import seal, verified

PINS=("b2acd66b4faba4931541c3277b6c02d6e77b00f0","23485a1cd718ac6fb4b6ced38e09de9a17604015","3d2b0e66b14c70f19f12aaeae316b1ea1a8da115")
SOURCE="1607d77f11b886cf7ab6d9fa37e78a9e202236b6"
PARENTS=(48434392900,48435283463,48436209596)
CHECKPOINT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
def req(ok,why):
    if not ok:raise ValueError(why)
def read(path,ref):
    x=gh_read(f"repos/{ROOT}/contents/{path}?ref={ref}")
    req(isinstance(x,dict) and x.get("encoding")=="base64","SOURCE_UNKNOWN")
    raw=base64.b64decode("".join(x["content"].split()),validate=True)
    req(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==x["sha"],"BLOB_BINDING")
    return json.loads(raw)
def command(*args,cwd=None):
    return subprocess.check_output(args,cwd=cwd,text=True,timeout=240).strip()
def checkout(root,mode):
    d=root/mode;d.mkdir()
    t=time.perf_counter()
    command("git","init","-q",cwd=d)
    command("git","remote","add","origin","https://github.com/"+ROOT+".git",cwd=d)
    command("git","fetch","--no-tags",*(["--depth=1"] if mode=="shallow" else []),"origin",SOURCE,cwd=d)
    command("git","checkout","-q","--detach","FETCH_HEAD",cwd=d)
    elapsed=time.perf_counter()-t
    req(command("git","rev-parse","HEAD",cwd=d)==SOURCE,"CHECKOUT_SHA")
    req(command("git","status","--porcelain",cwd=d)=="","CHECKOUT_DIRTY")
    return {"mode":mode,"seconds":elapsed,"tree":command("git","rev-parse","HEAD^{tree}",cwd=d),
       "git_bytes":sum(x.stat().st_size for x in (d/".git").rglob("*") if x.is_file()),
       "shallow":command("git","rev-parse","--is-shallow-repository",cwd=d)=="true"}
def choice(row):
    return {k:row.get(k) for k in ("kind","workflow","phase")}
def deterministic(candidates):
    req(len(candidates)==1,"NOT_SINGLETON")
    return candidates[0]
def examine(root,order):
    root.mkdir(parents=True,exist_ok=False)
    timings=[checkout(root,m) for m in order]
    req(timings[0]["tree"]==timings[1]["tree"],"CHECKOUT_TREE_PARITY")
    req({x["mode"]:x["shallow"] for x in timings}=={"full":False,"shallow":True},"CHECKOUT_DEPTH")
    old=root/"full"
    for name in ("tools/demiurge_conductor.py","tools/demiurge_full_launcher.py","janus_model/train_registry.py","janus_model/decision.py","janus_model/model.py"):
        req((old/name).read_bytes()==pathlib.Path(name).read_bytes(),"ORIGINAL_EXECUTABLE_DRIFT")
    cp=old/"janus_model/checkpoints/promoted.pt"
    req(hashlib.sha256(cp.read_bytes()).hexdigest()==CHECKPOINT,"CHECKPOINT_SHA")
    policy=json.loads((old/"demiurge/JANUS_CONDUCTOR_POLICY.json").read_text())
    launcher=json.loads((old/"demiurge/DEMIURGE_LAUNCHER_POLICY.json").read_text())
    cycles=[];prev_signals={};changes=0;observations=0
    for ref,run in zip(PINS,PARENTS):
        state=read(STATE,ref);receipt=read("demiurge/conductor/runs/"+state["last_cycle_id"]+".json",ref)
        evidence=verify_cycle(state,receipt)
        parent=gh_read(f"repos/{ROOT}/actions/runs/{run}")
        req(isinstance(parent,dict) and parent.get("conclusion")=="success" and parent.get("path")==".github/workflows/janus-demiurge-conductor.yml" and parent.get("head_sha")==receipt["source_sha"],"PARENT_RUN")
        req(receipt["policy_sha256"]==canonical_sha(policy) and receipt["launcher_policy_sha256"]==canonical_sha(launcher) and receipt["native_checkpoint_sha256"]==CHECKPOINT,"POLICY_OR_WEIGHT_DRIFT")
        active=[{"path":".github/workflows/"+x["workflow"],"state":x["state"]} for x in receipt["startup_inventory"]]
        history=[];used=set();measurements=[]
        for i,d in enumerate(receipt["decisions"]):
            candidates=admitted_buttons(policy,launcher,old/".github/workflows",active,d["current_phase"],used,i)
            startup=policy["startup_sequence"]
            if i<len(startup):candidates=[c for c in candidates if c.get("workflow")==startup[i]]
            req(len(candidates)==d["candidate_count"]==1,"CANDIDATE_PARITY")
            prompt=decision_prompt(source_sha=receipt["source_sha"],current_phase=d["current_phase"],step_count=i,history=history,signals=d["signals"],candidates=candidates)
            req(hashlib.sha256(prompt.encode()).hexdigest()==d["prompt_sha256"],"PROMPT_PARITY")
            t=time.perf_counter_ns()
            selected,scores=native_select(cp,prompt,candidates,current_phase=d["current_phase"],history=history,policy=policy)
            native_ns=time.perf_counter_ns()-t
            t=time.perf_counter_ns();fast=deterministic(candidates);fast_ns=time.perf_counter_ns()-t
            req(choice(selected)==choice(fast)==d["chosen"],"DECISION_PARITY")
            for s in d["signals"]:
                k=s["path"];observations+=1
                if prev_signals.get(k)!=s:changes+=1
                prev_signals[k]=s
            measurements.append({"phase":d["current_phase"],"chosen":d["chosen"],"native_ns":native_ns,"singleton_ns":fast_ns,"same_choice":True})
            if i<len(receipt["child_runs"]):
                history.append(receipt["child_runs"][i]);used.add(d["chosen"]["workflow"])
        cycles.append({"run":run,"receipt":evidence,"decisions":measurements,"checkpoint_sha256":CHECKPOINT,
          "memory_hashes":sorted({s["sha256"] for d in receipt["decisions"] for s in d["signals"] if s["path"].endswith("JANUS_VERIFIED_OUTCOME_MEMORY.json")}),
          "agent_task_utility":None,"gs_delta":None})
    req(hashlib.sha256(cp.read_bytes()).hexdigest()==CHECKPOINT,"WEIGHTS_CHANGED")
    return seal({"schema":"janus.conductor.r3.metabolism_exam.v1","status":"PASS_EXACT_HISTORICAL_CHOICE_AND_TREE_PARITY",
      "git":timings,"cycles":cycles,"signal_observations":observations,"signal_changes_including_initial":changes,
      "native_scoring_ns":sum(d["native_ns"] for c in cycles for d in c["decisions"]),
      "singleton_ns":sum(d["singleton_ns"] for c in cycles for d in c["decisions"]),
      "scope":"read-only historical replay; full vs shallow exact commit checkout; not live cycle acceleration",
      "production_modified":False,"dispatch_count":0,"paid_calls":0,"authority_delta":0,"new_gs_measured":False})
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=pathlib.Path,required=True);a.add_argument("--out",type=pathlib.Path,required=True);a.add_argument("--order",choices=["full-first","shallow-first"],required=True);v=a.parse_args()
    report=examine(v.root.resolve(),("full","shallow") if v.order=="full-first" else ("shallow","full"))
    req(verified(report),"REPORT_SEAL")
    v.out.parent.mkdir(parents=True,exist_ok=True);v.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("CONDUCTOR_R3_METABOLISM",json.dumps({k:report[k] for k in ("status","git","native_scoring_ns","singleton_ns","signal_observations","signal_changes_including_initial","sha256")},sort_keys=True))
if __name__=="__main__":main()
