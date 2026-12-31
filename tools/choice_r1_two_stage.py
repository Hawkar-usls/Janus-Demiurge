"""CHOICE R1 retrospective two-stage frozen inference on independently witnessed real PR events.
Diagnostic only: historical outcomes are not future prediction or causal learning.
"""
import hashlib,json,math,os,sys
from pathlib import Path
from tools import chosen_one_path_r1 as path
from tools import chosen_one_frame_r1 as frame
from janus_model.extensions.temporal_address import canonical,seal,verified,digest
ROOT=Path("runtime/choice-r1-two-stage")
CHECKPOINT=path.CHECKPOINT
COUNT=path.COUNT
def need(x,msg):
 if not x:raise RuntimeError(msg)
def context():
 c=path.context()
 need(os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_REF")=="refs/heads/main","MAIN_ONLY")
 return c
def write(name,data):
 ROOT.mkdir(parents=True,exist_ok=True)
 p=ROOT/(name+".json")
 with p.open("xb") as f:f.write(canonical(seal(data))+b"\n")
def read(name):
 raw=(ROOT/(name+".json")).read_bytes();d=json.loads(raw)
 need(verified(d) and raw==canonical(d)+b"\n","SEAL_"+name)
 return d
def prompt(r,stage,reverse=False):
 stamp=r["opened_at"] if stage=="opened" else r["merged_at"]
 mapping="A=unproved B=proved" if reverse else "A=proved B=unproved"
 q=f'PR {r["number"]} target main. {stamp} {stage}. Proves merge? {mapping}\nAnswer:'
 need(q.isascii() and len(q.encode())+9<=128,"CONTEXT")
 return q
def prepare():
 ctx=context();pool={}
 for page in range(1,4):
  batch=path.api("pulls",{"state":"closed","base":"main","sort":"created","direction":"desc","per_page":100,"page":page})
  for p in batch:
   if path.eligible(p):pool[p["number"]]=p
  if len(batch)<100 or (batch and min(p["created_at"] for p in batch)<path.AFTER):break
 need(len(pool)>=COUNT,"REAL_PR_COUNT")
 ids=sorted(pool,key=lambda n:digest([path.REPO,n,"CHOICE_R1_TWO_STAGE"]))[:COUNT]
 records=[path.witness(n) for n in ids]
 need(len({r["merge_commit_sha"] for r in records})==COUNT,"ROOT_REUSE")
 rows=[{"id":digest([r["number"],rev]),"number":r["number"],"prompt":prompt(r,"opened",rev),"reverse":rev} for r in records for rev in (False,True)]
 rows.sort(key=lambda r:r["id"])
 write("source",{"schema":"janus.choice.r1.source","context":ctx,"records":records})
 write("initial_inputs",{"schema":"janus.choice.r1.initial.inputs","context":ctx,"rows":rows,"source_sha256":read("source")["sha256"]})
 print("CHOICE_PREPARED",len(records),len(rows),flush=True)
def infer(rows):
 import torch
 from janus_model.checkpoint_admission import PROMOTED,preflight
 from janus_model.train_registry import load_checkpoint
 from janus_model.model import ByteTokenizer
 need(preflight(PROMOTED,expected_sha256=CHECKPOINT)==CHECKPOINT,"CHECKPOINT")
 torch.set_num_threads(2);model,_=load_checkpoint(PROMOTED,expected_sha256=CHECKPOINT);model.eval()
 need(model.config.context_length==128,"CONTEXT_DRIFT")
 out=[]
 for r in rows:
  ids=ByteTokenizer.encode(r["prompt"],bos=True)
  need(len(ids)+8<=128,"TOKEN_CONTEXT")
  with torch.inference_mode():
   logits,_=model(torch.tensor([ids],dtype=torch.long))
   vals=[float(logits[0,-1,ord(k)]) for k in "AB"]
   generated=model.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=8,temperature=1.0,top_k=1)
  toks=generated[0].tolist()[len(ids):]
  need(all(math.isfinite(v) for v in vals),"NONFINITE")
  out.append({"id":r["id"],"prompt_sha256":hashlib.sha256(r["prompt"].encode()).hexdigest(),"logits":vals,"forced_choice":frame.pick(vals),"generated_token_ids":toks})
 need(preflight(PROMOTED,expected_sha256=CHECKPOINT)==CHECKPOINT,"CHECKPOINT_DRIFT")
 return out
def initial():
 ctx=context();need(not (ROOT/"source.json").exists() and not os.getenv("GH_TOKEN"),"LABEL_LEAK")
 inputs=read("initial_inputs");need(inputs["context"]==ctx,"CONTEXT")
 rows=infer(inputs["rows"])
 write("initial_predictions",{"schema":"janus.choice.r1.initial.predictions","context":ctx,"inputs_sha256":inputs["sha256"],"checkpoint_sha256":CHECKPOINT,"rows":rows,"gradient_updates":0,"ocean":"HOLD"})
 print("CHOICE_INITIAL_COMMITTED",read("initial_predictions")["sha256"],flush=True)
def prepare_followup():
 ctx=context();src=read("source");initial_inputs=read("initial_inputs");first=read("initial_predictions")
 need(src["context"]==ctx and first["context"]==ctx and first["inputs_sha256"]==initial_inputs["sha256"],"BIND")
 need(len(first["rows"])==len(initial_inputs["rows"]),"COUNT")
 records={r["number"]:r for r in src["records"]}
 for r in records.values():need(path.witness(r["number"])==r,"REAL_SOURCE_REFETCH")
 # Actual event: half receive verified merge; half retain the opening-only observation.
 # Controls are genuine opening events, not fabricated outcomes.
 rows=[]
 for r in initial_inputs["rows"]:
  rec=records[r["number"]]
  reveal=int(r["id"],16)%2==0
  rows.append({"id":r["id"],"number":r["number"],"reverse":r["reverse"],"event":"merged" if reveal else "opened","prompt":prompt(rec,"merged" if reveal else "opened",r["reverse"])})
 write("followup_inputs",{"schema":"janus.choice.r1.followup.inputs","context":ctx,"initial_predictions_sha256":first["sha256"],"rows":rows})
 print("CHOICE_FIRST_SEAL_VERIFIED",first["sha256"],flush=True)
def followup():
 ctx=context();need(not (ROOT/"source.json").exists() and not os.getenv("GH_TOKEN"),"LABEL_LEAK")
 first=read("initial_predictions");data=read("followup_inputs")
 need(data["initial_predictions_sha256"]==first["sha256"],"FIRST_SEAL")
 rows=infer(data["rows"])
 write("followup_predictions",{"schema":"janus.choice.r1.followup.predictions","context":ctx,"initial_predictions_sha256":first["sha256"],"followup_inputs_sha256":data["sha256"],"checkpoint_sha256":CHECKPOINT,"rows":rows,"gradient_updates":0,"ocean":"HOLD"})
 print("CHOICE_FOLLOWUP_COMMITTED",read("followup_predictions")["sha256"],flush=True)
def grade():
 ctx=context();src=read("source");a=read("initial_inputs");b=read("initial_predictions");c=read("followup_inputs");d=read("followup_predictions")
 need(all(x["context"]==ctx for x in (src,a,b,c,d)),"CONTEXT")
 need(a["source_sha256"]==src["sha256"] and b["inputs_sha256"]==a["sha256"] and c["initial_predictions_sha256"]==b["sha256"] and d["initial_predictions_sha256"]==b["sha256"] and d["followup_inputs_sha256"]==c["sha256"],"CHAIN")
 records={r["number"]:r for r in src["records"]}
 for rec in records.values():need(path.witness(rec["number"])==rec,"SOURCE_DRIFT")
 need(len(a["rows"])==len(b["rows"])==len(c["rows"])==len(d["rows"])==COUNT*2,"COUNT")
 totals={"correct_revisions":0,"false_revisions":0,"correct_retention":0,"missed_revisions":0,"incorrect_retention":0,"other":0}
 for initial,pi,follow,pf in zip(a["rows"],b["rows"],c["rows"],d["rows"]):
  need(initial["id"]==pi["id"]==follow["id"]==pf["id"],"ROW_ID")
  need(hashlib.sha256(initial["prompt"].encode()).hexdigest()==pi["prompt_sha256"] and hashlib.sha256(follow["prompt"].encode()).hexdigest()==pf["prompt_sha256"],"PROMPT_BIND")
  need(initial["prompt"]==prompt(records[initial["number"]],"opened",initial["reverse"]) and follow["prompt"]==prompt(records[follow["number"]],follow["event"],follow["reverse"]),"PROMPT_WITNESS")
  need(pi["forced_choice"]==frame.pick(pi["logits"]) and pf["forced_choice"]==frame.pick(pf["logits"]),"CHOICE_BIND")
  truth0="A" if initial["reverse"] else "B"
  truth1=("B" if initial["reverse"] else "A") if follow["event"]=="merged" else truth0
  before,after=pi["forced_choice"],pf["forced_choice"]
  if before==truth0 and after==truth1:
   totals["correct_revisions" if truth0!=truth1 else "correct_retention"]+=1
  elif before==truth0 and after!=truth1:
   totals["missed_revisions" if truth0!=truth1 else "false_revisions"]+=1
  elif before!=truth0 and after==before:totals["incorrect_retention"]+=1
  else:totals["other"]+=1
 write("report",{"schema":"janus.choice.r1.two_stage.diagnostic.v1","context":ctx,"source_sha256":src["sha256"],"initial_predictions_sha256":b["sha256"],"followup_predictions_sha256":d["sha256"],"real_pr_roots":len(records),"cases":len(a["rows"]),"metrics":totals,"status":"DIAGNOSTIC_ONLY_NOT_INDEPENDENT_NEW_HOLDOUT","retrospective":True,"checkpoint_sha256":CHECKPOINT,"gradient_updates":0,"ocean":"HOLD","survive":"NOT_RUN","maat":"NOT_RUN","training":False,"promotion":False})
 print("CHOICE_REPORT",json.dumps(read("report"),sort_keys=True),flush=True)
def contract():
 need(prompt({"number":123,"opened_at":"2026-12-31T00:00:00Z","merged_at":"2026-12-31T01:00:00Z"},"opened").endswith("Answer:"),"PROMPT")
 print("CHOICE_CONTRACT_PASS")
if __name__=="__main__":
 {"contract":contract,"prepare":prepare,"initial":initial,"prepare_followup":prepare_followup,"followup":followup,"grade":grade}[sys.argv[1]]()
