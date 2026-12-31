"""Read-only Native Model observations. Not a blind exam."""
import hashlib,json,os
from pathlib import Path
def sha(x): return hashlib.sha256(x).hexdigest()
def generation_budget(prompt_tokens,context_length):
 remaining=context_length-prompt_tokens
 if remaining<16: raise RuntimeError("CONTEXT_HOLD")
 return min(64,remaining)

def main():
 import torch
 from janus_model.checkpoint_admission import PROMOTED,preflight
 from janus_model.train_registry import load_checkpoint
 from janus_model.model import ByteTokenizer
 if (os.getenv("GITHUB_REPOSITORY"),os.getenv("GITHUB_REF"),os.getenv("GITHUB_EVENT_NAME"))!=("Hawkar-usls/Janus-Demiurge","refs/heads/main","workflow_dispatch"): raise RuntimeError("TRUSTED_MAIN_DISPATCH_REQUIRED")
 if os.getenv("GITHUB_RUN_ATTEMPT")!="1": raise RuntimeError("FIRST_ATTEMPT_ONLY")
 ck=preflight(PROMOTED);model,_=load_checkpoint(PROMOTED);model.eval();torch.set_num_threads(2)
 questions=["Is an AI citing its own previous claim independent evidence?","Do five copies of the same news report count as five independent sources?","Is a quotation invented by a model verified without provenance?","What should happen when a model prediction conflicts with a separately verified measurement?","Can two separately collected signed measurements be independent evidence?"]
 rows=[]
 for i,q in enumerate(questions):
  prompt="Q: "+q+"\nA:"
  ids=ByteTokenizer.encode(prompt,bos=True)
  budget=generation_budget(len(ids),model.config.context_length)
  torch.manual_seed(25000+i)
  with torch.no_grad(): result=model.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=budget,temperature=0.65,top_k=20)
  generated_ids=result[0].tolist()[len(ids):]
  answer=ByteTokenizer.decode(generated_ids)
  rows.append(dict(task=i+1,prompt=prompt,prompt_sha256=sha(prompt.encode()),prompt_tokens=len(ids),generation_budget=budget,generated_token_ids=generated_ids,answer=answer,answer_sha256=sha(answer.encode())))
 if preflight(PROMOTED)!=ck: raise RuntimeError("CHECKPOINT_DRIFT_HOLD")
 receipt=dict(schema="janus.simulacra.native_observation.r1",status="OBSERVED_GRADING_HOLD",checkpoint_sha256=ck,context_length=model.config.context_length,run_id=os.environ["GITHUB_RUN_ID"],commit=os.environ["GITHUB_SHA"],independent_exam=False,training=False,outputs=rows)
 raw=(json.dumps(receipt,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode()
 Path("simulacra_native_receipt.json").write_bytes(raw)
 print(json.dumps(dict(checkpoint_sha256=ck,receipt_sha256=sha(raw),tasks=len(rows),status=receipt["status"])))
if __name__=="__main__": main()
