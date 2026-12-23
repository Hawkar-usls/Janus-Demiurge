"""Conservative R8/exam content overlap triage; never grants independence PASS."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from tools.g66_eight_source_readonly_validator import ROOT, RECEIPT

def normalized(text):
    return " ".join(re.findall(r"[^\\W_]+",unicodedata.normalize("NFKC",text).casefold(),re.UNICODE))

def shingles(text,n=3):
    words=normalized(text).split()
    return set(tuple(words[i:i+n]) for i in range(max(0,len(words)-n+1)))

def strings(value):
    if isinstance(value,str):
        yield value
    elif isinstance(value,dict):
        for k,v in value.items():
            if k not in ("sha256","task_id","root","head","repository","created_at"):
                yield from strings(v)
    elif isinstance(value,list):
        for v in value:
            yield from strings(v)

def overlap(a,b):
    x,y=normalized(a),normalized(b)
    if not x or not y:return None
    if x==y:return "EXACT_NORMALIZED_TEXT"
    if min(len(x),len(y))>=32 and (x in y or y in x):return "SUBSTRING"
    p,q=shingles(a),shingles(b)
    if len(p)>=3 and len(q)>=3 and len(p&q)/len(p|q)>=0.65:return "POSSIBLE_PARAPHRASE_TOKEN_SHINGLES"
    return None

def audit(exam=None):
    record=json.loads(RECEIPT.read_text())
    sources=[]
    for row in record["source_records"]:
        source=json.loads((ROOT/"candidates"/(row["root"]+".json")).read_text())
        for task in source.get("tasks",[]):
            for text in strings(task.get("input",{})):
                if normalized(text):
                    sources.append((row["root"],task["task_id"],text))
    result={"schema":"janus.maat.r8.exam_content_overlap_triage.r1",
            "r8_source_count":len(record["source_records"]),"r8_text_fragments":len(sources),
            "exam_material_provided":exam is not None,"matches":[],
            "semantic_independence":"UNPROVEN","training_authority":False,
            "promotion_authority":False,"gradient_updates":0}
    if exam is None:
        result["status"]="HOLD_NO_SEALED_EXAM_MATERIAL"
        return result
    data=json.loads(Path(exam).read_text())
    if not isinstance(data,dict) or not isinstance(data.get("items"),list):
        raise ValueError("EXAM_ITEMS_REQUIRED")
    for i,item in enumerate(data["items"]):
        if not isinstance(item,dict) or not isinstance(item.get("text"),str):
            raise ValueError("EXAM_ITEM_TEXT_REQUIRED")
        for root,task,text in sources:
            kind=overlap(text,item["text"])
            if kind:
                result["matches"].append({"exam_item":i,"r8_root":root,"r8_task":task,
                    "kind":kind,"r8_text_sha256":hashlib.sha256(text.encode()).hexdigest()})
    result["status"]="FAIL_POTENTIAL_LEAKAGE" if result["matches"] else "HOLD_HEURISTIC_CANNOT_PROVE_SEMANTIC_INDEPENDENCE"
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--exam",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    r=audit(args.exam)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["status"])

if __name__=="__main__":main()
