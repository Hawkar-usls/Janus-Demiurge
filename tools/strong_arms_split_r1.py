"""Strong Arms: read-only fail-closed real transcript splitter. No model calls/training."""
import argparse, hashlib, json, re
from pathlib import Path

def digest(b): return hashlib.sha256(b).hexdigest()
def split(source, budget, mode, chosen=None):
    if not 1 <= budget <= 100 or mode not in ("FORWARD","BACKWARD","ADAPTIVE"):
        raise ValueError("invalid budget/mode")
    if not source or any(not isinstance(x,dict) or not isinstance(x.get("get_seconds"),int) or not isinstance(x.get("text"),str) or not x["text"].strip() or not re.fullmatch(r"[0-9a-f]{64}",x.get("source_sha256","")) for x in source):
        raise ValueError("unverified event schema")
    if len({(x["get_seconds"],x["text"]) for x in source})!=len(source):
        raise ValueError("duplicate events")
    ordered=sorted(source,key=lambda x:x["get_seconds"])
    if source!=ordered: raise ValueError("events must be chronological")
    weights=[len(x["text"].encode("utf-8")) for x in source]
    total=sum(weights); limit=total*budget//100
    if not limit: raise ValueError("budget smaller than first event")
    indices=list(range(len(source))) if mode=="FORWARD" else list(range(len(source)-1,-1,-1))
    if mode=="ADAPTIVE":
        if chosen is None: raise ValueError("adaptive choices require externally recorded selector")
        if len(chosen)!=len(set(chosen)) or set(chosen)!=set(indices): raise ValueError("invalid selection permutation")
        indices=chosen
    selected=[]; used=0
    for i in indices:
        if used+weights[i]>limit: break
        selected.append(i);used+=weights[i]
    if not selected: raise ValueError("no whole events fit budget")
    return {"schema":"janus.strong_arms.split.v1","status":"READ_ONLY_NOT_EXAM_PASS","mode":mode,"budget_percent":budget,"budget_unit":"UTF8_EVENT_TEXT_BYTES","total_bytes":total,"visible_bytes":used,"visible_indices":selected,"visible_events":[source[i] for i in selected],"source_event_count":len(source),"learning":False,"maat":"HOLD"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True);p.add_argument("--output",required=True)
    p.add_argument("--budget",type=int,required=True);p.add_argument("--mode",choices=["FORWARD","BACKWARD","ADAPTIVE"],required=True)
    p.add_argument("--choices")
    a=p.parse_args()
    raw=Path(a.input).read_bytes();data=json.loads(raw)
    if data.get("admitted") is not True or not data.get("independent_provenance_verified") is True:
        raise ValueError("source not independently admitted")
    result=split(data["events"],a.budget,a.mode,json.loads(Path(a.choices).read_text()) if a.choices else None)
    result["input_sha256"]=digest(raw)
    result["receipt_sha256"]=digest(json.dumps(result,sort_keys=True,ensure_ascii=False).encode())
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__": main()
