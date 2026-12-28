"""Strong Arms: read-only fail-closed real transcript splitter. No model calls/training."""
import argparse, hashlib, json, re
from pathlib import Path

def digest(b): return hashlib.sha256(b).hexdigest()
def assert_observation_bundle(data, inventory, raw_sha256):
    # This CLI is diagnostic only. Approval requires an external reviewed source
    # inventory, not self-asserted booleans on an arbitrary payload.
    if inventory.get("status") != "INDEPENDENTLY_ADMITTED":
        raise ValueError("source inventory HOLD")
    approved=inventory.get("controls",{}).get("approved_observation_bundle_sha256")
    if not isinstance(approved,str) or not re.fullmatch(r"[0-9a-f]{64}",approved) or raw_sha256!=approved:
        raise ValueError("exact independently approved observation bundle hash required")
    if set(data) != {"schema","admitted","independent_provenance_verified","events"} or data.get("schema") != "janus.strong_arms.admitted_observations.v1":
        raise ValueError("unapproved observation envelope")
    if data.get("admitted") is not True or data.get("independent_provenance_verified") is not True:
        raise ValueError("source not independently admitted")
    pins={x["sha256"] for x in inventory["sources"] if x.get("role")=="admitted_observation" and x.get("independent_approval") is True and x.get("id") in ("NASA_AS11_TEC","NASA_AS11_CM")}
    if not pins or not isinstance(data["events"],list) or not data["events"]:
        raise ValueError("no admitted observations")
    for row in data["events"]:
        if not isinstance(row,dict) or set(row)!={"get_seconds","text","source_sha256"} or row["source_sha256"] not in pins:
            raise ValueError("unapproved observation row or extra metadata")

def split(source, budget, mode, chosen=None):
    if mode=="BASELINE" and budget==0:
        if source or chosen is not None:
            raise ValueError("zero-percent baseline must not receive observations or choices")
        return {"schema":"janus.strong_arms.split.v1","status":"READ_ONLY_NOT_EXAM_PASS","mode":"BASELINE","budget_percent":0,"budget_unit":"UTF8_EVENT_TEXT_BYTES","total_bytes":None,"visible_bytes":0,"visible_indices":[],"visible_events":[],"selected_source_sha256":[],"model_invocation_allowed":False,"source_event_count":0,"learning":False,"maat":"HOLD"}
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
    return {"schema":"janus.strong_arms.split.v1","status":"READ_ONLY_NOT_EXAM_PASS","mode":mode,"budget_percent":budget,"budget_unit":"UTF8_EVENT_TEXT_BYTES","total_bytes":total,"visible_bytes":used,"visible_indices":selected,"visible_events":[{"get_seconds":source[i]["get_seconds"],"text":source[i]["text"]} for i in selected],"selected_source_sha256":[source[i]["source_sha256"] for i in selected],"model_invocation_allowed":False,"source_event_count":len(source),"learning":False,"maat":"HOLD"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input");p.add_argument("--output",required=True)
    p.add_argument("--budget",type=int,required=True);p.add_argument("--mode",choices=["BASELINE","FORWARD","BACKWARD","ADAPTIVE"],required=True)
    p.add_argument("--choices")
    p.add_argument("--audit-only",action="store_true",required=True)
    a=p.parse_args()
    if a.mode=="BASELINE":
        if a.input or a.choices:
            raise ValueError("baseline requires no observation/choice file")
        result=split([],a.budget,a.mode)
        result["input_sha256"]=None
    else:
        if not a.input:
            raise ValueError("admitted observation file required")
        raw=Path(a.input).read_bytes();data=json.loads(raw)
        inventory=json.loads((Path(__file__).resolve().parents[1]/"protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json").read_bytes())
        assert_observation_bundle(data,inventory,digest(raw))
        result=split(data["events"],a.budget,a.mode,json.loads(Path(a.choices).read_text()) if a.choices else None)
        result["input_sha256"]=digest(raw)
    result["receipt_sha256"]=digest(json.dumps(result,sort_keys=True,ensure_ascii=False).encode())
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__": main()
