"""R4.7 scoped applicability sidecar; isolated, no registry or production writes."""
import json,hashlib,copy
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def issue(rule,origin,scope,requires):
    body=dict(rule=rule,origin=origin,scope=scope,requires=requires,authority="RULE_FIXTURE_ONLY")
    return dict(body,sha256=digest(body))
def admit(record,expected_hash,context):
    body={k:v for k,v in record.items() if k!="sha256"}
    if digest(body)!=expected_hash or record.get("sha256")!=expected_hash:return "HOLD_PROVENANCE"
    if record.get("authority")!="RULE_FIXTURE_ONLY":return "HOLD_AUTHORITY"
    if context.get("scope")!=record["scope"]:return "HOLD_SCOPE"
    if any(context.get(k)!=v for k,v in record["requires"].items()):return "HOLD_CONDITIONS"
    return "APPLICABLE_WITHIN_FIXTURE"
def main():
    r=issue("E=power*duration_hours","R46 typed.py spec: constant power, W and h/min only","energy_balance",{"constant_power":True,"power_unit":"W","duration_normalized":"h","source_verified":True})
    h=r["sha256"]
    c=dict(scope="energy_balance",constant_power=True,power_unit="W",duration_normalized="h",source_verified=True)
    results=[]
    for name,rec,ctx,expected in [
      ("valid",r,c,"APPLICABLE_WITHIN_FIXTURE"),
      ("missing_power_condition",r,{k:v for k,v in c.items() if k!="constant_power"},"HOLD_CONDITIONS"),
      ("varying_power",r,dict(c,constant_power=False),"HOLD_CONDITIONS"),
      ("minutes_not_normalized",r,dict(c,duration_normalized="min"),"HOLD_CONDITIONS"),
      ("incorrect_unit",r,dict(c,power_unit="kW"),"HOLD_CONDITIONS"),
      ("unverified_source",r,dict(c,source_verified=False),"HOLD_CONDITIONS"),
      ("wrong_scope",r,dict(c,scope="volume_balance"),"HOLD_SCOPE"),
      ("tampered_rule",dict(r,rule="E=power+duration_hours"),c,"HOLD_PROVENANCE"),
      ("rehashed_tamper",issue("E=power+duration_hours",r["origin"],r["scope"],r["requires"]),c,"HOLD_PROVENANCE")]:
        got=admit(rec,h,ctx)
        assert got==expected,(name,got,expected)
        results.append(dict(case=name,decision=got))
    print(json.dumps(dict(status="R47_SCOPED_MEMORY_FIXTURE",record=r,controls=results,passed=len(results),scope="local sidecar only; pinned expected hash, not external authentication or native Memory Cortex integration"),sort_keys=True),flush=True)
if __name__=="__main__":main()
