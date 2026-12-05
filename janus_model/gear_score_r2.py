"""R2: open-ended, capability-addressed Gear Score, research portfolio only.

Each reviewed suite has a finite award; the organism has no fixed maximum.
A new suite is a contract revision, never a candidate-controlled bonus.
Scores from different contracts or unverified bundles cannot be compared.
"""
from __future__ import annotations
import copy,hashlib,json,re
from fractions import Fraction
from janus_model.gear_score import verify_record
SCHEMA="janus.gear_score.r2.v1"
ORGANS=("INT","WIS","MEM","SPD","PRE","LING","ADAPT","SYNC","IMM","ENG")
# Category scores must not be silently attributed to individual organs.
# Concrete organ slots may also earn separately reviewed, nonoverlapping credits.
ORGAN_SLOTS=("ESSENCE","AURA","AUTODIDACT","TACHYON","SAMURAI","NIMB","MEMORY_CORTEX","I0","ROWAN","GOLEM","RUBICON","TRINITY","ARMOR_OF_GOD","SNAP","BEACON","RETINA","BEETLE","CHRONOS","VERSION_MEMORY","CORTEX_ROUTER","RELATIONAL_CORTEX","LOGICAL_CORTEX","LANGUAGE_RENDERER","SEMANTIC_FUSION")
ALL_SLOTS=ORGANS+ORGAN_SLOTS
HEX=re.compile(r"[0-9a-f]{64}\Z")
def sha(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def check_hash(h):
    if not isinstance(h,str) or not HEX.fullmatch(h):raise ValueError("INVALID_HASH")
    return h
def make_catalog(entries):
    # Owner-reviewed configuration, not input supplied by a training candidate.
    if not isinstance(entries,list) or not entries:raise ValueError("EMPTY_CATALOG")
    out={}
    for e in entries:
        if set(e)!={"id","organ","suite","award","kind"}:raise ValueError("CATALOG_FIELDS")
        if not isinstance(e["id"],str) or not e["id"] or e["id"] in out:raise ValueError("DUPLICATE_CAPABILITY")
        if e["organ"] not in ALL_SLOTS or e["kind"] not in ("exact","native_r1") or type(e["award"]) is not int or e["award"]<=0:raise ValueError("CATALOG_VALUE")
        check_hash(e["suite"]);out[e["id"]]=copy.deepcopy(e)
    if len({e["suite"] for e in out.values()})!=len(out):raise ValueError("DUPLICATE_SUITE")
    return {"schema":SCHEMA,"entries":out,"sha256":sha({"schema":SCHEMA,"entries":out})}
def validate_catalog(c):
    if c!=make_catalog(list(c["entries"].values())):raise ValueError("CATALOG_TAMPER")
def fraction(v):
    return Fraction(str(v))
def fmt(f):
    return {"exact":str(f),"display":round(float(f),2)}
def row_score(entry,row):
    if row["suite"]!=entry["suite"]:raise ValueError("SUITE_MISMATCH")
    check_hash(row["receipt"])
    if row["kind"]!=entry["kind"]:raise ValueError("METRIC_KIND")
    if entry["kind"]=="exact":
        if set(row)!={"kind","suite","receipt","measurement","correct","total"}:raise ValueError("EXACT_FIELDS")
        if type(row["correct"]) is not int or type(row["total"]) is not int or not 0<=row["correct"]<=row["total"] or row["total"]<=0:raise ValueError("EXACT_COUNTS")
        return Fraction(entry["award"]*row["correct"],row["total"])
    if set(row)!={"kind","suite","receipt","measurement","record"}:raise ValueError("NATIVE_FIELDS")
    r=row["record"];verify_record(r)
    if r["contract_sha256"]!=entry["suite"]:raise ValueError("NATIVE_CONTRACT")
    # Preserve R1 scale; R2 aggregate is not restricted to this component.
    if entry["award"]!=10000:raise ValueError("NATIVE_SCALE")
    return Fraction(7000)/(1+fraction(r["anchor_nll"]))+Fraction(3000*r["competency_exact"],r["competency_total"])
def grade(c,profile):
    validate_catalog(c)
    if set(profile)!={"bundle","catalog_sha256","measurements"}:raise ValueError("PROFILE_FIELDS")
    check_hash(profile["bundle"])
    if profile["catalog_sha256"]!=c["sha256"]:raise ValueError("CATALOG_MISMATCH")
    rows=profile["measurements"]
    if not isinstance(rows,dict) or not set(rows)<=set(c["entries"]):raise ValueError("UNREVIEWED_CAPABILITY")
    totals={o:Fraction(0) for o in ALL_SLOTS};counts={o:0 for o in ALL_SLOTS};details={};seen=set()
    for k,r in rows.items():
        m=r["measurement"]
        if not isinstance(m,str) or not m or m in seen:raise ValueError("DUPLICATE_MEASUREMENT")
        seen.add(m);e=c["entries"][k];score=row_score(e,r)
        totals[e["organ"]]+=score;counts[e["organ"]]+=1;details[k]=fmt(score)
    return {"catalog_sha256":c["sha256"],"bundle":profile["bundle"],"scope":"RESEARCH_PROFILE_NOT_LIVE_ORGANISM","total":fmt(sum(totals.values(),Fraction(0))),"organs":{o:{"score":fmt(totals[o]) if counts[o] else None,"measured_capabilities":counts[o],"status":"MEASURED" if counts[o] else "UNMEASURED"} for o in ALL_SLOTS},"capabilities":details,"measured":len(rows),"catalog_capabilities":len(c["entries"]),"missing":sorted(set(c["entries"])-set(rows))}
def compare(c,best,candidate,retention):
    """Only same contract and complete previous coverage. Exact paired retention
    evidence is externally authenticated by caller; this does not authenticate it."""
    a=grade(c,best);b=grade(c,candidate)
    old=best["measurements"];new=candidate["measurements"]
    if set(retention)!={"receipt","old_bundle","new_bundle","old_correct_lost","false_releases_old","false_releases_new"}:raise ValueError("RETENTION_FIELDS")
    check_hash(retention["receipt"])
    if retention["old_bundle"]!=best["bundle"] or retention["new_bundle"]!=candidate["bundle"]:raise ValueError("RETENTION_VERSION")
    for k in ("old_correct_lost","false_releases_old","false_releases_new"):
        if type(retention[k]) is not int or retention[k]<0:raise ValueError("RETENTION_COUNT")
    reasons=[]
    if not set(old)<=set(new):reasons.append("MISSING_PRIOR_CAPABILITY")
    for k in sorted(set(old)&set(new)):
        if row_score(c["entries"][k],new[k])<row_score(c["entries"][k],old[k]):reasons.append("CAPABILITY_REGRESSION:"+k)
        if c["entries"][k]["kind"]=="exact" and old[k]["total"]!=new[k]["total"]:reasons.append("DENOMINATOR_DRIFT:"+k)
        if c["entries"][k]["kind"]=="native_r1":
            x=old[k]["record"];y=new[k]["record"]
            if y["anchor_nll"]>x["anchor_nll"] or any(v and not y["competency_items"][i] for i,v in x["competency_items"].items()):reasons.append("NATIVE_PROTECTED_REGRESSION:"+k)
    if retention["old_correct_lost"]:reasons.append("PROTECTED_ITEM_LOSS")
    if retention["false_releases_new"]>retention["false_releases_old"]:reasons.append("FALSE_RELEASE_REGRESSION")
    delta=Fraction(b["total"]["exact"])-Fraction(a["total"]["exact"])
    if delta<0:reasons.append("TOTAL_REGRESSION")
    if delta==0:reasons.append("NO_NEW_VERIFIED_GAIN")
    if best["bundle"]==candidate["bundle"]:reasons.append("SAME_BUNDLE")
    return {"allow":not reasons,"reasons":reasons,"delta":fmt(delta),"best":a,"candidate":b}
def initial(c,profile):
    grade(c,profile)
    return {"schema":SCHEMA,"catalog_sha256":c["sha256"],"best":copy.deepcopy(profile),"events":[],"head":"0"*64,"production_authority":False}
def transition(c,state,candidate,retention):
    """Append only in research memory; update best pointer on strictly safe gain."""
    if state["schema"]!=SCHEMA or state["catalog_sha256"]!=c["sha256"] or state["production_authority"] is not False:raise ValueError("STATE_CONTRACT")
    old=copy.deepcopy(state);head="0"*64;seen=set();expected_best=None
    for e in old["events"]:
        h=e["sha256"];body={k:v for k,v in e.items() if k!="sha256"}
        if e["previous"]!=head or h!=sha(body) or e["candidate_bundle"] in seen:raise ValueError("LEDGER_CHAIN")
        if expected_best is not None and e["prior_best"]!=expected_best:raise ValueError("BEST_CHAIN")
        if e["resulting_best"]!=(e["candidate_bundle"] if e["decision"]["allow"] else e["prior_best"]):raise ValueError("BEST_TRANSITION")
        expected_best=e["resulting_best"]
        seen.add(e["candidate_bundle"]);head=h
    if head!=old["head"]:raise ValueError("LEDGER_HEAD")
    if expected_best is not None and old["best"]["bundle"]!=expected_best:raise ValueError("BEST_POINTER")
    if candidate["bundle"] in seen:raise ValueError("REPLAYED_CANDIDATE")
    decision=compare(c,old["best"],candidate,retention)
    event={"previous":head,"candidate_bundle":candidate["bundle"],"prior_best":old["best"]["bundle"],"decision":decision,"retention":retention,"resulting_best":candidate["bundle"] if decision["allow"] else old["best"]["bundle"]}
    event["sha256"]=sha(event);old["events"].append(event);old["head"]=event["sha256"]
    if decision["allow"]:old["best"]=copy.deepcopy(candidate)
    return old,event
