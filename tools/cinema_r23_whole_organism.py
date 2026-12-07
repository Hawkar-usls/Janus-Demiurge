"""R23 coverage planner: all source positions receive a disposition; no ambient authority."""
import os,json,re
from pathlib import Path
from tools.key_cat_log_daily import sha,write_once,REPO
from tools.cinema_r22_assimilation import read,verify,provenance,head,tree,CIN
from janus_model.algorithmic.cinema_narrative_levels import exam as narrative_exam
from janus_model.algorithmic.cinema_context_fusion import exam as fusion_exam
from tools.cinema_r21_interaction import cases as r21_cases,score as r21_score
from janus_model.algorithmic import cinema_interaction as rate

def pinned(p):
    return read(p["repository"],p["ref"],p["path"],p["blob"])[0]
def plan(cov,candidates):
    roles={"AURA","AUTODIDACT","SAMURAI","NIMB","MEMORY_CORTEX","RUBICON","SNAP","BEACON","BEETLE","TACHYON","ROWAN","I0","CHRONOS","ARMOR_OF_GOD","CORTEX_ROUTER","RELATIONAL_CORTEX","LOGICAL_CORTEX","SEMANTIC_FUSION","HRAIN","TRINITY","VERSION_MEMORY"}
    rows=[]
    def add(ns,i,role,status,reason):
        rows.append({"namespace":ns,"id":i,"role":role,"disposition":status,"reason":reason,"live_execution":False})
    for n in cov["legacy_modules"]:
        add("legacy",n["id"],n["type"],"HOLD_MISSING_INTERFACE","Historical declaration; canonical alias and live interface not independently resolved")
    for n in cov["gear_score_slots"]:
        k=n["id"];add("gs",k,n["proposed_role"],"REQUIRED" if k in roles else "CONDITIONAL","Planned functional role; requires typed contract and evidence" if k in roles else "Evaluate only if relevant to candidate; no measured transfer or GS credit")
    for k,n in cov["federation_members"].items():
        status="REQUIRED" if k=="cinema" or n["mode"]=="EXISTING_OUTBOUND_TYPED_ROUTE" else "CONDITIONAL"
        add("federation",k,n["role"],status,"Manifest route does not prove execution; preserve declared authority and private binding")
    for n in cov["additional_review_candidates"]:
        add("additional",n["id"],"UNRESOLVED","HOLD_MISSING_INTERFACE","Canonical identity and permission not reconciled")
    keys=[(r["namespace"],r["id"]) for r in rows]
    expected=sum(cov["counts"][k] for k in ("legacy_modules","gs_slots","federated_members","additional_review_candidates"))
    if len(keys)!=expected or len(set(keys))!=expected:raise ValueError("coverage mismatch")
    return {"positions":len(rows),"unique_modules":None,"candidate_ids":candidates,"rows":rows,"execution_authority":False,"paid_budget":0}

def seal(kind,name,d,token):
    d["receipt_sha256"]=sha(d);write_once(kind,name,d,token);return d
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    rid=os.environ["GITHUB_RUN_ID"];token=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    p=json.loads(Path("protocol/CINEMA_R23_WHOLE_ORGANISM.json").read_text());cov=pinned(p["coverage"])
    if cov["id"]!="JANUS-CINEMA-R23-ALL-MODULE-COVERAGE" or cov["policy"]["paid_budget"]!=0:raise ValueError("policy")
    old=pinned(p["interaction_model"]);old_exam=pinned(p["interaction_exam"]);verify(old);verify(old_exam)
    if old_exam["model_archive_sha256"]!=old["receipt_sha256"] or old_exam["model_sha256"]!=sha(old["model"]):raise ValueError("model binding")
    docs=[]
    for i,pin in zip((1011,1012),p["intakes"]):
        d=pinned(pin);doc=provenance(i,d);docs.append((d,doc))
    ids=[{x["mechanism_id"] for x in d["rubicon"]["candidates"]} for d,_ in docs]
    if "CINEMA_GEMINI_1011_E1.AURA" not in ids[0] or "CINEMA_GEMINI_1012_E1.AUTODIDACT" not in ids[1]:raise ValueError("candidate identity")
    from tools.cinema_r22_assimilation import APPROVED
    a=APPROVED["CINEMA_GEMINI_1012_E1.AUTODIDACT"]
    entry=next(x for x in docs[1][1]["janus_optional_analogies"]["entries"] if x["id"]=="AUTODIDACT")
    if entry["target"]!=a["organ"] or entry["en"]!=a["hypothesis"] or entry["test"]["en"]!=a["exam"]:raise ValueError("template provenance")
    # Queue considers every registered source position for every film proposal, not as an execution claim.
    hist=tree(REPO,head(REPO,"janus/key-observation-history"));ch=head(CIN);ct=tree(CIN,ch)
    pending=[]
    for path,blob in sorted(ct.items()):
        m=re.fullmatch(r"drafts/GEMINI/([0-9]+)/1\.json",path)
        if m:
            name="cinema-r23-plan-"+m[1]+"-"+blob[:12]+"-"+p["coverage"]["blob"][:12]
            if "key-history/metabolism/"+name+".json" not in hist:pending.append((int(m[1]),path,blob,name))
    plans=[]
    for i,path,blob,name in pending[:2]:
        d,_=read(CIN,ch,path,blob);provenance(i,d);route=plan(cov,[x["mechanism_id"] for x in d["rubicon"]["candidates"]])
        rec=seal("metabolism",name,{"schema":"janus.cinema.r23.route.v1","run_id":rid,"film_id":i,"intake":{"ref":ch,"path":path,"blob":blob},"policy":p["coverage"],"plan":route,"home":False,"gs_delta":None},token)
        plans.append({"film_id":i,"receipt":rec["receipt_sha256"],"positions":route["positions"]})
    # One composition evaluation for pinned candidate pair; future runs still produce new route plans.
    name="cinema-r23-composition-"+p["coverage"]["blob"][:12]
    if "key-history/metabolism/"+name+".json" not in hist:
        learned=narrative_exam()
        if learned["learned"]["correct"]!=learned["learned"]["n"]:raise ValueError("narrative calibration")
        fit_seen=set();r21_cases(21001,120,fit_seen);old_test=r21_cases(21002,100,fit_seen,True)
        retention=r21_score(old_test,lambda r:rate.predict(r,old["model"]))
        result=fusion_exam(old["model"],learned["model"])
        rec=seal("metabolism",name,{"schema":"janus.cinema.r23.composition.v1","run_id":rid,"policy":p["coverage"],"sources":p["intakes"],"model_receipts":{"rate":old["receipt_sha256"],"narrative":learned},"retention":retention,"composition":result,"executed_local_adapters":["interaction_rate","narrative_levels","context_fusion"],"runtime_organ_calls":[],"native_neural_weights_changed":False,"provider_calls":0,"paid_budget":0,"home":False,"independent_snap":False,"gs_delta":None},token)
        print("R23_COMPOSITION",json.dumps(rec))
    print("R23_PLANS",json.dumps({"pending":len(pending),"new":plans}))
if __name__=="__main__":main()
