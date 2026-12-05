"""One authorized, nonrenewable 67-credit batch. No retry after uncertain POST."""
import os,json,re,time,datetime,pathlib
from tools.key_cat_log_daily import safe_call,account_gate,write_once,sha,Hold,QUERY,REPO,results
BATCH="key-cat-log-batch67-20261206"
TARGETS=["J203635.31-395520.1","J203455.20-400618.6","J054148.43-063124.8","J054108.47-062327.6","J102222.53-333623.7","J102113.96-334805.4","J102142.78-335754.3","J012224.08-314131.3","J012205.64-313817.9"]
TOPICS=[
"WISE infrared excess galaxy contamination spectroscopic confirmation",
"AllWISE Atlas empirical PSF point source extension calibration",
"WISE W4 sensitivity single exposure detection completeness",
"WISE source confusion angular resolution blended background galaxies",
"Gaia AllWISE epoch proper motion cross identification",
"2MASS WISE infrared color selection completeness",
"WISE young stellar object classification external validation",
"WISE AGN quasar infrared colors spectroscopic catalog",
"WISE AGB stars circumstellar dust infrared color",
"WISE planetary nebula infrared photometry classification",
"WISE brown dwarf methane colors W1 W2",
"WISE star forming galaxies infrared spectral energy distribution",
"WISE Galactic cirrus diffuse dust background structure",
"WISE diffraction spikes artifacts contamination flags",
"WISE image coadd correlated noise photometry",
"WISE empirical point spread function spatial variation color dependence",
"WISE deconvolution morphology injection recovery validation",
"astronomy image difference PSF matching false positive",
"astronomy gravitational lensing arc morphology false positives",
"infrared gravitational lensing multiple image achromaticity",
"strong gravitational lens catalog southern sky image crossmatch",
"astronomical dust extinction map infrared source identification",
"Planck dust emission map infrared point source cirrus",
"Galactic latitude selection bias infrared excess search",
"astronomy anomaly detection isolation forest photometry field holdout",
"astronomy semi supervised novelty detection unknown labels calibration",
"astronomy open set recognition rejection unknown sources",
"astronomy cross survey image morphology PSF resolution",
"astronomy synthetic injection geometric structures recovery blind",
"astronomy multiple testing false discovery rate anomaly search",
"Project Hephaistos Dyson sphere candidate radio galaxy contaminants",
"Dyson sphere search infrared waste heat natural dust degeneracy",
"infrared technosignature upper limits selection function",
"WISE NEOWISE epoch variability archive photometry",
"astronomy independent observations optical infrared morphology",
"astronomy source matching uncertainty likelihood ratio",
"astronomy image artifact classification independent holdout",
"astronomical catalog spectroscopic class imbalanced training",
"astronomy machine learning domain shift sky region validation",
"astronomy catalog photometric uncertainty propagated colors"
]
TASKS=[f'AllWISE "{t}" infrared source identification astronomical catalog' for t in TARGETS]+[f'AllWISE "{t}" WISE Gaia infrared background contaminant' for t in TARGETS]+[f'AllWISE "{t}" infrared variability source classification' for t in TARGETS]+TOPICS
assert len(TASKS)==67 and len(set(TASKS))==67
def main():
    assert os.environ["GITHUB_REPOSITORY"]==REPO and os.environ["GITHUB_REF"]=="refs/heads/research/key-cat-log-batch-67" and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    rid=os.environ["GITHUB_RUN_ID"]; assert rid.isdecimal()
    t=os.environ.get("JANUS_GOLEM_TAVILY_TOKEN","");g=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    p=pathlib.Path("key-batch67");p.mkdir(exist_ok=True)
    report={"batch":BATCH,"run_id":rid,"max_credits":67,"attempts":0,"reported_credits":0,"sources":[],"status":"HOLD","paid_fallback":False}
    try:
        m=account_gate(safe_call("https://api.tavily.com/usage","GET",t))
        assert m["plan_limit"]-m["plan_used"]>=67+100
        if m["key_limit"] is not None: assert m["key_limit"]-m["key_usage"]>=67
        report["before"]=m
        report["reservation"]=write_once("reservations",BATCH,{"batch":BATCH,"max_credits":67,"run_id":rid,"tasks_sha256":sha(TASKS),"no_retry":True,"owner_authorized":True},g)
        seen=set()
        for i,task in enumerate(TASKS):
            # One durable slot before POST; a lost response consumes its reserved slot.
            q=dict(QUERY,query=task)
            slot=f"{BATCH}-{i:02d}"
            write_once("reservations",slot,{"batch":BATCH,"slot":i,"max_credits":1,"query_sha256":sha(q),"run_id":rid,"no_retry":True},g)
            report["attempts"]+=1
            r={"slot":i,"query":task,"status":"UNKNOWN"}
            try:
                raw=safe_call("https://api.tavily.com/search","POST",t,q)
                credit=raw.get("usage",{}).get("credits")
                r["reported_credits"]=credit
                if type(credit) is not int or credit!=1: raise Hold("credit_drift_or_unknown")
                report["reported_credits"]+=credit
                r["sources"]=results(raw)
                r["status"]="DISCOVERY_OBSERVED"
                for x in r["sources"]:
                    match=re.search(r"/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?",x["url"])
                    ident=match.group(1) if match else x["url"]
                    if ident not in seen:
                        seen.add(ident);report["sources"].append(dict(x,arxiv_id=ident))
            except Hold as e:
                r["reason"]=str(e)
            r["receipt_sha256"]=sha(r)
            (p/(f"{i:02d}.json")).write_text(json.dumps(r,indent=2)+"\n")
            write_once("metabolism",slot,r,g)
            if r["status"]!="DISCOVERY_OBSERVED": raise Hold(r["reason"])
            if (i+1)%5==0:
                m=account_gate(safe_call("https://api.tavily.com/usage","GET",t))
                if m["plan_limit"]-m["plan_used"]<67-i-1: raise Hold("remaining_budget")
                if m["key_limit"] is not None and m["key_limit"]-m["key_usage"]<67-i-1: raise Hold("remaining_key_budget")
            print("BATCH_SLOT",i+1,"credits",report["reported_credits"],"unique",len(seen),flush=True)
            time.sleep(1.1)
        report["status"]="COMPLETE"
    except (Hold,AssertionError) as e: report["reason"]=str(e) or "quota_or_scope_gate"
    try: report["after"]=account_gate(safe_call("https://api.tavily.com/usage","GET",t))
    except Hold as e: report["after_error"]=str(e)
    report["receipt_sha256"]=sha(report)
    (p/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    write_once("metabolism",BATCH,report,g)
    print("BATCH_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="sources"}|{"unique_sources":len(report["sources"])}))
if __name__=="__main__":main()
