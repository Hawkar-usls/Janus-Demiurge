"""ANARCHY R1.6: read-only public GitHub witness adapter.
Repository discovery / CI receipts are scoped observations, NEVER organ health.
No provider/model calls, writes to target repos, or autonomous mitigation.
"""
import argparse
import datetime as dt
import json
import os
import re
import urllib.request
import urllib.error
from pathlib import Path
from anarchy_r11_journal import digest

MANIFEST="repos/Hawkar-usls/janus-meta-registry/contents/agent-observatory/JANUS_CONTOUR_MANIFEST.json"
OWNER="hawkar-usls"
VALID=re.compile(r"^Hawkar-usls/[A-Za-z0-9_.-]+$",re.I)
CONCLUSIONS={"success","failure","cancelled","skipped","timed_out","action_required","neutral","stale","startup_failure"}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def api(path,token=None):
    headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-ANARCHY-readonly",
             "X-GitHub-Api-Version":"2022-11-28"}
    if token: headers["Authorization"]="Bearer "+token
    req=urllib.request.Request("https://api.github.com/"+path,headers=headers,method="GET")
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=10) as response:
        return json.load(response)

def discover(manifest):
    if manifest.get("schema")!="janus.agent.observatory.contour-manifest.v2":
        raise ValueError("unsupported contour schema")
    excluded={x.lower() for x in manifest.get("private_or_nonpublic_exclusions",[])}
    names={}
    for item in manifest["repositories"]:
        repo=item["repo"]
        if not VALID.fullmatch(repo): raise ValueError("invalid repo scope")
        if repo.lower() not in excluded: names[repo.lower()]=repo
    return [names[k] for k in sorted(names)]

def collect(manifest,read,*,limit=40):
    if type(limit) is not int or not 1<=limit<=40: raise ValueError("request cap")
    names=discover(manifest); rows=[]
    for idx,repo in enumerate(names):
        row={"repository":repo,"scope":"PUBLIC_REPOSITORY_METADATA_AND_CI",
             "membership":"DECLARED_PUBLIC_CONTOUR","organ_health":"UNKNOWN","ci":[]}
        if idx>=limit:
            row["observation"]="UNKNOWN_BUDGET_CAP"; rows.append(row);continue
        try:
            meta=read("repos/"+repo)
            if meta.get("private") is not False or meta.get("visibility")!="public" or str(meta.get("full_name","")).lower()!=repo.lower():
                row["observation"]="UNKNOWN_PUBLIC_SCOPE";rows.append(row);continue
            row["archived"]=meta.get("archived") is True
            row["default_branch"]=meta.get("default_branch")
            response=read("repos/"+repo+"/actions/runs?per_page=5")
            for run in response.get("workflow_runs",[]):
                sha=run.get("head_sha","")
                rid=run.get("id")
                if not re.fullmatch(r"[0-9a-f]{40}",sha) or type(rid) is not int: continue
                status=run.get("status")
                conclusion=run.get("conclusion")
                if status not in {"completed","queued","in_progress","requested","waiting","pending"}:continue
                if conclusion is not None and conclusion not in CONCLUSIONS:continue
                row["ci"].append({"run_id":rid,"head_sha":sha,"status":status,"conclusion":conclusion,
                                  "updated_at":run.get("updated_at"),
                                  "url":f"https://github.com/{repo}/actions/runs/{rid}"})
            row["observation"]="CI_RECEIPTS_OBSERVED" if row["ci"] else "NO_VISIBLE_CI_RECEIPTS"
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            row["observation"]="UNKNOWN_READ_FAILURE"
        rows.append(row)
    return {"schema":"janus.anarchy.public-witness.v1.6","rows":rows,
            "declared_count":len(names),"ci_observed":sum(bool(r["ci"]) for r in rows),
            "organ_health_confirmed":0,"native_admission":False,"admission":"HOLD",
            "external_effects":0,"paid_model_calls":0,"gs_delta":0,
            "evidence_boundary":"CI run metadata only; no authenticated BEACON semantic health or independent signature"}

def self_test():
    m={"schema":"janus.agent.observatory.contour-manifest.v2",
       "repositories":[{"repo":"Hawkar-usls/A"},{"repo":"Hawkar-usls/B"},{"repo":"Hawkar-usls/C"}],
       "private_or_nonpublic_exclusions":["Hawkar-usls/C"]}
    def read(p):
        if p=="repos/Hawkar-usls/A":return {"private":False,"visibility":"public","full_name":"Hawkar-usls/A","default_branch":"main"}
        if p.endswith("A/actions/runs?per_page=5"):return {"workflow_runs":[{"id":1,"head_sha":"a"*40,"status":"completed","conclusion":"success"}]}
        if p=="repos/Hawkar-usls/B":return {"private":True,"visibility":"private"}
        raise AssertionError("out-of-scope read "+p)
    r=collect(m,read)
    assert r["declared_count"]==2 and r["ci_observed"]==1
    assert all(x["organ_health"]=="UNKNOWN" for x in r["rows"])
    assert r["rows"][1]["observation"]=="UNKNOWN_PUBLIC_SCOPE"
    assert collect(m,read,limit=1)["rows"][1]["observation"]=="UNKNOWN_BUDGET_CAP"
    assert r["native_admission"] is False
    print("ANARCHY R1.6 witness boundary exam PASS")

def main():
    p=argparse.ArgumentParser();p.add_argument("--live",action="store_true");p.add_argument("--out")
    args=p.parse_args()
    if not args.live:self_test();return
    if not args.out: p.error("--out required")
    import base64
    token=os.environ.get("GITHUB_TOKEN")
    raw=api(MANIFEST,token)
    manifest=json.loads(base64.b64decode(raw["content"]))
    result=collect(manifest,lambda path:api(path,token))
    result.update(manifest_blob=raw["sha"],observed_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                  collector_run=os.environ.get("GITHUB_RUN_ID"),collector_sha=os.environ.get("GITHUB_SHA"))
    result["digest"]=digest(result)
    Path(args.out).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"Public contour: {result['declared_count']} declared, {result['ci_observed']} with visible CI receipts; native health UNKNOWN")

if __name__=="__main__":main()
