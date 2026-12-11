"""EGO R1.3: bounded federation witness and evidence-linked repair queue.
Read-only observation. No remote code execution, model calls or training authority.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import urllib.request
import urllib.error
from critic import seal, EXAMS
from journal import START, BASE_BLOB, git, git_evidence, validate, verify_baseline

HERE=pathlib.Path(__file__).parent
OWNER="Hawkar-usls"
SHA=re.compile(r"[0-9a-f]{40}")
TRAINING="3ebc161efece7a4d8b4dee609f576ce04f64fb60"
# Exact known repository associations, not evidence of individual organ behavior.
MAPPING={
 "DEMIURGE":"Janus-Demiurge","Demi_Head":"Demi_Head","HRAiN":"Hrain",
 "iNaiHR":"iNaiHR","Meta Registry":"janus-meta-registry","BEETLE":"janus-lapis",
 "I0":"janus-io","SWARM":"janus-distributed-ai-swarm","VOICE":"The-Voice-of-Janus",
 "AURA":"aura-oracle-tg","COSMOS":"Janus-Cosmos","CAT-LOG × CAT SHAITAN":"Fast-CAT-SHAiTan",
 "TOPA":"TOPA","AIFC":"AIFC","CINEMA":"Janus_Cinema","SKINGPT":"SkinGPT",
 "HELIOS":"Janus-HELIOS","MCP CORE":"Janus-mcp-core","JANUS PORTAL":"Janus-Portal",
}
MAX_RESPONSE=524288

def fetch_head(repo):
    if repo not in set(MAPPING.values()):
        raise ValueError("repository outside allowlist")
    url=f"https://api.github.com/repos/{OWNER}/{repo}/commits?per_page=1"
    headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-EGO-R13"}
    # No token sent across repositories; only public metadata permitted.
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=8) as r:
        if r.geturl()!=url:
            raise ValueError("unexpected redirect")
        data=r.read(MAX_RESPONSE+1)
    if len(data)>MAX_RESPONSE:
        raise ValueError("response bound")
    rows=json.loads(data)
    sha=rows[0]["sha"]
    if not isinstance(sha,str) or not SHA.fullmatch(sha):
        raise ValueError("invalid head")
    return sha

def federation(read_head):
    verify_baseline(HERE/"founding_review.json")
    organs=json.loads((HERE/"founding_review.json").read_bytes())["baseline"]["organs"]
    heads={}
    for repo in sorted(set(MAPPING.values())):
        try:
            sha=read_head(repo)
            if not isinstance(sha,str) or not SHA.fullmatch(sha):
                raise ValueError("invalid head")
            heads[repo]={"head":sha,"observation":"REPOSITORY_HEAD_OBSERVED"}
        except (OSError,ValueError,KeyError,IndexError,TypeError):
            heads[repo]={"head":None,"observation":"UNAVAILABLE"}
    rows=[]
    for entry in organs:
        organ=entry["organ"]
        repo=MAPPING.get(organ)
        rows.append({"organ":organ,"repo":repo,"head":heads[repo]["head"] if repo else None,
                     "observation":heads[repo]["observation"] if repo else "UNMAPPED",
                     "competence":"UNKNOWN"})
    return rows

def proposals(journal):
    validate(journal)
    # Baseline receipt precedes journal start; recover it separately from actual Git.
    try:
        git("merge-base","--is-ancestor",START,journal["cursor"])
        expected=git("rev-list","--reverse","--topo-order",START+".."+journal["cursor"]).decode().splitlines()
    except subprocess.CalledProcessError as exc:
        raise ValueError("journal cursor is not verifiable in Git history") from exc
    records=[r["change_sha"] for r in journal["records"]]
    if set(expected) != set(records) or len(expected) != len(records):
        raise ValueError("journal ancestry coverage mismatch")
    positions={sha:index for index,sha in enumerate(records)}
    try:
        lineage=git("rev-list","--parents",START+".."+journal["cursor"]).decode().splitlines()
    except subprocess.CalledProcessError as exc:
        raise ValueError("journal ancestry cannot be verified") from exc
    for line in lineage:
        fields=line.split()
        child=fields[0]
        for parent in fields[1:]:
            if parent in positions and positions[parent]>=positions[child]:
                raise ValueError("journal record order is not topological")
    sources=[(TRAINING,git_evidence(TRAINING))]
    for r in journal["records"]:
        actual=git_evidence(r["change_sha"])
        if actual!=r["evidence"]:
            raise ValueError("journal evidence does not match Git")
        sources.append((r["change_sha"],actual))
    entries={}
    for sha,items in sources:
        for item in items:
            diag=item.get("diagnostic",{})
            blob=item.get("blob")
            if diag.get("training_status")!="REJECTED" or not isinstance(blob,str) or not SHA.fullmatch(blob):
                continue
            regressions=sorted(k for k,v in diag.get("metrics",{}).items() if v.get("verdict")=="REPORTED_REGRESSION")
            if not regressions:
                continue
            # Same receipt encountered in a merge must not create another proposal.
            key=seal({"blob":blob,"kind":"REJECTED_TRAINING_REGRESSION"})
            if key not in entries:
                entries[key]={"id":key,"source_commit":sha,"receipt_blob":blob,
                   "receipt_path":item["path"],"metrics":regressions,
                   "finding":"REJECTED_CANDIDATE_LOSS_INCREASE_NOT_DEPLOYED_REGRESSION",
                   "route":["AUTODIDACT","RUBICON","ARMOR"],"status":"PROPOSED_DIAGNOSTIC",
                   "acceptance":"Fresh matched-budget exam; no protected item loss; independently verified",
                   "dispatch_authority":False,"training_authority":False}
    # No dropping historical entries: bounded failure instead.
    if len(entries)>4096:
        raise ValueError("repair queue capacity HOLD")
    return list(entries.values())


def prepare_dormammu_handoff(previous, current, *, expected_parent_seal,
                            expected_current_seal, expected_target):
    """Read-only NIMB consumer boundary; pins must come from trusted caller.
    Checks one journal generation transition, not remote custody/authorization.
    A complete diagnostic handoff never grants dispatch or training authority.
    """
    validate(previous)
    validate(current)
    if (not isinstance(expected_parent_seal, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_parent_seal)
            or previous["seal"] != expected_parent_seal
            or not isinstance(expected_current_seal, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_current_seal)
            or current["seal"] != expected_current_seal):
        raise ValueError("externally pinned journal seal mismatch")
    if (current.get("schema") != "janus.ego.journal.v2"
            or current.get("parent_seal") != expected_parent_seal
            or current.get("generation") != previous.get("generation", 0) + 1
            or current["records"][:len(previous["records"])] != previous["records"]):
        raise ValueError("journal lineage mismatch")
    if (not isinstance(expected_target, str) or not SHA.fullmatch(expected_target)
            or current["cursor"] != expected_target
            or current.get("catch_up", {}).get("target") != expected_target
            or current.get("catch_up", {}).get("complete") is not True):
        raise ValueError("complete pinned target required")
    old_status = previous.get("catch_up", {})
    if old_status.get("complete") is False and old_status.get("target") != expected_target:
        raise ValueError("in-progress target changed")
    # Re-read original Git evidence and preserve its diagnostic classification.
    # No external model, assignment or issue creation happens here.
    queue = proposals(current)
    out = {"schema":"janus.ego.dormammu.handoff.v1",
           "source":"research/ego/living.py:proposals",
           "target":expected_target,"journal_seal":expected_current_seal,
           "parent_seal":expected_parent_seal,"generation":current["generation"],
           "queue":queue,"status":"HOLD_BROKER_ADMISSION_REQUIRED",
           "remote_custody_verified":False,"dispatch_authority":False,
           "training_authority":False,"provider_calls":0,
           "ego_tears":"LOCKED","gs_delta":0}
    out["seal"] = seal(out)
    return out

def report(journal,read_head):
    rows=federation(read_head)
    queue=proposals(journal)
    out={"schema":"janus.ego.living.shadow.v1","baseline_blob":BASE_BLOB,
         "journal_seal":journal["seal"],"target":journal["cursor"],"organs":rows,
         "catch_up":journal.get("catch_up",{"target":None,"complete":None}),
         "queue":queue,"debt":{"open_diagnostics":len(queue),"independent_exam_unknown":len(EXAMS)},
         "forecast":None,"signed_exam_receipts":[],"new_score":None,
         "native_authority":False,"ego_tears":"LOCKED","paid_model_calls":0}
    out["seal"]=seal(out)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--journal",type=pathlib.Path,required=True)
    p.add_argument("--output",type=pathlib.Path,required=True)
    a=p.parse_args()
    if a.journal.stat().st_size>16*1024*1024:
        raise ValueError("journal byte bound")
    j=json.loads(a.journal.read_bytes())
    a.output.write_text(json.dumps(report(j,fetch_head),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
