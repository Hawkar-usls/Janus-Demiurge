"""LIVING README R1.1: read-only documentation proposals from Conductor observations."""
from __future__ import annotations
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote
from tools.conductor_organism_observation import gh_read
from tools.living_readme_mit_status import render as render_status, insert as insert_status, self_test as status_self_test

REPO = re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]+")
SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
BEGIN = b"<!-- JANUS-LIVING-README:BEGIN -->"
END = b"<!-- JANUS-LIVING-README:END -->"
LIMIT = 100

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def valid_sha(x):
    return isinstance(x,str) and SHA.fullmatch(x) is not None

def patch(original, body):
    if BEGIN in body or END in body:
        raise ValueError("NESTED_MARKER")
    if original.count(BEGIN) != original.count(END) or original.count(BEGIN) > 1:
        raise ValueError("INVALID_MARKERS")
    block = BEGIN+b"\n"+body.rstrip()+b"\n"+END
    if BEGIN not in original:
        sep = b"" if original.endswith(b"\n\n") else b"\n" if original.endswith(b"\n") else b"\n\n"
        return original+sep+block+b"\n"
    i,j=original.index(BEGIN),original.index(END)
    if j<i:
        raise ValueError("REVERSED_MARKERS")
    return original[:i]+block+original[j+len(END):]

def propose(repo, organ, read):
    row={"repository":repo,"status":"HOLD","authority_delta":0,"write_authorized":False}
    if not isinstance(repo,str) or not REPO.fullmatch(repo):
        return {"status":"HOLD_INVALID_REPOSITORY","authority_delta":0,"write_authorized":False}
    meta=read("repos/"+repo)
    if not isinstance(meta,dict) or meta.get("private") is not False or meta.get("full_name","").lower()!=repo.lower():
        return {"status":"HOLD_METADATA","authority_delta":0,"write_authorized":False}
    if meta.get("fork") is not False or meta.get("archived") is not False:
        return dict(row,status="HOLD_METADATA")
    branch=meta.get("default_branch")
    if not isinstance(branch,str) or not branch:
        return dict(row,status="HOLD_DEFAULT_BRANCH")
    head=read("repos/"+repo+"/commits/"+quote(branch,safe=""))
    sha=head.get("sha") if isinstance(head,dict) else None
    if not valid_sha(sha):
        return dict(row,status="HOLD_HEAD")
    row["target_sha"]=sha
    doc=read("repos/"+repo+"/readme?ref="+sha)
    if not isinstance(doc,dict) or doc.get("path")!="README.md" or doc.get("encoding")!="base64" or not valid_sha(doc.get("sha")):
        return dict(row,status="HOLD_README")
    try:
        raw=base64.b64decode("".join(doc["content"].split()),validate=True)
        if len(raw)>262144:
            raise ValueError("SIZE")
        raw.decode("utf-8")
        algo = hashlib.sha1 if len(doc["sha"]) == 40 else hashlib.sha256
        if algo(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=doc["sha"]:
            raise ValueError("BLOB_MISMATCH")
        runs=organ.get("observation",{}).get("runs",[])
        exact=sorted({r["id"] for r in runs if isinstance(r,dict) and r.get("head_sha")==sha and type(r.get("id")) is int and r["id"]>0})
        # Stable navigation, not a volatile HEAD stamp in the managed block.
        # Immutable observation evidence remains in the proposal artifact.
        body=(
          "## Living README — evidence navigation\n\n"
          "This managed section links to current public evidence. Historical descriptions outside it are preserved.\n\n"
          "- [Current workflow observations](https://github.com/"+repo+"/actions)\n"
          "- [JANUS canonical organism](https://github.com/Hawkar-usls/Janus/blob/main/organism/JANUS_ORGANISM_v1.json)\n"
          "- [Fleet documentation census](https://github.com/Hawkar-usls/janus-meta-registry/actions/workflows/janus-contour-inventory-health.yml)\n\n"
          "CI success alone does not establish runtime capability, learning, neural improvement, or independent attestation."
        ).encode()
        status_body=render_status(repo,runs,default_branch=branch)
        updated=insert_status(patch(raw,body),status_body)
        row.update(readme_blob_sha=doc["sha"],readme_sha256=digest(raw),candidate_sha256=digest(updated),
                   exact_head_run_ids=exact,capability_attestation="UNKNOWN",
                   status="NO_CHANGE" if raw==updated else "REVIEW_REQUIRED",
                   candidate_block=None if raw==updated else (BEGIN+b"\n"+body+b"\n"+END).decode(),
                   operational_status_block=status_body.decode(),
                   publication_format="MIT_INSPIRED_RESEARCH_STATUS_V1")
    except (ValueError,TypeError,KeyError,AttributeError):
        row["status"]="HOLD_README_INTEGRITY"
    return row

def collect(report, read=gh_read):
    if report.get("schema")!="janus.demiurge.conductor_organism_observation.v2" or report.get("authority_delta")!=0 or report.get("dispatch_count")!=0 or not valid_sha(report.get("manifest_sha")):
        raise ValueError("UNBOUND_CONDUCTOR_OBSERVATION")
    organs=report.get("organs")
    if not isinstance(organs,dict) or len(organs)>LIMIT or report.get("member_count")!=len(organs):
        raise ValueError("INVALID_MEMBERS")
    rows=[]
    seen=set()
    for organ in organs.values():
        if not isinstance(organ,dict):
            raise ValueError("INVALID_MEMBER")
        if organ.get("class")=="PRIVATE_GATED" or not organ.get("repository"):
            continue
        repo=organ["repository"]
        if not isinstance(repo,str) or not REPO.fullmatch(repo):
            raise ValueError("INVALID_REPOSITORY")
        if repo.lower() in seen:
            continue
        seen.add(repo.lower())
        rows.append(propose(repo,organ,read))
    return {"schema":"janus.living_readme.conductor_proposals.v1","manifest_sha":report["manifest_sha"],
            "observation_sha256":digest(json.dumps(report,sort_keys=True,separators=(",",":")).encode()),
            "status":"REVIEW_ONLY","proposals":rows,"authority_delta":0,"dispatch_count":0,
            "write_count":0,"external_ai_calls":0,"automatic_publication":False}

def self_test():
    repo="Hawkar-usls/Janus-Demiurge"
    head="a"*40
    raw=b"# Historic\n\nOriginal text.\n"
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    def mock(p):
        if p=="repos/"+repo: return {"private":False,"fork":False,"archived":False,"full_name":repo,"default_branch":"main"}
        if "/commits/" in p: return {"sha":head}
        if "/readme?" in p: return {"path":"README.md","sha":blob,"encoding":"base64","content":base64.b64encode(raw).decode()}
        raise AssertionError(p)
    report={"schema":"janus.demiurge.conductor_organism_observation.v2","manifest_sha":head,"authority_delta":0,"dispatch_count":0,"member_count":2,
      "organs":{"a":{"repository":repo,"class":"CORE","observation":{"runs":[{"id":1,"head_sha":head},{"id":2,"head_sha":"b"*40}]}},
                "b":{"class":"PRIVATE_GATED","repository":None}}}
    out=collect(report,mock)
    assert len(out["proposals"])==1
    row=out["proposals"][0]
    assert row["status"]=="REVIEW_REQUIRED" and row["exact_head_run_ids"]==[1]
    assert row["capability_attestation"]=="UNKNOWN" and out["write_count"]==0
    body=row["candidate_block"].encode().split(b"\n",1)[1].rsplit(b"\n",1)[0]
    updated=patch(raw,body)
    assert updated.startswith(raw) and patch(updated,body)==updated
    rendered=insert_status(updated,row["operational_status_block"].encode())
    assert digest(rendered)==row["candidate_sha256"] and insert_status(rendered,row["operational_status_block"].encode())==rendered
    private=propose(repo,{},lambda p: {"private":True})
    assert private["status"]=="HOLD_METADATA" and "repository" not in private
    h256="a"*64
    b256=hashlib.sha256(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    def mock256(p):
        if "/commits/" in p: return {"sha":h256}
        if "/readme?" in p: return {"path":"README.md","sha":b256,"encoding":"base64","content":base64.b64encode(raw).decode()}
        return mock(p)
    assert propose(repo,{},mock256)["status"]=="REVIEW_REQUIRED"
    for bad in (BEGIN,END,END+BEGIN,BEGIN+BEGIN+END+END):
        try: patch(bad,b"x")
        except ValueError: pass
        else: raise AssertionError("FAIL_OPEN_MARKERS")
    try: collect(dict(report,authority_delta=1),mock)
    except ValueError: pass
    else: raise AssertionError("FAIL_OPEN_AUTHORITY")
    status_self_test()
    print("LIVING_README_CONDUCTOR_TEST=PASS")

if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        self_test()
    else:
        if len(sys.argv)!=3: raise SystemExit("expected input and output paths")
        data=collect(json.loads(Path(sys.argv[1]).read_text()))
        Path(sys.argv[2]).write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
        print("LIVING_README_CONDUCTOR_REVIEW_ONLY",len(data["proposals"]))
