"""Targeted alternate-edition check of eight damaged TEC timestamps.

Never creates observations for JANUS, scores an exam or trains. The NASA HTML
is a derivative of the same conversation, not an independent recording.
"""
import argparse
import hashlib
import json
import os
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .strong_arms_visual_audit_r1 import pinned, require
else:
    from strong_arms_visual_audit_r1 import pinned, require

LIMIT = 25_000_000
PATH = "/wp-content/uploads/static/history/alsj/a11/a11transcript_tec.html"
HOSTS = {"nasa.gov", "www.nasa.gov", "history.nasa.gov"}
TIME = re.compile(r"(?<!\w)(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(CC|CDR|CMP|LMP|CMF|CDF|SC|MS|CSQ|CAPCOM)\b(?:\s*\([A-Z /]+\))?")
TARGETS = {3,10,19,21,28,33,35,38}

def sha(b): return hashlib.sha256(b).hexdigest()

def allowed(url):
    u = urlsplit(url)
    return u.scheme == "https" and u.netloc in HOSTS and u.path == PATH and not u.query and not u.fragment

class NASAOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(allowed(newurl), "UNAPPROVED_REDIRECT")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def fetch(url):
    require(allowed(url), "UNAPPROVED_URL")
    req = urllib.request.Request(url, headers={"User-Agent":"JANUS-Strong-Arms-research/1.0"})
    with urllib.request.build_opener(NASAOnly()).open(req, timeout=90) as resp:
        require(allowed(resp.geturl()), "UNAPPROVED_FINAL_URL")
        raw = resp.read(LIMIT+1)
        require(0 < len(raw) <= LIMIT and resp.headers.get_content_type()=="text/html", "INVALID_HTML_RESPONSE")
        return raw,resp.geturl(),resp.headers.get_content_charset() or "utf-8"

class Visible(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.chunks=[]; self.hidden=0
    def handle_starttag(self, tag, attrs):
        if tag in ("script","style"): self.hidden+=1
    def handle_endtag(self, tag):
        if tag in ("script","style"): self.hidden=max(0,self.hidden-1)
    def handle_data(self, data):
        if not self.hidden: self.chunks.append(data)

def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+",s.casefold()))

def rows(raw, charset):
    p=Visible(); p.feed(raw.decode(charset, errors="replace")); p.close()
    visible=" ".join(" ".join(p.chunks).split())
    starts=list(TIME.finditer(visible))
    found=[]
    for i,m in enumerate(starts):
        d,h,minute,sec=map(int,m.groups()[:4])
        if d>9 or h>=24 or minute>=60 or sec>=60: continue
        end=starts[i+1].start() if i+1<len(starts) else len(visible)
        payload=visible[m.end():end].strip()
        found.append(dict(index=i,seconds=((d*24+h)*60+minute)*60+sec,
                          speaker=m[5],text=norm(payload),visible_offset=m.start(),
                          row_sha256=sha(visible[m.start():end].encode("utf-8"))))
    return found

def matches(row, anchor):
    if row["speaker"]!=anchor["speaker"]: return False
    # Anchor matching uses words and speaker, not timestamp or desired order.
    text,needle=row["text"],norm(anchor["words"])
    if anchor["match"]=="exact": return text==needle
    if anchor["match"]=="contains": return " "+needle+" " in " "+text+" "
    raise ValueError("INVALID_ANCHOR_MODE")

def reconcile(alternate, anchors):
    a,b=anchors
    candidates=[]
    for i,x in enumerate(alternate):
        if not matches(x,a): continue
        for y in alternate[i+1:i+9]:
            if y["index"]-x["index"]<=8 and matches(y,b): candidates.append((x,y))
    if len(candidates)!=1:
        return dict(status="HOLD_AMBIGUOUS_OR_MISSING_MATCH",matched_pair_count=len(candidates))
    x,y=candidates[0]
    evidence=[{k:z[k] for k in ("index","seconds","speaker","visible_offset","row_sha256")} for z in (x,y)]
    return dict(status="ALTERNATE_EDITION_CORROBORATED" if x["seconds"]<=y["seconds"] else "ALTERNATE_EDITION_BACKWARD_PRESERVED",matched_pair_count=1,evidence=evidence)

def load_prior(path,plan):
    pin=plan["visual_artifact"]
    with pinned(path,pin) as z:
        names=z.namelist()
        ordinary={"receipt.json","inversions.json","pao-header-candidates.json","raster-ocr.json"}
        pixels=[n for n in names if re.fullmatch(r"pixels/NASA_AS11_(TEC|CM|PAO)-\d{4}\.png",n)]
        require(len(names)==len(set(names)) and len(pixels)==67 and set(names)==ordinary|set(pixels),"UNEXPECTED_VISUAL_MEMBERS")
        receipt_raw=z.read("receipt.json"); inversions_raw=z.read("inversions.json")
        require(sha(receipt_raw)==pin["receipt_sha256"] and sha(inversions_raw)==pin["inversions_sha256"],"VISUAL_MEMBER_HASH_MISMATCH")
        r=json.loads(receipt_raw); c=json.loads(inversions_raw)
        require(str(r["github_run_id"])==str(pin["run_id"]) and r["admitted"] is False and r["model_invocations"]==0 and len(c)==58,"VISUAL_LINEAGE_MISMATCH")
        return c

def check_case(case,prior):
    previous=prior[case["case_id"]-1]["original"]
    require(len(previous)==2 and len(case["original"])==2,"PAIR_SCHEMA")
    for a,b in zip(previous,case["original"]):
        require(a["source_id"]=="NASA_AS11_TEC" and all(a[k]==b[k] for k in ("page","line","raw_line","source_sha256")) and a["get_seconds"]==b["expected_original_get_seconds"],"ORIGINAL_ROW_MISMATCH")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--visual",required=True);p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json");p.add_argument("--out",default="runtime/strong-arms-tec-reconciliation")
    a=p.parse_args()
    inventory=json.loads(Path(a.inventory).read_bytes());plan=inventory["targeted_reconciliation"]
    output=Path(a.out);output.mkdir(parents=True,exist_ok=False)
    prior=load_prior(a.visual,plan)
    cases=plan["case_anchors"]
    require(len(cases)==8 and {c["case_id"] for c in cases}==TARGETS,"TARGET_SET_CHANGED")
    for c in cases: check_case(c,prior)
    raw,final,charset=fetch(plan["url"]);digest=sha(raw)
    (output/"NASA_AS11_TEC_HTML_ALTERNATE.html").write_bytes(raw)
    alternate=rows(raw,charset)
    require(len(alternate)>=5000,"UNEXPECTED_TRANSCRIPT_SIZE")
    results=[];deltas=[]
    for c in cases:
        r=reconcile(alternate,c["alternate_match"]);r.update(case_id=c["case_id"],original=c["original"],prior_visual_proposal=c["prior_visual_proposal"],admitted=False)
        if r["status"]=="ALTERNATE_EDITION_CORROBORATED":
            observed=[e["seconds"] for e in r["evidence"]]
            r["agrees_with_prior_visual_proposal"]=observed==c["prior_visual_proposal"]
            for old,new in zip(c["original"],observed):
                if old["expected_original_get_seconds"]!=new:
                    deltas.append(dict(old,proposed_get_seconds=new,case_id=c["case_id"],alternate_source_sha256=digest,admitted=False))
        results.append(r)
    resolved=sum(r["status"]=="ALTERNATE_EDITION_CORROBORATED" for r in results)
    (output/"reconciliation.json").write_text(json.dumps(dict(cases=results,proposed_deltas=deltas,admitted=False),indent=2)+"\n")
    report=dict(schema="janus.strong_arms.tec_edition_reconciliation.v1",status="HOLD_UNADMITTED",github_sha=os.environ.get("GITHUB_SHA"),github_run_id=os.environ.get("GITHUB_RUN_ID"),previous_visual_artifact=plan["visual_artifact"],original_lineage_verified=True,alternate_source_id=plan["source_id"],alternate_url=plan["url"],final_url=final,alternate_sha256=digest,alternate_bytes=len(raw),alternate_charset=charset,parsed_rows=len(alternate),cases_checked=len(results),cases_corroborated=resolved,remaining_hold=8-resolved,
                matched_cases=[dict(case_id=r["case_id"],status=r["status"],observed_get_seconds=[e["seconds"] for e in r.get("evidence",[])],agrees_with_prior_visual_proposal=r.get("agrees_with_prior_visual_proposal")) for r in results],proposed_deltas=len(deltas),same_mission_derivative_not_independent_exam=True,independent_approval=False,
                evaluator_archive_absent=True,exam_sealed=False,model_corpus_emitted=False,admitted=False,training=False,model_invocations=0,maat="HOLD",survive="NOT_RUN")
    (output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print("STRONG_ARMS_RECONCILIATION="+json.dumps(report,separators=(",",":")))

if __name__=="__main__":
    main()
