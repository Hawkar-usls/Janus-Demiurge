"""Targeted alternate-edition check of eight damaged TEC timestamps.

Never creates observations for JANUS, scores an exam or trains. The NASA HTML
is a derivative of the same conversation, not an independent recording.
"""
import argparse
import hashlib
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .strong_arms_visual_audit_r1 import pinned, require, exact_members
else:
    from strong_arms_visual_audit_r1 import pinned, require, exact_members

PATH = "/wp-content/uploads/static/history/alsj/a11/a11transcript_tec.html"
HOSTS = {"nasa.gov", "www.nasa.gov", "history.nasa.gov"}
TIME = re.compile(r"(?<!\w)(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(CC|CDR|CMP|LMP|CMF|CDF|SC|MS|CSQ|CAPCOM)\b(?:\s*\([A-Z /]+\))?")
TARGETS = {3,10,19,21,28,33,35,38}

def sha(b): return hashlib.sha256(b).hexdigest()

def allowed(url):
    u = urlsplit(url)
    return u.scheme == "https" and u.netloc in HOSTS and u.path == PATH and not u.query and not u.fragment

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

def reconcile(alternate, anchors, context=None):
    a,b=anchors
    max_gap=context['max_gap'] if context else 8
    candidates=[]
    for i,x in enumerate(alternate):
        if not matches(x,a): continue
        for j in range(i+1,min(len(alternate),i+max_gap+1)):
            y=alternate[j]
            if y["index"]-x["index"]>max_gap or not matches(y,b): continue
            if context:
                if i==0 or j+1==len(alternate): continue
                if alternate[i-1]["index"]!=x["index"]-1 or alternate[j+1]["index"]!=y["index"]+1: continue
                if not matches(alternate[i-1],context["preceding"]) or not matches(alternate[j+1],context["following"]): continue
            candidates.append((x,y))
    if len(candidates)!=1:
        return dict(status="HOLD_AMBIGUOUS_OR_MISSING_MATCH",matched_pair_count=len(candidates))
    x,y=candidates[0]
    evidence=[{k:z[k] for k in ("index","seconds","speaker","visible_offset","row_sha256")} for z in (x,y)]
    return dict(status="ALTERNATE_EDITION_MATCHED_IN_ORDER" if x["seconds"]<=y["seconds"] else "ALTERNATE_EDITION_BACKWARD_PRESERVED",matched_pair_count=1,evidence=evidence)

def load_prior(path,plan):
    pin=plan["visual_artifact"]
    with pinned(path,pin) as z:
        names=z.namelist()
        ordinary={"receipt.json","inversions.json","pao-header-candidates.json","raster-ocr.json"}
        pixels=[n for n in names if re.fullmatch(r"pixels/NASA_AS11_(TEC|CM|PAO)-\d{4}\.png",n)]
        require(len(names)==len(set(names)) and len(pixels)==67 and set(names)==ordinary|set(pixels),"UNEXPECTED_VISUAL_MEMBERS")
        exact_members(z,ordinary|set(pixels))
        receipt_raw=z.read("receipt.json"); inversions_raw=z.read("inversions.json")
        require(sha(receipt_raw)==pin["receipt_sha256"] and sha(inversions_raw)==pin["inversions_sha256"],"VISUAL_MEMBER_HASH_MISMATCH")
        r=json.loads(receipt_raw); c=json.loads(inversions_raw)
        require(str(r["github_run_id"])==str(pin["run_id"]) and r["admitted"] is False and r["model_invocations"]==0 and len(c)==58,"VISUAL_LINEAGE_MISMATCH")
        # The original surrounding words, not timestamps, disambiguate the repeated "Okay".
        raster=[q for q in json.loads(z.read("raster-ocr.json")) if q["sid"]=="NASA_AS11_TEC" and q["page"]==388]
        require(len(raster)==1,"RASTER_CONTEXT_MISSING")
        pattern=r"backing into the cable [a-z0-9]{2} \d{2} \d{2} \d{2} cdr okay [a-z0-9]{2} \d{2} \d{2} \d{2} lmp turn around to your right would be better [a-z0-9]{2} \d{2} \d{2} \d{2} cdr i don t want to go into the sun"
        require(all(re.search(pattern,norm(raster[0][psm])) for psm in ("4","6")),"RASTER_CONTEXT_NOT_CORROBORATED")
        return c

def load_reconciliation(path,plan):
    pin=plan["prior_reconciliation_artifact"]
    with pinned(path,pin) as z:
        expected={"receipt.json","reconciliation.json","NASA_AS11_TEC_HTML_ALTERNATE.html"}
        require(len(z.namelist())==len(expected) and set(z.namelist())==expected,"PRIOR_RECONCILIATION_MEMBERS")
        exact_members(z,expected)
        rb=z.read("receipt.json"); cb=z.read("reconciliation.json"); raw=z.read("NASA_AS11_TEC_HTML_ALTERNATE.html")
        require(sha(rb)==pin["receipt_sha256"] and sha(cb)==pin["reconciliation_sha256"] and sha(raw)==pin["html_sha256"] and len(raw)==pin["html_bytes"],"PRIOR_RECONCILIATION_MEMBER_HASH")
        r=json.loads(rb); historical=json.loads(cb)
        require(str(r["github_run_id"])==str(pin["run_id"]) and r["previous_visual_artifact"]==plan["visual_artifact"] and r["alternate_sha256"]==sha(raw) and r["alternate_bytes"]==len(raw) and r["admitted"] is False and r["model_invocations"]==0 and r["cases_corroborated"]==7 and r["remaining_hold"]==1 and historical["admitted"] is False,"PRIOR_RECONCILIATION_LINEAGE")
        require(len(historical["cases"])==8 and {c["case_id"] for c in historical["cases"]}==TARGETS,"PRIOR_CASE_SET")
        require([c["case_id"] for c in historical["cases"] if c["status"]=="HOLD_AMBIGUOUS_OR_MISSING_MATCH"]==[38],"PRIOR_HOLD_SET")
        return raw,r,historical

def check_case(case,prior):
    previous=prior[case["case_id"]-1]["original"]
    require(len(previous)==2 and len(case["original"])==2,"PAIR_SCHEMA")
    for a,b in zip(previous,case["original"]):
        require(a["source_id"]=="NASA_AS11_TEC" and all(a[k]==b[k] for k in ("page","line","raw_line","source_sha256")) and a["get_seconds"]==b["expected_original_get_seconds"],"ORIGINAL_ROW_MISMATCH")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--visual",required=True);p.add_argument("--prior-reconciliation",required=True);p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json");p.add_argument("--out",default="runtime/strong-arms-tec-reconciliation")
    a=p.parse_args()
    inventory=json.loads(Path(a.inventory).read_bytes());plan=inventory["targeted_reconciliation"]
    output=Path(a.out);output.mkdir(parents=True,exist_ok=False)
    prior=load_prior(a.visual,plan)
    cases=plan["case_anchors"]
    require(len(cases)==8 and {c["case_id"] for c in cases}==TARGETS,"TARGET_SET_CHANGED")
    for c in cases: check_case(c,prior)
    raw,previous,history=load_reconciliation(a.prior_reconciliation,plan)
    digest=sha(raw);final=previous["final_url"];charset=previous["alternate_charset"]
    require(allowed(final),"PRIOR_UNAPPROVED_URL")
    (output/"NASA_AS11_TEC_HTML_ALTERNATE.html").write_bytes(raw)
    alternate=rows(raw,charset)
    require(len(alternate)==previous["parsed_rows"],"PRIOR_TRANSCRIPT_SIZE_CHANGED")
    historical={c["case_id"]:c for c in history["cases"]}
    results=[];deltas=[]
    for c in cases:
        old=historical[c["case_id"]]
        require(old["original"]==c["original"] and old["prior_visual_proposal"]==c["prior_unaccepted_visual_reading"],"PRIOR_CASE_BINDING_CHANGED")
        if c["case_id"]!=38:
            require(old["status"]=="ALTERNATE_EDITION_CORROBORATED" and old["matched_pair_count"]==1 and len(old["evidence"])==2,"PRIOR_MATCH_NOT_UNIQUE")
            r=dict(status="ALTERNATE_EDITION_MATCHED_IN_ORDER",evidence=old["evidence"],matched_pair_count=1,carried_from_verified_parent=True,prior_status=old["status"])
        else:
            r=reconcile(alternate,c["alternate_match"],c["adjacent_context"])
            r["carried_from_verified_parent"]=False
            r["adjacent_context_verified_in_both_prior_raster_modes"]=True
        r.update(case_id=c["case_id"],original=c["original"],prior_unaccepted_visual_reading=c["prior_unaccepted_visual_reading"],automated_visual_evidence=prior[c["case_id"]-1]["evidence"],admitted=False)
        if r["status"]=="ALTERNATE_EDITION_MATCHED_IN_ORDER":
            observed=[e["seconds"] for e in r["evidence"]]
            r["agrees_with_prior_unaccepted_visual_reading"]=observed==c["prior_unaccepted_visual_reading"]
            for old_row,new in zip(c["original"],observed):
                if old_row["expected_original_get_seconds"]!=new:
                    deltas.append(dict(old_row,proposed_get_seconds=new,case_id=c["case_id"],alternate_source_sha256=digest,admitted=False))
        results.append(r)
    resolved=sum(r["status"]=="ALTERNATE_EDITION_MATCHED_IN_ORDER" for r in results)
    agreement=sum(r.get("agrees_with_prior_unaccepted_visual_reading") is True for r in results)
    (output/"reconciliation.json").write_text(json.dumps(dict(cases=results,proposed_deltas=deltas,admitted=False),indent=2)+"\n")
    report=dict(schema="janus.strong_arms.tec_edition_reconciliation.v1",status="HOLD_UNADMITTED",github_sha=os.environ.get("GITHUB_SHA"),github_run_id=os.environ.get("GITHUB_RUN_ID"),previous_visual_artifact=plan["visual_artifact"],original_lineage_verified=True,alternate_source_id=plan["source_id"],alternate_url=plan["url"],final_url=final,alternate_sha256=digest,alternate_bytes=len(raw),alternate_charset=charset,parsed_rows=len(alternate),cases_checked=len(results),unique_alternate_in_order_matches=resolved,remaining_hold=8-resolved,agreement_with_unaccepted_visual_reading=agreement,disagreement_with_unaccepted_visual_reading=resolved-agreement,prior_cases_carried_unchanged=7,newly_checked_case_ids=[38],previous_reconciliation_artifact=plan["prior_reconciliation_artifact"],manual_visual_provenance=plan["prior_registry_receipt"],
                matched_cases=[dict(case_id=r["case_id"],status=r["status"],observed_get_seconds=[e["seconds"] for e in r.get("evidence",[])],agrees_with_prior_unaccepted_visual_reading=r.get("agrees_with_prior_unaccepted_visual_reading")) for r in results],proposed_deltas=len(deltas),same_mission_derivative_not_independent_exam=True,independent_approval=False,
                evaluator_archive_absent=True,exam_sealed=False,model_corpus_emitted=False,admitted=False,training=False,model_invocations=0,maat="HOLD",survive="NOT_RUN")
    (output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print("STRONG_ARMS_RECONCILIATION="+json.dumps(report,separators=(",",":")))

if __name__=="__main__":
    main()
