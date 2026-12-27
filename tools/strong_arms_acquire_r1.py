"""Read-only NASA PDF acquisition; candidate lines are never admitted model input."""
import argparse, hashlib, io, json, os, re, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

MAX_BYTES=150_000_000
OBSERVATION_URLS={"NASA_AS11_TEC":"https://www.nasa.gov/wp-content/uploads/2026/01/as11-tec.pdf?emrc=340ba7","NASA_AS11_PAO":"https://www.nasa.gov/wp-content/uploads/2026/01/as11-pao.pdf?emrc=73bc32","NASA_AS11_CM":"https://www.nasa.gov/wp-content/uploads/2026/01/as11-cm.pdf?emrc=0b1223"}
RESERVED_ID='NASA_A11_MISSION_REPORT'
RESERVED_URL='https://ntrs.nasa.gov/api/citations/19700008096/downloads/19700008096.pdf'
DAY_TIME=re.compile(r"^\s*(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\S.*)$")
HOUR_TIME=re.compile(r"^\s*(\d{1,3}):(\d{2}):(\d{2})\s+(\S.*)$")
def sha(b): return hashlib.sha256(b).hexdigest()
def allowed(url):
    return url in OBSERVATION_URLS.values()
class NASAOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl): raise ValueError("redirect outside NASA")
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def fetch(url):
    if not allowed(url): raise ValueError("unapproved host")
    req=urllib.request.Request(url,headers={"User-Agent":"JANUS-Strong-Arms-research/1.0"})
    with urllib.request.build_opener(NASAOnly()).open(req,timeout=60) as r:
        if not allowed(r.geturl()): raise ValueError("redirect outside NASA")
        b=r.read(MAX_BYTES+1)
        final,typ=r.geturl(),r.headers.get("Content-Type")
    if not b or len(b)>MAX_BYTES: raise ValueError("missing/oversized source")
    if not b.startswith(b"%PDF-"): raise ValueError("response not PDF")
    return b,final,typ
def parse_line(line):
    m=DAY_TIME.fullmatch(line)
    if m:
        d,h,minute,sec=map(int,m.groups()[:4])
        if h>=24 or d>9: return None
        h+=d*24
        payload=m.group(5)
    else:
        m=HOUR_TIME.fullmatch(line)
        if not m: return None
        h,minute,sec=map(int,m.groups()[:3])
        payload=m.group(4)
    if minute>=60 or sec>=60 or h>=240: return None
    return h*3600+minute*60+sec,payload
def extract_pdf(raw,digest,sid):
    from pypdf import PdfReader
    reader=PdfReader(io.BytesIO(raw))
    events,empty,rejected=[],[],0
    for page_num,page in enumerate(reader.pages,1):
        page_text=page.extract_text() or ""
        if not page_text.strip(): empty.append(page_num)
        for line_num,line in enumerate(page_text.splitlines(),1):
            parsed=parse_line(line)
            if parsed is None:
                if re.match(r"^\s*[0-9O]{2}[\s:]",line): rejected+=1
                continue
            elapsed,payload=parsed
            events.append(dict(get_seconds=elapsed,text=payload,raw_line=line,page=page_num,line=line_num,source_id=sid,source_sha256=digest))
    regressions=sum(b["get_seconds"]<a["get_seconds"] for a,b in zip(events,events[1:]))
    return len(reader.pages),events,empty,rejected,regressions

# R1 replay: original bytes are verified again on a different Actions run.
# Two PDF engines can recover layout but share the same pre-existing OCR layer.
import collections, subprocess, zipfile, tempfile, unicodedata

FOUR_LAYOUT=re.compile(r"^\s*([0-9O]{2})[\s:\-]+([0-9O]{2})[\s:\-]+([0-9O]{2})[\s:\-]+([0-9O]{2})(?:\s+(\S.*))?\s*$")
THREE_LAYOUT=re.compile(r"^\s*([0-9O]{1,3})\s*:\s*([0-9O]{2})\s*:\s*([0-9O]{2})(?:\s+(\S.*))?\s*$")
def layout_line(line):
    # No guessing B/8, S/5, etc.; O/0 is explicitly tagged, not verified.
    line=unicodedata.normalize("NFKC",line)
    m=FOUR_LAYOUT.fullmatch(line)
    if m:
        parts=m.groups()[:4]
        d,h,minute,sec=[int(x.replace("O","0")) for x in parts]
        if d>9 or h>=24: return None
        h+=24*d
        payload=m.group(5) or ""
        fmt="D_H_M_S"
    else:
        m=THREE_LAYOUT.fullmatch(line)
        if not m: return None
        parts=m.groups()[:3]
        h,minute,sec=[int(x.replace("O","0")) for x in parts]
        payload=m.group(4) or ""
        fmt="H_M_S"
    if h>=240 or minute>=60 or sec>=60: return None
    return dict(get_seconds=h*3600+minute*60+sec,text=payload,
                timestamp_fields=list(parts),format=fmt,ocr_correction=any("O" in x for x in parts))

def layout_candidates(pages,sid,digest,engine):
    rows=[];empty=[];headers=0;rejected=0
    for pn,page in enumerate(pages,1):
        if not page.strip(): empty.append(pn)
        for ln,line in enumerate(page.splitlines(),1):
            v=layout_line(line)
            if v is None:
                if re.match(r"^\s*[0-9O]{2}[\s:\-]",line): rejected+=1
                continue
            if not v["text"].strip(): headers+=1
            rows.append(dict(v,page=pn,line=ln,raw_line=line,source_id=sid,source_sha256=digest,engine=engine))
    return rows,dict(candidate_rows=len(rows),with_text=sum(bool(x["text"].strip()) for x in rows),
                     timestamp_only=headers,ocr_corrected=sum(x["ocr_correction"] for x in rows),
                     empty_text_pages=empty,rejected_timestamp_like_lines=rejected,
                     time_regressions=sum(b["get_seconds"]<a["get_seconds"] for a,b in zip(rows,rows[1:])))

def comparison_key(row):
    return (row["page"],row["get_seconds"]," ".join(row["text"].split()).casefold())

def validate_inventory(config):
    rows=config["sources"]
    if len(rows)!=4 or {r["id"] for r in rows}!=set(OBSERVATION_URLS)|{RESERVED_ID}:
        raise ValueError("SOURCE_ID_ALLOWLIST")
    for r in rows:
        if r["id"]==RESERVED_ID:
            if r["url"]!=RESERVED_URL or r.get("download_for_source_audit") is not False or not r["role"].startswith("sealed"):
                raise ValueError("EVALUATOR_MUST_BE_EXCLUDED")
        elif r["url"]!=OBSERVATION_URLS[r["id"]] or r.get("download_for_source_audit") is not True or not r["role"].startswith("candidate_"):
            raise ValueError("OBSERVATION_URL_ROLE_MISMATCH")
    pins=config["replay"]["pdfs"]
    if len(pins)!=3 or {p["id"] for p in pins}!=set(OBSERVATION_URLS):
        raise ValueError("REPLAY_SOURCE_ID_ALLOWLIST")

def replay_archive(args,root,inventory_raw):
    from pypdf import PdfReader
    plan=json.loads(inventory_raw)["replay"]
    archive=Path(args.replay_zip).read_bytes()
    if len(archive)!=plan["artifact_bytes"] or sha(archive)!=plan["artifact_sha256"]:
        raise ValueError("PINNED_ARTIFACT_HASH_MISMATCH")
    receipts=[]
    with zipfile.ZipFile(io.BytesIO(archive)) as z, tempfile.TemporaryDirectory() as td:
        infos=z.infolist()
        expected={"receipt.json"}|{sid+suffix for sid in OBSERVATION_URLS for suffix in (".pdf",".events.json")}
        actual=[i.filename for i in infos]
        if len(actual)!=len(expected) or set(actual)!=expected or sum(i.file_size for i in infos)>=200_000_000:
            raise ValueError("ARCHIVE_MEMBER_ALLOWLIST_MISMATCH")
        # Check each uncompressed member before parsing any observations.
        for pin in plan["pdfs"]:
            info=z.getinfo(pin["id"]+".pdf")
            if info.file_size!=pin["bytes"] or sha(z.read(info))!=pin["sha256"]:
                raise ValueError("PINNED_PDF_HASH_MISMATCH_"+pin["id"])
        for pin in plan["pdfs"]:
            sid=pin["id"];digest=pin["sha256"];raw=z.read(sid+".pdf")
            path=Path(td)/(sid+".pdf");path.write_bytes(raw)
            reader=PdfReader(io.BytesIO(raw))
            if len(reader.pages)!=pin["pages"]: raise ValueError("PINNED_PAGE_COUNT_MISMATCH")
            # Preserve page boundaries independently from the previous line extraction.
            pypages=[];engine_errors=[]
            for pn,page in enumerate(reader.pages,1):
                try: pypages.append(page.extract_text(extraction_mode="layout") or "")
                except Exception as exc: pypages.append("");engine_errors.append([pn,type(exc).__name__])
            subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(path),str(path)+".txt"],check=True,timeout=180)
            poppages=Path(str(path)+".txt").read_text(encoding="utf8").split("\f")
            if poppages and not poppages[-1].strip(): poppages.pop()
            if len(poppages)!=pin["pages"]: raise ValueError("POPPLER_PAGE_COUNT_MISMATCH_"+sid)
            a,ast=layout_candidates(pypages,sid,digest,"pypdf_layout")
            b,bst=layout_candidates(poppages,sid,digest,"poppler_layout")
            # Multiset matching retains repeats; only exact page/time/normalized text matches reported.
            ac=collections.Counter(comparison_key(x) for x in a if x["text"] and not x["ocr_correction"])
            bc=collections.Counter(comparison_key(x) for x in b if x["text"] and not x["ocr_correction"])
            exact=sum((ac&bc).values())
            record=dict(id=sid,sha256=digest,byte_count=len(raw),pages=len(reader.pages),
                        previous_candidates=pin["previous_candidates"],pdf_sha256_reverified=True,
                        pypdf=ast,poppler=bst,pypdf_layout_errors=engine_errors,
                        exact_page_time_text_agreement=exact,
                        visual_ocr_independence=False,extraction_verified=False,
                        admitted=False,independent_provenance_verified=False)
            receipts.append(record)
            # Audit-only candidates and page text: not a prompt, not a training corpus.
            out=dict(schema="janus.strong_arms.unverified_layout_candidates.v1",
                     admitted=False,independent_provenance_verified=False,
                     pypdf_layout=a,poppler_layout=b,record=record)
            (root/(sid+".candidates.json")).write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
            for name,pages in (("pypdf",pypages),("poppler",poppages)):
                (root/(sid+"."+name+".pages.json")).write_text(json.dumps(pages,ensure_ascii=False),encoding="utf8")
    report=dict(schema="janus.strong_arms.archive_replay.v1",
                status="HOLD_PENDING_VISUAL_EXTRACTION_AND_EXAM_ISOLATION",
                input_artifact_id=plan["artifact_id"],input_artifact_sha256=plan["artifact_sha256"],
                input_artifact_sha256_reverified=True,source_run_id=plan["source_run_id"],
                inventory_sha256=sha(inventory_raw),github_sha=os.environ.get("GITHUB_SHA"),
                github_run_id=os.environ.get("GITHUB_RUN_ID"),source_receipts=receipts,
                training=False,model_invocations=0,maat="HOLD",survive="NOT_RUN")
    (root/"receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("STRONG_ARMS_REPLAY="+json.dumps(report,separators=(",",":")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json")
    p.add_argument("--out",default="runtime/strong-arms-acquisition")
    p.add_argument("--replay-zip")
    args=p.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=False)
    if Path(args.inventory).resolve()!=(Path(__file__).resolve().parents[1]/"protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json"):
        raise ValueError("CANONICAL_INVENTORY_REQUIRED")
    inventory_raw=Path(args.inventory).read_bytes()
    validate_inventory(json.loads(inventory_raw))
    if args.replay_zip:
        replay_archive(args,root,inventory_raw)
        return
    receipts=[]
    for source in json.loads(inventory_raw)["sources"]:
        sid=source["id"]
        if not re.fullmatch(r"NASA_[A-Z0-9_]+",sid): raise ValueError("invalid source id")
        entry=dict(id=sid,url=source["url"],role=source["role"],status="HOLD",admitted=False,independent_provenance_verified=False)
        if source.get("download_for_source_audit") is not True or source["role"].startswith("sealed"):
            entry["reason"]="RESERVED_FOR_SEPARATE_EVALUATOR";receipts.append(entry);continue
        try:
            raw,final,typ=fetch(source["url"]);digest=sha(raw)
            path=root/(sid+".pdf");path.write_bytes(raw)
            if sha(path.read_bytes())!=digest: raise ValueError("stored bytes hash mismatch")
            entry.update(byte_count=len(raw),sha256=digest,final_url=final,content_type=typ,stored_bytes_sha256_verified=True)
            pages,events,empty,rejected,regressions=extract_pdf(raw,digest,sid)
            entry.update(pages=pages,expected_pages=source["expected_pdf_pages"],page_count_matches=pages==source["expected_pdf_pages"],extracted_candidate_lines=len(events),empty_text_pages=empty,rejected_timestamp_like_lines=rejected,candidate_time_regressions=regressions,extraction_verified=False)
            output=dict(schema="janus.strong_arms.unverified_lines.v1",admitted=False,independent_provenance_verified=False,source_sha256=digest,warning="Line candidates only; continuation lines, OCR errors and forecasts require independent review.",events=events)
            (root/(sid+".events.json")).write_text(json.dumps(output,indent=2),encoding="utf-8")
        except Exception as exc:
            entry["reason"]=type(exc).__name__+":"+str(exc)[:180]
        receipts.append(entry)
    report=dict(schema="janus.strong_arms.acquisition.v1",status="HOLD_PENDING_INDEPENDENT_EXTRACTION_REVIEW",inventory_sha256=sha(inventory_raw),github_sha=os.environ.get("GITHUB_SHA"),github_run_id=os.environ.get("GITHUB_RUN_ID"),source_receipts=receipts,training=False,maat="HOLD",survive="NOT_RUN")
    (root/"receipt.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report))
if __name__=="__main__": main()
