"""Read-only NASA PDF acquisition; candidate lines are never admitted model input."""
import argparse, hashlib, io, json, os, re, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

MAX_BYTES=150_000_000
DAY_TIME=re.compile(r"^\s*(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\S.*)$")
HOUR_TIME=re.compile(r"^\s*(\d{1,3}):(\d{2}):(\d{2})\s+(\S.*)$")
def sha(b): return hashlib.sha256(b).hexdigest()
def allowed(url):
    u=urlsplit(url)
    return u.scheme=="https" and u.netloc=="www.nasa.gov"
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
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json")
    p.add_argument("--out",default="runtime/strong-arms-acquisition")
    args=p.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=False)
    inventory_raw=Path(args.inventory).read_bytes()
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
