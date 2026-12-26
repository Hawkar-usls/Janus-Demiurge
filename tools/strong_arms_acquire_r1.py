"""Read-only Apollo 11 source acquisition. Extracted events remain UNVERIFIED."""
import argparse, hashlib, json, re, urllib.request
from pathlib import Path

MAX_BYTES=35_000_000
GET=re.compile(r"(?<!\\d)(\\d{1,3}):(\\d{2}):(\\d{2})(?!\\d)")
def sha(b): return hashlib.sha256(b).hexdigest()
def fetch(url):
    if not url.startswith("https://www.nasa.gov/"): raise ValueError("unapproved host")
    req=urllib.request.Request(url,headers={"User-Agent":"JANUS-Strong-Arms-research/1.0"})
    with urllib.request.urlopen(req,timeout=45) as r:
        if not r.geturl().startswith("https://www.nasa.gov/"): raise ValueError("redirected outside NASA")
        b=r.read(MAX_BYTES+1)
    if not b or len(b)>MAX_BYTES: raise ValueError("missing/oversized source")
    return b
def extract_pdf(raw):
    if not raw.startswith(b"%PDF"): raise ValueError("not a PDF")
    from pypdf import PdfReader
    import io
    reader=PdfReader(io.BytesIO(raw))
    if len(reader.pages)<2: raise ValueError("unexpected page count")
    events=[]; ambiguous=0
    for page_num,page in enumerate(reader.pages,1):
        for line_num,line in enumerate((page.extract_text() or "").splitlines(),1):
            matches=list(GET.finditer(line))
            if len(matches)!=1:
                if matches: ambiguous+=1
                continue
            m=matches[0];h,minute,sec=map(int,m.groups())
            if minute>=60 or sec>=60: ambiguous+=1;continue
            content=line.strip()
            if len(content)<12:continue
            events.append({"get_seconds":h*3600+minute*60+sec,"text":content,"page":page_num,"line":line_num,"source_sha256":sha(raw)})
    return len(reader.pages),events,ambiguous
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json")
    a.add_argument("--out",default="runtime/strong-arms-acquisition")
    args=a.parse_args();root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    inventory=json.loads(Path(args.inventory).read_text())
    receipts=[]
    for source in inventory["sources"]:
        entry={"id":source["id"],"url":source["url"],"status":"HOLD","admitted":False}
        try:
            raw=fetch(source["url"])
            entry.update(byte_count=len(raw),sha256=sha(raw),signature=raw[:8].hex())
            if raw.startswith(b"%PDF"):
                pages,events,ambiguous=extract_pdf(raw)
                entry.update(pages=pages,extracted_lines=len(events),ambiguous_lines=ambiguous,extraction_verified=False)
                (root/(source["id"]+".events.json")).write_text(json.dumps({"admitted":False,"independent_provenance_verified":False,"events":events},indent=2))
            else:
                entry["reason"]="NOT_PDF"
            (root/(source["id"]+".source")).write_bytes(raw)
        except Exception as exc:
            entry["reason"]=type(exc).__name__+":"+str(exc)[:160]
        receipts.append(entry)
    report={"schema":"janus.strong_arms.acquisition.v1","status":"HOLD_PENDING_INDEPENDENT_EXTRACTION_REVIEW","source_receipts":receipts,"training":False,"maat":"HOLD"}
    (root/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"sources":[{"id":x["id"],"status":x["status"],"reason":x.get("reason"),"sha256":x.get("sha256")} for x in receipts]}))
if __name__=="__main__":main()
