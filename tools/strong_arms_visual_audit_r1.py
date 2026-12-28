"""Strong Arms image-only audit of pinned archives. Never emits admitted events."""
import argparse
import collections
import concurrent.futures
import datetime
import difflib
import json
import io
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .strong_arms_acquire_r1 import sha
else:
    from strong_arms_acquire_r1 import sha

IDS = ("NASA_AS11_TEC", "NASA_AS11_CM", "NASA_AS11_PAO")
PAO_SAMPLE = (2, 3, 4, 17, 18, 51, 101, 201, 301, 401, 501, 593, 601, 633)
HEADER = re.compile(r"^\s*[._~\-]*\s*APOLLO\s+(?:11|1!|II|Ii)\s+MISSION\s+COMMENTARY\b", re.I)
GET = re.compile(r"\bGET\s*[:=]?\s*(T\s*-\s*)?(\d{1,3}(?:\s*:\s*\d{2}){0,2})(?![\dA-Za-z:\[])", re.I)
DAY = re.compile(r"\b7[/-](\d{1,2})[/-]69\b")
CLOCK = re.compile(r"\bCDT\s*[:=]?\s*(\d{1,2}):(\d{2})(?:\s*([ap])\.?m\.?)?\b", re.I)
ROW = re.compile(r"^\s*(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(CC|CDR|CMP|LMP|SC|MS|CSQ|CAPCOM)\s+(\S.*)$")
EPOCH_CDT = datetime.datetime(1969, 7, 16, 8, 32)
# Direct image inspections, exact source/page/line anchors. Not independent MAAT.
# TEC p122 150 dpi: printed day is 01; both adjacent timestamps visible.
MANUAL = {
    ("NASA_AS11_TEC", 122, 58): ("02 11 08 44", "TIME", 126524, "Printed 01 11 08 44, CC"),
    ("NASA_AS11_TEC", 122, 60): ("01 11 08 48", "TIME", 126528, "Printed 01 11 08 48, CMP"),
    ("NASA_AS11_TEC", 563, 43): ("00 17 03 38", "BODY", None, "Numbers in indented PAD utterance body; no time or speaker column."),
    ("NASA_AS11_TEC", 574, 27): ("00 18 03 38", "BODY", None, "Numbers in indented PAD utterance body; no time or speaker column."),
    ("NASA_AS11_PAO", 593, 20): ("195:12:04", "BODY", None, "Future schedule in PAO tape body, GET; not observation time."),
    ("NASA_AS11_PAO", 593, 21): ("11:44:53", "BODY", None, "Future schedule in PAO tape body, CDT; not GET observation time."),
}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def pinned(path, pin):
    raw = Path(path).read_bytes()
    require(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"], "PINNED_ZIP_MISMATCH")
    return zipfile.ZipFile(io.BytesIO(raw))

def exact_members(z, names):
    require(sorted(z.namelist()) == sorted(names), "UNEXPECTED_ARCHIVE_MEMBER")
    require(sum(i.file_size for i in z.infolist()) < 200_000_000, "ARCHIVE_TOO_LARGE")

def normalized(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))

def parse_row(line):
    m = ROW.fullmatch(line)
    if not m:
        return None
    d, h, minute, sec = map(int, m.groups()[:4])
    if d > 9 or h >= 24 or minute >= 60 or sec >= 60:
        return None
    return dict(seconds=((d*24+h)*60+minute)*60+sec, text=m[5]+" "+m[6], raw=line)

def match(row, ocr_text):
    target = normalized(row["text"])
    if not target:
        return None
    candidates = []
    for ln in ocr_text.splitlines():
        v = parse_row(ln)
        if v:
            n = normalized(v["text"])
            score = difflib.SequenceMatcher(None, target, n, autojunk=False).ratio()
            candidates.append((score, v))
    candidates.sort(key=lambda x:x[0], reverse=True)
    if not candidates:
        return None
    score, v = candidates[0]
    # Never use the original timestamp to locate a row (circular error correction).
    if score < .88 or (len(candidates) > 1 and score-candidates[1][0] < .12):
        return None
    if len(target) < 15 and score != 1:
        return None
    return dict(v, text_similarity=round(score, 4))

def endpoint(row, raster):
    key = (row["source_id"], row["page"], row["line"])
    m = MANUAL.get(key)
    if m:
        prefix, kind, seconds, reason = m
        require(" ".join(row["raw_line"].split()).startswith(prefix), "MANUAL_ANCHOR_CHANGED")
        return dict(status="IMAGE_DIRECT_"+kind, corrected_seconds=seconds, reason=reason)
    matches = [match(row, raster[str(psm)]) for psm in (4,6)]
    if all(matches) and matches[0]["seconds"] == matches[1]["seconds"]:
        return dict(status="RASTER_OCR_CONCORDANCE_PROPOSAL", corrected_seconds=matches[0]["seconds"], matches=matches)
    return dict(status="UNRESOLVED", corrected_seconds=None, matches=matches)

def classify(a, b):
    if any(x["status"] == "IMAGE_DIRECT_BODY" for x in (a,b)):
        return "BODY_NOT_EVENT"
    if any(x["corrected_seconds"] is None for x in (a,b)):
        return "UNRESOLVED"
    if a["corrected_seconds"] > b["corrected_seconds"]:
        return "BACKWARD_PRESERVED_PENDING_SOURCE_ORDER_REVIEW"
    return "CORRECTION_SUPPORTED" if all(x["status"].startswith("IMAGE_DIRECT") for x in (a,b)) else "RASTER_CORRECTION_PROPOSED"

def headers(page):
    return [(i, line) for i,line in enumerate(page.splitlines(), 1) if HEADER.match(line)]

def cdt_seconds(line):
    day, clock = DAY.search(line), CLOCK.search(line)
    if not day or not clock:
        # Some headers place CDT after the time.
        return []
    d = int(day[1]); h, m = int(clock[1]), int(clock[2])
    if not 16 <= d <= 24 or h >= 24 or m >= 60:
        return []
    if clock[3]:
        if not 1 <= h <= 12: return []
        h = h % 12 + (12 if clock[3].lower() == "p" else 0)
    return [int((datetime.datetime(1969,7,d,h,m)-EPOCH_CDT).total_seconds())]

def pao_header(line):
    if not HEADER.match(line):
        return None
    base = dict(raw=line, role="TAPE_HEADER_NOT_EVENT", admitted=False)
    m = GET.search(line)
    if not m:
        return dict(base, status="HOLD_MISSING_OR_MALFORMED_GET")
    vals = [int(x.strip()) for x in m[2].split(":")]
    tail = line[m.end():]
    if tail.startswith(":") and not re.match(r"^:\s", tail):
        return dict(base, status="HOLD_MALFORMED_GET")
    # Countdown T-M:S or T-H:M:S. Bare countdown numbers are ambiguous
    # except explicitly printed units; the rounded header is not an event time.
    options = []
    if m[1]:
        if len(vals)==3 and vals[1]<60 and vals[2]<60:
            options.append((-(vals[0]*3600+vals[1]*60+vals[2]),"SECOND","T-H:M:S"))
        elif len(vals)==2 and vals[1]<60:
            options.append((-(vals[0]*60+vals[1]),"SECOND","T-M:S"))
        elif len(vals)==1 and re.match(r"^\s*min\b",tail,re.I):
            options.append((-vals[0]*60,"MINUTE","T-MIN"))
    elif len(vals)==3 and vals[1]<60 and vals[2]<60:
        options.append((vals[0]*3600+vals[1]*60+vals[2],"SECOND","H:M:S"))
    elif len(vals)==2 and vals[1]<60:
        # Early tape labels may mean M:S (not H:M). Use the separately
        # printed CDT/date to disambiguate, otherwise HOLD.
        options.append((vals[0]*3600+vals[1]*60,"MINUTE","H:M"))
        if vals[0]<60:
            options.append((vals[0]*60+vals[1],"SECOND","M:S"))
    if len(options)>1:
        clock=cdt_seconds(line)
        options=[o for o in options if any(abs(o[0]-c)<=120 for c in clock)]
    if len(options)!=1:
        return dict(base,status="HOLD_AMBIGUOUS_OR_INVALID_GET")
    t,precision,fmt=options[0]
    if not -10000 <= t < 240*3600:
        return dict(base,status="HOLD_OUT_OF_RANGE")
    return dict(base,status="HEADER_CANDIDATE",reported_get_seconds=t,precision=precision,format=fmt)

def rasterize(job):
    sid, pn, work, output = job
    # Image-only OCR: no text layer passed in, independently rendered from PDF.
    stem=work/f"{sid}-{pn:04d}"
    subprocess.run(["pdftoppm","-f",str(pn),"-l",str(pn),"-r","250","-gray","-singlefile","-png",str(work/(sid+".pdf")),str(stem)],check=True,timeout=45)
    img=stem.with_suffix(".png")
    result={"image_sha256":sha(img.read_bytes()),"dpi":250}
    for psm in (4,6):
        result[str(psm)] = subprocess.run(["tesseract",str(img),"stdout","-l","eng","--psm",str(psm)],env=dict(os.environ,OMP_THREAD_LIMIT="1"),check=True,capture_output=True,text=True,timeout=90).stdout
    # Retain pixels for reproducible, independently reviewable correction evidence.
    img.replace(output/img.name)
    return sid,pn,result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--original",required=True)
    p.add_argument("--replay",required=True)
    p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json")
    p.add_argument("--out",default="runtime/strong-arms-visual-audit")
    args=p.parse_args()
    config=json.loads(Path(args.inventory).read_bytes())
    plan=config["replay"]; pin=config["visual_audit"]
    output=Path(args.out); output.mkdir(parents=True,exist_ok=False)
    pixels=output/"pixels"; pixels.mkdir()
    with pinned(args.original,dict(bytes=plan["artifact_bytes"],sha256=plan["artifact_sha256"])) as orig, pinned(args.replay,pin["layout_artifact"]) as replay, tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        exact_members(orig,["receipt.json"]+[sid+suffix for sid in IDS for suffix in (".pdf",".events.json")])
        exact_members(replay,["receipt.json"]+[sid+suffix for sid in IDS for suffix in (".candidates.json",".poppler.pages.json",".pypdf.pages.json")])
        prior=json.loads(replay.read("receipt.json"))
        require(str(prior["github_run_id"])==str(pin["layout_artifact"]["run_id"]) and prior["input_artifact_sha256"]==plan["artifact_sha256"],"REPLAY_LINEAGE_MISMATCH")
        inversion_pairs=[]; candidate_pages=set(); pao_pages=None
        for entry in plan["pdfs"]:
            sid=entry["id"]; b=orig.read(sid+".pdf")
            require(len(b)==entry["bytes"] and sha(b)==entry["sha256"], "PDF_PIN_MISMATCH")
            (work/(sid+".pdf")).write_bytes(b)
            rows=json.loads(replay.read(sid+".candidates.json"))["poppler_layout"]
            require(all(r["source_id"]==sid and r["source_sha256"]==entry["sha256"] and 1<=r["page"]<=entry["pages"] for r in rows),"ROW_PROVENANCE_MISMATCH")
            for a,b in zip(rows,rows[1:]):
                if a["get_seconds"]>b["get_seconds"]:
                    inversion_pairs.append((a,b))
                    candidate_pages.update((sid,r["page"]) for r in (a,b))
            if sid=="NASA_AS11_PAO":
                pao_pages=json.loads(replay.read(sid+".poppler.pages.json"))
                require(len(pao_pages)==entry["pages"],"PAO_PAGE_COUNT_MISMATCH")
        require(len(inversion_pairs)==58,"BASELINE_INVERSION_COUNT_CHANGED")
        candidate_pages.update(("NASA_AS11_PAO",pn) for pn in PAO_SAMPLE)
        rasters={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for sid,pn,result in pool.map(rasterize,[(sid,pn,work,pixels) for sid,pn in sorted(candidate_pages)]):
                rasters[(sid,pn)]=result
        cases=[]
        for a,b in inversion_pairs:
            ev=[endpoint(r,rasters[(r["source_id"],r["page"])]) for r in (a,b)]
            cases.append(dict(original=[a,b],evidence=ev,status=classify(*ev)))
        pao=[]
        for pn,page in enumerate(pao_pages,1):
            for ln,line in headers(page):
                v=pao_header(line)
                v.update(page=pn,line=ln)
                pao.append(v)
        pao_pixels={str(pn):{str(psm):[dict(pao_header(l),line=i) for i,l in headers(rasters[("NASA_AS11_PAO",pn)][str(psm)])] for psm in (4,6)} for pn in PAO_SAMPLE}
        (output/"inversions.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2)+"\n")
        (output/"pao-header-candidates.json").write_text(json.dumps(dict(admitted=False,headers=pao,raster_sample=pao_pixels),ensure_ascii=False,indent=2)+"\n")
        (output/"raster-ocr.json").write_text(json.dumps([dict(sid=sid,page=pn,**v) for (sid,pn),v in sorted(rasters.items())],ensure_ascii=False))
        # The reserved evaluator source was neither fetched nor contained in either
        # exact allowlisted ZIP. No model-visible corpus or exam answer is emitted.
        report=dict(schema="janus.strong_arms.visual_audit.v1",status="HOLD_UNADMITTED",
                    github_sha=os.environ.get("GITHUB_SHA"),github_run_id=os.environ.get("GITHUB_RUN_ID"),
                    pinned_original=plan["artifact_sha256"],pinned_replay=pin["layout_artifact"]["sha256"],
                    pdf_sha256_verified={x["id"]:x["sha256"] for x in plan["pdfs"]},
                    raster_pages=len(rasters),raster_engine="pdftoppm + Tesseract psm 4/6 (independent of PDF text layer)",
                    tesseract_version=subprocess.check_output(["tesseract","--version"],text=True).splitlines()[0],
                    inversion_count=len(cases),inversion_status_counts=dict(collections.Counter(x["status"] for x in cases)),
                    pao_header_count=len(pao),pao_header_status_counts=dict(collections.Counter(x["status"] for x in pao)),
                    pao_independent_sample_pages=list(PAO_SAMPLE),
                    evaluator_archive_absent=True,model_corpus_emitted=False,
                    exam_sealed=False,exam_independence_verified=False,
                    prior_knowledge_audit="HOLD",admitted=False,independent_provenance_verified=False,
                    training=False,model_invocations=0,maat="HOLD",survive="NOT_RUN",
                    blockers=["Full extraction/continuations and true utterance ordering unverified",
                              "Raster concordance proposals need independent review",
                              "PAO forecasts and clock semantics not admitted",
                              "Separate evaluator labels and model prior-exposure audit absent",
                              "Actual token budget and adaptive policy not validated"])
        (output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
        print("STRONG_ARMS_VISUAL_AUDIT="+json.dumps(report,separators=(",",":")))

if __name__=="__main__":
    main()
