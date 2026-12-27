"""PAO conservative, traceable quarantine; no admitted events or model calls."""
import argparse
import collections
import json
import os
import re
from pathlib import Path

from tools.strong_arms_visual_audit_r1 import IDS, exact_members, pinned, require, sha, pao_header

# These are explicit printed role labels, not general OCR corrections.
ROLES = {x: x for x in ("PAO", "CAPCOM", "SC", "EAGLE", "COLUMBIA", "ARMSTRONG", "ALDRIN", "COLLINS", "TRANQUILITY", "HOUSTON", "CDR", "CMP", "LMP")}
ROLES["CAP COM"] = "CAPCOM"
ROLE = re.compile(r"^\s{1,}(?P<label>[A-Z0-9][A-Z0-9 /.-]{0,25}?)\s{4,}(?P<body>\S.*)$")
# A recall-oriented lexical flag, not proof of absence of semantic leakage.
FORECAST = re.compile(r"\b(?:will|shall|would|should|could|may|might|going to|gonna|expect\w*|anticipat\w*|plan\w*|schedul\w*|target\w*|predict\w*|estimat\w*|project\w*|forecast\w*|next|later|upcoming|forthcoming|due to|coming up|about to|shortly|soon|LOS|AOS|if|assuming|suppos\w*)\b|(?:\b\w+['’]ll\b)|\b(?:in|within|after|by)\s+(?:about\s+|another\s+)?\d+\s*(?:seconds?|minutes?|hours?|days?|secs?|mins?|hrs?)\b", re.I)
BODY_CLOCK = re.compile(r"\b(?:GET|CDT|GMT|UTC|ground elapsed time|mission elapsed time)\b|\b\d{1,3}\s*:\s*\d{2}(?:\s*:\s*\d{2})?\b", re.I)
REPLAY = re.compile(r"\b(?:play\s*back|replay\w*|pre-record\w*|prerecord\w*|recorded|recording|tape replay|tape of|tape recording|recorded tape|earlier|previously|recap|review of|repeat of|back at|as we heard|a while ago|ago|yesterday|a recording)\b", re.I)
COMMAND = re.compile(r"\?|^\s*(?:please|stand by|go ahead|roger|okay|copy|affirmative|negative|check|confirm|verify|tell|give|read|say|turn|switch|perform|report|request)\b", re.I)
CURRENT = re.compile(r"\b(?:we (?:show|are showing|have observed|are receiving|are reading|see|hear)|we['’]re (?:showing|receiving|reading|seeing|hearing)|(?:telemetry|instrument|indicator|gauge|display|radar|signal)\s+(?:shows?|indicates?|reads?|is reading)|currently (?:showing|reading|receiving))\b", re.I)
HEADER_LIKE = re.compile(r"AP[O0]LL[O0].{0,30}(?:M[ I1]SSION|COMMENTARY)|MISSION\s+COMMENTARY", re.I)

def compact(text):
    return " ".join(text.split())

def classify(role, text, header, replay_page):
    # Every classification remains audit-only. Header time is a tape label,
    # not availability or utterance time. Never promote a positive lexical hit.
    flags = []
    if FORECAST.search(text): flags.append("FORECAST_OR_CONDITIONAL")
    if BODY_CLOCK.search(text): flags.append("BODY_CLOCK_NOT_EVENT")
    if REPLAY.search(text) or replay_page: flags.append("REPLAY_OR_RETROSPECTIVE")
    if COMMAND.search(text): flags.append("DIALOGUE_OR_COMMAND")
    if CURRENT.search(text): flags.append("CURRENT_REPORT_MARKER")
    if role not in ROLES.values(): flags.append("UNKNOWN_OR_ORPHAN_ROLE")
    if header is None or header["status"] != "HEADER_CANDIDATE": flags.append("MISSING_OR_HELD_TAPE_CLOCK")
    if "REPLAY_OR_RETROSPECTIVE" in flags: status = "HOLD_REPLAY_OR_RETROSPECTIVE"
    elif "FORECAST_OR_CONDITIONAL" in flags or "BODY_CLOCK_NOT_EVENT" in flags:
        status = "HOLD_FORECAST_OR_MIXED_OR_BODY_CLOCK"
    elif "UNKNOWN_OR_ORPHAN_ROLE" in flags or "MISSING_OR_HELD_TAPE_CLOCK" in flags:
        status = "HOLD_UNATTRIBUTED_OR_UNTIMED"
    elif "DIALOGUE_OR_COMMAND" in flags: status = "HOLD_DIALOGUE_OR_COMMAND"
    elif "CURRENT_REPORT_MARKER" in flags: status = "OBSERVATION_CANDIDATE_UNVERIFIED"
    else: status = "HOLD_SEMANTIC_UNCERTAINTY"
    return status, flags

def audit(pages, prior_headers):
    indexed = {(h["page"], h["line"]): h for h in prior_headers}
    require(len(indexed)==len(prior_headers), "DUPLICATE_PRIOR_HEADER")
    seen_headers=set()
    dispositions=[]
    expected=set()
    for pn, page in enumerate(pages,1):
        header=None
        group=[]
        role=None
        replay_page=bool(REPLAY.search(compact(page)))
        def flush():
            nonlocal group,role
            if not group: return
            body=compact(" ".join(x[2] for x in group))
            status,flags=classify(role,body,header,replay_page)
            dispositions.append(dict(page=pn,lines=[x[0] for x in group],
                line_sha256=[sha(x[1].encode()) for x in group],
                role=role,header_line=header["line"] if header else None,
                body_sha256=sha(body.encode()),status=status,flags=flags,admitted=False,
                event_get_seconds=None,availability_get_seconds=None))
            group=[];role=None
        for ln,raw in enumerate(page.splitlines(),1):
            if not raw.strip(): continue
            expected.add((pn,ln))
            parsed=pao_header(raw)
            if parsed or HEADER_LIKE.search(raw):
                flush()
                if parsed:
                    require((pn,ln) in indexed and dict(parsed,page=pn,line=ln)==indexed[(pn,ln)],"PRIOR_HEADER_MISMATCH")
                    header=indexed[(pn,ln)]
                    seen_headers.add((pn,ln))
                    status="TAPE_HEADER_NOT_EVENT_"+header["status"]
                else:
                    header=None
                    status="HOLD_UNRECOGNIZED_HEADER"
                dispositions.append(dict(page=pn,lines=[ln],line_sha256=[sha(raw.encode())],
                    role=None,header_line=None,body_sha256=None,status=status,flags=[],admitted=False,
                    event_get_seconds=None,availability_get_seconds=None))
                continue
            match=ROLE.match(raw)
            if match:
                flush()
                role=ROLES.get(compact(match["label"]))
                group=[(ln,raw,match["body"])]
            else:
                # No carry across page/header boundaries. Continuations stay
                # attached to the immediately preceding group; an unknown
                # label is never treated as a recognized speaker.
                group.append((ln,raw,raw))
        flush()
    require(seen_headers==set(indexed),"HEADER_COVERAGE_CHANGED")
    actual=[(g["page"],ln) for g in dispositions for ln in g["lines"]]
    require(len(actual)==len(set(actual)) and set(actual)==expected,"LINE_COVERAGE_FAILURE")
    return dispositions,len(expected)

def budget_audit(raw_bytes, state, checkpoint, gates):
    context=state.get("config",{}).get("context_length")
    valid=isinstance(context,int) and context>1
    sha_declared=state.get("checkpoint_sha256")
    sha_actual=sha(checkpoint.read_bytes()) if checkpoint.is_file() else None
    # Config is a declared bound; no model loaded or actual prompt serialized.
    identity=bool(sha_actual and sha_actual==sha_declared)
    limit=context-1 if valid else None
    cases=[]
    for mode,pct in [("BASELINE",0)]+[(m,p) for p in (1,2) for m in ("FORWARD","BACKWARD","ADAPTIVE")]:
        reasons=list(gates)
        if not identity: reasons.append("CHECKPOINT_BYTES_UNVERIFIED")
        reasons.append("EXACT_SERIALIZED_EXAM_PROMPT_UNAVAILABLE")
        raw_nominal=raw_bytes*pct//100
        if pct:
            reasons.append("NO_ADMITTED_OBSERVATION_DENOMINATOR")
            if limit is None or raw_nominal>limit: reasons.append("RAW_CANDIDATE_BUDGET_EXCEEDS_DECLARED_CONTEXT_BOUND")
        if mode=="ADAPTIVE": reasons.append("CAUSAL_ADAPTIVE_POLICY_UNVERIFIED")
        cases.append(dict(mode=mode,budget_percent=pct,state="HOLD_NOT_EXECUTED",
            raw_candidate_nominal_bytes=raw_nominal,admitted_budget_bytes=None if pct else 0,
            effective_prompt_tokens=None,model_invocations=0,score=None,reasons=reasons))
    return dict(declared_checkpoint_sha256=sha_declared,actual_checkpoint_sha256=sha_actual,
        checkpoint_bytes_verified=identity,declared_context_tokens=context,
        declared_max_prompt_utf8_bytes_before_formatting=limit,context_model_loaded=False,
        candidate_text_bytes_not_admitted=raw_bytes,cases=cases,training=False,maat="HOLD",survive="NOT_RUN")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--layout",required=True); p.add_argument("--visual",required=True)
    p.add_argument("--inventory",default="protocol/STRONG_ARMS_APOLLO_11_SOURCES_R1.json")
    p.add_argument("--out",default="runtime/strong-arms-pao-filter")
    a=p.parse_args()
    inv=json.loads(Path(a.inventory).read_bytes())
    plan=inv["pao_filter"]
    output=Path(a.out); output.mkdir(parents=True,exist_ok=False)
    rp=inv["visual_audit"]["layout_artifact"]
    vp=inv["targeted_reconciliation"]["visual_artifact"]
    with pinned(a.layout,rp) as layout,pinned(a.visual,vp) as visual:
        exact_members(layout,["receipt.json"]+[sid+suffix for sid in IDS for suffix in (".candidates.json",".poppler.pages.json",".pypdf.pages.json")])
        pixels=[n for n in visual.namelist() if re.fullmatch(r"pixels/NASA_AS11_(?:TEC|CM|PAO)-\d{4}\.png",n)]
        require(len(pixels)==67,"PIXEL_COUNT_CHANGED")
        exact_members(visual,["receipt.json","inversions.json","raster-ocr.json","pao-header-candidates.json"]+pixels)
        for z,n,h in [(layout,"receipt.json",plan["layout_receipt_sha256"]),(visual,"receipt.json",vp["receipt_sha256"]),(layout,"NASA_AS11_PAO.poppler.pages.json",plan["pao_pages_sha256"]),(visual,"pao-header-candidates.json",plan["pao_headers_sha256"])]:
            require(sha(z.read(n))==h,"MEMBER_DIGEST_CHANGED")
        prior=json.loads(visual.read("receipt.json"))
        require(prior["pinned_replay"]==rp["sha256"] and prior["pao_header_count"]==678 and prior["admitted"] is False,"VISUAL_LINEAGE_MISMATCH")
        pages=json.loads(layout.read("NASA_AS11_PAO.poppler.pages.json"))
        require(len(pages)==633,"PAO_PAGE_COUNT_CHANGED")
        heads=json.loads(visual.read("pao-header-candidates.json"))
        require(heads["admitted"] is False,"HEADER_ADMISSION_UNEXPECTED")
        rows,count=audit(pages,heads["headers"])
        sources={}
        for sid in ("NASA_AS11_TEC","NASA_AS11_CM"):
            candidates=json.loads(layout.read(sid+".candidates.json"))
            require(candidates["admitted"] is False,"LAYOUT_ADMISSION_UNEXPECTED")
            rs=candidates["poppler_layout"]
            pin=next(s["sha256"] for s in inv["sources"] if s["id"]==sid)
            require(all(r["source_id"]==sid and r["source_sha256"]==pin for r in rs),"ROW_LINEAGE_MISMATCH")
            sources[sid]={"candidate_rows":len(rs),"raw_text_bytes":sum(len(r["text"].encode()) for r in rs)}
        state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_bytes())
        budgets=budget_audit(sum(s["raw_text_bytes"] for s in sources.values()),state,Path("janus_model/checkpoints/promoted.pt"),
            ["CORPUS_NOT_INDEPENDENTLY_ADMITTED","SEALED_EXAM_ACCESS_AND_OVERLAP_NOT_VERIFIED"])
        dispositions=output/"pao-dispositions.json"
        dispositions.write_text(json.dumps(rows,ensure_ascii=False,separators=(",",":"))+"\n")
        (output/"budget-preflight.json").write_text(json.dumps(budgets,indent=2)+"\n")
        report=dict(schema="janus.strong_arms.pao_quarantine.v1",status="FILTER_AUDIT_COMPLETE_ADMISSION_HOLD",
            github_sha=os.environ.get("GITHUB_SHA"),github_run_id=os.environ.get("GITHUB_RUN_ID"),
            source_sha256=prior["pdf_sha256_verified"]["NASA_AS11_PAO"],
            pinned_layout=rp,pinned_visual=vp,pages=len(pages),nonblank_lines=count,
            disposition_groups=len(rows),line_coverage_verified=True,
            status_counts=dict(collections.Counter(r["status"] for r in rows)),
            status_line_counts=dict(collections.Counter(r["status"] for r in rows for _ in r["lines"])),
            header_status_counts=dict(collections.Counter(h["status"] for h in heads["headers"])),
            disposition_sha256=sha(dispositions.read_bytes()),
            budget_preflight_sha256=sha((output/"budget-preflight.json").read_bytes()),
            raw_candidate_sources=sources,admitted_event_count=0,
            lexical_filter_only=True,semantic_independence_verified=False,
            tape_header_not_utterance_time=True,evaluator_archive_absent=True,
            model_corpus_emitted=False,model_invocations=0,training=False,maat="HOLD",survive="NOT_RUN",
            blockers=["Independent visual/semantic adjudication of candidate utterances and actual availability times",
                      "Private evaluator access/overlap and frozen prompt commitment",
                      "Admitted budget and causal adaptive policy verification"])
        (output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
        print("STRONG_ARMS_PAO_FILTER="+json.dumps(report,separators=(",",":")))

if __name__=="__main__":
    main()
