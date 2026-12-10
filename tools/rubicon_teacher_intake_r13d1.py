"""R1.3D.1 offline intake candidate. No provider, execution or training authority."""
import hashlib
import json
import re
import sys
from pathlib import Path
from tools.beacon_external_receiver import check, seal, sha

LIMIT = 2_000_000
FENCE = chr(96) * 3
TERMS = ("ROWAN", "BBC1", "COUSTEAU", "ARGO")
HISTORICAL = "ceb0c1db55c4901d7ca2cd160c5a2fb7dfe2d50ddb74174dc0db256d0530268c"

class Reject(ValueError):
    pass

def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise Reject("DUPLICATE_KEY")
        result[k] = v
    return result

def decode_json(s):
    try:
        return json.loads(s, object_pairs_hook=unique)
    except Reject:
        raise
    except (ValueError, RecursionError):
        raise Reject("JSON_SYNTAX") from None

def extract(raw, disk=b""):
    messages = []
    for blob in (raw, disk):
        if type(blob) is not bytes or len(blob) > LIMIT:
            raise Reject("STREAM_BOUND")
        try:
            body = blob.decode("utf-8").strip()
        except UnicodeError:
            raise Reject("UTF8") from None
        if not body:
            continue
        events = []
        for line in body.splitlines():
            try:
                row = decode_json(line)
            except Reject:
                continue
            if type(row) is dict and type(row.get("type")) is str and type(row.get("data")) is dict:
                events.append(row)
        if events:
            for event in events:
                typ, data = event["type"], event["data"]
                if typ.startswith("tool.execution") or data.get("toolRequests"):
                    raise Reject("TOOL_ACTIVITY")
                if typ == "assistant.message":
                    content = data.get("content")
                    if type(content) is str and content.strip():
                        messages.append(content.strip())
        elif blob is raw:
            messages.append(body)
        else:
            raise Reject("DISK_EVENT_FORMAT")
    distinct = set(messages)
    if not distinct:
        raise Reject("NO_ASSISTANT_MESSAGE")
    if len(distinct) != 1:
        raise Reject("AMBIGUOUS_ASSISTANT_MESSAGE")
    return distinct.pop()

def parse_reply(reply, expected):
    if type(expected) is not dict or not expected or any(type(k) is not str or type(v) is not str for k,v in expected.items()):
        raise Reject("EXPECTED_SCHEMA")
    if len(reply) > 3000:
        raise Reject("REPLY_BOUND")
    form = "STRICT"
    fence = re.fullmatch(re.escape(FENCE) + r"(?:json)?[ \t]*\r?\n(.*?)\r?\n" + re.escape(FENCE), reply, re.S)
    if fence:
        reply, form = fence.group(1), "FENCED"
    d = decode_json(reply)
    if type(d) is not dict or set(d) != set(expected):
        raise Reject("QUESTION_IDS")
    for k,v in d.items():
        if type(v) is not str or not 10 <= len(v) <= 80 or not re.fullmatch(r"[A-Za-z0-9 ,.'()?/-]+\?", v):
            raise Reject("QUESTION_FORMAT")
        if v == expected[k]:
            raise Reject("UNCHANGED")
        if re.findall(r"\d+",v) != re.findall(r"\d+",expected[k]):
            raise Reject("NUMBER_DRIFT")
        if any(term in expected[k] and term not in v for term in TERMS):
            raise Reject("IDENTIFIER_DRIFT")
    return d, form

def intake(raw, expected, disk=b"", exit_code=0):
    # No raw content or unverified partial answers in public receipts.
    packet = {"schema":"janus.rubicon.teacher_intake.r13d1.v1","provider_calls":0,
              "training_admitted":False,"semantic_equivalence_verified":False,
              "production_authority":False,"billing_settled":False,"ipc":None,"gs_delta":0,
              "questions":None,"candidate_sha256":None}
    try:
        if type(exit_code) is not int or exit_code != 0:
            raise Reject("EXIT_CODE")
        reply = extract(raw,disk)
        d, form = parse_reply(reply,expected)
        packet.update(status="STRUCTURE_PASS_REVIEW_REQUIRED",reason=None,format=form,
                      questions=d,candidate_sha256=sha(d))
    except Reject as err:
        packet.update(status="HOLD_TEACHER_INTEGRITY",reason=str(err),format="INVALID")
    return seal(packet)

def historical(root):
    # Original BEACON hash validation and exact run binding. No reconstruction of missing raw.
    files = ("plan.json","receipt.json","teacher.json")
    raw = {name:(root/name).read_bytes() for name in files}
    manifest = (root/"manifest.sha256").read_text().splitlines()
    expected = {hashlib.sha256(raw[name]).hexdigest()+"  "+name for name in files}
    if len(manifest)!=3 or set(manifest)!=expected:
        raise Reject("MANIFEST")
    plan, receipt, teacher = (decode_json(raw[name].decode()) for name in files)
    check(plan); check(receipt)
    if receipt["sha256"]!=HISTORICAL or receipt["run"]!="48616191253" or teacher["run"]!=receipt["run"] or plan["run"]!=receipt["run"] or receipt["teacher"]!=teacher or teacher["plan_sha"]!=plan["sha256"] or receipt["plan_sha"]!=plan["sha256"] or teacher["prompt_sha"]!=plan["prompt_sha256"]:
        raise Reject("HISTORICAL_BINDING")
    if teacher["questions"] is not None or receipt["status"]!="HOLD_TEACHER_INTEGRITY" or receipt["billing_settled"] is not False:
        raise Reject("HISTORICAL_STATE")
    return seal({"schema":"janus.rubicon.teacher_history.r13d1.v1","source_receipt":receipt["sha256"],"status":"HOLD_RAW_RESPONSE_NOT_RETAINED","historical_questions":0,"provider_calls":0,"training_admitted":False,"billing_settled":False,"ipc":None,"gs_delta":0})

if __name__ == "__main__":
    print(json.dumps(historical(Path(sys.argv[1])),sort_keys=True))
