"""Full Meta Registry snapshot audit, with per-file grounded inquiry.
Reads only tracked .json files. No execution of registry content, no truth
admission from self-reported status, no native LLM understanding claim."""
import argparse,collections,hashlib,importlib.util,json,math,os,re,subprocess,time,sys
from pathlib import Path
PIN="0a258552048add7eb261d1ee8a0583495fa9f80f"
SAM="081b031c57c649201277b8aea6012a7b58609e89"
MAX_BYTES=128*1024*1024
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return digest(canonical(x))
def git(root,*args):return subprocess.check_output(["git","-C",str(root),*args])
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=True,indent=2,allow_nan=False)+"\n",encoding="utf8")
def load_sam(p):
    b=p.read_bytes();assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==SAM
    s=importlib.util.spec_from_file_location("samurai_registry",p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def parse(b):
    dup=[]
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:dup.append(k)
            d[k]=v
        return d
    def invalid(c):raise ValueError("NON_FINITE_LITERAL")
    x=json.loads(b.decode("utf-8-sig"),object_pairs_hook=pairs,parse_constant=invalid)
    return x,len(dup)
def escape(s):return str(s).replace("~","~0").replace("/","~1")
def follow(x,path):
    for k in path:
        if isinstance(x,list):
            if type(k) is not int:raise KeyError(k)
            x=x[k]
        else:x=x[k]
    return x
STATUS={"status","verdict","conclusion","decision","admission","home","result_status","candidate_gate","production_admission","independent_exam","independent_custody","gs_delta"}
EVIDENCE={"sha256","blob","commit","commit_sha","head_sha","artifact","artifact_id","run","run_id","job","job_id","receipt_sha256","source_sha256","source_receipt"}
HEX=re.compile(r"^[0-9a-fA-F]{40}$|^[0-9a-fA-F]{64}$")
def status_class(v):
    if type(v) is bool:return "DECLARED_TRUE" if v else "DECLARED_FALSE"
    if isinstance(v,str):
        v=v.upper().strip()
        if any(x in v for x in ("FAIL","REJECT","REGRESSION")):return "DECLARED_FAIL"
        if any(x in v for x in ("HOLD","UNKNOWN","PENDING","PROPOSED","NOT_STARTED","NOT_EXECUTED","NOT_EVALUATED","IN_PROGRESS","RUNNING")):return "DECLARED_UNRESOLVED"
        if "PASS" in v or v in ("VERIFIED","CONFIRMED","SUCCESS","COMPLETED"):return "DECLARED_POSITIVE"
    return "OTHER_DECLARATION"
def exam_file(x,blob,sam):
    counts=collections.Counter();classes=collections.Counter();evidence=collections.Counter();gaps=collections.Counter()
    selected=[];gap_pointers=[];first=None;stack=[((),x)];maxdepth=0;nonfinite=0
    while stack:
        p,v=stack.pop();maxdepth=max(maxdepth,len(p));counts["nodes"]+=1
        if isinstance(v,dict):
            counts["objects"]+=1
            stack.extend((p+(k,),a) for k,a in reversed(list(v.items())))
        elif isinstance(v,list):
            counts["arrays"]+=1
            stack.extend((p+(i,),a) for i,a in reversed(list(enumerate(v))))
        else:
            counts["scalars"]+=1
            if isinstance(v,float) and not math.isfinite(v):nonfinite+=1;continue
            if first is None:first=(p,v)
            k=str(p[-1]).lower() if p else ""
            if k in STATUS:
                classes[status_class(v)]+=1
                if len(selected)<4:selected.append((p,v,"DECLARATION"))
                if status_class(v)=="DECLARED_UNRESOLVED":
                    gaps["declared_unresolved"]+=1
                    if len(gap_pointers)<16:gap_pointers.append({"pointer":"/"+"/".join(escape(z) for z in p),"kind":"DECLARED_UNRESOLVED","question_ru":"Какое проверяемое свидетельство необходимо для устранения этого HOLD/UNKNOWN?"})
                if k in ("independent_exam","independent_custody","production_admission") and v is False:gaps[k+"_false"]+=1
            if k in EVIDENCE:
                evidence["fields"]+=1
                if isinstance(v,str) and HEX.fullmatch(v):evidence["hash_shape"]+=1
                elif type(v) is int and v>0:evidence["numeric_id_shape"]+=1
                # Shape is not a verified external receipt.
                if len(selected)<4:selected.append((p,v,"EVIDENCE_FIELD"))
    if not selected and first is not None:selected=[(*first,"VALUE")]
    if not selected:selected=[((),x,"EMPTY_CONTAINER")]
    rows=[]
    for i,(p,v,kind) in enumerate(selected):
        val=follow(x,p);ok=canonical(val)==canonical(v)
        atom=(blob,i,"source_value_match")
        verdict,_=sam.session(((atom,ok,"synthetic"),),((atom,),),"adaptive")
        conflict,_=sam.session(((atom,ok,"synthetic"),(atom,not ok,"synthetic")),((atom,),),"adaptive")
        missing=(blob,i,"external_truth")
        unknown,_=sam.session(((missing,True,"external"),),((missing,),),"adaptive")
        rows.append({"pointer":"/"+"/".join(escape(k) for k in p) if p else "","kind":kind,"question_ru":"Какое значение записано по указанному JSON Pointer?","value_sha256":sha(v),"recovered_sha256":sha(val),"source_exact":ok,"samurai_verdict":verdict,"contradiction_rejected":conflict==["UNKNOWN"],"external_truth_unknown":unknown==["UNKNOWN"]})
    return {"counts":dict(counts),"max_depth":maxdepth,"nonfinite_numbers":nonfinite,"declarations":dict(classes),"evidence_fields":dict(evidence),"knowledge_gaps":dict(gaps),"gap_examples":gap_pointers,"questions":rows}
def main(a):
    start=time.monotonic();root=a.registry.resolve();out=a.out;out.mkdir(parents=True,exist_ok=True)
    head=git(root,"rev-parse","HEAD").decode().strip();assert head==PIN
    sam=load_sam(a.samurai/"tools/samurai_r52_selective_intelligence.py")
    checks=sam.checks()
    entries=[]
    for item in git(root,"ls-tree","-r","-l","-z","HEAD").split(b"\0"):
        if not item:continue
        meta,path=item.split(b"\t",1);mode,typ,blob,size=meta.decode().split()
        name=os.fsdecode(path)
        if name.lower().endswith(".json"):entries.append((name,mode,typ,blob,int(size) if size!="-" else None))
    entries.sort();assert entries
    write(out/"snapshot.json",{"source_repo":"Hawkar-usls/janus-meta-registry","commit":head,"scope":"all tracked .json paths recursively, including non-data directories; JSONL excluded as separate format","count":len(entries),"manifest_sha256":sha(entries),"max_single_file_bytes":MAX_BYTES})
    totals=collections.Counter();classes=collections.Counter();gaps=collections.Counter();evidence=collections.Counter();dirs=collections.Counter();duplicates=collections.Counter()
    last=None;issues=[]
    with (out/"file-exam.jsonl").open("w",encoding="utf8") as log:
        for i,(name,mode,typ,blob,size) in enumerate(entries):
            r={"sequence":i,"previous":last,"path":name,"git_blob":blob,"bytes":size,"snapshot":head}
            totals["files_seen"]+=1;dirs[name.split("/")[0] if "/" in name else "(root)"]+=1
            try:
                if typ!="blob" or mode not in ("100644","100755"):raise ValueError("HOLD_NON_REGULAR_GIT_OBJECT")
                if size is None or size>MAX_BYTES:raise ValueError("HOLD_SIZE_LIMIT")
                path=root/name
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):raise ValueError("HOLD_UNSAFE_PATH")
                b=path.read_bytes()
                if len(b)!=size or hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=blob:raise ValueError("HOLD_BLOB_MISMATCH_OR_LFS")
                r["sha256"]=digest(b);duplicates[r["sha256"]]+=1;totals["bytes_read"]+=len(b)
                try:x,d= parse(b)
                except (ValueError,UnicodeError,RecursionError):raise ValueError("INVALID_JSON_OR_ENCODING")
                totals["parsed"]+=1
                if d:
                    r["duplicate_keys"]=d;raise ValueError("HOLD_DUPLICATE_KEYS")
                audit=exam_file(x,blob,sam)
                if audit["nonfinite_numbers"]:raise ValueError("HOLD_NONFINITE_NUMBERS")
                r["audit"]=audit
                passed=all(q["source_exact"] and q["samurai_verdict"]==["TRUE"] and q["contradiction_rejected"] and q["external_truth_unknown"] for q in audit["questions"])
                r["status"]="SOURCE_GROUNDED_PASS" if passed else "HOLD_EXAM"
                totals["questions"]+=len(audit["questions"]);totals["questions_passed"]+=sum(q["source_exact"] and q["samurai_verdict"]==["TRUE"] for q in audit["questions"])
                totals["contradiction_rejected"]+=sum(q["contradiction_rejected"] for q in audit["questions"]);totals["external_truth_unknown"]+=sum(q["external_truth_unknown"] for q in audit["questions"])
                totals["nodes"]+=audit["counts"]["nodes"];totals["scalars"]+=audit["counts"].get("scalars",0)
                classes.update(audit["declarations"]);gaps.update(audit["knowledge_gaps"]);evidence.update(audit["evidence_fields"])
            except (OSError,ValueError,TypeError,RecursionError,OverflowError,KeyError) as ex:
                # Do not log raw registry contents or exception payloads.
                r["status"]=str(ex) if str(ex) in {"HOLD_NON_REGULAR_GIT_OBJECT","HOLD_SIZE_LIMIT","HOLD_UNSAFE_PATH","HOLD_BLOB_MISMATCH_OR_LFS","INVALID_JSON_OR_ENCODING","HOLD_DUPLICATE_KEYS","HOLD_NONFINITE_NUMBERS"} else "HOLD_READ_OR_EXAM_ERROR"
            totals[r["status"]]+=1
            if r["status"]!="SOURCE_GROUNDED_PASS":issues.append({"path":name,"status":r["status"],"git_blob":blob})
            r["receipt_sha256"]=sha(r);last=r["receipt_sha256"];log.write(json.dumps(r,ensure_ascii=True,allow_nan=False)+"\n")
            if (i+1)%250==0:log.flush();print("REGISTRY_PROGRESS",i+1,len(entries),flush=True)
    # Second pass validates receipt chain and manifest coverage without keeping all raw values in memory.
    prev=None;seen=0
    with (out/"file-exam.jsonl").open() as log:
        for line in log:
            row=json.loads(line);h=row.pop("receipt_sha256")
            assert row["sequence"]==seen and row["previous"]==prev and row["path"]==entries[seen][0] and row["git_blob"]==entries[seen][3] and sha(row)==h
            seen+=1;prev=h
    assert seen==len(entries) and prev==last
    report={"status":"REGISTRY_SOURCE_AUDIT_PASS" if not issues else "REGISTRY_SOURCE_AUDIT_HOLD","snapshot":head,"tracked_json":len(entries),"totals":dict(totals),"status_declarations":dict(classes),"knowledge_gap_declarations":dict(gaps),"gap_examples_per_file_limit":16,"evidence_field_shapes":dict(evidence),"directories":dict(dirs),"duplicate_content_groups":sum(v>1 for v in duplicates.values()),"extra_duplicate_content_files":sum(v-1 for v in duplicates.values() if v>1),"issues":issues,"receipt_count":seen,"receipt_root":last,"samurai_original_checks":checks,"wall_seconds":time.monotonic()-start,"independent_truth_verified":False,"native_akinator_exam":False,"scope":"Full tracked JSON traversal, syntax, integrity, nested scalar scan, per-file source-value recovery and original Samurai local consistency controls. Declaration counts are field occurrences, not verified current organ capabilities. No external verification of references, semantic comprehension or training. Missing/oversize/ambiguous files remain HOLD.","gs_delta":0,"home":"HOLD"}
    write(out/"report.json",report);print("REGISTRY_EXAM_RESULT "+json.dumps({k:v for k,v in report.items() if k!="issues"},ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("registry","samurai","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
