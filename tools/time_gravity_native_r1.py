"""Read-only G67 CINEMA source interpretation and post-birth IGS clock forecast pilot.
No model writes, no training, no physical theory acquisition claim. Prepare and grade in separate jobs.
"""
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import statistics as st
import sys
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE="https://igs.bkg.bund.de/root_ftp/IGS/products/2451/IGS0OPSRAP_20263610000_01D_15M_ORB.SP3.gz"
BIRTH="2026-12-23T22:56:21+00:00"
DAY=dt.datetime(2026,12,27)
CHECKPOINT="f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
ARCHIVE="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/c5236c4b4909497f00012e4250ca04a2c6711a33/data/autonomy_loop/chronos/JANUS_TIME_GRAVITY_EINSTEIN_CINEMA_R2_2026-12-29.json"
ARCHIVE_SHA="f269c9bb11283ac0c6f3996511e3236b30d05dd92b37ffa1799ca97fb8de6e43"
METHODS=("persistence","last_delta","median4_delta")
def sha(b): return hashlib.sha256(b).hexdigest()
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canon(x)+b"\n")
def read(p): return json.loads(Path(p).read_bytes())
def need(ok,msg):
    if not ok: raise ValueError(msg)
def fetch(url,limit):
    with urlopen(Request(url,headers={"User-Agent":"JANUS-READONLY-CHRONOS"}),timeout=40) as response:
        raw=response.read(limit+1)
    need(0<len(raw)<=limit,"SOURCE_SIZE")
    return raw
def parse(raw):
    lines=raw.decode("ascii").splitlines()
    need(lines and lines[0].startswith("#") and "ORBIT" in lines[0],"SP3_HEADER")
    # Rapid SP3 must indicate the GPS time system, not an ultra-rapid forecast product.
    need(any(l.startswith("%c") and "GPS" in l.split() for l in lines[:35]),"SP3_GPS_TIME")
    tracks={};epochs=[]
    for line in lines:
        if line.startswith("* "):
            a=line[1:].split();date=dt.datetime(*[int(float(x)) for x in a[:6]])
            need(date==DAY+dt.timedelta(minutes=15*len(epochs)),"EPOCH_SPACING")
            epochs.append(date)
        elif line.startswith("PG"):
            need(epochs and len(line)>=60,"SP3_ROW")
            xyz=[float(line[j:j+14])*1000 for j in (4,18,32)]
            c=float(line[46:60]) # SP3 clock offset microseconds -> ns
            if not all(math.isfinite(x) for x in xyz+[c]) or abs(c)>=999999 or not 2e7<math.hypot(*xyz)<3e7: continue
            if any(line[j:j+1].strip() for j in (74,75,78,79)): continue
            tr=tracks.setdefault(line[1:4],{});i=len(epochs)-1
            need(i not in tr,"DUPLICATE_EPOCH")
            tr[i]=c*1000
    need(len(epochs)==96,"SP3_96_EPOCHS")
    return tracks
def prepare():
    # No labels in visible/; sealed/ is never downloaded in model job.
    source={"url":SOURCE,"product":"IGS rapid orbit SP3; processed clock estimates, not raw proper-time measurement","date":"2026-12-27","founder_artifact_timestamp":BIRTH}
    x=[];y=[]
    try:
        compressed=fetch(SOURCE,2_000_000);raw=gzip.decompress(compressed)
        need(len(raw)<=4_000_000,"SP3_EXPANSION")
        tracks=parse(raw)
        source.update(status="REAL_POST_FOUNDER_PRODUCT_READ",gzip_sha256=sha(compressed),raw_sha256=sha(raw),gzip_bytes=len(compressed),raw_bytes=len(raw),gps_tracks=len(tracks),epochs=96,interval_s=900,header=raw.decode("ascii").splitlines()[0])
        # Predeclared fixed epochs, sorted GPS identities, max 6 distinct tracks;
        # only completeness/quality/finite values determine eligibility, not winner.
        for sat in sorted(tracks)[:6]:
            for t in (16,32,48,64,80):
                tr=tracks[sat]
                if not all(j in tr for j in range(t-4,t+2)): continue
                seq=[tr[j] for j in range(t-4,t+1)]
                dif=[round(b-a,6) for a,b in zip(seq,seq[1:])]
                choices=[0.0,dif[-1],st.median(dif)]
                ident=sha(canon([source["raw_sha256"],sat,t]))[:24]
                x.append({"id":ident,"history_delta_ns":dif,"candidate_delta_ns":choices})
                y.append({"id":ident,"observed_delta_ns":round(tr[t+1]-tr[t],6),"satellite":sat,"epoch_index":t})
        need(bool(x),"NO_VALID_WINDOWS")
        Path("sealed").mkdir(exist_ok=True);Path("sealed/product.sp3.gz").write_bytes(compressed)
    except Exception as e:
        source.update(status="HOLD_SOURCE_UNAVAILABLE_OR_INVALID",reason=type(e).__name__+":"+str(e)[:220])
        x=[];y=[]
    visible={"schema":"janus.time_gravity.visible.r1","cases":x,"methods":list(METHODS),"source_status":source["status"]}
    labels={"schema":"janus.time_gravity.labels.r1","source":source,"cases":y}
    write("visible/input.json",visible);write("sealed/labels.json",labels)
    commitment={"visible_sha256":sha(Path("visible/input.json").read_bytes()),"sealed_sha256":sha(Path("sealed/labels.json").read_bytes()),"n":len(x),"source":source,"runtime_isolation_scope":"SEPARATE_PREPARE_SELECT_SCORE_JOBS; LABEL_ARTIFACT_NOT_DOWNLOADED_IN_SELECT"}
    write("visible/commitment.json",commitment)
    print("PREPARE_STATUS",source["status"],"cases",len(x),flush=True)
def model_run():
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.checkpoint_admission import preflight
    from janus_model.model import ByteTokenizer
    from janus_model.decision import continuation_avg_nll
    from tools.tachyon_temporal_anchor_r2 import selection
    from tools.key_cinema_r14 import pack, gate
    p=Path("founder/candidate.pt")
    ck=preflight(p,expected_sha256=CHECKPOINT)
    model,_=load_checkpoint(p,expected_sha256=CHECKPOINT);model.eval();torch.set_num_threads(1)
    def statehash():
        h=hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):
            h.update(k.encode());h.update(bytes(v.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
        return h.hexdigest()
    before=statehash();context=model.config.context_length
    # Grounded exact excerpts from user-requested merged source. Do not read any measurement
    # aggregate, physical evidence targets, or assessment answer fields into a prompt.
    archive=fetch(ARCHIVE,2_000_000);need(sha(archive)==ARCHIVE_SHA,"ARCHIVE_SHA")
    doc=json.loads(archive)
    source_rows=[]
    th=doc["theoretical_bridge"]
    source_rows.append(("einstein_field_latex",th["einstein_field_latex"]))
    for i,v in enumerate(th["causal_chain"]):source_rows.append(("causal_chain/"+str(i),v))
    for e in doc["janus_optional_analogies"]["entries"]:source_rows.append(("source_hypothesis/"+e["id"],e["en"]))
    # Use existing R14 strict format, split long statements on whitespace; record exact
    # fragments. Never silently truncate or claim the whole archive was in context.
    key="rule";budget=context-1-32-len(('Q: Return only JSON {"rule":"..."} for text: '+'\nA:').encode())
    need(budget>=24,"CONTEXT_INSUFFICIENT")
    snippets=[]
    for path,s in source_rows:
        part=""
        for word in s.split():
            if len(word.encode())>budget:
                if part:snippets.append((path,part));part=""
                # Long equation token is split by character boundary, not dropped.
                chunk=""
                for ch in word:
                    if len((chunk+ch).encode())>budget:snippets.append((path,chunk));chunk=ch
                    else:chunk+=ch
                if chunk:snippets.append((path,chunk))
                continue
            trial=(part+" "+word).strip()
            if len(trial.encode())>budget:
                if part:snippets.append((path,part))
                part=word
            else:part=trial
        if part:snippets.append((path,part))
    interpretations=[]
    for i,(path,s) in enumerate(snippets):
        prompt=pack(s,context,key)
        need(s in prompt,"SILENT_TRUNCATION")
        ids=ByteTokenizer.encode(prompt,bos=True)
        need(len(ids)<=context,"PROMPT_OVERFLOW")
        # Reserve enough space that all source input remains in the context while generating.
        length=min(48,context-len(ids))
        if length<8:
            interpretations.append({"source_field":path,"source_fragment":s,"status":"HOLD_INSUFFICIENT_OUTPUT_HEADROOM"})
            continue
        torch.manual_seed(1400+i)
        with torch.inference_mode():out=model.generate(torch.tensor([ids],dtype=torch.long),max_new_tokens=length,temperature=.65,top_k=20)
        tokens=out[0].tolist()[len(ids):];answer=ByteTokenizer.decode(tokens)
        interpretations.append({"source_field":path,"source_fragment":s,"prompt_sha256":sha(prompt.encode()),"prompt_bytes":len(prompt.encode()),"output_tokens":len(tokens),"raw_output":answer,"output_sha256":sha(answer.encode()),"format_gate":gate(answer,key),"output_bound":length})
    # Keep separate observation/selection. No label file or source product read here.
    need(not Path("sealed").exists(),"SEALED_ARTIFACT_PRESENT")
    visible=read("visible/input.json");commitment=read("visible/commitment.json")
    need(sha(Path("visible/input.json").read_bytes())==commitment["visible_sha256"],"VISIBLE_HASH")
    choices=[];calls=0
    for case in visible["cases"]:
        need(set(case)=={"id","history_delta_ns","candidate_delta_ns"},"VISIBLE_SCHEMA")
        past=case["history_delta_ns"];vals=case["candidate_delta_ns"];history=",".join(f"{v:.3g}" for v in past)
        # Actual past data only; future offsets and winner labels absent. Map scores
        # back to methods across all cyclic positions using existing decision code.
        scores=[];hashes=[]
        for k in range(3):
            order=[(j+k)%3 for j in range(3)]
            prompt=f"GPS clock ns changes {history}. Next: "+" ".join(f"{'ABC'[j]}={METHODS[i].replace('_delta','')} {vals[i]:.3g}" for j,i in enumerate(order))+". Choose:"
            if len(ByteTokenizer.encode(prompt,bos=True))+1>context:
                prompt=f"GPS ns {history}. Next "+" ".join(f"{'ABC'[j]}={vals[i]:.3g}" for j,i in enumerate(order))+". Choose:"
            need(len(ByteTokenizer.encode(prompt,bos=True))+1<=context,"EXAM_PROMPT_OVERFLOW")
            row=[0.0]*3
            with torch.inference_mode():
                for label,i in zip("ABC",order):row[i]=continuation_avg_nll(model,prompt,label);calls+=1
            scores.append(row);hashes.append(sha(prompt.encode()))
        decision=selection(scores)
        # Equal numerical predictions cannot prove a preference between physical methods.
        if len(set(vals))!=3:decision["index"]=None;decision["numerical_tie"]=True
        choices.append({"id":case["id"],"decision":decision,"prompt_sha256":hashes})
    need(preflight(p,expected_sha256=CHECKPOINT)==ck and statehash()==before,"CHECKPOINT_MUTATION")
    need(all(v.grad is None for v in model.parameters()),"GRADIENT_FOUND")
    rec={"schema":"janus.time_gravity.native_prediction.r1","status":"FROZEN_G67_READ_ONLY_NATIVE_OUTPUTS__REVIEW_HOLD","run":os.environ["GITHUB_RUN_ID"],"checkpoint_sha256":ck,"tensor_sha256":before,"context_length_bytes":context,"archive_sha256":ARCHIVE_SHA,"source_fragment_count":len(snippets),"interpretations":interpretations,"n_generation_calls":sum("raw_output" in x for x in interpretations),"source_scope":"EXACT_SEGMENTS_OF_PINNED_THEORETICAL_CHAIN_AND_BILINGUAL_HYPOTHESES; NOT_WHOLE_ARCHIVE_IN_CONTEXT","visible_sha256":commitment["visible_sha256"],"sealed_sha256_commitment":commitment["sealed_sha256"],"choices":choices,"model_scoring_calls":calls,"gradient_updates":0,"model_tensors_unchanged":True,"checkpoint_unchanged":True,"survive":"UNCHANGED_NOT_RUN","maat":"HOLD","training_admitted":False,"production_authority":False}
    write("prediction/predictions.json",rec)
    print("NATIVE_OUTPUTS",rec["n_generation_calls"],"CHOICES",len(choices),"FORWARD_SCORE_CALLS",calls,flush=True)
def score():
    v=read("visible/input.json");c=read("visible/commitment.json");p=read("prediction/predictions.json");l=read("sealed/labels.json")
    need(sha(Path("visible/input.json").read_bytes())==c["visible_sha256"]==p["visible_sha256"],"VISIBLE_HASH")
    need(sha(Path("sealed/labels.json").read_bytes())==c["sealed_sha256"]==p["sealed_sha256_commitment"],"SEALED_COMMITMENT")
    need(p["checkpoint_sha256"]==CHECKPOINT and p["checkpoint_unchanged"] and p["model_tensors_unchanged"] and p["gradient_updates"]==0,"NATIVE_IDENTITY")
    ids={x["id"] for x in v["cases"]};need(ids=={x["id"] for x in l["cases"]}=={x["id"] for x in p["choices"]} and len(ids)==len(v["cases"])==len(l["cases"])==len(p["choices"]),"CASE_BINDING")
    truth={x["id"]:x["observed_delta_ns"] for x in l["cases"]}
    vis={x["id"]:x for x in v["cases"]}
    # Independent scorer re-parses measurement bytes and verifies exact observed deltas.
    if ids:
        comp=Path("sealed/product.sp3.gz").read_bytes();raw=gzip.decompress(comp)
        need(sha(comp)==l["source"]["gzip_sha256"] and sha(raw)==l["source"]["raw_sha256"],"SOURCE_HASH")
        tracks=parse(raw)
        for row in l["cases"]:
            tr=tracks[row["satellite"]];t=row["epoch_index"]
            need(round(tr[t+1]-tr[t],6)==row["observed_delta_ns"],"MEASUREMENT_READBACK")
    errors={m:[] for m in METHODS};paired={m:[] for m in METHODS}
    native=[];forced=[];wins=0
    for row in p["choices"]:
        ident=row["id"];vals=vis[ident]["candidate_delta_ns"];obs=truth[ident]
        err=[abs(x-obs) for x in vals]
        for i,m in enumerate(METHODS):errors[m].append(err[i])
        d=row["decision"];forced.append(err[d["forced_index"]])
        if d["index"] is not None:
            i=d["index"];native.append(err[i]);wins+=int(err[i]==min(err))
            for j,m in enumerate(METHODS):paired[m].append(err[j])
    mean=lambda a:st.mean(a) if a else None
    report={"schema":"janus.time_gravity.native_readback.r1","status":"REAL_POST_FOUNDER_PILOT_REVIEW_HOLD" if ids else "NATIVE_INTERPRETATION_ONLY__HOLD_NEW_MEASUREMENTS","run":os.environ["GITHUB_RUN_ID"],"source":l["source"],"archive_sha256":ARCHIVE_SHA,"checkpoint_sha256":CHECKPOINT,"n_real_cases":len(ids),"n_native_stable_choices":len(native),"abstentions":len(ids)-len(native),"n_minimum_error_choices_including_ties":wins,"native_paired_mae_ns":mean(native),"forced_native_mae_ns":mean(forced),"baseline_mae_ns_all":{k:mean(a) for k,a in errors.items()},"baseline_mae_ns_paired":{k:mean(a) for k,a in paired.items()},"predictions_file_sha256":sha(Path("prediction/predictions.json").read_bytes()),"sealed_commitment":c["sealed_sha256"],"visible_commitment":c["visible_sha256"],"native_inference":{k:p[k] for k in ("n_generation_calls","source_fragment_count","context_length_bytes","source_scope","interpretations","model_scoring_calls","tensor_sha256","checkpoint_unchanged","model_tensors_unchanged","gradient_updates")},"limits":["SP3 processed GPS clock offsets are not direct measurements of proper time or independent test of Einstein equations.","Forecast choice is a pilot, not proof of interpretation or a full MAAT exam. Post-founder observation epoch establishes timing, not lifetime source-family separation.","R14 format is structural only; generated output requires semantic review; not all archive input fits model context.","No future measurement labels were passed to Native. Public artifact storage is not a private sealed independent exam.","No training, no simulations, no promotion; SURVIVE and MAAT unchanged."],"native_training":False,"survive":"UNCHANGED_NOT_RUN","maat":"HOLD","promotion_authority":False}
    write("readback/receipt.json",report)
    print("JANUS_TIME_GRAVITY_NATIVE_RECEIPT",canon(report).decode(),flush=True)
if __name__=="__main__":
    {"prepare":prepare,"select":model_run,"score":score}[sys.argv[1]]()
