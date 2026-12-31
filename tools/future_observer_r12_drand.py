"""FUTURE OBSERVER R1.2: one prospective software negative control.
Independent runner roles, signed external outcomes; not a physical or Native Model experiment.
No credentials beyond Actions read token; private openings never uploaded before outcomes.
"""
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
from functools import partial
import secrets
import subprocess
import sys
import time
import zipfile

from tools.future_observer_r1 import (
    PILOT_ID, PILOT_N, batch_digest, balanced_allocation, commitment,
    disclosure_envelope, digest, canonical, write_new, utc)
from janus_model.extensions import temporal_address as t
from janus_model.extensions.tachyon_memory_value import organic_workflow_baseline_r37

CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS = 1692803367
PERIOD = 3
N_HISTORY = 16
N_SAMPLE = 10
SEED_OFFSET = 35
FIRST_OFFSET = 25
MARGIN = 15
PREFIX = "fo-r12-"
WORKFLOW = ".github/workflows/future-observer-r12-one-shot.yml"
HELPER = "experiments/ocean_transformer/drand_pilot/signed_quicknet.mjs"
ROOT = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "future-observer-r12"
RUN = os.environ.get("GITHUB_RUN_ID")
REPO = "Hawkar-usls/Janus-Demiurge"
PROFILE = os.environ.get("JANUS_FO_PROFILE", "R12")
if PROFILE not in ("R12", "R13"):
    raise ValueError("UNKNOWN_RESEARCH_PROFILE")
REPLICATION = PROFILE == "R13"
PREVIOUS_LAST = 35260360
if REPLICATION:
    PILOT_ID = "future-observer-r13-replication-01"
    PREFIX = "fo-r13-"
    WORKFLOW = ".github/workflows/future-observer-r13-replication.yml"
    ROOT = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "future-observer-r13"
    commitment = partial(commitment, pilot_id=PILOT_ID)
    batch_digest = partial(batch_digest, pilot_id=PILOT_ID)
    balanced_allocation = partial(balanced_allocation, pilot_id=PILOT_ID)
    disclosure_envelope = partial(disclosure_envelope, pilot_id=PILOT_ID)
PRIMARY = ("two-sided difference in forecast match proportions shown vs hidden; exact balanced randomization test; replicate only if shown > hidden and p < 0.05"
           if REPLICATION else "two-sided difference in proportion of ones shown vs hidden; exact balanced randomization test")
SECONDARY = ("outcome ones difference and Brier by arm" if REPLICATION else "prediction match rate and Brier by arm")

def require(ok, code):
    if not ok:
        raise ValueError(code)

def at(round_id):
    return GENESIS + (round_id - 1) * PERIOD

def api(endpoint, raw=False):
    data = subprocess.check_output(["gh", "api", "--method", "GET", endpoint], timeout=35)
    return data if raw else json.loads(data)

def guard():
    require(os.environ.get("GITHUB_REPOSITORY") == REPO and
            os.environ.get("GITHUB_RUN_ATTEMPT") == "1" and
            os.environ.get("GITHUB_EVENT_NAME") == "push", "UNAUTHORIZED_ATTEMPT")
    info = api(f"repos/{REPO}/actions/runs/{RUN}")
    require(info["path"] == WORKFLOW and info["head_sha"] == os.environ["GITHUB_SHA"] and
            info["head_branch"] == "research/future-observer-r1-disclosure-20261230",
            "WORKFLOW_IDENTITY")
    runs = api(f"repos/{REPO}/actions/workflows/{info['workflow_id']}/runs?event=push&per_page=100")
    require(runs["total_count"] == 1 and
            [str(x["id"]) for x in runs["workflow_runs"]] == [RUN], "ONE_SHOT_ALREADY_USED_OR_UNKNOWN")

def out(name, value):
    write_new(ROOT / f"{name}.json", value)

def read_local(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())

def artifact(name, wait_seconds=600):
    deadline = time.monotonic() + wait_seconds
    while True:
        resp = api(f"repos/{REPO}/actions/runs/{RUN}/artifacts?name={PREFIX+name}&per_page=10")
        found = [a for a in resp["artifacts"] if a["name"] == PREFIX+name]
        require(len(found) <= 1, "DUPLICATE_ARTIFACT")
        if found:
            a = found[0]
            break
        require(time.monotonic() < deadline, "ARTIFACT_NOT_AVAILABLE_"+name)
        time.sleep(5)
    require(not a["expired"] and 0<a["size_in_bytes"]<=1048576 and
            str(a["workflow_run"]["id"]) == RUN, "ARTIFACT_SCOPE")
    raw = api(f"repos/{REPO}/actions/artifacts/{a['id']}/zip", raw=True)
    require(len(raw)<=1048576 and a.get("digest") == "sha256:"+digest(raw), "ARTIFACT_DIGEST")
    with zipfile.ZipFile(io.BytesIO(raw)) as arc:
        fs = arc.infolist()
        require(len(fs)==1 and fs[0].filename == name+".json" and fs[0].file_size<=1048576,
                "ARTIFACT_CONTENT_SCOPE")
        obj = json.loads(arc.read(fs[0]))
    return obj, {"id":a["id"],"digest":a["digest"],"created_at":a["created_at"],"name":a["name"]}

def ts(meta):
    return utc(meta["created_at"]).timestamp()

def sleep_until(epoch):
    delay = epoch - time.time()
    require(delay < 650, "WAIT_OUTSIDE_BOUND")
    if delay > 0:
        time.sleep(delay)

def invoke(mode, arg, dest):
    subprocess.run(["node", HELPER, mode, str(arg), str(dest)], check=True, timeout=150)
    return json.loads(dest.read_bytes())

def latest(name):
    return invoke("latest", "-", ROOT/(name+".json"))

def signed_batch(rounds, name):
    request = ROOT/(name+"-request.json")
    write_new(request, {"rounds":rounds})
    data = invoke("batch", request, ROOT/(name+"-signed.json"))
    require(data["chain_hash"]==CHAIN and [x["round"] for x in data["beacons"]]==rounds,
            "BEACON_ROUND_SET")
    for x in data["beacons"]:
        require(x["chain_hash"]==CHAIN and x["genesis_time"]==GENESIS and x["period"]==PERIOD
                and x["signature_verified_by_pinned_client"] is True and
                hashlib.sha256(bytes.fromhex(x["signature"])).hexdigest()==x["randomness"],
                "BEACON_CONTENT")
    return {x["round"]:x for x in data["beacons"]}

def bit(rec, i):
    return (bytes.fromhex(rec["randomness"])[i//8] >> (7-i%8)) & 1

def event_id(round_id):
    return "quicknet:"+str(round_id)

def forecast(round_id, i, history, nonce):
    selected = sorted(history, key=lambda x: digest(canonical([nonce.hex(),x])))[:N_SAMPLE]
    rows = [{"id":r,"conclusion":"success" if bit(history[r],i) else "failure",
             "wall_seconds":None} for r in selected]
    prob = organic_workflow_baseline_r37(rows)["p_workflow_success"]
    return {"round":round_id,"bit_index":i,"p_one":prob,"prediction":int(prob>=.5),
            "history_rounds":sorted(selected)}

def validate_manifest(m):
    require(m["pilot"]==PILOT_ID and str(m["run_id"])==RUN and m["chain_hash"]==CHAIN and
            m["seed_round"]==m["anchor_round"]+SEED_OFFSET and
            m["rounds"]==list(range(m["seed_round"]+FIRST_OFFSET,m["seed_round"]+FIRST_OFFSET+PILOT_N))
            and m["history_rounds"]==list(range(m["history_rounds"][0],m["history_rounds"][0]+N_HISTORY))
            and m["history_rounds"][-1]<=m["anchor_round"]
            and set(m["commitments"])=={event_id(r) for r in m["rounds"]}
            and m["batch_sha256"]==batch_digest(m["commitments"]), "MANIFEST_SCOPE")
    require(t.verified(m), "MANIFEST_SEAL")
    require(m["primary"]==PRIMARY and m["secondary"]==SECONDARY, "ENDPOINT_CHANGED")
    if REPLICATION:
        require(min(m["history_rounds"])>PREVIOUS_LAST, "PREVIOUS_TRIAL_OVERLAP")
    return m

def before_manifest(m, meta):
    validate_manifest(m)
    require(ts(meta) < at(m["seed_round"])-MARGIN, "MANIFEST_TOO_LATE")

def prepare():
    guard()
    first = latest("first")["round"]
    if REPLICATION:
        require(first-N_HISTORY>PREVIOUS_LAST, "PREVIOUS_TRIAL_OVERLAP")
    history = signed_batch(list(range(first-N_HISTORY,first)),"history")
    anchor = latest("anchor")["round"]
    seed = anchor + SEED_OFFSET
    rounds = list(range(seed+FIRST_OFFSET,seed+FIRST_OFFSET+PILOT_N))
    private, commits = {}, {}
    for i,r in enumerate(rounds):
        nonce = secrets.token_bytes(32)
        eid = event_id(r)
        f = forecast(r,i,history,nonce)
        private[eid] = {"forecast":f,"nonce":nonce.hex()}
        commits[eid] = commitment(eid,f,nonce)
    # Only this file is retained in the producer runner, never an early artifact.
    out("private", {"openings":private,"history":list(history.values())})
    m = t.seal({"schema":"janus.future_observer."+PROFILE.lower()+".manifest","pilot":PILOT_ID,"run_id":RUN,
        "chain_hash":CHAIN,"anchor_round":anchor,"seed_round":seed,"rounds":rounds,
        "history_rounds":list(history),"method":"TACHYON_R37_LAPLACE_ADAPTED_TO_PRIVATE_10_OF_16_SIGNED_HISTORY_BITS",
        "commitments":commits,"batch_sha256":batch_digest(commits),"n":PILOT_N,
        "outcome":"bit i in signed Quicknet round rounds[i]",
        "primary":PRIMARY,
        "secondary":SECONDARY,"stopping":"one fixed complete batch, otherwise HOLD",
        "training_admission":False,"promotion_authority":False})
    out("manifest",m)
    print(PROFILE+"_COMMITTED",m["sha256"],"seed",seed,"first",rounds[0],"last",rounds[-1])

def reveal():
    m,meta=artifact("manifest")
    before_manifest(m,meta)
    require(m==read_local("manifest"),"MANIFEST_LOCAL_MISMATCH")
    sleep_until(at(m["seed_round"])+6)
    seed = signed_batch([m["seed_round"]],"seed")[m["seed_round"]]
    b=bytes.fromhex(seed["randomness"])
    openings=read_local("private")["openings"]
    envelopes={}
    for eid,o in openings.items():
        nonce=bytes.fromhex(o["nonce"])
        e=disclosure_envelope(m["commitments"],b,eid,o["forecast"],nonce)
        if e["arm"]=="SHOWN":
            e["nonce"]=o["nonce"]  # opening for shown only
        envelopes[eid]=e
    require(time.time()<at(m["rounds"][0])-MARGIN,"REVEAL_TOO_LATE")
    out("shown",t.seal({"manifest_sha256":m["sha256"],"seed":seed,"envelopes":envelopes}))

def validate_shown(m,s,seed):
    require(t.verified(s) and s["manifest_sha256"]==m["sha256"] and
            s["seed"]["round"]==seed["round"] and s["seed"]["signature"]==seed["signature"] and
            s["seed"]["randomness"]==seed["randomness"],"SHOWN_SEED_BINDING")
    arms=balanced_allocation(m["commitments"],bytes.fromhex(seed["randomness"]))
    require(set(s["envelopes"])==set(arms),"ENVELOPE_SET")
    seen={}
    for eid,arm in arms.items():
        e=s["envelopes"][eid]
        require(e["pilot"]==PILOT_ID and e["arm"]==arm and e["event_id"]==eid and e["commitment"]==m["commitments"][eid]
                and e["batch_sha256"]==m["batch_sha256"],"ARM_BINDING")
        if arm=="SHOWN":
            require(commitment(eid,e["forecast"],bytes.fromhex(e["nonce"]))==e["commitment"],"SHOWN_OPENING")
            seen[eid]=t.digest(e["forecast"])
        else:
            # exact allowlist: no hidden forecast, nonce, or auxiliary predictor value
            require(set(e)=={"pilot","event_id","arm","batch_sha256","commitment","exposure_verified",
                             "causal_trial_admission","training_admission","promotion_authority"},"HIDDEN_LEAK")
    require(len(seen)==32,"EXPOSURE_COUNT")
    return arms,seen

def observe():
    m,mm=artifact("manifest")
    before_manifest(m,mm)
    s,sm=artifact("shown")
    require(at(m["seed_round"])<=ts(sm)<at(m["rounds"][0])-MARGIN,"SHOWN_TIME")
    seed=signed_batch([m["seed_round"]],"observer-seed")[m["seed_round"]]
    _,seen=validate_shown(m,s,seed)
    require(time.time()<at(m["rounds"][0])-MARGIN,"OBSERVER_TOO_LATE")
    out("exposure",t.seal({"schema":"janus.future_observer."+PROFILE.lower()+".machine_exposure",
        "manifest_sha256":m["sha256"],"shown_sha256":s["sha256"],"seen_forecast_digests":seen,
        "role":"separate GitHub runner read and validated 32 actual payloads; no human exposure claimed"}))

def collect():
    m,mm=artifact("manifest")
    before_manifest(m,mm)
    # This runner reads neither shown payload nor exposure nor private openings.
    sleep_until(at(m["rounds"][-1])+6)
    actual=signed_batch(m["rounds"],"actual")
    out("outcomes",t.seal({"schema":"janus.future_observer."+PROFILE.lower()+".external_outcomes",
        "manifest_sha256":m["sha256"],"beacons":list(actual.values()),
        "role":"separate runner; fixed rounds obtained directly from external signed Quicknet source"}))

def open_all():
    m,mm=artifact("manifest")
    s,sm=artifact("shown")
    e,em=artifact("exposure")
    o,om=artifact("outcomes")
    before_manifest(m,mm)
    require(t.verified(e) and t.verified(o) and e["shown_sha256"]==s["sha256"] and
            e["manifest_sha256"]==o["manifest_sha256"]==m["sha256"],"LATE_WITNESS_BINDING")
    require(at(m["seed_round"])<=ts(sm)<=ts(em)<at(m["rounds"][0])-MARGIN and
            ts(om)>=at(m["rounds"][-1]),"LATE_WITNESS_TIME")
    private=read_local("private")
    out("openings",t.seal({"manifest_sha256":m["sha256"],**private,
        "outcomes_sha256":o["sha256"],"exposure_sha256":e["sha256"]}))

def signature_identity(rec):
    return (rec["round"],rec["randomness"],rec["signature"],rec["chain_hash"])

def exact_p(rows, key):
    total=sum(x[key] for x in rows)
    shown=sum(x[key] for x in rows if x["arm"]=="SHOWN")
    n=PILOT_N//2
    # Under sharp no-effect null, all balanced assignments are equiprobable.
    # Two-sided difference of proportions, discrete exact hypergeometric calculation.
    d=abs(2*shown-total)
    num=sum(math.comb(total,k)*math.comb(PILOT_N-total,n-k)
            for k in range(max(0,n-(PILOT_N-total)),min(n,total)+1) if abs(2*k-total)>=d)
    return num/math.comb(PILOT_N,n)

def evaluate():
    names=["manifest","shown","exposure","outcomes","openings"]
    pairs={name:artifact(name,30) for name in names}
    m,s,e,o,p=[pairs[name][0] for name in names]
    meta={name:pairs[name][1] for name in names}
    before_manifest(m,meta["manifest"])
    require(all(t.verified(x) for x in (s,e,o,p)) and
            all(x["manifest_sha256"]==m["sha256"] for x in (s,e,o,p)) and
            e["shown_sha256"]==s["sha256"] and p["outcomes_sha256"]==o["sha256"] and
            p["exposure_sha256"]==e["sha256"],"FINAL_SEAL_BINDING")
    require(at(m["seed_round"])<=ts(meta["shown"])<=ts(meta["exposure"])<at(m["rounds"][0])-MARGIN
            and at(m["rounds"][-1])<=ts(meta["outcomes"])<=ts(meta["openings"]),
            "FINAL_CAUSAL_ORDER")
    # Re-fetch and BLS-verify every source in evaluator, not merely accept producer claims.
    checks=signed_batch(m["history_rounds"]+[m["seed_round"]]+m["rounds"],"evaluator")
    for records, rounds in [(p["history"],m["history_rounds"]),(o["beacons"],m["rounds"])]:
        require([x["round"] for x in records]==rounds and
                all(signature_identity(x)==signature_identity(checks[x["round"]]) for x in records),
                "FINAL_BEACON_READBACK")
    seed=checks[m["seed_round"]]
    arms,seen=validate_shown(m,s,seed)
    require(seen==e["seen_forecast_digests"] and set(p["openings"])==set(arms),"EXPOSURE_BINDING")
    history={r:checks[r] for r in m["history_rounds"]}
    rows=[]
    for i,r in enumerate(m["rounds"]):
        eid=event_id(r); opening=p["openings"][eid]; nonce=bytes.fromhex(opening["nonce"])
        f=forecast(r,i,history,nonce)
        require(f==opening["forecast"] and commitment(eid,f,nonce)==m["commitments"][eid],"FORECAST_READBACK")
        y=bit(checks[r],i)
        rows.append({"event_id":eid,"round":r,"bit_index":i,"arm":arms[eid],"prediction":f["prediction"],
                     "p_one":f["p_one"],"outcome":y,"match":int(y==f["prediction"]),
                     "brier":(f["p_one"]-y)**2})
    groups={}
    for arm in ("SHOWN","HIDDEN"):
        group=[x for x in rows if x["arm"]==arm]
        require(len(group)==32,"ARM_N")
        groups[arm]={"n":len(group),"ones":sum(x["outcome"] for x in group),
                     "matches":sum(x["match"] for x in group),"mean_brier":sum(x["brier"] for x in group)/len(group)}
    match_diff=(groups["SHOWN"]["matches"]-groups["HIDDEN"]["matches"])/32
    outcome_diff=(groups["SHOWN"]["ones"]-groups["HIDDEN"]["ones"])/32
    match_p=exact_p(rows,"match"); outcome_p=exact_p(rows,"outcome")
    result=t.seal({"schema":"janus.future_observer."+PROFILE.lower()+".negative_control_result","pilot":PILOT_ID,
        "status":"SOFTWARE_NEGATIVE_CONTROL_COMPLETE","run_id":RUN,"manifest_sha256":m["sha256"],
        "source_artifacts":meta,"n":len(rows),"rows":rows,"groups":groups,
        "primary_endpoint":"match" if REPLICATION else "outcome",
        "primary_difference":match_diff if REPLICATION else outcome_diff,
        "primary_exact_two_sided_randomization_p":match_p if REPLICATION else outcome_p,
        "match_difference":match_diff,"match_exact_p":match_p,
        "outcome_difference":outcome_diff,"outcome_exact_p":outcome_p,
        "secondary_exact_match_randomization_p":match_p if not REPLICATION else None,
        "replication_status":(("DIRECTIONAL_MATCH_REPLICATED_NOMINAL" if match_diff>0 and match_p<.05 else "ANOMALY_NOT_REPLICATED") if REPLICATION else "NOT_APPLICABLE"),
        "external_signed_source_verified":True,"machine_exposure_verified":True,
        "physical_retrocausality_tested":False,"independent_institution_attested":False,
        "training_admission":False,"promotion_authority":False,"authority_delta":0})
    out("result",result)
    print(PROFILE+"_RESULT",json.dumps(result,sort_keys=True))

if __name__=="__main__":
    os.umask(0o077)
    ROOT.mkdir(mode=0o700,exist_ok=True)
    {"prepare":prepare,"reveal":reveal,"observe":observe,"collect":collect,
     "open":open_all,"evaluate":evaluate}[sys.argv[1]]()
