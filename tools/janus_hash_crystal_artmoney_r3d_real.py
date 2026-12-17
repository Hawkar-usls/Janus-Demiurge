"""R3D: Odonto-inspired fit-efficiency BioRegulator and bounded recovery. Research only.
Reuse the matched neural trainer, authentic pool event, and frozen rate controls.
SAT donor is not used as a neural optimizer; lifecycle operator is adapted.
"""
import json, math, os, sys, re, hashlib, subprocess, socket, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from tools import janus_hash_crystal_fresh_r2c as r2c

base=r2c.base
prior=r2c.prior
registry=r2c.registry
base.OUT=Path("runtime/hash-crystal-artmoney-r3d-real")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3D_REAL.json")
registry.REGISTRY_COMMIT="fd0776239f1d3b699fcc2f59f3db39b7b5227f82"
base.r2.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
base.r2.r.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
NEED=base.NEED
PAIR=("ARTMANI_LAYOUT","ARTMONEY_SURVIVE")
FIXED="ARTMONEY_FIXED_HIGH"
RAMP="ARTMONEY_OPEN_LOOP_RAMP"
BIO="ODONTO_BIOREGULATOR"
BIO_RAMP="ODONTO_BIOREG_OPEN_LOOP"
BIO_MEAN="ODONTO_BIOREG_FIXED_MEAN"
MATCHED=PAIR+(FIXED,RAMP,BIO,BIO_RAMP,BIO_MEAN)
base.ARMS=base.ARMS+(FIXED,RAMP,BIO,BIO_RAMP,BIO_MEAN)
# Donor entropy contract; R3E chaos is deliberately disabled.
ENTROPY_INITIAL=.10
ENTROPY_FLOOR=.01
ENTROPY_DECREMENT=.02
BIO_OPEN_FACTORS=(1.,1.,.9,.8,.7,.6,.55,.55)
BIO_FIXED_FACTOR=sum(BIO_OPEN_FACTORS)/len(BIO_OPEN_FACTORS)
BIO_CONTRACT={"score":"committed_replay_mean_NLL_improvement_per_normalized_LR",
              "first_commit":"reference_only","new_best":"entropy_minus_0.02_floor_0.01",
              "initial_entropy":ENTROPY_INITIAL,"floor_entropy":ENTROPY_FLOOR,
              "entropy_decrement":ENTROPY_DECREMENT,"stagnation":"count_only_no_inject_chaos",
              "lr_factor":"0.5+5*entropy_times_own_rejection_scale",
              "own_rejection_scale_shrink":.72,"joint_commit_scale_recovery":1.08,
              "open_loop_factors":list(BIO_OPEN_FACTORS),"fixed_mean_factor":BIO_FIXED_FACTOR,
              "heldout_feedback":False,"production_authority":False}
# Locked R3 open-loop rates, selected before new pool observation.
OPEN_LOOP=(1.5e-6,1.6200000000000002e-6,1.7496000000000004e-6,1.8895680000000005e-6,
           2.040733440000001e-6,2.203992115200001e-6,2.25e-6,2.25e-6)
FIXED_LR=1.9379866944000004e-6
PRIOR=(
    ("49929910050",Path("runtime/hash-crystal-r3d-prior/r2b")),
    ("49931956119",Path("runtime/hash-crystal-r3d-prior/r2c")),
    ("49994554517",Path("runtime/hash-crystal-r3d-prior/r3")),
    ("50001190205",Path("runtime/hash-crystal-r3d-prior/r3b")),
    ("50002822133",Path("runtime/hash-crystal-r3d-prior/r3c")),
)
ROLES=("fresh","replay_fit","protected_held","semantic_held")
SHRINK=.72
EXPAND=1.08
MIN_FACTOR=.25
MAX_FACTOR=1.5
POOL_CAP=64
MIN_POOL=32
MAX_PROPOSALS=2*base.STEPS
HARD_CONTRACT={"pool_cap":POOL_CAP,"minimum_pool":MIN_POOL,"ranking":"most_negative_cosine_of_fresh_gradient_against_real_replay_refs_then_semantic_nll_then_sha256",
               "parent_context_only":True,"heldout_scoring":False,"max_retries_per_row":1,"max_proposals":MAX_PROPOSALS,
               "retry_same_batch_and_rng":True,"synthetic_rows":False,"fit_gate_unchanged":True}

FAILED_PLAN=Path("runtime/hash-crystal-r3d-prior/failed-r3d/plan.json")
PROVENANCE_CONTRACT={"default":"DENY","allowed":["WITNESS_IMPORT_RECEIPT","ROWAN_PIPELINE_RECEIPT","ROWAN_PROVIDER_RECEIPT","ROWAN_COUNCIL_RECEIPT"],"check_all_roles":True,"verify_ranked_pool":True,"github_run_metadata":True,"prior_failed_plan_excluded":True,"no_synthetic":True,"no_unverified_fallback":True}
def failed_plan():
    q=base.sealed(FAILED_PLAN)
    NEED(q["run"]=="50005660267" and q["sha256"]=="bb6be36606a5abec9d0df077502157d7451bafe96c232fc350abd50ecb2b2ce6"
         and q["authority"] is False and base.p.verify(q["split"]),"FAILED_R3D_PLAN_BIND")
    return q

def canonical_digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def hex64(v):
    return isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) is not None

def classify(row):
    """Positive admission only. Actual archived operational observations, not scientific or biological proof."""
    path=row["path"];h=row["sha256"]
    if not path.endswith(".json") or re.search(r"synthetic|simulated|simulation|fixture|mock|toy|benchmark|hypothetical",path,re.I):
        return None
    # Avoid reading arbitrary JSON: allow only established importer families.
    witness=re.fullmatch(r"data/witness_importer/observations/(\d{4}-\d{2}-\d{2})/(\d+)-(\d+)\.json",path)
    health=re.fullmatch(r"data/rowan/health/receipts/ROWAN-PIPELINE-(\d+)-([0-9a-f]{16})\.json",path)
    provider=re.fullmatch(r"data/rowan/receipts/ROWAN-S2-(\d+)-([0-9a-f]{16})\.json",path)
    council=re.fullmatch(r"data/rowan/coordination/receipts/ROWAN-COUNCIL-(\d+)-([0-9a-f]{16})\.json",path)
    if not any((witness,health,provider,council)): return None
    try:
        o=json.loads(row["raw"])
        if not isinstance(o,dict): return None
        if witness:
            c=o["collector"]; seal=o["receipt_sha256"]
            if not (o["schema"]=="janus.external_witness.import_receipt.v1" and c["repository"]=="Hawkar-usls/janus-meta-registry"
                and c["type"]=="TRUSTED_META_REGISTRY_IMPORTER_NOT_EXTERNAL_WITNESS" and str(c["run_id"])==witness[2]
                and str(c["run_attempt"])==witness[3] and re.fullmatch("[0-9a-f]{40}",c["source_commit_sha"])
                and o["observed_at_utc"].startswith(witness[1]+"T") and o["authority"]["scientific_proof"] is False
                and hex64(seal) and canonical_digest({k:v for k,v in o.items() if k!="receipt_sha256"})==seal
                and any(isinstance(v,dict) and isinstance(v.get("last_schedule_run"),dict)
                    and re.fullmatch(r"https://github\.com/Hawkar-usls/[^/]+/actions/runs/\d+",str(v["last_schedule_run"].get("run_url","")))
                    for v in o["observations"].values())): return None
            return {"kind":"WITNESS_IMPORT_RECEIPT","repo":c["repository"],"run_id":int(c["run_id"]),"source_head":c["source_commit_sha"],"attempt":int(c["run_attempt"])}
        if health:
            if not (o["schema_id"]=="janus.rowan.pipeline_integrity_state.v1" and str(o["latest_archived_source_run"])==health[1]
                    and h.startswith(health[2]) and o["science_gates"]["model_production_promotion"] is False
                    and o["archived_receipt_sha256_prefixes"]): return None
            # Match the source archive named by the actual watchdog, not a free-form assertion.
            roots=registry.r.REG/"data/rowan/receipts"
            if not any(hashlib.sha256(f.read_bytes()).hexdigest()[:20] in o["archived_receipt_sha256_prefixes"]
                       for f in roots.glob(f"ROWAN-S2-{health[1]}-*.json") if f.is_file() and not f.is_symlink()): return None
            return {"kind":"ROWAN_PIPELINE_RECEIPT","repo":"Hawkar-usls/Janus","run_id":int(health[1])}
        if provider:
            src=o["source"]
            if not (o["schema_id"]=="janus.meta_registry.rowan_evidence_receipt.v1"
                    and o["method"]=="READ_ONLY_INDEPENDENT_PROVIDER_RECEIPT_REPLAY"
                    and src["repo"]=="Hawkar-usls/Janus" and str(src["run_id"])==provider[1]
                    and src["run_link"]==f"https://github.com/Hawkar-usls/Janus/actions/runs/{provider[1]}"
                    and hex64(src["source_artifact_sha256"]) and canonical_digest(o).startswith(provider[2])
                    and o["cases"] and all(v["provider_state"]=="PROVIDER_RESULT_RETURNED" for v in o["cases"])): return None
            return {"kind":"ROWAN_PROVIDER_RECEIPT","repo":src["repo"],"run_id":int(provider[1])}
        if council:
            src=o["sources"]; seal=o["source_binding_sha256"]
            if not (o["schema_id"]=="janus.meta_registry.rowan_council_provenance.v1"
                    and o["source_kind"]=="INDEPENDENT_CROSS_REPO_READ_ONLY_REPLAY" and str(src["meta_canonical_run"])==council[1]
                    and hex64(seal) and seal.startswith(council[2])
                    and canonical_digest({k:v for k,v in o.items() if k!="source_binding_sha256"})==seal
                    and hex64(src["rowan_source_artifact_sha256"]) and o["authority"]["hypotheses_are_empirical_proof"] is False): return None
            return {"kind":"ROWAN_COUNCIL_RECEIPT","repo":"Hawkar-usls/Janus","run_id":int(council[1])}
    except (KeyError,ValueError,TypeError,AttributeError,OSError):
        return None
    return None

def verify_provenance(rows):
    unique={r["sha256"]:r for r in rows}
    bindings={h:classify(r) for h,r in unique.items()}
    NEED(all(bindings.values()),"R3D_PROVENANCE_DENIED")
    keys=sorted({(v["repo"],v["run_id"]) for v in bindings.values()})
    NEED(len(keys)<=100,"R3D_PROVENANCE_BUDGET")
    def lookup(key):
        repo,rid=key
        v=json.loads(subprocess.check_output(["gh","api",f"repos/{repo}/actions/runs/{rid}"],text=True,timeout=25))
        NEED(v["id"]==rid and v["repository"]["full_name"].casefold()==repo.casefold() and v["status"]=="completed"
             and re.fullmatch("[0-9a-f]{40}",v["head_sha"]),"R3D_PROVENANCE_RUN_BIND")
        return key,{"repo":repo,"run_id":rid,"head_sha":v["head_sha"],"conclusion":v["conclusion"],"run_attempt":v["run_attempt"]}
    with ThreadPoolExecutor(max_workers=4) as executor: evidence=dict(executor.map(lookup,keys))
    out=[]
    for h,v in sorted(bindings.items()):
        e=evidence[(v["repo"],v["run_id"])]
        if v["kind"]=="WITNESS_IMPORT_RECEIPT":
            NEED(e["head_sha"]==v["source_head"] and e["run_attempt"]>=v["attempt"] and e["conclusion"]=="success","R3D_WITNESS_RUN_BIND")
        out.append({"sha256":h,"path":unique[h]["path"],"source":v,"github":e})
    return out

original_protocol=base.protocol
def protocol():
    q=original_protocol()
    cpu={"ATEN_CPU_CAPABILITY":"default","MKL_CBWR":"COMPATIBLE","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    NEED(all(os.environ.get(k)==v for k,v in cpu.items()) and q["design"]["cpu_reproducibility"]=={**cpu,"ranking_relative_tolerance":1e-5,"ranking_absolute_tolerance":1e-6},"R3D_CPU_CONTRACT")
    NEED(q["design"]["paired_arms"]==list(MATCHED)
         and q["design"]["rate_controls"]=={"fixed_high":FIXED_LR,"open_loop":list(OPEN_LOOP),
             "fixed_basis":"arithmetic_mean_of_R3_open_loop_proposal_rates", "heldout_feedback":False}
         and math.isclose(FIXED_LR,sum(OPEN_LOOP)/len(OPEN_LOOP),rel_tol=1e-14)
         and len(OPEN_LOOP)==base.STEPS
         and q["design"]["hard_experience"]==HARD_CONTRACT
         and q["design"]["bioregulator"]==BIO_CONTRACT
         and q["design"]["provenance"]==PROVENANCE_CONTRACT
         and q["design"]["adaptive_policy"]=={"base_lr":base.LR,"initial_factor":1,
             "shrink_on_own_fit_rejection":SHRINK,"expand_on_joint_commit":EXPAND,
             "hold_on_other_arm_rejection":1,"min_factor":MIN_FACTOR,"max_factor":MAX_FACTOR,
             "threshold_adaptive_vs_layout":base.RISK,"heldout_feedback":False}
         and q["design"]["fit_risk"]==base.FIT_RISK
         and q["design"]["retention_risk_each_group"]==base.RISK
         and q["replication_of_run"]==[int(run) for run,_ in PRIOR]
         and q["limits"]["production_authority"] is False,"ARTMONEY_R3D_PROTOCOL")
    return q
base.protocol=protocol
original_validate_plan=base.validate_plan
def validate_plan():
    q=original_validate_plan();p=protocol()
    NEED(all(q[k]==p[k] for k in ("architecture","design","source","initialization")),"R3D_FROZEN_CONTRACT")
    return q
base.validate_plan=validate_plan

def previous():
    evidence=[]
    for run,root in PRIOR:
        plan=base.sealed(root/"plan.json")
        event=base.sealed(root/"event.json")
        NEED(plan["run"]==run and plan["parent"]==base.r2.PARENT
             and base.p.verify(plan["split"]) and event["plan"]==plan["sha256"]
             and event["status"]=="OBSERVED" and event["authority"] is False
             and plan["split"]["source_commit"]!=registry.REGISTRY_COMMIT,
             "PREVIOUS_EVIDENCE_BIND")
        if run=="49994554517":
            exam=base.sealed(root/"exam.json")
            result=base.sealed(root/"result.json")
            NEED(exam["result"]==result["sha256"] and result["plan"]==plan["sha256"]
                 and result["event"]==event["sha256"] and result["authority"] is False
                 and exam["authority"] is False and exam["independent_runner"] is True
                 and exam["paired_comparison"]["learning_rates"][PAIR[1]]==list(OPEN_LOOP),
                 "R3_OPEN_LOOP_SOURCE_BIND")
        if run=="50001190205":
            exam=base.sealed(root/"exam.json")
            result=base.sealed(root/"result.json")
            NEED(exam["result"]==result["sha256"] and result["plan"]==plan["sha256"]
                 and result["event"]==event["sha256"] and exam["authority"] is False
                 and exam["paired_comparison"]["adaptive_equals_open_loop_schedule"] is True,
                 "R3B_CONTROL_EVIDENCE_BIND")
        if run=="50002822133":
            exam=base.sealed(root/"exam.json")
            result=base.sealed(root/"result.json")
            NEED(exam["result"]==result["sha256"] and result["plan"]==plan["sha256"]
                 and result["event"]==event["sha256"] and exam["authority"] is False
                 and exam["independent_runner"] is True
                 and exam["paired_comparison"]["hard_selection_independently_replayed"] is True
                 and exam["paired_comparison"]["adaptive_equals_open_loop_schedule"] is True
                 and exam["paired_comparison"]["joint_rejections"]==0,"R3C_REPLAY_EVIDENCE_BIND")
        evidence.append((plan,event))
    return evidence

def exclusions():
    return {row["sha256"] for plan in [p for p,_ in previous()]+[failed_plan()] for role in ROLES for row in plan["split"][role]}

def excluded_paths():
    return {row["path"] for plan in [p for p,_ in previous()]+[failed_plan()] for role in ROLES for row in plan["split"][role]}

def research_record(path):
    p=path.casefold()
    return any(s in p for s in ("artmoney","artmani","hash-crystal","hash_crystal","bioregulator"))

def eligible_inventory(rows):
    excluded=exclusions();prior_paths=excluded_paths()
    return {h:r for h,r in rows.items() if h not in excluded
            and r["path"] not in prior_paths and not research_record(r["path"]) and classify(r) is not None}

def hard_selection(parent,rows,documents,r1_exam):
    # Reserve replay and held-out rows by existing hash-split rule; never score held-out.
    rows=eligible_inventory(rows)
    print("R3D_REAL_INVENTORY",len(rows),flush=True)
    _,fit,held,facts=r2c.original_plan_next(rows,documents,r1_exam)
    offered={z["sha256"] for z in base.read(Path("janus_model/state/LAST_CORPUS_MANIFEST.json"))["records"] if z["split"]=="train"}
    ctx=parent.config.context_length
    pool=[r for h,r in sorted(rows.items()) if h not in documents and h not in r1_exam and h not in offered
          and int(h[:8],16)%10!=0 and r["fact"] and len(b"".join(r["fact"]))-1<=ctx][:POOL_CAP]
    NEED(len(pool)>=MIN_POOL,"HARD_REAL_POOL_INSUFFICIENT")
    provenance=verify_provenance(pool+fit+held+facts)
    print("R3D_PROVENANCE_VERIFIED",json.dumps({"unique_rows":len(provenance),"families":{kind:sum(x["source"]["kind"]==kind for x in provenance) for kind in PROVENANCE_CONTRACT["allowed"]}},sort_keys=True),flush=True)
    before=digest_state(dict(parent.state_dict()))
    parent.eval()
    named=list(parent.named_parameters())
    refs=base.r3.replay_refs(parent,[base.r2.at(r,0,ctx) for r in fit])
    matrix=torch.stack([torch.cat([ref[k].reshape(-1) for k,_ in named]) for ref in refs])
    norms=matrix.norm(dim=1)
    NEED(bool(torch.isfinite(matrix).all()) and bool((norms>0).all()),"HARD_REPLAY_GRADIENT")
    matrix=matrix/norms[:,None]
    ranked=[]
    for row in pool:
        x,y,_=base.r2.at(row,0,ctx);sx,sy,_=base.r1.fact_pair(row)
        _,raw=parent(x,y);_,sem=parent(sx,sy)
        grads=torch.autograd.grad(.45*raw+.20*sem,[v for _,v in named])
        vec=torch.cat([g.detach().reshape(-1) for g in grads])
        norm=vec.norm()
        NEED(bool(torch.isfinite(vec).all()) and float(norm)>0,"HARD_GRADIENT")
        # A negative dot is a first-order interference proxy, not an observed rejection.
        cos=float((matrix@(vec/norm)).min())
        vals=(cos,float(raw.detach()),float(sem.detach()))
        NEED(all(math.isfinite(v) for v in vals),"HARD_SCORE_FINITE")
        ranked.append({"sha256":row["sha256"],"path":row["path"],"min_cosine":round(cos,7),
                       "raw_nll":round(vals[1],7),"semantic_nll":round(vals[2],7)})
    ranked.sort(key=lambda z:(z["min_cosine"],-z["semantic_nll"],z["sha256"]))
    chosen=[rows[z["sha256"]] for z in ranked[:base.STEPS]]
    NEED(before==digest_state(dict(parent.state_dict())),"PULP_PARENT_CHANGED_BY_SCORER")
    NEED(not ({r["sha256"] for r in chosen+fit}&{r["sha256"] for r in held+facts}),"HARD_SPLIT_LEAK")
    receipt={"schema":"janus.odonto.hard_fit_rank.r1","authority":False,"parent":base.r2.PARENT,
             "registry_commit":registry.REGISTRY_COMMIT,"parent_context":ctx,
             "scoring_contract":HARD_CONTRACT,"provenance_contract":PROVENANCE_CONTRACT,"provenance":provenance,"ranked":ranked,
             "selected":[z["sha256"] for z in ranked[:base.STEPS]],
             "negative_cosine_count":sum(z["min_cosine"]<0 for z in ranked)}
    return (chosen,fit,held,facts),receipt

def freeze():
    base.scope();v=protocol();ledger=base.sealed(base.LEDGER)
    NEED(ledger["production_authority"] is False,"LEDGER_SCOPE")
    rows,_=base.r2.inventory()
    parent,_,_=base.recover_parent()
    groups,receipt=hard_selection(parent,dict(sorted(rows.items())),ledger["documents"],set())
    base.save(base.OUT/"difficulty.json",receipt)
    rd=base.sealed(base.OUT/"difficulty.json")
    split=base.r2.source_plan(*groups)
    base.save(base.OUT/"plan.json",{"schema":"janus.hash.crystal.odonto.r3d.plan","protocol_sha256":base.c.filehash(base.PROTOCOL),
        "parent":base.r2.PARENT,"prior_ledger":ledger["sha256"],"split":split,"architecture":v["architecture"],
        "design":v["design"],"source":v["source"],"initialization":v["initialization"],"difficulty_sha256":rd["sha256"],
        "run":os.environ["GITHUB_RUN_ID"],"code":os.environ["GITHUB_SHA"],"authority":False})
    print("HASH_CRYSTAL_PLAN_FROZEN",base.sealed(base.OUT/"plan.json")["sha256"],flush=True)
    print("ODONTO_HARD_SELECTION",json.dumps({"pool_scored":len(receipt["ranked"]),
           "negative_cosine_count":receipt["negative_cosine_count"],"selected":receipt["ranked"][:base.STEPS],
           "receipt_sha256":rd["sha256"]},sort_keys=True),flush=True)

def distinct_capture():
    user=prior.r2.identity().rsplit(".",1)[0]+".JANUS-CrystalObserverR2B"
    prior.DIAG["identity_verified"]=True
    with socket.create_connection(("pool.nerdminers.org",3333),timeout=8) as sock:
        prior.DIAG["tcp_connected"]=True
        # Historical BUZZ sends both JSON-RPC messages immediately via println.
        requests=[{"id":1,"method":"mining.subscribe","params":["NerdMinerV2/JANUS-CrystalObserverR2B"]},
                  {"id":2,"method":"mining.authorize","params":[user,"x"]}]
        NEED([m["method"] for m in requests]==["mining.subscribe","mining.authorize"],"WIRE")
        sock.sendall(b"".join(json.dumps(m,separators=(",",":")).encode()+b"\r\n" for m in requests))
        prior.DIAG["wire_messages_sent"]=2
        deadline=time.monotonic()+180;buf=b"";notify=None;count=0;excluded={e['source_hash'] for _,e in previous()};prior.DIAG['duplicate_notifies']=0
        while time.monotonic()<deadline and count<256:
            sock.settimeout(max(.1,min(5,deadline-time.monotonic())))
            try:part=sock.recv(8192)
            except socket.timeout:continue
            if not part:raise ValueError("SOCKET_CLOSED")
            buf+=part;NEED(len(buf)<=256*1024,"STRATUM_BOUND")
            while b"\n" in buf:
                line,buf=buf.split(b"\n",1);count+=1;NEED(count<=256,"STRATUM_COUNT")
                obj=json.loads(line)
                if not isinstance(obj,dict):continue
                if obj.get("id")==1:
                    NEED(obj.get("error") is None and isinstance(obj.get("result"),list),"SUBSCRIBE_REJECTED")
                    prior.DIAG["subscription_accepted"]=True
                elif obj.get("id")==2:
                    NEED(obj.get("error") is None and obj.get("result") is True,"AUTHORIZE_REJECTED")
                    prior.DIAG["authorization_accepted"]=True
                elif obj.get("method")=="mining.set_difficulty":
                    params=obj.get("params")
                    if isinstance(params,list) and params and isinstance(params[0],(int,float)) and not isinstance(params[0],bool):
                        prior.DIAG["difficulty_server"]=params[0]
                elif obj.get("method")=="mining.notify" and notify is None:
                    prior.DIAG["notify_seen"]=True
                    j=obj.get("params");NEED(isinstance(j,list) and 9<=len(j)<=12,"NOTIFY_LENGTH")
                    candidate=prior.r2.job(j[:9],line)
                    if candidate["source_hash"] in excluded:
                        prior.DIAG["duplicate_notifies"]+=1
                    else:
                        notify=candidate
                if prior.DIAG["subscription_accepted"] and prior.DIAG["authorization_accepted"] and notify is not None:
                    return {**notify,**prior.DIAG,"worker_suffix":"JANUS-CrystalObserverR2B","identity_verified_against_buzz_and_zim":True}
        raise ValueError("DUPLICATE_EVENT" if prior.DIAG["duplicate_notifies"] else "NO_AUTHORIZED_NOTIFY")
prior.capture=distinct_capture

# All four matched arms use exactly R2C's ARTMANI_LAYOUT seed.
def paired_seed(arm,event,name,tensor):
    return r2c.layout_seed(PAIR[0] if arm in MATCHED else arm,event,name,tensor)
base.seed_tensor=paired_seed

def digest_state(obj):
    tree,raw=base.p.pack(obj)
    return base.p.digest(base.p.canonical({"tree":tree,"tensor_bytes":base.p.digest(raw)}))

def initial_match(children,opts,migration):
    signatures={a:{"model":digest_state(dict(children[a].state_dict())),
                   "optimizer":digest_state(opts[a].state_dict()),
                   "new_rows":base.p.digest(base.p.canonical(migration[a]["initialized"]))}
                for a in base.ARMS}
    NEED(all(signatures[a]==signatures[MATCHED[0]] for a in MATCHED),"MATCHED_INIT_DIGEST")
    NEED(all(torch.equal(v,children[a].state_dict()[k]) for a in MATCHED[1:]
             for k,v in children[MATCHED[0]].state_dict().items()),"MATCHED_MODEL_EXACT")
    NEED(len({s["model"] for s in signatures.values()})==len(base.ARMS)-len(MATCHED)+1,"ONLY_DECLARED_MATCHED_IDENTICAL")
    receipt={"matched_group":list(MATCHED),"exact_model_and_adamw":True,"signatures":signatures,
             "optimizer_lr_before_policy":base.LR,"first_proposal_lr":{a:proposed_lr(a,1,{},[]) for a in MATCHED},"shared_proposal_rng":True}
    print("ARTMONEY_R3D_MATCHED_INITIALIZATION",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
base.initial_match=initial_match

def bio_policy(history,exposure):
    # Replay from immutable history before every proposal. Use only jointly committed,
    # comparable replay-fit losses, never heldout metrics or cross-example NLL.
    entropy=ENTROPY_INITIAL; best=None; reference=None; stale=0; scale=1.; trace=[]
    NEED(len(history)==len(exposure),"BIO_HISTORY_LENGTH")
    for entry,tx in zip(history,exposure):
        signal=None; action="PEER_HOLD"
        if not entry["fit_accepted"]:
            scale=max(.25,scale*SHRINK); action="SURVIVE_SHRINK"
        elif tx["joint_accepted"]:
            scale=min(1.,scale*EXPAND)
            mean=sum(float(x) for x in entry["fit"]["fit"])/len(entry["fit"]["fit"])
            NEED(math.isfinite(mean),"BIO_FIT_FINITE")
            if reference is None:
                action="REFERENCE"
            else:
                signal=(reference-mean)/(entry["lr"]/base.LR)
                NEED(math.isfinite(signal) and signal>=-1e-12,"BIO_SCORE")
                if best is None or signal>best:
                    best=signal; stale=0; entropy=max(ENTROPY_FLOOR,entropy-ENTROPY_DECREMENT)
                    action="CRYSTALLIZE_RESEARCH"
                else:
                    stale+=1; action="STABLE_NO_CHAOS"
            reference=mean
        rate=base.LR*max(MIN_FACTOR,min(1.,(.5+5.*entropy)*scale))
        trace.append({"proposal":tx["proposal"],"action":action,"score":signal,
                      "best":best,"entropy":entropy,"stagnation":stale,"rejection_scale":scale,
                      "next_lr":rate,"joint_commit":tx["joint_accepted"]})
    return {"next_lr":trace[-1]["next_lr"] if trace else base.LR,"trace":trace}

def proposed_lr(arm,i,hist,exposure):
    if arm==BIO:
        return bio_policy(hist.get(arm,[])[:i-1],exposure[:i-1])["next_lr"]
    if arm==BIO_RAMP:
        return base.LR*BIO_OPEN_FACTORS[min(i,len(BIO_OPEN_FACTORS))-1]
    if arm==BIO_MEAN:
        return base.LR*BIO_FIXED_FACTOR
    if arm==FIXED:
        return FIXED_LR
    if arm==RAMP:
        return OPEN_LOOP[min(i,len(OPEN_LOOP))-1]
    if arm!=PAIR[1] or i==1:
        return base.LR
    previous_step=hist[arm][i-2]
    previous_joint=exposure[i-2]["joint_accepted"]
    # Only own previous fit assessment and actual joint commit are input.
    factor=SHRINK if not previous_step["fit_accepted"] else EXPAND if previous_joint else 1.0
    return min(base.LR*MAX_FACTOR,max(base.LR*MIN_FACTOR,previous_step["lr"]*factor))
base.proposed_lr=proposed_lr

# Odonto lifecycle: immutable PULP, transient branch, DENTIN commit or EXIT rollback.
def proposal_rows(fresh,exposure):
    for row in fresh:
        yield row
        if not exposure[-1]["joint_accepted"]:
            yield row
base.proposal_rows=proposal_rows
base.proposal_limit=lambda:MAX_PROPOSALS

def proposal_slot(i,row,exposure):
    if not exposure:
        return 1
    last=exposure[-1]
    return last["odonto"]["slot"] if last["fresh"]["source_sha256"]==row["sha256"] else last["odonto"]["slot"]+1
base.proposal_slot=proposal_slot

def pulp_digest(q,event):
    return base.SHA(base.p.canonical({"parent":base.r2.PARENT,"plan":q["sha256"],"event":event["sha256"]}))

def state_sig(model,optimizer):
    return {"model":digest_state(dict(model)),"optimizer":digest_state(optimizer)}

def tubule_digest(pulp,arm,i,slot,bh,before,previous):
    return base.SHA(base.p.canonical({"pulp":pulp,"arm":arm,"proposal":i,"slot":slot,"batch":bh,
                                      "before":before,"previous_tubule":previous}))

def transaction_metadata(q,event,i,slot,row,bh,snapshots,children,opts,results,joint,exposure):
    pulp=pulp_digest(q,event);last=exposure[-1]["odonto"] if exposure else None
    retry=bool(last and last["slot"]==slot)
    branches={}
    for arm in base.ARMS:
        prior=last["branches"][arm] if last else None
        before=state_sig(*snapshots[arm])
        after=state_sig(children[arm].state_dict(),opts[arm].state_dict())
        NEED(prior is None or before==prior["after"],"ODONTO_LINEAGE")
        NEED(joint or before==after,"ODONTO_ROLLBACK_NOT_EXACT")
        if joint:
            NEED(before["model"]!=after["model"],"ODONTO_NO_GROWTH")
        branches[arm]={"tubule":tubule_digest(pulp,arm,i,slot,bh,before,prior["tubule"] if prior else None),
            "previous_tubule":prior["tubule"] if prior else None,"before":before,"after":after,
            "vitality":bool(results[arm]["accepted"]),
            "exit":"DENTIN_COMMITTED" if joint else "CONFLICT_ROLLBACK" if not results[arm]["accepted"] else "PEER_ROLLBACK",
            "regenerated_from":prior["tubule"] if retry else None}
    return {"odonto":{"pulp":pulp,"slot":slot,"attempt":2 if retry else 1,"branches":branches}}
base.transaction_metadata=transaction_metadata

def validate_exposure(exposure):
    NEED(base.STEPS<=len(exposure)<=MAX_PROPOSALS,"ODONTO_PROPOSAL_BUDGET")
    j=0;last=None
    for slot in range(1,base.STEPS+1):
        NEED(j<len(exposure),"ODONTO_SLOT_MISSING")
        first=exposure[j];NEED(first["odonto"]["slot"]==slot and first["odonto"]["attempt"]==1,"ODONTO_SLOT_ORDER")
        j+=1
        if not first["joint_accepted"]:
            NEED(j<len(exposure),"ODONTO_RETRY_MISSING")
            retry=exposure[j]
            NEED(retry["odonto"]["slot"]==slot and retry["odonto"]["attempt"]==2
                 and retry["batch_sha256"]==first["batch_sha256"]
                 and retry["fresh"]==first["fresh"] and retry["replay"]==first["replay"]
                 and retry["semantic"]==first["semantic"],"ODONTO_RETRY_BATCH_BIND")
            j+=1
    NEED(j==len(exposure),"ODONTO_EXTRA_PROPOSALS")
    for i,entry in enumerate(exposure,1):
        o=entry["odonto"];NEED(entry["proposal"]==i and set(o["branches"])==set(base.ARMS)
            and entry["joint_accepted"]==all(entry["individual_fit"].values()),"ODONTO_EXPOSURE_BIND")
        for arm,b in o["branches"].items():
            prev=last["branches"][arm] if last else None
            prev_id=prev["tubule"] if prev else None
            NEED(b["previous_tubule"]==prev_id and (prev is None or b["before"]==prev["after"])
                 and b["tubule"]==tubule_digest(o["pulp"],arm,i,o["slot"],entry["batch_sha256"],b["before"],prev_id)
                 and b["vitality"]==entry["individual_fit"][arm]
                 and b["exit"]==("DENTIN_COMMITTED" if entry["joint_accepted"] else "CONFLICT_ROLLBACK" if not b["vitality"] else "PEER_ROLLBACK")
                 and b["regenerated_from"]==(prev_id if o["attempt"]==2 else None)
                 and (entry["joint_accepted"] or b["before"]==b["after"]),"ODONTO_TUBULE_WITNESS")
        last=o
base.validate_exposure=validate_exposure

def independent_initial_check(q,event,result,parent,old_opt,g,fit):
    # Independent recreation from original G66, recorded event, and frozen plan.
    NEED(event["source_hash"] not in {e["source_hash"] for _,e in previous()},"REPEATED_EVENT_EXAM")
    excluded=exclusions()
    prior_paths=excluded_paths()
    NEED(all(r["sha256"] not in excluded and r["path"] not in prior_paths
             and not research_record(r["path"]) for role in ROLES for r in q["split"][role]),"REPEATED_DOCUMENT_EXAM")
    # Re-score only the same training-only pool, using original parent. No held-out loss queried.
    rd=base.sealed(base.OUT/"difficulty.json")
    NEED(rd["sha256"]==q["difficulty_sha256"] and rd["authority"] is False,"ODONTO_DIFFICULTY_BIND")
    ledger=base.sealed(base.LEDGER)
    NEED(ledger["sha256"]==q["prior_ledger"],"ODONTO_LEDGER_BIND")
    rows,_=base.r2.inventory()
    groups,replayed=hard_selection(parent,dict(sorted(rows.items())),ledger["documents"],set())
    NEED(base.r2.source_plan(*groups)==q["split"] and rd["selected"]==replayed["selected"]
         and len(rd["ranked"])==len(replayed["ranked"]) and rd["provenance_contract"]==PROVENANCE_CONTRACT
         and rd["provenance"]==replayed["provenance"],"ODONTO_DIFFICULTY_REPLAY")
    old_scores={r["sha256"]:r for r in rd["ranked"]}
    NEED(set(old_scores)=={r["sha256"] for r in replayed["ranked"]},"ODONTO_DIFFICULTY_POOL")
    drifts=[]
    for r in replayed["ranked"]:
        old=old_scores[r["sha256"]]
        for k in ("min_cosine","raw_nll","semantic_nll"):
            if old["path"]!=r["path"] or not math.isclose(old[k],r[k],rel_tol=1e-5,abs_tol=1e-6):
                drifts.append({"sha256":r["sha256"],"path":r["path"],"field":k,"original":old[k],"replay":r[k]})
    print("R3D_DIFFICULTY_REPLAY",json.dumps({"scores_checked":len(replayed["ranked"])*3,"drifts":drifts,"exam_runtime":base.c.fingerprint()},sort_keys=True),flush=True)
    NEED(not drifts,"ODONTO_DIFFICULTY_DRIFT")
    for z in result["exposure"]:
        NEED(z["odonto"]["pulp"]==pulp_digest(q,event)
             and z["fresh"]["source_sha256"]==rd["selected"][z["odonto"]["slot"]-1],"ODONTO_PULP_BIND")
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    probe=base.r2.at(fit[0],0,parent.config.context_length)[0]
    children={};opts={};migration={}
    for arm in base.ARMS:
        children[arm],opts[arm],migration[arm]=base.init_arm(arm,event,parent,old_opt,probe,cfg)
    recreated=initial_match(children,opts,migration)
    NEED(recreated==result["initialization_receipt"],"INDEPENDENT_INITIALIZATION_REPLAY")
    histories={a:result["arms"][a]["fit_history"] for a in base.ARMS}
    for a in base.ARMS:
        sig=recreated["signatures"][a]
        NEED(result["exposure"][0]["odonto"]["branches"][a]["before"]=={"model":sig["model"],"optimizer":sig["optimizer"]},"ODONTO_INITIAL_DENTIN_BIND")
    accepted=result["accepted_updates_per_arm"]
    final_digests={}
    for arm in base.ARMS:
        NEED(len(histories[arm])==len(result["exposure"]),"LR_HISTORY_LENGTH")
        for i,step in enumerate(histories[arm],1):
            expected=proposed_lr(arm,i,histories,result["exposure"])
            NEED(math.isclose(step["lr"],expected,rel_tol=1e-14,abs_tol=0)
                 and step["fit_accepted"]==result["exposure"][i-1]["individual_fit"][arm],"ADAPTIVE_POLICY_REPLAY")
        row=result["arms"][arm]
        root=base.OUT/arm
        if accepted:
            ident=base.read(root/"continuity/latest.json")["manifest"]["identity"]
            rec=base.sealed(root/"continuity/latest-receipt.json")
            NEED(rec==row["continuity"] and ident["arm"]==arm and ident["plan"]==q["sha256"]
                 and ident["parent"]==base.r2.PARENT and ident["train"]==base.SHA(base.p.canonical(result["exposure"]))
                 and ident["optimizer_step_offset"]==24 and ident["steps"]==accepted,"CONTINUITY_BIND")
            state,manifest=base.c.read(root/"continuity",ident,rec["manifest_sha256"])
            checkpoint,_=base.n.load_checkpoint(root/"candidate.pt",expected_sha256=row["checkpoint_sha256"])
            NEED(manifest["step"]==accepted and manifest["payload_sha256"]==rec["payload_sha256"]
                 and set(checkpoint.state_dict())==set(state["model"])
                 and all(torch.equal(v,state["model"][k]) for k,v in checkpoint.state_dict().items())
                 and all(v["step"].item()==24+accepted for v in state["optimizer"]["state"].values())
                 and state["optimizer"]["param_groups"][0]["lr"]==ident["lr"],"CONTINUITY_STATE")
            final_digests[arm]=state_sig(state["model"],state["optimizer"])
            NEED(final_digests[arm]==result["exposure"][-1]["odonto"]["branches"][arm]["after"],"ODONTO_FINAL_DENTIN_BIND")
    # Baseline, adaptive and ramp start with the same rate; fixed-high differs at step one.
    first=histories[PAIR[0]][0]
    NEED(all(first["fit_accepted"]==histories[a][0]["fit_accepted"]
             and first["loss"]==histories[a][0]["loss"] and first["fit"]==histories[a][0]["fit"]
             for a in (PAIR[1],RAMP,BIO,BIO_RAMP)),"FIRST_MATCHED_STEP_NOT_IDENTICAL")
    rates={a:[z["lr"] for z in histories[a]] for a in MATCHED}
    schedule_same=all(math.isclose(a,b,rel_tol=1e-14,abs_tol=0) for a,b in zip(rates[PAIR[1]],rates[RAMP]))
    # Only require exact final state when executed LR lists are literally identical.
    exact_same=rates[PAIR[1]]==rates[RAMP]
    if accepted and exact_same:
        NEED(final_digests[PAIR[1]]==final_digests[RAMP],"IDENTICAL_EXECUTION_DIVERGED")
    bio_trace=bio_policy(histories[BIO],result["exposure"])["trace"]
    bio_exact_same=rates[BIO]==rates[BIO_RAMP]
    if accepted and bio_exact_same:
        NEED(final_digests[BIO]==final_digests[BIO_RAMP],"BIO_IDENTICAL_EXECUTION_DIVERGED")
    own_rejections=sum(not z["fit_accepted"] for z in histories[PAIR[1]])
    shrink_reactions=sum(histories[PAIR[1]][i-1]["fit_accepted"] is False and histories[PAIR[1]][i]["lr"]<histories[PAIR[1]][i-1]["lr"] for i in range(1,len(histories[PAIR[1]])))
    retries=[z for z in result["exposure"] if z["odonto"]["attempt"]==2]
    return {"initialization_recreated":True,"policy_schedule_replayed":True,
            "hard_pool_scored":len(rd["ranked"]),"hard_pool_negative_cosine_count":rd["negative_cosine_count"],
            "hard_selection_independently_replayed":True,"odonto_lineage_verified":True,
            "joint_rejections":sum(not z["joint_accepted"] for z in result["exposure"]),
            "same_batch_retries":len(retries),"recovered_rows":sum(z["joint_accepted"] for z in retries),
            "adaptive_own_fit_rejections":own_rejections,"adaptive_shrink_reactions":shrink_reactions,
            "first_proposal_identical_for_same_lr":True,"continuity_states_checked":len(base.ARMS) if accepted else 0,
            "distinct_prior_runs":[run for run,_ in PRIOR],"learning_rates":rates,
            "accepted_lr_sums":{a:sum(lr for lr,z in zip(rates[a],result["exposure"]) if z["joint_accepted"]) for a in MATCHED},
            "adaptive_equals_open_loop_schedule":schedule_same,
            "exactly_same_schedule_final_state_equal":bool(accepted and exact_same and final_digests[PAIR[1]]==final_digests[RAMP]) if accepted and exact_same else None,
            "final_state_digests":final_digests,
             "bioregulator_trace":bio_trace,
             "bioregulator_matches_open_loop_exactly":bio_exact_same,
             "bio_exact_schedule_final_state_equal":bool(accepted and bio_exact_same and final_digests[BIO]==final_digests[BIO_RAMP]) if accepted and bio_exact_same else None}
base.independent_initial_check=independent_initial_check

def comparison(result,outcomes,initial_check):
    adaptive=outcomes[BIO]
    controls=tuple(a for a in MATCHED if a!=BIO)
    deltas={a:adaptive["semantic_nll_gain"]-outcomes[a]["semantic_nll_gain"] for a in controls}
    retain=all(outcomes[a]["retention_pass"] for a in MATCHED)
    rates=initial_check["learning_rates"];trace=initial_check["bioregulator_trace"]
    switched=any(not math.isclose(a,b,rel_tol=1e-14,abs_tol=0) for a,b in zip(rates[BIO],rates[BIO_RAMP]))
    stable=any(z["action"]=="STABLE_NO_CHAOS" for z in trace)
    crystallize=sum(z["action"]=="CRYSTALLIZE_RESEARCH" for z in trace)
    threshold=base.RISK
    positive=bool(result["accepted_updates_per_arm"] and switched and stable and crystallize and retain
                  and all(delta>=threshold for delta in deltas.values()))
    return {**initial_check,"semantic_gain_delta_bio_minus":deltas,"all_matched_retention_pass":retain,
            "predeclared_effect_threshold":threshold,"bio_distinct_from_open_loop":switched,
            "bio_stability_hold_exercised":stable,"bio_crystallize_count":crystallize,
            "odonto_terminal":"RESEARCH_DENTIN__FORMAL_MAAT_AND_CUSTODY_HOLD",
            "nll_effect_screen":positive,"single_event_positive_screen":bool(positive and adaptive["functional_acquisition_pass"]),
            "replication_required":True,"production_authority":False}
base.independent_comparison=comparison

def exam():
    base.exam()
    result=base.sealed(base.OUT/"exam.json")
    if "paired_comparison" in result:
        print("ARTMONEY_R3D_MATCHED_EXAM",json.dumps(result["paired_comparison"],sort_keys=True),flush=True)

if __name__=="__main__":
    {"freeze":freeze,"observe":prior.observe,"train":base.train,"exam":exam}[sys.argv[1]]()
