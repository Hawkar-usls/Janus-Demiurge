"""R2.9A: bounded counterfactual probes of three original JANUS components.
Authored boundary cases, actual measured executions. Not historic incident data.
No source modification, external code execution, or production admission.
"""
import argparse, copy, hashlib, json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from restored import hrain_event_outbox as outbox
from restored import archivist_memory_graph_projector as archivist
from restored import dream_bus_router as dream
from janus_model.extensions import temporal_address as nimb
from daddy_keymaster import broker

PINS={"restored/hrain_event_outbox.py":"075e9b484392d73ed4084340b0921131d951f711",
"restored/archivist_memory_graph_projector.py":"32e13e8fe6366ef3095959acc97c76bd181927ac",
"restored/dream_bus_router.py":"fe450db4e031cc5ea7ec8f6c7c449e28ad13ff3e"}
def req(ok,msg):
    if not ok: raise ValueError(msg)
def blob(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+bytes([0])+b).hexdigest()
def probe(fn):
    try: return bool(fn())
    except (ValueError,TypeError,OverflowError): return False

def run_cases():
    rows=[]
    def compare(module,attr,wrapper,family,source,cases):
        original=getattr(module,attr)
        before=[probe(fn) for _,_,fn in cases]
        with patch.object(module,attr,wrapper(original)):
            after=[probe(fn) for _,_,fn in cases]
        req(getattr(module,attr) is original,"ROLLBACK_IDENTITY")
        back=[probe(fn) for _,_,fn in cases]
        req(back==before,"ROLLBACK_BEHAVIOR")
        for i,((label,kind,_),b,a) in enumerate(zip(cases,before,after)):
            rows.append(nimb.seal({"family":family,"target":module.__name__+"."+attr,
                "source_blob":PINS[source],"case":label,"case_kind":kind,"baseline":b,"patched":a,
                "effect":int(a)-int(b),"regression":b and not a,"rollback_exact":True,
                "scope":"AUTHORED_BOUNDARY_CASE_REAL_COMPONENT_EXECUTION",
                "partition":"R29A_EXPLORATION_NOT_BLIND_HOLDOUT"}))
    def window_wrapper(fn):
        def bounded(path,*,max_cycle_events=64):
            result=fn(path,max_cycle_events=max_cycle_events)
            return [r for r in result if r["critical"]] if int(max_cycle_events)<=0 else result
        return bounded
    def window_case(n,limit):
        def check():
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/"events.jsonl"
                outbox.append(p,{"type":"record","cycle":0})
                for i in range(n): outbox.append(p,{"type":"cycle","cycle":i+1})
                before=p.read_bytes()
                got=outbox.active_window(p,max_cycle_events=limit)
                ids=[r["payload"]["cycle"] for r in got]
                expected=[0]+list(range(max(1,n-max(0,limit)+1),n+1))
                return ids==expected and p.read_bytes()==before and outbox.verify(p)["valid"]
        return check
    cases=[(f"n{n}-limit{limit}","boundary" if limit<=0 else "retention",window_case(n,limit)) for n in (2,3,5,8) for limit in (0,-1,1,3)]
    compare(outbox,"active_window",window_wrapper,"zero_slice_budget","restored/hrain_event_outbox.py",cases)
    def checkpoint_wrapper(fn):
        def bounded(ids):
            # Python isdigit() accepts superscripts that int() cannot parse.
            # Preserve original behavior for normal decimal IDs; classify invalid
            # spellings as ignored instead of allowing a single row to abort.
            ids=list(ids)
            clean=[]; invalid=[]
            for value in ids:
                s=str(value)
                if s.startswith("MEM_") and s[4:].isdigit():
                    try: int(s[4:])
                    except ValueError:
                        invalid.append(s);continue
                clean.append(value)
            result=fn(clean)
            if invalid:
                result["ignored_node_ids"]=sorted(set(result["ignored_node_ids"]+invalid))
                result.pop("checkpoint_sha256")
                result["checkpoint_sha256"]=hashlib.sha256(archivist._canon(result)).hexdigest()
            return result
        return bounded
    def checkpoint_case(n,suffix,bad):
        def check():
            r=archivist.derive_checkpoint([f"MEM_{n}","MEM_"+suffix])
            valid=max(n,int(suffix)) if not bad else n
            h=r["checkpoint_sha256"]; body={k:v for k,v in r.items() if k!="checkpoint_sha256"}
            return r["checkpoint_max_memory_id"]==valid and (not bad or "MEM_"+suffix in r["ignored_node_ids"]) and hashlib.sha256(archivist._canon(body)).hexdigest()==h
        return check
    cases=[(f"n{n}-id{i}","boundary" if bad else "retention",checkpoint_case(n,s,bad)) for n in (3,17,29,41) for i,(s,bad) in enumerate((("²",True),("³",True),("002",False),("19",False)))]
    compare(archivist,"derive_checkpoint",checkpoint_wrapper,"numeric_identifier_parse","restored/archivist_memory_graph_projector.py",cases)
    def snapshot_wrapper(fn):
        def snapshot(event,source="unknown"):
            return fn(copy.deepcopy(event),source)
        return snapshot
    def snapshot_case(n,mutate):
        def check():
            payload={"type":"dream","values":[{"x":n}]}
            env=dream.normalize_event(payload,"r29")
            if mutate: payload["values"][0]["x"]+=1
            identity={"source":env["source"],"observed_type":env["observed_type"],"payload":env["payload"]}
            return env["payload"]["values"][0]["x"]==n and hashlib.sha256(dream._canonical(identity)).hexdigest()==env["event_id"] and env["lane"]=="MEMORY"
        return check
    cases=[(f"n{n}-mutate{m}","boundary" if m else "retention",snapshot_case(n,m)) for n in range(8) for m in (False,True)]
    compare(dream,"normalize_event",snapshot_wrapper,"mutable_payload_alias","restored/dream_bus_router.py",cases)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    req(all(blob(ROOT/k)==v for k,v in PINS.items()),"SOURCE_DRIFT")
    policy=broker.check_policy(broker.load(ROOT/"daddy_keymaster/POLICY.json"))
    req(policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True,"KEY_POLICY")
    rows=run_cases()
    groups={}
    for r in rows:
        g=groups.setdefault(r["family"],{"baseline":0,"patched":0,"total":0,"regressions":0,"positive":0})
        g["baseline"]+=r["baseline"];g["patched"]+=r["patched"];g["total"]+=1;g["regressions"]+=r["regression"];g["positive"]+=r["effect"]>0
    ledger=nimb.Ledger()
    ledger.append("GENESIS","r29a-measured-pairs",{"parents":[],"checkpoint_sha256":nimb.digest(PINS),"evidence_sha256":nimb.digest(rows),"outcome":"OBSERVED"})
    req(nimb.Ledger(ledger.events).tip==ledger.tip,"NIMB_REPLAY")
    summary={"status":"EXPLORATION_PASS" if all(g["positive"]>0 and not g["regressions"] and g["patched"]==g["total"] for g in groups.values()) else "EXPLORATION_HOLD",
      "families":len(groups),"pairs":len(rows),"groups":groups,"nimb_replay":True,
      "new_training_rows_admitted":0,"production_admission":False,"gs_delta":0,"paid_calls":0,
      "limitations":["Authored probes on genuine components, not historical incidents.","Repairs are scoped wrappers, not generalized MonkeyPatcher selection.","All results are exploration; independent blind families and cost measurements remain absent.","No AGAPE neural training, independent EGO SNAP or permanent archive."]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_bytes(nimb.canonical(nimb.seal({"summary":summary,"pairs":rows,"journal":ledger.events}))+b"\n")
    print("R29A_RESULT "+json.dumps(summary,sort_keys=True))
if __name__=="__main__":main()
