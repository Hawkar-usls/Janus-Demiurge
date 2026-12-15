"""ANARCHY R1.1: transactional shadow journal; no external actuator authority.
The verifier is an injected trust-boundary adapter, never a producer boolean.
No production BEACON verifier or KEY reservation is configured here.
"""
import hashlib
import json
import sqlite3
from anarchy_r1_shadow import Observation, Snapshot, STATES, evaluate

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def pack(s):
    return dict(tick=s.tick, debt=s.debt, unrest=dict(s.unrest),
                receipts=sorted(s.receipts), critical_ticks=dict(s.critical_ticks))

def unpack(d):
    return Snapshot(d["tick"], d["debt"], d["unrest"],
                    frozenset(d["receipts"]), d["critical_ticks"])

class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY, parent TEXT NOT NULL, body TEXT NOT NULL, hash TEXT NOT NULL UNIQUE)")
        self.db.execute("CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON history BEGIN SELECT RAISE(ABORT,'append only'); END")
        self.db.execute("CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON history BEGIN SELECT RAISE(ABORT,'append only'); END")

    def read(self):
        parent, state, evidence = "GENESIS", Snapshot(), {}
        for seq, p, raw, h in self.db.execute("SELECT seq,parent,body,hash FROM history ORDER BY seq"):
            body = json.loads(raw)
            if p != parent or h != digest([seq,p,body]) or seq != state.tick+1:
                raise ValueError("journal integrity failure")
            state, evidence, parent = unpack(body["snapshot"]), body["evidence"], h
        return parent, state, evidence

    def step(self, expected_head, now, envelopes, verifier, organs, dependencies=None,
             freshness_seconds=3600, critical_threshold=3, collapse_threshold=14):
        """now is trusted caller time, verifier(payload, proof) authenticates
        source and organ authority. Unknown or stale input cannot alter debt.
        Epochs are observation batches, not elapsed physical time.
        """
        if type(now) is not int or type(freshness_seconds) is not int or freshness_seconds <= 0:
            raise ValueError("invalid clock policy")
        organs = set(organs)
        if not organs:
            raise ValueError("explicit organ inventory required")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            head, state, evidence = self.read()
            if head != expected_head:
                raise ValueError("CAS conflict")
            last = self.db.execute("SELECT body FROM history ORDER BY seq DESC LIMIT 1").fetchone()
            if last and now <= json.loads(last[0])["now"]:
                raise ValueError("nonmonotonic epoch clock")
            accepted, rejected, grouped = [], [], {}
            for envelope in envelopes:
                payload = envelope.get("payload")
                if not isinstance(payload, dict):
                    rejected.append("MALFORMED"); continue
                organ, status = payload.get("organ"), payload.get("state")
                event, source, ts = payload.get("event_id"), payload.get("source"), payload.get("observed_at")
                if (organ not in organs or status not in STATES or type(ts) is not int
                    or not isinstance(event,str) or not event or not isinstance(source,str) or not source):
                    rejected.append("INVALID"); continue
                if not 0 <= now-ts <= freshness_seconds:
                    rejected.append("STALE_OR_FUTURE"); continue
                # The external verifier must verify these exact canonical bytes
                # and scope; proof bytes and signing credentials are not logged.
                try:
                    valid = verifier(canonical(payload).encode(), envelope.get("proof")) is True
                except Exception:
                    valid = False
                if not valid:
                    rejected.append("UNAUTHENTICATED"); continue
                key = digest([source,event])
                if key in evidence:
                    rejected.append("REPLAY"); continue
                grouped.setdefault(organ, []).append((key,payload))
            observations = []
            # Ambiguous or conflicting reports remain unknown, not majority votes.
            for organ in sorted(organs):
                items = grouped.get(organ,[])
                if len(items) != 1:
                    if items: rejected.append("AMBIGUOUS")
                    continue
                key,payload = items[0]
                if key in evidence:
                    rejected.append("REPLAY"); continue
                if payload["state"] == "RECOVERED":
                    ref = payload.get("resolves")
                    prior = evidence.get(ref) if isinstance(ref,str) else None
                    if not prior or prior["organ"] != organ or prior["state"] not in {"IMPAIRED","CRITICAL"} or prior.get("resolved") or prior["observed_at"] >= payload["observed_at"]:
                        rejected.append("UNBOUND_RECOVERY"); continue
                if any(p["organ"] == organ and p["observed_at"] >= payload["observed_at"] for p in evidence.values()):
                    rejected.append("OUT_OF_ORDER"); continue
                if payload["state"] == "RECOVERED":
                    prior["resolved"] = True
                evidence[key] = {k:payload[k] for k in ("organ","state","observed_at","source")}
                accepted.append(key)
                observations.append(Observation(organ,payload["state"],key,True))
            # Include every registered organ even if currently unobserved.
            dep = {o: list((dependencies or {}).get(o,[])) for o in organs}
            new, report = evaluate(state,state.tick+1,observations,
                dependencies=dep,free_budget=0,critical_threshold=critical_threshold,
                collapse_threshold=collapse_threshold)
            report.update(schema="janus.anarchy.shadow.v1.1", rejected=rejected,
                accepted_evidence=accepted, forecast_basis="conditional epochs only; not calibrated time",
                coverage=len(accepted)/len(organs), budget_authority="NONE",
                quarantine_proposals=[], repair_candidates=[],
                rubicon_requests=[{"organ":o,"action":"DIAGNOSE_ROOT_CAUSE",
                    "mode":"ADVISORY_ONLY","authority":False} for o in report["critical"]],
                nimb="LOCAL_SQLITE_REFERENCE_ONLY",
                admission="HOLD", paid_calls=0, external_effects=0, gs_delta=0)
            body = dict(now=now,snapshot=pack(new),evidence=evidence,report=report)
            h = digest([new.tick,head,body])
            self.db.execute("INSERT INTO history VALUES (?,?,?,?)",(new.tick,head,canonical(body),h))
            self.db.execute("COMMIT")
            return h,report
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

def self_test():
    import tempfile
    from pathlib import Path
    import hmac
    key = b"synthetic-fixture-not-a-production-key"
    def sign(p):
        return hmac.new(key,canonical(p).encode(),"sha256").hexdigest()
    def verify(raw,proof):
        return isinstance(proof,str) and hmac.compare_digest(hmac.new(key,raw,"sha256").hexdigest(),proof)
    def env(event,state,ts,**kw):
        p=dict(organ="A",source="test",event_id=event,state=state,observed_at=ts,**kw)
        return dict(payload=p,proof=sign(p))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"journal.sqlite"
        j=Journal(path)
        head,r=j.step("GENESIS",100,[env("f","FLOW",100)],verify,["A","B"])
        assert r["system_debt"]==0 and "B" in r["unknown"]
        head,r=j.step(head,101,[env("a","CRITICAL",101)],verify,["A","B"],{"B":["A"]})
        assert r["system_debt"]==1 and r["dependency_exposure"]["B"]==["A"]
        ref=r["accepted_evidence"][0]
        head,r=j.step(head,102,[env("a","CRITICAL",101)],verify,["A","B"])
        assert r["system_debt"]==1 and "REPLAY" in r["rejected"]
        bad=env("b","CRITICAL",103);bad["payload"]["state"]="RECOVERED"
        head,r=j.step(head,103,[bad],verify,["A","B"])
        assert "UNAUTHENTICATED" in r["rejected"] and r["system_debt"]==1
        head,r=j.step(head,104,[env("c","RECOVERED",104)],verify,["A","B"])
        assert "UNBOUND_RECOVERY" in r["rejected"]
        j.db.close();j=Journal(path)
        assert j.read()[0]==head and j.read()[1].debt==1
        try: j.step("GENESIS",105,[],verify,["A","B"])
        except ValueError: pass
        else: raise AssertionError("CAS failure")
        head,r=j.step(head,105,[env("d","RECOVERED",105,resolves=ref)],verify,["A","B"])
        assert r["system_debt"]==0
        head,r=j.step(head,106,[env("e","RECOVERED",106,resolves=ref)],verify,["A","B"])
        assert "UNBOUND_RECOVERY" in r["rejected"] and r["system_debt"]==0
        head,r=j.step(head,4000,[env("stale","CRITICAL",1)],verify,["A","B"])
        assert "STALE_OR_FUTURE" in r["rejected"]
        assert r["paid_calls"]==r["external_effects"]==r["gs_delta"]==0
        assert r["admission"]=="HOLD" and r["repair_candidates"]==[]
        try: j.db.execute("DELETE FROM history")
        except sqlite3.DatabaseError: pass
        else: raise AssertionError("append-only guard failure")
        j.db.close()
    print("ANARCHY R1.1 shadow journal exam PASS; synthetic verifier only")

if __name__=="__main__":
    self_test()
