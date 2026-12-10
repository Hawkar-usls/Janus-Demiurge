"""ANARCHY R1.3 prospective shadow examination.
Forecasts target the first accepted observation in a fixed future window.
No live scheduling, external action, causal or paid-compute authority.
"""
import json
from fractions import Fraction
from anarchy_r11_journal import Journal, canonical, digest

class Prospective:
    def __init__(self,journal):
        self.j=journal
        self.db=journal.db
        self.db.execute("CREATE TABLE IF NOT EXISTS forecasts (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS outcomes (id TEXT PRIMARY KEY, body TEXT NOT NULL, hash TEXT NOT NULL)")
        for table in ("forecasts","outcomes"):
            for op in ("UPDATE","DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_{op}_guard BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append only'); END")
    def _latest(self):
        row=self.db.execute("SELECT body FROM history ORDER BY seq DESC LIMIT 1").fetchone()
        if row is None: raise ValueError("no observation epoch")
        return json.loads(row[0])
    def register(self, expected_head, organ, probability_bp, deadline, tolerance, model_id):
        """Register against the current journal clock/head, before target window."""
        if (not isinstance(organ,str) or not organ or not isinstance(model_id,str) or not model_id
            or type(probability_bp) is not int or not 0<=probability_bp<=10000
            or type(deadline) is not int or type(tolerance) is not int or tolerance<=0):
            raise ValueError("invalid forecast")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            head,state,evidence=self.j.read()
            latest=self._latest()
            registered=latest["now"]
            if head!=expected_head or deadline<=registered:
                raise ValueError("stale head or nonfuture target")
            inventory=set(latest["report"]["critical"]+latest["report"]["unknown"]+
                          latest["report"]["flow"]+list(state.unrest))
            inventory.update(e["organ"] for e in evidence.values())
            if organ not in inventory: raise ValueError("unknown organ")
            body=dict(organ=organ,probability_bp=probability_bp,deadline=deadline,
                      tolerance=tolerance,model_id=model_id,registered_at=registered,
                      journal_head=head,registered_tick=state.tick,
                      target="FIRST_ACCEPTED_CRITICAL_STATE_IN_WINDOW",
                      authority=False)
            # One target per organ/model/window; no retrospective replacement.
            for raw, in self.db.execute("SELECT body FROM forecasts"):
                old=json.loads(raw)
                if (old["organ"],old["model_id"],old["deadline"])==(organ,model_id,deadline):
                    raise ValueError("duplicate target")
            fid=digest(body)
            self.db.execute("INSERT INTO forecasts VALUES (?,?)",(fid,canonical(body)))
            self.db.execute("COMMIT")
            return fid
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
    def resolve(self,fid,expected_head):
        """Resolve only after window closes; no evidence means unscored UNKNOWN."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            head,state,evidence=self.j.read()
            latest=self._latest()
            if head!=expected_head: raise ValueError("stale head")
            row=self.db.execute("SELECT body FROM forecasts WHERE id=?",(fid,)).fetchone()
            if not row: raise ValueError("missing forecast")
            f=json.loads(row[0])
            if digest(f)!=fid: raise ValueError("forecast integrity")
            old=self.db.execute("SELECT body,hash FROM outcomes WHERE id=?",(fid,)).fetchone()
            if old:
                result=json.loads(old[0])
                if digest(result)!=old[1]: raise ValueError("outcome integrity")
                self.db.execute("COMMIT")
                return result
            end=f["deadline"]+f["tolerance"]
            if latest["now"]<=end: raise ValueError("target window still open")
            # Use only receipts actually accepted in a later journal epoch.
            eligible=[]
            for seq,raw in self.db.execute("SELECT seq,body FROM history WHERE seq>? ORDER BY seq",(f["registered_tick"],)):
                ep=json.loads(raw)
                for key in ep["report"]["accepted_evidence"]:
                    e=ep["evidence"][key]
                    if (e["organ"]==f["organ"] and f["deadline"]<=e["observed_at"]<=end
                        and ep["now"]<=end):
                        eligible.append((e["observed_at"],seq,key,e["state"]))
            hit=min(eligible) if eligible else None
            # FLOW is not proof of healthy operation; unknown is unscored.
            y=1 if hit and hit[3]=="CRITICAL" else 0 if hit and hit[3] in {"HEALTHY","RECOVERED","IMPAIRED"} else None
            score=None if y is None else str(Fraction((f["probability_bp"]-10000*y)**2,100000000))
            result=dict(forecast_id=fid,outcome=y,brier=score,receipt=hit[2] if hit else None,
                        resolved_head=head,status="UNKNOWN" if y is None else "SCORED",
                        prevention_claim=False,authority=False)
            self.db.execute("INSERT INTO outcomes VALUES (?,?,?)",(fid,canonical(result),digest(result)))
            self.db.execute("COMMIT")
            return result
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
    def metrics(self):
        scores=[]
        unknown=0
        total=self.db.execute("SELECT count(*) FROM forecasts").fetchone()[0]
        for raw,h in self.db.execute("SELECT body,hash FROM outcomes"):
            r=json.loads(raw)
            if digest(r)!=h: raise ValueError("outcome integrity")
            if r["brier"] is None: unknown+=1
            else: scores.append(Fraction(r["brier"]))
        return dict(registered=total,scored=len(scores),unknown=unknown,
                    pending=total-len(scores)-unknown,
                    mean_brier=str(sum(scores,Fraction())/len(scores)) if scores else None,
                    native_admission=False,gs_delta=0,paid_calls=0,external_effects=0)

def paired_synthetic_exam(pairs):
    """Each pair is one predeclared independent synthetic scenario, not live efficacy."""
    seen=set(); avoided=0; worsened=0; unchanged=0
    for ident,control,protected in pairs:
        if ident in seen or type(control) is not int or type(protected) is not int or control not in (0,1) or protected not in (0,1):
            raise ValueError("invalid matched trial")
        seen.add(ident)
        if control>protected: avoided+=1
        elif control<protected: worsened+=1
        else: unchanged+=1
    return dict(n=len(seen),avoided=avoided,worsened=worsened,unchanged=unchanged,
                evidence_class="SYNTHETIC_ONLY",live_benefit=False,gs_delta=0)

def self_test():
    import tempfile,hmac
    from pathlib import Path
    key=b"synthetic-only"
    def verify(raw,proof):
        return isinstance(proof,str) and hmac.compare_digest(hmac.new(key,raw,"sha256").hexdigest(),proof)
    def env(organ,state,t):
        p=dict(organ=organ,state=state,observed_at=t,source="fixture",event_id=f"{organ}-{t}")
        return dict(payload=p,proof=hmac.new(key,canonical(p).encode(),"sha256").hexdigest())
    def reject(fn):
        try: fn()
        except ValueError: return
        raise AssertionError("invalid transition accepted")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"j.sqlite"; j=Journal(path); p=Prospective(j)
        head,_=j.step("GENESIS",100,[env("A","HEALTHY",100)],verify,["A","B","C"])
        a=p.register(head,"A",8000,200,10,"model-v1")
        b=p.register(head,"B",9000,200,10,"model-v1")
        c=p.register(head,"C",1000,200,10,"model-v1")
        reject(lambda:p.register(head,"A",0,200,10,"model-v1"))
        reject(lambda:p.register(head,"A",0,100,10,"model-v1"))
        reject(lambda:p.resolve(a,head))
        head,_=j.step(head,200,[env("A","CRITICAL",200),env("C","HEALTHY",200)],verify,["A","B","C"])
        reject(lambda:p.resolve(a,head))
        head,_=j.step(head,211,[],verify,["A","B","C"])
        j.db.close();j=Journal(path);p=Prospective(j)
        assert p.resolve(a,head)["brier"]=="1/25"
        assert p.resolve(b,head)["status"]=="UNKNOWN"
        assert p.resolve(c,head)["brier"]=="1/100"
        assert p.resolve(a,head)["outcome"]==1
        m=p.metrics();assert m["scored"]==2 and m["unknown"]==1 and m["mean_brier"]=="1/40"
        assert m["paid_calls"]==m["external_effects"]==m["gs_delta"]==0
        j.db.close()
    assert paired_synthetic_exam([("x",1,0),("y",0,1),("z",0,0)])["worsened"]==1
    reject(lambda:paired_synthetic_exam([("x",1,0),("x",1,0)]))
    print("ANARCHY R1.3 prospective exam PASS; synthetic only")
if __name__=="__main__":
    self_test()
