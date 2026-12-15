"""ANARCHY R1.4: evidence-separated acquired-immunity reference.
Synthetic learning only. No actuator, native model training, or paid calls.
"""
from dataclasses import dataclass
from fractions import Fraction
from collections import defaultdict
from anarchy_r11_journal import digest

@dataclass(frozen=True)
class Episode:
    ident: str
    family: str
    signals: tuple
    label: str
    action: str
    control_loss: int
    treated_loss: int
    evidence_class: str = "SYNTHETIC_ONLY"

def signature(signals):
    if not signals or any(not isinstance(s,str) or not s for s in signals):
        raise ValueError("nonempty signals required")
    return frozenset(signals)

def similarity(a,b):
    return Fraction(len(a&b),len(a|b))

class ImmuneMemory:
    def __init__(self,episodes):
        self.episodes=tuple(episodes)
        ids=set()
        for e in self.episodes:
            signature(e.signals)
            if (not e.ident or e.ident in ids or not e.family or not e.action
                or e.label not in {"CRISIS","FLOW","UNKNOWN"}
                or e.evidence_class!="SYNTHETIC_ONLY"
                or type(e.control_loss) is not int or type(e.treated_loss) is not int
                or min(e.control_loss,e.treated_loss)<0):
                raise ValueError("invalid or non-synthetic training episode")
            ids.add(e.ident)
        self.fingerprint=digest([dict(ident=e.ident,family=e.family,signals=sorted(signature(e.signals)),
            label=e.label,action=e.action,control_loss=e.control_loss,treated_loss=e.treated_loss)
            for e in self.episodes])
    def recommend(self,signals,*,observation_state,threshold=Fraction(2,3),min_support=2):
        if observation_state not in {"CRITICAL","IMPAIRED","FLOW","UNKNOWN","HEALTHY"}:
            raise ValueError("unknown observation state")
        if not 0<threshold<=1 or type(min_support) is not int or min_support<2:
            raise ValueError("invalid policy")
        sig=signature(signals)
        base=dict(memory=self.fingerprint,authority=False,paid_calls=0,external_effects=0,
                  native_admission=False,gs_delta=0,action=None)
        if observation_state in {"FLOW","UNKNOWN","HEALTHY"}:
            return dict(base,status="PROTECT_FLOW" if observation_state=="FLOW" else "OBSERVE_ONLY")
        matched=[e for e in self.episodes if similarity(sig,signature(e.signals))>=threshold]
        positives=[e for e in matched if e.label=="CRISIS"]
        if any(e.label!="CRISIS" for e in matched):
            return dict(base,status="CONFLICT_HOLD")
        if len({e.family for e in positives})<min_support:
            return dict(base,status="NOVEL_OR_INSUFFICIENT_SUPPORT")
        by_action=defaultdict(list)
        for e in positives:
            by_action[e.action].append(e)
        candidates=[]
        for action,es in by_action.items():
            effects=[e.control_loss-e.treated_loss for e in es]
            if len({e.family for e in es})>=min_support and min(effects)>0:
                candidates.append((Fraction(sum(effects),len(effects)),action))
        if not candidates:
            return dict(base,status="NO_SAFE_CANDIDATE")
        score,action=sorted(candidates,key=lambda x:(-x[0],x[1]))[0]
        return dict(base,status="ADVISORY_REPAIR",action=action,
                    matched=sorted(e.ident for e in positives),mean_synthetic_benefit=str(score))

def exam(memory,cases):
    """Family-disjoint holdout. Outcomes are caller-defined synthetic fixtures.
    Compares no action, fixed reactive action and learned advisory selection.
    """
    families={e.family for e in memory.episodes}
    ids=set()
    results=[]
    for c in cases:
        if c["family"] in families or c["id"] in ids:
            raise ValueError("train/test leakage or duplicate case")
        ids.add(c["id"])
        losses=c["losses"]
        if any(type(v) is not int or v<0 for v in losses.values()) or "NONE" not in losses or "RETRY" not in losses:
            raise ValueError("invalid synthetic losses")
        r=memory.recommend(c["signals"],observation_state=c["state"])
        action=r["action"] or "NONE"
        if action not in losses: raise ValueError("missing counterfactual fixture")
        reactive="RETRY" if c["state"] in {"CRITICAL","IMPAIRED"} else "NONE"
        results.append(dict(id=c["id"],state=c["state"],action=action,
            baseline=losses["NONE"],reactive=losses[reactive],learned=losses[action]))
    return dict(n=len(results),baseline=sum(r["baseline"] for r in results),
        reactive=sum(r["reactive"] for r in results),learned=sum(r["learned"] for r in results),
        flow_interventions=sum(r["state"]=="FLOW" and r["action"]!="NONE" for r in results),
        unknown_interventions=sum(r["state"]=="UNKNOWN" and r["action"]!="NONE" for r in results),
        worsened_vs_baseline=sum(r["learned"]>r["baseline"] for r in results),
        evidence_class="SYNTHETIC_ONLY",native_admission=False,gs_delta=0,results=results)

def self_test():
    es=[Episode("1","train-a",("stale","queue","timeout"),"CRISIS","DIAGNOSE",10,2),
        Episode("2","train-b",("stale","queue","timeout","retry"),"CRISIS","DIAGNOSE",12,3),
        Episode("3","train-c",("stale","queue","timeout"),"CRISIS","RETRY",10,15),
        Episode("4","train-d",("stale","queue","timeout"),"CRISIS","RETRY",10,12)]
    m=ImmuneMemory(es)
    sig=("stale","queue","timeout")
    assert m.recommend(sig,observation_state="CRITICAL")["action"]=="DIAGNOSE"
    assert m.recommend(sig,observation_state="FLOW")["action"] is None
    assert m.recommend(sig,observation_state="UNKNOWN")["action"] is None
    assert m.recommend(("novel",),observation_state="CRITICAL")["action"] is None
    assert ImmuneMemory(es+[Episode("5","train-e",sig,"FLOW","NONE",0,0)]).recommend(sig,observation_state="CRITICAL")["status"]=="CONFLICT_HOLD"
    cases=[dict(id="a",family="test-a",signals=sig,state="CRITICAL",losses={"NONE":10,"RETRY":14,"DIAGNOSE":2}),
           dict(id="b",family="test-b",signals=sig+("retry",),state="IMPAIRED",losses={"NONE":8,"RETRY":9,"DIAGNOSE":3}),
           dict(id="c",family="test-c",signals=sig,state="FLOW",losses={"NONE":0,"RETRY":5,"DIAGNOSE":4}),
           dict(id="d",family="test-d",signals=sig,state="UNKNOWN",losses={"NONE":0,"RETRY":5,"DIAGNOSE":4}),
           dict(id="e",family="test-e",signals=("novel",),state="CRITICAL",losses={"NONE":7,"RETRY":6,"DIAGNOSE":9})]
    r=exam(m,cases)
    assert (r["baseline"],r["reactive"],r["learned"])==(25,29,12)
    assert r["flow_interventions"]==r["unknown_interventions"]==r["worsened_vs_baseline"]==0
    try: exam(m,[dict(cases[0],family="train-a")])
    except ValueError: pass
    else: raise AssertionError("leakage accepted")
    import json
    print(json.dumps(r,sort_keys=True))
    print("ANARCHY R1.4 synthetic acquired-immunity exam PASS")

if __name__=="__main__":
    self_test()
