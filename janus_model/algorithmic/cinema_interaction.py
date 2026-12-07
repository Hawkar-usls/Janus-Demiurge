"""Bounded learned interaction-rate classifier from a CINEMA proposal.
No emotion inference, film-view claim, or production admission.
"""
from fractions import Fraction
LABELS=("DECREASE","STABLE","INCREASE")
def valid(r):
    return r["comparable"] is True and r["complete"] is True and all(type(r[k]) is int for k in ("before","after","before_minutes","after_minutes")) and r["before"]>=0 and r["after"]>=0 and r["before_minutes"]>0 and r["after_minutes"]>0
def feature(r):
    return Fraction(r["after"],r["after_minutes"])-Fraction(r["before"],r["before_minutes"])
def oracle(r):
    if not valid(r):return "UNKNOWN"
    a,b=r["before_minutes"],r["after_minutes"]
    x=10*(r["after"]*a-r["before"]*b)
    return "DECREASE" if x< -a*b else "INCREASE" if x>a*b else "STABLE"
def train(rows):
    # Learn two boundaries from examples; no hard-coded threshold in learner.
    d={label:[feature(r) for r,y in rows if y==label] for label in LABELS}
    if not all(d.values()):raise ValueError("missing class")
    lo=(max(d["DECREASE"])+min(d["STABLE"]))/2;hi=(max(d["STABLE"])+min(d["INCREASE"]))/2
    if not lo<hi:raise ValueError("nonseparable data")
    return {"schema":"janus.cinema.aura.interaction.v1","lo":[lo.numerator,lo.denominator],"hi":[hi.numerator,hi.denominator],"scope":"observed interaction rate, not emotional state"}
def predict(r,model):
    if not valid(r):return "UNKNOWN"
    x=feature(r)
    return "DECREASE" if x<Fraction(*model["lo"]) else "INCREASE" if x>Fraction(*model["hi"]) else "STABLE"
def raw_baseline(r):
    if not valid(r):return "UNKNOWN"
    return "DECREASE" if r["after"]<r["before"] else "INCREASE" if r["after"]>r["before"] else "STABLE"
