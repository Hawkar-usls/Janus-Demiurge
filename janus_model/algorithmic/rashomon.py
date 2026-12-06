"""RASHOMON: preserve incompatible claims; do not manufacture independent evidence."""
from collections import defaultdict, Counter

def resolve(reports, threshold=2):
    if type(threshold) is not int or threshold<1:raise ValueError("threshold")
    roots=defaultdict(set); unverified=[]
    for report in reports:
        value,root=report.get("value"),report.get("root")
        if not isinstance(value,str) or not value or not isinstance(root,str) or not root or report.get("verified") is not True:
            unverified.append(report);continue
        roots[root].add(value)
    conflict_roots=sorted(k for k,v in roots.items() if len(v)>1)
    supports=defaultdict(set)
    for root,values in roots.items():
        for value in values:supports[value].add(root)
    supported={k:sorted(v) for k,v in sorted(supports.items())}
    verdict=None
    if not conflict_roots and len(supported)==1:
        value,rs=next(iter(supported.items()))
        if len(rs)>=threshold:verdict=value
    return {"status":"SUPPORTED_CANDIDATE" if verdict is not None else "HOLD","value":verdict,"support":supported,"conflict_roots":conflict_roots,"unverified_count":len(unverified),"reports":reports}

def baseline(reports):
    c=Counter(x["value"] for x in reports if isinstance(x.get("value"),str))
    if not c:return None
    r=c.most_common()
    return r[0][0] if len(r)==1 or r[0][1]>r[1][1] else None

def score(fn,cases):
    correct=wrong=abstain=0
    for reports,truth in cases:
        v=fn(reports)
        if v is None:abstain+=1
        elif v==truth:correct+=1
        else:wrong+=1
    return {"correct":correct,"wrong":wrong,"abstain":abstain,"total":len(cases)}

def calibrate(cases):
    # A declared selective-risk loss, fitted only on calibration fixtures.
    candidates=[]
    for t in (1,2,3):
        s=score(lambda r:resolve(r,t)["value"],cases)
        candidates.append((10*s["wrong"]+s["abstain"],t,s))
    loss,t,s=min(candidates,key=lambda x:(x[0],x[1]))
    return {"threshold":t,"calibration":s,"loss":loss}
