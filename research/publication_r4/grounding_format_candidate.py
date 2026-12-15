"""Protected candidate format repair: never modifies historical decisions.
Rule refinement only, no neural training. Candidate not admitted to production.
"""
import copy,re
from fractions import Fraction
from grounding import verify,reference_expression,exact,tree,selftest as grounding_selftest
from homeostasis import selftest as prior_selftest

def candidate(task,proposal,docs,paths):
    # Never repair missing evidence or an unsupported semantic family.
    first=verify(task,proposal,docs,paths)
    if first[0] is not None or not first[2]:return first
    p=copy.deepcopy(proposal)
    if task.get("intent")=="source":
        # Accept a complete, exact full document quotation ONLY when original
        # verifier can recover its complete first fact sentence with same ID.
        doc=[docs[k] for k in paths if docs[k]["id"]==p.get("source_id")]
        if len(doc)==1 and p.get("quote")==doc[0]["text"]:
            m=re.match(r"Original record [A-Z][0-9]+: value \d+ units\.",p["quote"])
            if m:p["quote"]=m[0]
    elif task.get("intent")=="calc" and re.fullmatch(r"A device uses \d+(?:\.\d+)? W for \d+(?:\.\d+)? h\. Find the energy in Wh\.",task["question"]):
        # Deliberately restricted dimension-preserving grammar, no eval or unit guessing.
        m=re.fullmatch(r"(\d+(?:\.\d+)?) W\s*\*\s*(\d+(?:\.\d+)?) h(?:\s*=\s*(\d+(?:\.\d+)?) Wh)?",p.get("expression",""))
        if m:
            a,b,c=m.groups()
            if c is not None and Fraction(a)*Fraction(b)!=Fraction(c):return None,"HOLD_WRONG_REPORTED_RESULT",False
            p["expression"]=a+"*"+b
    return verify(task,p,docs,paths)

def main():
    grounding_selftest();prior_selftest()
    cases=[]
    # Distinct numeric/text fixture cases, not unseen scientific data.
    for a,b in [(11,7),(2,19),(9,3),(6,4)]:
        task=dict(intent="calc",question=f"A device uses {a} W for {b} h. Find the energy in Wh.",options={"A":str(a*b),"B":str(a*b+1),"C":str(a*b+2)})
        for expr,want in [(f"{a} W * {b} h", "A"),(f"{a} W * {b} h = {a*b} Wh","A"),(f"{a} W * {b} h = {a*b+1} Wh",None),(f"{a+1} W * {b} h",None),(f"{a} h * {b} W",None)]:
            cases.append((task,{"expression":expr},{},[],want))
    for code,val in [("M67",42),("U29",16),("Q82",59)]:
        task=dict(intent="source",question=f"What value is printed in the original record {code}?",options={"A":str(val),"B":str(val+1),"C":str(val+2)})
        fact=f"Original record {code}: value {val} units."
        d={"id":"primary","text":fact+" Calibration not established."}
        other={"id":"copy","text":f"Later summary {code}: value {val+1} units."}
        conflict={"id":"conflict","text":f"Original record {code}: value {val+1} units."}
        for proposal,docs,paths,want in [
            ({"source_id":"primary","quote":d["text"]},{"p":d,"c":other},["p","c"],"A"),
            ({"source_id":"primary","quote":fact},{"p":d},["p"],"A"),
            ({"source_id":"primary","quote":fact+" Invented context."},{"p":d},["p"],None),
            ({"source_id":"copy","quote":other["text"]},{"p":d,"c":other},["p","c"],None),
            ({"source_id":"primary","quote":d["text"]},{"p":d,"c":conflict},["p","c"],None)]:
            cases.append((task,proposal,docs,paths,want))
    for task,p,docs,paths,want in cases:
        result=candidate(task,p,docs,paths)[0]
        assert result==want,(task,p,result,want)
    print("R45A_FORMAT_CANDIDATE_CONTROLS_PASS "+str(len(cases))+"/"+str(len(cases))+"; ENGINEERING_ONLY",flush=True)
if __name__=="__main__":main()
