"""R3I: evidence-first acquisition bottleneck audit, no synthetic tasks or model promotion."""
import json, pathlib, sys
ROOT=pathlib.Path("runtime/r3i-input")
OUT=pathlib.Path("runtime/r3i-audit")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    exam=json.loads((ROOT/"exam.json").read_text())
    result=json.loads((ROOT/"result.json").read_text())
    report={"schema":"janus.r3i.acquisition_bottleneck.v1","source_run":50055190785,
            "source":"immutable R3H independent exam artifact","production_authority":False,
            "g66_unchanged":True,"maat_unchanged":True,
            "exam_top_level_keys":sorted(exam),"result_top_level_keys":sorted(result),
            "conclusion":"INSUFFICIENT_DIAGNOSTIC_EVIDENCE"}
    pair=exam.get("paired_comparison",{})
    r3h=pair.get("r3h",{})
    arms=r3h.get("arms",{})
    if arms:
        report["arms"]={a:{"free_exact":v.get("free_exact"),"functional_acquisition_pass":v.get("functional_acquisition_pass"),"semantic_nll_gain":v.get("semantic_nll_gain"),"retention_pass":v.get("retention_pass")} for a,v in arms.items()}
        report["conclusion"]="NO_FUNCTIONAL_ACQUISITION" if all(v.get("free_exact")==0 for v in arms.values()) else "REQUIRES_INDEPENDENT_REVIEW"
    # Explicitly flag absence of per-example causal evidence rather than fabricate labels.
    report["next_evidence_needed"]=["per-example G66 predictions and reference outcomes",
        "provenance-verified train-only examples with positive/negative labels",
        "frozen unseen evaluation split and independent MAAT"]
    (OUT/"diagnosis.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("R3I_ACQUISITION_AUDIT",json.dumps(report,sort_keys=True),flush=True)
    if not arms:sys.exit("R3I_MISSING_INDEPENDENT_R3H_ARMS")
if __name__=="__main__":main()
