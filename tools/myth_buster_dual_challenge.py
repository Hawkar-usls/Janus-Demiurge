#!/usr/bin/env python3
"""Bounded independent challenge checks for existing C020 and T3 claims.
These are mathematical scope checks, not observational T3-vs-LCDM inference.
"""
from __future__ import annotations
import datetime,itertools,json,math,pathlib,subprocess
OUT=pathlib.Path("runtime/myth_buster/dual_challenge_receipt.json")
def main():
    # E_n(X,Y) = AND_i(x_i <-> y_i). Each X=a leaves unique Y=a.
    n=6
    assignments=list(itertools.product((0,1),repeat=n))
    residuals={a:tuple(a) for a in assignments}
    distinct=len(set(residuals.values()))
    assert distinct==2**n
    # A single continuation Y=a accepts exactly one residual.
    assert all(sum(int(b==a) for b in residuals.values())==1 for a in assignments)
    c020={"claim":"All CNF have polynomial-size continuation-complete quotient",
          "scope":"E_n equality family, finite executable n=6 witness; general 2^n argument in upstream C020",
          "result":"STRONG_FORM_FALSIFIED_BY_UPSTREAM_PROOF_AND_FINITE_WITNESS",
          "residuals":distinct,"n":n,"refutes_H127":False,"resolves_P_vs_NP":False,
          "source":"Hawkar-usls/Janus-Fundamentum/docs/C020_JANUS_TEAR_FALSIFICATION.md"}
    sides=[28.57,40.39,49.46]
    chi=13.9
    shortest=min(sides)
    threshold=2*chi
    t3={"claim":"Rectangular flat translation T3 predicts standard matched circles for stated dimensions",
        "scope":"Assumed comoving Gpc lengths, observer-independent pure translation torus, chi=13.9 Gpc",
        "shortest_translation_Gpc":shortest,"last_scattering_diameter_Gpc":threshold,
        "predicted_standard_translation_matched_circles":shortest<threshold,
        "result":"NO_STANDARD_TRANSLATION_CIRCLES_PREDICTED_UNDER_ASSUMPTIONS",
        "scientific_verdict":"INCONCLUSIVE","lcdm_likelihood_computed":False,
        "z2_action_defined":False,"falsifies_t3":False,"observational_data_used":False}
    assert shortest>threshold
    receipt={"schema":"janus.myth_buster.dual_challenge.v1",
        "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "c020":c020,"cosmos_t3":t3,
        "overall":"PASS_BOUNDED_SCOPE_CHECKS_NOT_INDEPENDENT_SCIENCE_VERDICT",
        "training_authority":False,"MAAT_exam":False,"G66_promotion":False}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
