#!/usr/bin/env python3
"""Acquire authentic Planck TT bandpowers and record a reproducible observational diagnostic.
No T3-vs-LCDM likelihood is claimed.
"""
import datetime,hashlib,json,pathlib,urllib.request
ROOT=pathlib.Path("runtime/cosmos");ROOT.mkdir(parents=True,exist_ok=True)
URL="https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/COM_PowerSpect_CMB-TT-binned_R3.01.txt"
def main():
    receipt={"schema":"janus.cosmos.t3.planck_tt_receipt.v1","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"agent":"SCOUT_COSMOS_04","status":"FAIL","science_verdict":"INCONCLUSIVE","t3_vs_lcdm":"NOT_COMPUTED","z2":"UNSPECIFIED"}
    try:
        req=urllib.request.Request(URL,headers={"User-Agent":"JANUS-COSMOS-T3/1.0"})
        with urllib.request.urlopen(req,timeout=90) as response:
            payload=response.read(12_000_001)
        if len(payload)>12_000_000:raise ValueError("TT file exceeds 12MB cap")
        decoded=payload.decode("ascii")
        rows=[]
        for line in decoded.splitlines():
            line=line.strip()
            if not line or line.startswith("#"):continue
            parts=line.split()
            if len(parts)<2:continue
            try: ell,dl=float(parts[0]),float(parts[1])
            except ValueError:continue
            rows.append((ell,dl))
        if len(rows)<20:raise ValueError("insufficient TT bandpowers")
        if any(rows[i][0]>=rows[i+1][0] for i in range(len(rows)-1)):raise ValueError("nonmonotonic multipoles")
        receipt.update({"status":"PASS","source_url":URL,"sha256":hashlib.sha256(payload).hexdigest(),"bytes":len(payload),"rows":len(rows),"ell_min":rows[0][0],"ell_max":rows[-1][0],"diagnostic":"Measured binned temperature power spectrum only. No topology-specific covariance or null-model likelihood."})
    except Exception as exc:receipt["error"]=f"{type(exc).__name__}: {exc}"
    finally:
        (ROOT/"torus_t3_planck_tt_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt,indent=2))
    if receipt["status"]!="PASS":raise SystemExit(1)
if __name__=="__main__":main()
