#!/usr/bin/env python3
"""Real Planck observational intake; no fabricated T3 model likelihood."""
import hashlib, json, math, os, pathlib, urllib.request, datetime
ROOT=pathlib.Path("runtime/cosmos")
ROOT.mkdir(parents=True,exist_ok=True)
FILES=[
 ("TT","https://zenodo.org/records/16283859/files/COM_PowerSpect_CMB-TT-binned_R3.01.txt?download=1","ef320d7452d00bc38214df320f61eed2"),
 ("SMICA","https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/component-maps/cmb/COM_CMB_IQU-smica_2048_R3.00_full.fits",None)
]
def acquire(kind,url,expected_md5):
    target=ROOT/("planck_tt.txt" if kind=="TT" else "planck_smica.fits")
    md5=hashlib.md5();sha=hashlib.sha256();size=0
    request=urllib.request.Request(url,headers={"User-Agent":"JANUS-COSMOS-T3-research/1.0"})
    with urllib.request.urlopen(request,timeout=90) as src,target.open("wb") as dst:
        while True:
            chunk=src.read(1024*1024)
            if not chunk:break
            dst.write(chunk);md5.update(chunk);sha.update(chunk);size+=len(chunk)
            if size>600_000_000:raise ValueError("file size safety limit")
    if expected_md5 and md5.hexdigest()!=expected_md5:raise ValueError("Planck published MD5 mismatch")
    if kind=="SMICA":
        with target.open("rb") as f: header=f.read(80)
        if not (header.startswith(b"SIMPLE  =") or header.startswith(b"XTENSION=")):raise ValueError("invalid FITS header")
    return {"kind":kind,"source_url":url,"size_bytes":size,"md5":md5.hexdigest(),"sha256":sha.hexdigest(),"published_md5_verified":bool(expected_md5),"format_check":"FITS_HEADER" if kind=="SMICA" else "TEXT"}
def main():
    receipt={"schema":"janus.cosmos.t3.observation_intake.v1","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"agent":"SCOUT_COSMOS_04","input_artifacts":[],"observational_intake":"FAIL","t3_vs_lcdm":"NOT_COMPUTED","topology_verdict":"INCONCLUSIVE","reason":"No validated T3 sky covariance, topology likelihood, matched-circles search or independent exam. TT best-fit values are not an independent test.","historical_agent_state_modified":False}
    try:
        for kind,url,md5 in FILES:receipt["input_artifacts"].append(acquire(kind,url,md5))
        receipt["observational_intake"]="PASS"
    except Exception as exc:
        receipt["error"]=str(exc)
    finally:
        (ROOT/"torus_t3_observation_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt,indent=2))
    if receipt["observational_intake"]!="PASS":raise SystemExit(1)
if __name__=="__main__":main()
