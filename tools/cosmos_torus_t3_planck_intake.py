#!/usr/bin/env python3
"""Authentic Planck SMICA intake -> low-resolution CMB correlation diagnostic.
This does NOT constitute a T3 versus LambdaCDM likelihood comparison.
"""
import datetime
import hashlib
import json
import pathlib
import urllib.request

ROOT = pathlib.Path("runtime/cosmos")
ROOT.mkdir(parents=True, exist_ok=True)
URL = "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/component-maps/cmb/COM_CMB_IQU-smica_2048_R3.00_full.fits"
MAX_BYTES = 2_000_000_000
TARGET_NSIDE = 64

def fetch():
    target = ROOT / "planck_smica_source.fits"
    sha = hashlib.sha256()
    size = 0
    request = urllib.request.Request(URL, headers={"User-Agent": "JANUS-COSMOS-T3/1.1"})
    with urllib.request.urlopen(request, timeout=180) as source, target.open("wb") as output:
        content_length = source.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_BYTES:
            raise ValueError("source Content-Length exceeds 2GB safety cap")
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("source exceeds 2GB safety cap")
            output.write(chunk)
            sha.update(chunk)
    with target.open("rb") as stream:
        if not stream.read(80).startswith(b"SIMPLE  ="):
            raise ValueError("not a FITS primary header")
    return target, {"url": URL, "source_size_bytes": size, "source_sha256": sha.hexdigest(), "format": "FITS"}

def main():
    receipt = {
        "schema": "janus.cosmos.t3.observation_intake.v2",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "agent_id": "SCOUT_COSMOS_04",
        "observational_intake": "FAIL",
        "t3_vs_lcdm": "NOT_COMPUTED",
        "science_verdict": "INCONCLUSIVE",
        "z2_action": "UNSPECIFIED",
        "warning": "Unmasked SMICA TT correlation is an exploratory diagnostic, not a topology test; foreground/systematic contamination and a null distribution remain unassessed.",
        "historical_agent_state_modified": False,
    }
    source = None
    try:
        import healpy as hp
        import numpy as np
        source, metadata = fetch()
        receipt["source"] = metadata
        temperature = hp.read_map(str(source), field=0, dtype=np.float32, verbose=False)
        source_nside = hp.get_nside(temperature)
        if source_nside != 2048:
            raise ValueError(f"unexpected source nside: {source_nside}")
        low = hp.ud_grade(temperature, nside_out=TARGET_NSIDE)
        if not np.all(np.isfinite(low)):
            raise ValueError("invalid/unseen CMB temperature pixels: fail closed")
        low_path = ROOT / "planck_smica_temperature_nside64.fits"
        hp.write_map(str(low_path), low, overwrite=True, dtype=np.float32)
        ell_max = min(3 * TARGET_NSIDE - 1, 128)
        cl = hp.anafast(low, lmax=ell_max)
        receipt["low_resolution"] = {
            "nside": TARGET_NSIDE,
            "source_nside": source_nside,
            "pixel_count": int(low.size),
            "sha256": hashlib.sha256(low_path.read_bytes()).hexdigest(),
            "file": low_path.name,
            "processing": "healpy.ud_grade, temperature field only, no mask",
        }
        receipt["angular_correlation_diagnostic"] = {
            "method": "healpy.anafast on downgraded SMICA T map",
            "ell_max": ell_max,
            "cl_ell_2_10": [float(x) for x in cl[2:11]],
            "topology_inference": "NOT_VALID_WITHOUT_MODEL_AND_NULL",
        }
        receipt["observational_intake"] = "PASS"
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if source is not None:
            source.unlink(missing_ok=True)
        path = ROOT / "torus_t3_observation_receipt.json"
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if receipt["observational_intake"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
