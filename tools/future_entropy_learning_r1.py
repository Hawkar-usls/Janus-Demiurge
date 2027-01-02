#!/usr/bin/env python3
"""Read-only drand intake for JANUS Future Entropy Learning R1.
Network JSON is untrusted until independently verified. Never trains or promotes.
"""
import argparse, datetime as dt, hashlib, json, pathlib, urllib.request

CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS = 1692803367
PERIOD = 3
HAWKING_ROUND = 35377012

def fetch(round_number):
    req = urllib.request.Request(
        f"https://api.drand.sh/{CHAIN}/public/{round_number}",
        headers={"User-Agent": "janus-future-entropy-r1"})
    with urllib.request.urlopen(req, timeout=20) as res:
        return json.load(res)

def collect(rounds, cutoff, online):
    if len(rounds) != len(set(rounds)) or not rounds:
        raise ValueError("nonunique or empty rounds")
    if any(x <= 0 or x == HAWKING_ROUND for x in rounds):
        raise ValueError("invalid or Hawking-101 isolated round")
    rows = []
    for n in rounds:
        publish_unix = GENESIS + (n-1)*PERIOD
        if publish_unix >= cutoff:
            raise ValueError("future or non-historical round")
        row = {"round": n, "publish_unix": publish_unix, "status": "HOLD_UNVERIFIED"}
        if online:
            payload = fetch(n)
            if payload.get("round") != n:
                raise ValueError("round identity mismatch")
            signature = bytes.fromhex(payload["signature"])
            if len(signature) != 48 or hashlib.sha256(signature).hexdigest() != payload["randomness"].lower():
                raise ValueError("signature/hash structure mismatch")
            row["randomness"] = payload["randomness"].lower()
            row["signature_sha256"] = hashlib.sha256(signature).hexdigest()
            row["status"] = "HOLD_BLS_NOT_VERIFIED"
        rows.append(row)
    return {"schema":"janus.future_entropy_learning.r1", "source":"drand-quicknet",
            "chain_hash":CHAIN, "historical_cutoff_unix":cutoff,
            "hawking_trial_01_excluded":True, "rows":rows,
            "admission":"HOLD_NO_BLS_OR_OCEAN_ATTESTATION",
            "training_performed":False, "survive_maat":"UNCHANGED",
            "note":"No unverified beacon value is training-admissible. No target leakage."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rounds", default="30000000,30000001,30000002")
    p.add_argument("--cutoff",type=int,default=1798761600)
    p.add_argument("--online",action="store_true")
    p.add_argument("--output",default="future_entropy_r1_receipt.json")
    a=p.parse_args()
    rounds=[int(x) for x in a.rounds.split(",")]
    result=collect(rounds,a.cutoff,a.online)
    out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["admission"],"rows":len(result["rows"]),"sha256":hashlib.sha256(out.read_bytes()).hexdigest()}))
if __name__=="__main__":main()
