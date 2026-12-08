"""Read-only source discovery; source presence is not runtime evidence."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
def fetch(url):
    with urllib.request.urlopen(url,timeout=30) as r:
        data=r.read(8_000_001)
        if len(data)>8_000_000:raise ValueError("source too large")
        return data
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--bindings",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    cfg=json.loads(Path(a.bindings).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    spec=fetch(cfg["spec_url"]);j=json.loads(spec);(out/"protocol.json").write_bytes(spec)
    inv={x["organ"]:{"source_status":"UNKNOWN","runtime_status":"UNKNOWN","classification":"UNVERIFIED"} for x in j["architecture"]["organ_contracts"]}
    for x in cfg["pins"]:
        row=inv[x["organ"]];row.update(pin=x,classification="SOURCE_CANDIDATE_ONLY")
        try:
            b=fetch("https://raw.githubusercontent.com/"+x["repo"]+"/"+x["commit"]+"/"+x["path"])
            actual=blob(b);row["observed_blob"]=actual;row["source_status"]="VERIFIED" if actual==x["blob"] else "MISMATCH"
        except Exception as e:row["source_status"]="UNKNOWN";row["error"]=type(e).__name__
    (out/"source-audit.json").write_text(json.dumps({"inventory":inv,"protocol_sha256":hashlib.sha256(spec).hexdigest()},indent=2))
    print("SOURCE_AUDIT",json.dumps({k:v["source_status"] for k,v in inv.items()}))
if __name__=="__main__":main()
