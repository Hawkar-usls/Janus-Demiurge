"""NIMB durable snapshot retention and verified backfill.
No deletion, no paid storage, finite explicit byte budget; receipt-only on exhaustion.
"""
import argparse,json,re,shutil,tempfile
from pathlib import Path
from janus_model.extensions import living_timeline as l,native_continuity as c,temporal_address as t
# Emergency bounded headroom: 32 MiB, no deletion or paid storage.
BUDGET=544*1024*1024
FILES=("latest.json","latest-receipt.json")
MAX_FILE=16_000_000
def check_path(ledger,dest):
    ledger=ledger.resolve();dest=dest.resolve()
    rel=dest.relative_to(ledger)
    if len(rel.parts)!=2 or not re.fullmatch("[0-9]{1,20}",rel.parts[0]) or not re.fullmatch("[0-9]{1,10}",rel.parts[1]):raise ValueError("ATTEMPT_PATH")
    return rel
def usage(ledger):
    total=0
    for f in ledger.glob("*/*/*/*.json"):
        if f.is_symlink():raise ValueError("SYMLINK")
        if f.parent.name in ("first","final") and f.name in FILES:
            total+=f.stat().st_size
    # Count new compressed MAAT history inside the existing storage ceiling.
    for f in ledger.glob("*/*/maat-gradient-memory.json.gz"):
        if f.is_symlink() or not f.is_file():raise ValueError("MAAT_ARCHIVE_FILE")
        total+=f.stat().st_size
    return total
def validate(dest,first,final):
    r=l.verify_bundle(dest);a,am,at,_=l.snapshot(first);b,bm,bt,_=l.snapshot(final)
    if a!=r["first_receipt"] or b!=r["final_receipt"] or am["identity"]!=bm["identity"] or at!=bt[:len(at)] or not a["step"]<b["step"]:raise ValueError("PAIR_BINDING")
    return r
def stage(ledger,dest,first,final,budget=BUDGET):
    rel=check_path(ledger,dest)
    r=validate(dest,first,final)
    if (r["run"],r["attempt"])!=rel.parts:raise ValueError("PATH_BINDING")
    src={role+"/"+name:root/name for role,root in (("first",first),("final",final)) for name in FILES}
    for f in src.values():
        if f.is_symlink() or not f.is_file() or not 0<f.stat().st_size<=MAX_FILE:raise ValueError("FILE_BOUND")
    pair=t.seal({"schema":"janus.temporal.payload.pair.v1","files":{k:c.filehash(f) for k,f in sorted(src.items())}})
    current=usage(ledger);needed=sum(f.stat().st_size for f in src.values())
    if (dest/"payload-pair.json").exists():
        existing=l.read_json(dest/"payload-pair.json")
        if existing!=pair or any(c.filehash(dest/k)!=v for k,v in pair["files"].items()):raise ValueError("IMMUTABLE_PAIR")
        validate(dest,dest/"first",dest/"final")
        return {"status":"ALREADY_PRESENT","run":r["run"],"attempt":r["attempt"],"used":current,"budget":budget}
    if (dest/"first").exists() or (dest/"final").exists():raise ValueError("PARTIAL_EXISTING")
    if current+needed>budget:
        return {"status":"HOLD_BYTE_BUDGET","run":r["run"],"attempt":r["attempt"],"used":current,"needed":needed,"budget":budget}
    # Isolated staging; a failed workflow never pushes this partial state.
    with tempfile.TemporaryDirectory(prefix=".pair-",dir=dest) as td:
        tmp=Path(td)
        for k,f in src.items():
            target=tmp/k;target.parent.mkdir(exist_ok=True);shutil.copyfile(f,target)
        if any(c.filehash(tmp/k)!=v for k,v in pair["files"].items()):raise ValueError("COPY_HASH")
        validate(dest,tmp/"first",tmp/"final")
        for role in ("first","final"):(tmp/role).rename(dest/role)
        l.write(dest/"payload-pair.json",pair)
    return {"status":"STAGED_VERIFIED","run":r["run"],"attempt":r["attempt"],"pair":pair["sha256"],"used":current+needed,"budget":budget}
def find_source(download):
    for root in (download/"runtime",download):
        first=root/"temporal-first";final=root/"native-continuity"
        if all((d/n).is_file() for d in (first,final) for n in FILES):return first,final
    raise ValueError("ARTIFACT_LAYOUT")
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="mode",required=True)
    for mode in ("stage","backfill"):
        x=sub.add_parser(mode);x.add_argument("--ledger",type=Path,required=True);x.add_argument("--dest",type=Path,required=True)
        if mode=="stage":
            x.add_argument("--first",type=Path,required=True);x.add_argument("--final",type=Path,required=True)
        else:x.add_argument("--download",type=Path,required=True)
    a=ap.parse_args()
    first,final=(a.first,a.final) if a.mode=="stage" else find_source(a.download)
    result=stage(a.ledger,a.dest,first,final)
    print("NIMB_PAYLOAD_RETENTION="+t.canonical(result).decode(),flush=True)
if __name__=="__main__":main()
