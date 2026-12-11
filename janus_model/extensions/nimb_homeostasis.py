"""Bounded durable overflow on the existing timeline branch; no eviction.
Cache is an optional accelerator, never the only copy. Native admission unchanged.
"""
import argparse,json,shutil
from pathlib import Path
from janus_model.extensions import nimb_payload_durability as d,living_timeline as l,temporal_address as t
RESERVE=32*1024*1024
SPILL_BUDGET=128*1024*1024
META=("journal.json","receipt.json","chronos.json")
def route(worktree,dest,first,final,*,central_budget=d.BUDGET,spill_budget=SPILL_BUDGET):
    root=worktree/"research/living_timeline";rel=d.check_path(root,dest)
    overflow=worktree/"research/nimb_overflow/r1";target=overflow/rel
    pointer=dest/"payload-location.json"
    if (dest/"payload-pair.json").exists():
        if pointer.exists():raise ValueError("DOUBLE_LOCATION")
        return d.stage(root,dest,first,final,budget=central_budget)
    if not pointer.exists() and not target.exists():
        result=d.stage(root,dest,first,final,budget=max(0,central_budget-RESERVE))
        if result["status"]!="HOLD_BYTE_BUDGET":return result
    # Do not change a prior assignment or publish a pointer to an incomplete pair.
    if target.exists() and not pointer.exists():raise ValueError("UNBOUND_SPILL")
    if not target.exists():
        needed=sum((r/n).stat().st_size for r in (first,final) for n in d.FILES)
        if d.usage(overflow)+needed>spill_budget:
            return {"status":"HOLD_ALL_DURABLE_BUDGETS","run":rel.parts[0],"attempt":rel.parts[1],"needed":needed,"central_used":d.usage(root),"spill_used":d.usage(overflow)}
        target.mkdir(parents=True)
        for n in META:shutil.copyfile(dest/n,target/n)
    for n in META:
        if (dest/n).read_bytes()!=(target/n).read_bytes():raise ValueError("METADATA_BINDING")
    result=d.stage(overflow,target,first,final,budget=spill_budget)
    if result["status"] not in ("STAGED_VERIFIED","ALREADY_PRESENT"):raise ValueError("SPILL_NOT_DURABLE")
    pair=l.read_json(target/"payload-pair.json")
    record=t.seal({"schema":"janus.nimb.payload.location.v1","run":rel.parts[0],"attempt":rel.parts[1],"path":str(target.relative_to(worktree)),"pair_sha256":pair["sha256"],"storage":"GIT_DURABLE_OVERFLOW","cache_authority":False})
    if pointer.exists():
        if l.read_json(pointer)!=record:raise ValueError("IMMUTABLE_LOCATION")
    else:l.write(pointer,record)
    return {**result,"status":"OVERFLOW_"+result["status"],"location":record,"central_used":d.usage(root),"spill_used":d.usage(overflow),"spill_budget":spill_budget}
def main():
    a=argparse.ArgumentParser();a.add_argument("--worktree",type=Path,required=True);a.add_argument("--dest",type=Path,required=True);a.add_argument("--first",type=Path);a.add_argument("--final",type=Path);a.add_argument("--download",type=Path);v=a.parse_args()
    first,final=d.find_source(v.download) if v.download else (v.first,v.final)
    r=route(v.worktree,v.dest,first,final)
    print("NIMB_HOMEOSTASIS="+t.canonical(r).decode(),flush=True)
    # Reuse the current native timeline commit. A HOLD on full snapshots
    # does not preclude staging a smaller, independently verified history.
    # Backfill mode is left unchanged; it has a different provenance scope.
    if not v.download:
        from janus_model.extensions import nimb_gradient_memory as g
        runtime=final.parent
        try:
            gr=g.stage(v.worktree,v.dest,runtime/"neural-activity/maat-r14b",
                       runtime/"brain-base.json")
        except (ValueError,TypeError,KeyError,OSError,EOFError,RuntimeError) as exc:
            gr={"status":"HOLD_GRADIENT_ARCHIVE","error":type(exc).__name__}
        print("NIMB_MAAT_GRADIENT_MEMORY="+t.canonical(gr).decode(),flush=True)
    if r["status"]=="HOLD_ALL_DURABLE_BUDGETS":raise SystemExit(3)
if __name__=="__main__":main()
