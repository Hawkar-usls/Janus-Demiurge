"""Migrate archived state and resume on two PyTorch versions. No production authority."""
import argparse,copy,json,os,shutil,random
from pathlib import Path
import torch
from research.mcp_orchestrator.r23a import diagnostic as d
from research.mcp_orchestrator.r22 import recovery_exam as e
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,sha
from research.mcp_orchestrator.r23b import genome as g
ARCHIVE="fa0baf868862f834dbb8c39f82c37e61c869aa1c"
SOURCE="855ba4c88f7a381f696df026d23e2ef9f88111a0e94e5268ff7418765977bc46"
BASELINE="dbd820713bc6f0fad87d6e6f46654d1f3fd2265f8da8295b732f133574b443dc"
ROOT="research/mcp_orchestrator/r23a_ledger/47656855090/1/r23a-source-fp64"
def same(a,b):
    ta,ra=g.pack(a);tb,rb=g.pack(b)
    return ta==tb and ra==rb
def reject(fn):
    try:fn()
    except (ValueError,KeyError,TypeError,RuntimeError,OverflowError):return True
    return False
def produce(archive,out):
    source=archive/ROOT
    saved=g.validate_state(d.load_bound(source/"step09.pt",SOURCE))
    origin={"archive_commit":ARCHIVE,"path":ROOT+"/step09.pt","checkpoint_sha256":SOURCE,"baseline_sha256":BASELINE}
    v1=g.export(saved,out/"v1",1,origin)
    v2=g.migrate_v1_v2(out/"v1",out/"v2",v1["sha256"])
    a,_=g.import_state(out/"v1",v1["sha256"]);b,_=g.import_state(out/"v2",v2["sha256"])
    assert same(saved,a) and same(a,b) and v1["payload_sha256"]==v2["payload_sha256"]
    controls={}
    # All negative controls are on copies. Original v1/v2 stay immutable.
    for name in ("tampered_payload","tampered_manifest","unknown_version","foreign_parent","bad_offset"):
        p=out/("negative_"+name);shutil.copytree(out/"v2",p)
        m=json.loads((p/"genome.json").read_text());raw=(p/"tensors.bin").read_bytes()
        if name=="tampered_payload":(p/"tensors.bin").write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        elif name=="tampered_manifest":m["step"]=24
        else:
            if name=="unknown_version":m["version"]=99
            elif name=="foreign_parent":m["base_sha256"]="a"*64
            else:
                # Find first tensor and corrupt its offset, then reseal.
                def alter(x):
                    if isinstance(x,dict):
                        if x.get("t")=="tensor":x["offset"]+=1;return True
                        return any(alter(v) for v in x.values())
                    if isinstance(x,list):return any(alter(v) for v in x)
                    return False
                assert alter(m["tree"])
            m=seal({k:v for k,v in m.items() if k!="sha256"})
        if name!="tampered_payload":(p/"genome.json").write_bytes(canonical(m)+b"\n")
        controls[name]=reject(lambda:g.import_state(p))
        shutil.rmtree(p)
    controls["wrong_seal"]=reject(lambda:g.import_state(out/"v2","0"*64))
    controls["wrong_migration_path"]=reject(lambda:g.migrate_v1_v2(out/"v2",out/"bad",v2["sha256"]))
    controls["rollback"]=same(g.import_state(out/"v1",v1["sha256"])[0],saved)
    assert all(controls.values())
    r=seal({"schema":"janus.mcp.r23b.export","run":int(os.environ["GITHUB_RUN_ID"]),"head":os.environ["WORKER_COMMIT"],"v1":v1["sha256"],"v2":v2["sha256"],"payload_sha256":v2["payload_sha256"],"lossless":True,"controls":controls,"production_authority":False})
    g.save(out/"export.json",canonical(r)+b"\n");print("MCP_R23B_EXPORT="+canonical(r).decode(),flush=True)
def behavior(state):
    route,opt,rng=d.prepare("fp64")
    route.adapter.load_state_dict(state["adapter"],strict=True)
    route.eval()
    rows=e.make_rows("test")[:16]
    answers=[]
    # Fixed diagnostic probes; no claim of novel capability.
    with torch.no_grad():
        for row in rows:
            x,y=e.make_batch([row],[0],answer_only=True)
            z,loss=route(x,y)
            answers.append({"predictions_sha256":sha(z.argmax(-1).tolist()),"loss_hex":float(loss).hex(),"logits_sha256":e.tensor_digest(z)})
    return answers
def consume(archive,source,out):
    export=json.loads((source/"export.json").read_text())
    assert export["run"]==int(os.environ["GITHUB_RUN_ID"]) and export["head"]==os.environ["WORKER_COMMIT"] and all(export["controls"].values())
    a,m1=g.import_state(source/"v1",export["v1"]);b,m2=g.import_state(source/"v2",export["v2"])
    legacy=g.validate_state(d.load_bound(archive/ROOT/"step09.pt",SOURCE))
    baseline=g.validate_state(d.load_bound(archive/ROOT/"baseline.pt",BASELINE))
    assert same(legacy,a) and same(a,b) and m2["migration"]["from_manifest_sha256"]==m1["sha256"]
    # Compare two formats under the same runtime, then independently against
    # the original archived baseline. Numeric compatibility cannot imply exact.
    fp=d.fingerprint("fp64");risk="EXACT_UNPROVEN__ARCHIVED_PROFILE_AND_RUNTIME_CHECK_REQUIRED"
    ba=behavior(legacy);bb=behavior(b);assert ba==bb
    restored,base,n=d.train("fp64",out,b)
    assert n==15 and restored["trace"][:9]==legacy["trace"] and e.sha256_file(e.PROMOTED)==g.PARENT
    pairs={k:[sha(e.tree_digest(baseline[k])),sha(e.tree_digest(restored[k]))] for k in d.FIELDS}
    measures={k:d.numerical(baseline[k],restored[k],1e-10,1e-8) for k in ("adapter","optimizer","probe_logits")}
    trace=[]
    for u,v in zip(baseline["trace"],restored["trace"],strict=True):
        x,y=float.fromhex(u["loss_hex"]),float.fromhex(v["loss_hex"])
        trace.append({"step":u["step"],"exact":u==v,"batch_equal":u["batch_sha256"]==v["batch_sha256"],"loss_abs":abs(x-y),"loss_within":abs(x-y)<=1e-10+1e-8*abs(x)})
    exact=all(x==y for x,y in pairs.values()) and all(t["exact"] for t in trace)
    portable=all(v["within"] for v in measures.values()) and all(t["batch_equal"] and t["loss_within"] for t in trace) and all(pairs[k][0]==pairs[k][1] for k in ("python_rng","torch_rng"))
    # Final exported state remains isolated. Identity is the current run.
    final=g.export(restored,out/"final",1,{"source_manifest":m2["sha256"],"historical_source":SOURCE})
    assert same(g.import_state(out/"final",final["sha256"])[0],restored)
    r=seal({"schema":"janus.mcp.r23b.exam","run":int(os.environ["GITHUB_RUN_ID"]),"head":os.environ["WORKER_COMMIT"],"fingerprint":fp,"source_manifest":m2["sha256"],"final_manifest":final["sha256"],"lossless_format_migration":True,"rollback_verified":True,"same_runtime_probe_matches":len(ba),"probe_count":16,"probe_digest":sha(ba),"exact_pass":exact,"portable_diagnostic_pass":portable,"exact_pairs":sum(x==y for x,y in pairs.values()),"pairs":pairs,"numeric":measures,"trace":trace,"resumed_steps":n,"repeat_saved_steps":0,"risk":risk,"frozen_parent":g.PARENT,"production_authority":False,"gs_credit":0})
    g.save(out/"report.json",canonical(r)+b"\n");print("MCP_R23B_REPORT="+canonical(r).decode(),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("produce","consume"));p.add_argument("--archive",type=Path,required=True);p.add_argument("--source",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);d.configure("fp64")
    if a.mode=="produce":produce(a.archive,a.out)
    else:consume(a.archive,a.source,a.out)
if __name__=="__main__":main()
