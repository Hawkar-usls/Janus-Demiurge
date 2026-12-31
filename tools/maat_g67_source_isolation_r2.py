"""Fail-closed MAAT source isolation and frozen panel admission; no model scoring."""
import hashlib
import json
import os
from pathlib import Path

ROLES=("training","validation","spent_exam","acquisition","application","retention","heredity","autonomy")
REQUIRED=("source_id","source_version","content_sha256","semantic_group_sha256","family","captured_at_utc")
OUT=Path("runtime/g67-maat-isolation-r2/receipt.json")
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def check(manifest):
    errors=[]
    if not isinstance(manifest,dict) or manifest.get("schema")!="janus.maat.g67.isolation_manifest.r2":
        return ["INVALID_MANIFEST_SCHEMA"]
    if manifest.get("candidate_sha256") is None or not isinstance(manifest.get("candidate_sha256"),str) or len(manifest["candidate_sha256"])!=64:
        errors.append("CANDIDATE_BINDING_MISSING")
    if manifest.get("frozen_before_scoring") is not True:
        errors.append("FREEZE_BEFORE_SCORING_NOT_PROVEN")
    partitions=manifest.get("partitions")
    if not isinstance(partitions,dict):
        return errors+["PARTITIONS_MISSING"]
    if set(partitions)!=set(ROLES):
        errors.append("PARTITIONS_INCOMPLETE")
    seen={}
    for role in ROLES:
        rows=partitions.get(role)
        if not isinstance(rows,list) or not rows:
            errors.append("MISSING_PROVENANCE_"+role.upper())
            continue
        for index,row in enumerate(rows):
            if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k] for k in REQUIRED):
                errors.append("INVALID_SOURCE_ROW_"+role.upper()+"_"+str(index))
                continue
            if len(row["content_sha256"])!=64 or len(row["semantic_group_sha256"])!=64:
                errors.append("INVALID_HASH_"+role.upper()+"_"+str(index))
                continue
            # Exact source, version, bytes and semantic family must not cross roles.
            for key in (("id",row["source_id"]),("version",row["source_id"],row["source_version"]),
                        ("bytes",row["content_sha256"]),("semantic",row["semantic_group_sha256"])):
                if key in seen and seen[key]!=role:
                    errors.append("CROSS_PARTITION_OVERLAP_"+key[0].upper())
                seen.setdefault(key,role)
    return sorted(set(errors))
def main():
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    path=Path("runtime/g67-maat-isolation-r2/input-manifest.json")
    manifest=json.loads(path.read_text()) if path.is_file() else None
    errors=check(manifest)
    receipt={"schema":"janus.maat.g67.isolation_receipt.r2","manifest_present":manifest is not None,
             "manifest_sha256":digest(manifest) if manifest is not None else None,
             "isolation_proven":not errors,"errors":errors,"exam_admitted":False,
             "candidate_scored":False,"production_authority":False,
             "maat_status":"HOLD","reason":"INDEPENDENT_EXAM_EXECUTION_NOT_PROVEN" if not errors else "SOURCE_ISOLATION_NOT_PROVEN"}
    receipt["sha256"]=digest(receipt)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print("G67_MAAT_ISOLATION="+json.dumps(receipt,sort_keys=True))
    # Missing evidence is an explicit HOLD receipt, not a green proof.
    # HOLD is a valid audited result; never convert it into exam PASS.


# Exact archived source custody is a prerequisite, not the complete eight-role proof.
# These IDs and byte hashes bind the exact lineage examined by CSTL, not G68-A/B.
def audit_archives(root):
    import re
    import zipfile
    from collections import Counter
    def sha(raw):return hashlib.sha256(raw).hexdigest()
    def seal_ok(obj):
        return obj.get("sha256")==sha(json.dumps({k:v for k,v in obj.items() if k!="sha256"},sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    def need(condition,reason):
        if not condition:raise ValueError(reason)
    anchors={
        67:("948273a00fa30b73a635af7867765967b873ae658441e738da6bf03adf80b7b1","2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084","f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba","training-receipt.json","0d28788dc654899c71237b8f8bebf3638605337bf812537daeeece6206cadc60",51458053365,17715578222),
        68:("a18a55138a31bbe5738861d30b83c4c38489033cbc063f7349403ade49fed92c","f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba","955f45f84e4ed7c1b98ce8fb1ca8d2d5eeac19fae5d7adf6539f215ea809bd5a","generation-receipt.json","613dbc05b5d09d6fc5b9872daf044139cab81e907c8d24050ff6af01bd8f5b15",52130957126,17985380377)}
    reports={}
    for gen,(zip_sha,parent,child,receipt_name,receipt_sha,run,aid) in anchors.items():
        raw=(root/f"G{gen}.zip").read_bytes()
        need(sha(raw)==zip_sha,"ZIP_SHA:"+str(gen))
        with zipfile.ZipFile(root/f"G{gen}.zip") as z:
            names=z.namelist()
            def member(n):
                need(names.count(n)==1 and z.getinfo(n).file_size<=12_000_000,"ARTIFACT_MEMBER:"+n)
                return z.read(n)
            need(sha(member("candidate.pt"))==child,"CHECKPOINT_SHA")
            producer_raw=member(receipt_name)
            need(sha(producer_raw)==receipt_sha,"PRODUCER_SHA")
            producer=json.loads(producer_raw)
            continuity=json.loads(member("continuity/latest.json"))["manifest"]
            continuation=json.loads(member("continuity/latest-receipt.json"))
            need(seal_ok(continuity) and seal_ok(continuation),"CONTINUITY_SEAL")
            ident=continuity["identity"]
            need(ident["parent"]==parent and continuation["manifest_sha256"]==continuity["sha256"]
                 and continuation["step"]==continuation["target"]==12,"LINEAGE_BINDING")
            if gen==67:
                need(producer["parent_checkpoint_sha256"]==parent and producer["candidate_checkpoint_sha256"]==child
                     and producer["continuity"]["receipt"]==continuation,"FOUNDER_BINDING")
            else:
                need(seal_ok(producer) and producer["founder_sha256"]==parent and producer["candidate_sha256"]==child
                     and producer["founder_continuity_manifest_sha256"]==reports["G67"]["continuity_manifest_sha256"]
                     and producer["descendant_continuity_manifest_sha256"]==continuity["sha256"]
                     and producer["descendant_continuity_receipt_sha256"]==continuation["sha256"]
                     and producer["training_corpus_sha256"]==ident["train"] and producer["holdout_sha256"]==ident["holdout"],"DESCENDANT_BINDING")
            cm_raw=member("corpus/corpus_manifest.json")
            need(sha(cm_raw)==ident["corpus"],"CORPUS_MANIFEST_SHA")
            manifest=json.loads(cm_raw)
            rows=manifest["records"]
            expected={role:Counter((r["path"],r["sha256"]) for r in rows if r["split"]==role) for role in ("train","holdout")}
            need(sum(sum(c.values()) for c in expected.values())==len(rows)==manifest["record_count"],"RECORD_COUNT")
            path_sets={k:{p for p,h in c} for k,c in expected.items()}
            sha_sets={k:{h for p,h in c} for k,c in expected.items()}
            counts={"train":sum(expected["train"].values()),"holdout":sum(expected["holdout"].values())}
            result={"producer_run":run,"artifact_id":aid,"zip_sha256":zip_sha,
                    "parent_sha256":parent,"candidate_sha256":child,"producer_receipt_sha256":receipt_sha,
                    "continuity_manifest_sha256":continuity["sha256"],"continuity_receipt_sha256":continuation["sha256"],
                    "corpus_manifest_sha256":sha(cm_raw),"claimed_train_sha256":ident["train"],"claimed_holdout_sha256":ident["holdout"],
                    "registry_source_commit":manifest["source_commit"],"manifest_record_counts":counts,
                    "manifest_cross_role_path_count":len(path_sets["train"] & path_sets["holdout"]),
                    "manifest_cross_role_file_sha_count":len(sha_sets["train"] & sha_sets["holdout"]),
                    "missing_original_members":[n for n in ("corpus/train.txt","corpus/holdout.txt") if n not in names],
                    "raw_original_corpus_verified":False,"semantic_disjointness_proven":False,
                    "spent_exam_exclusion_proven":False,"full_source_isolation":"HOLD"}
            if not result["missing_original_members"]:
                train=member("corpus/train.txt"); hold=member("corpus/holdout.txt")
                need(sha(train)==ident["train"] and sha(hold)==ident["holdout"],"EXACT_CORPUS_BYTES")
                need(len(train)==manifest["train_bytes"] and len(hold)==manifest["holdout_bytes"],"CORPUS_SIZES")
                result["raw_original_corpus_verified"]=True
            if gen==67:
                need(result["raw_original_corpus_verified"],"G67_ORIGINAL_BYTES_REQUIRED")
                reg=member("corpus/registry_train.txt"); key=member("keymaster/training.txt")
                need(train.startswith(reg+key),"TRAIN_COMPONENT_ORDER")
                arc=manifest["arxiv_primary_learning"]; frontier=manifest["frontier_memory"]
                off=arc["training_pack_offset_bytes"]; start=len(reg)+len(key)
                need(start<=off<=len(train),"TRAIN_COMPONENT_OFFSETS")
                components={"registry":reg,"keymaster":key,"frontier":train[start:off],"arxiv":train[off:]}
                need(len(reg)==manifest["registry_train_bytes"] and len(key)==manifest["keymaster_training_bytes"]
                     and sha(key)==manifest["keymaster_training_pack_sha256"]
                     and len(components["frontier"])==frontier["training_bytes"]
                     and sha(components["frontier"])==frontier["training_pack_sha256"]
                     and len(components["arxiv"])==arc["training_bytes"]
                     and sha(components["arxiv"])==arc["training_pack_sha256"],"COMPONENT_BINDINGS")
                material=sha(json.dumps({"train":sha(reg),"holdout":sha(hold)},sort_keys=True).encode())
                need(material==manifest["registry_selected_material_sha256"],"REGISTRY_SELECTED_MATERIAL")
                # The archived envelopes identify declared source records. They do not
                # prove the original source-file bytes or the particular sampled rows.
                pattern=rb'<JANUS_REGISTRY_RECORD path=("(?:[^"\\]|\\.)*") sha256=([0-9a-f]{64})(?: [^>]*?)?>'
                def headers(data):
                    return Counter((json.loads(p.decode()),h.decode()) for p,h in re.findall(pattern,data))
                actual={"train":headers(reg),"holdout":headers(hold)}
                need(actual==expected,"SOURCE_ENVELOPES_MISMATCH")
                need(headers(train)==expected["train"],"EXTRA_REGISTRY_ENVELOPES")
                # A 128-token context plus its next byte is a complete 129-byte
                # training/evaluation window. Count exact overlap; do not equate
                # repeated boilerplate with semantic leakage or mark a gate PASS.
                width=ident["config"]["context_length"]+1
                need(width==129,"CONTEXT_IDENTITY")
                held={hold[i:i+width] for i in range(len(hold)-width+1)}
                overlap=set()
                hits=0
                for i in range(len(train)-width+1):
                    w=train[i:i+width]
                    if w in held:
                        hits+=1;overlap.add(w)
                hcounts=sum(hold[i:i+width] in overlap for i in range(len(hold)-width+1))
                result.update({"registry_envelopes_match_manifest":True,
                    "registry_selected_material_sha256":material,
                    "component_bytes_and_sha256":{k:{"bytes":len(v),"sha256":sha(v)} for k,v in components.items()},
                    "training_bytes":len(train),"holdout_bytes":len(hold),
                    "exact_context_plus_next_byte_overlap":{"window_bytes":width,"unique_shared_windows":len(overlap),
                        "training_window_occurrences":hits,"holdout_window_occurrences":hcounts,
                        "shared_window_hash_manifest_sha256":digest(sorted(sha(w) for w in overlap)),
                        "scope":"RAW_BYTE_WINDOW_OVERLAP_NOT_SEMANTIC_TEST_OR_SAMPLED_BATCH_REPLAY"},
                    "source_record_claims_verified_against_archived_envelopes":True,
                    "original_registry_source_file_bytes_reverified":False,
                    "source_row_to_exact_gradient_proven":False})
            reports[f"G{gen}"]=result
    report={"schema":"janus.maat.g67.exact_archived_source_custody.r1",
            "run_id":os.environ["GITHUB_RUN_ID"],"head_sha":os.environ["GITHUB_SHA"],
            "status":"VERIFIED_PARTIAL_CUSTODY_SOURCE_ISOLATION_HOLD","generations":reports,
            "full_source_isolation":"HOLD","maat_status":"HOLD","survive_status":"HOLD",
            "exam_admitted":False,"candidate_scored":False,"gradient_updates":0,"production_authority":False}
    report["sha256"]=digest(report)
    target=OUT.parent/"byte-custody.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("G67_EXACT_SOURCE_CUSTODY="+json.dumps(report,sort_keys=True))

def custody_main():
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("AUTHORIZED_ACTIONS_ONLY")
    audit_archives(OUT.parent)

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--byte-custody"]:
        custody_main()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("UNKNOWN_ARGUMENT")
