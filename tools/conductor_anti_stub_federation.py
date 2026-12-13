"""One source-pinned ANTI-STUB intake across canonical JANUS organs.
Uses existing CONDUCTOR manifest/GET membrane; no external source execution.
Historical AUTONOMY LOOP: freeze source, bounded work, persistent continuation.
"""
import base64
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import quote
from tools.conductor_organism_observation import read_manifest, gh_read, REPO, SHA
from tools.beacon_external_receiver import seal

MAX_BYTES = 180000
ROOT_REPO = "Hawkar-usls/Janus-Demiurge"

def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()

def scan(patcher, previous=None, read=gh_read):
    manifest, manifest_commit, manifest_sha = read_manifest(read)
    old = (previous or {}).get("federation",{}).get("organs",{})
    def one(item):
        key, member = item
        repo = member.get("repo")
        if not isinstance(repo,str) or not REPO.fullmatch(repo) or member.get("class") == "PRIVATE_GATED":
            return key, {"status":"HOLD_PRIVATE_OR_UNRESOLVED"}, []
        if repo == ROOT_REPO:
            return key, {"repository":repo,"status":"LOCAL_FIXED_SCOPE"}, []
        prior = old.get(key,{})
        meta = read("repos/"+repo+"/commits/main")
        head = (meta or {}).get("sha") if isinstance(meta,dict) else None
        if not isinstance(head,str) or not SHA.fullmatch(head):
            return key, {"repository":repo,"status":"HOLD_HEAD","cursor":prior.get("cursor","")}, []
        tree = read("repos/"+repo+"/git/trees/"+head+"?recursive=1")
        if not isinstance(tree,dict) or not isinstance(tree.get("tree"),list):
            return key, {"repository":repo,"status":"HOLD_TREE","cursor":prior.get("cursor","")}, []
        paths=[]
        for row in tree["tree"]:
            p=row.get("path","")
            if (not isinstance(p,str) or not re.fullmatch(r"[A-Za-z0-9_./-]+\.py",p)
                    or ".." in PurePosixPath(p).parts or p.startswith("/")
                    or row.get("type")!="blob" or row.get("mode")!="100644"
                    or type(row.get("size")) is not int or not 0<row["size"]<=MAX_BYTES
                    or not SHA.fullmatch(str(row.get("sha","")))
                    or any(part in {"tests","fixtures","archaeology","vendor","node_modules","venv","__pycache__","ancestry"} for part in PurePosixPath(p).parts)
                    or PurePosixPath(p).name.startswith("test_")):
                continue
            paths.append(row)
        paths.sort(key=lambda r:r["path"])
        if not paths:
            return key, {"repository":repo,"commit":head,"status":"HOLD_NO_ELIGIBLE_PYTHON","tree_truncated":tree.get("truncated")}, []
        cursor=prior.get("cursor","")
        row=next((x for x in paths if x["path"]>cursor),paths[0])
        p=row["path"]
        info={"repository":repo,"commit":head,"cursor":cursor,"attempted_path":p,"eligible_visible":len(paths),"tree_truncated":tree.get("truncated"),"status":"HOLD_SOURCE"}
        obj=read("repos/"+repo+"/contents/"+quote(p,safe="/")+"?ref="+head)
        try:
            if not isinstance(obj,dict) or obj.get("encoding")!="base64" or obj.get("path")!=p or obj.get("sha")!=row["sha"]:
                raise ValueError("BLOB_METADATA")
            raw=base64.b64decode("".join(obj["content"].split()),validate=True)
            if len(raw)!=row["size"] or git_blob(raw)!=row["sha"]:
                raise ValueError("BLOB_BYTES")
            d=patcher.inspect_anti_stub(path=p,source_bytes=raw)
            d=seal({**{k:v for k,v in d.items() if k!="sha256"},"repository":repo,
                    "source_commit":head,"source_git_blob":row["sha"]})
            info.update(status="SOURCE_SCANNED",cursor=p,source_blob=row["sha"],suspects=len(d["findings"]))
            return key,info,[d]
        except (ValueError,KeyError,TypeError,RecursionError):
            return key,info,[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(one,sorted(manifest["members"].items())))
    return {"manifest_commit":manifest_commit,"manifest_sha256":manifest_sha,
            "organs":{key:info for key,info,_ in results},
            "coverage":"ONE_ROTATING_ELIGIBLE_PYTHON_FILE_PER_PUBLIC_REMOTE_ORGAN_PER_CYCLE",
            "complete":False},[d for _,_,rows in results for d in rows]
