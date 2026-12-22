"""Read-only compatibility census for every tracked Python source.

Compiles source without importing/executing it. Import-root results are
diagnostics, not dependency or runtime correctness attestations.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter

MAX_FILE_BYTES = 8_000_000

def tracked(root):
    raw = subprocess.check_output(
        ["git","-C",str(root),"ls-files","-z","--","*.py"], timeout=90)
    return sorted(set(Path(x.decode("utf-8")) for x in raw.split(b"\x00") if x))

def inspect_source(path, root, known):
    rel = path.as_posix()
    full = root / path
    row = {"path":rel,"sha256":None,"syntax":"UNKNOWN","unresolved_import_roots":[]}
    try:
        if (path.is_absolute() or ".." in path.parts or full.is_symlink()
                or not full.is_file() or not full.resolve().is_relative_to(root.resolve())
                or full.stat().st_size > MAX_FILE_BYTES):
            row["reason"]="UNSAFE_OR_OVERSIZE_SOURCE"
            return row
        raw = full.read_bytes()
        row["sha256"]=hashlib.sha256(raw).hexdigest()
        compile(raw,rel,"exec",dont_inherit=True)
        tree=ast.parse(raw,filename=rel)
        imports=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                imports.update(n.name.split(".")[0] for n in node.names)
            elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module:
                imports.add(node.module.split(".")[0])
        row["syntax"]="PASS"
        row["unresolved_import_roots"]=sorted(imports-known)
    except SyntaxError as exc:
        row.update(syntax="FAIL",reason=exc.msg,line=exc.lineno,column=exc.offset)
    except (OSError,UnicodeError,ValueError,RecursionError) as exc:
        row["reason"]=type(exc).__name__
    return row

def audit(root):
    files=tracked(root)
    modules={p.parts[0] if len(p.parts)>1 else p.stem for p in files}
    # Bare sibling imports may resolve under a script's actual sys.path.
    # Count these as possibly local, not proven importable.
    modules.update(p.stem for p in files)
    known=modules|set(sys.stdlib_module_names)|set(importlib.metadata.packages_distributions())
    results=[inspect_source(p,root,known) for p in files]
    counts=Counter(r["syntax"] for r in results)
    return {"schema":"janus.python.compatibility.audit.r1",
            "head":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],timeout=15).decode().strip(),
            "python":sys.version,"tracked_py_files":len(files),"syntax_counts":dict(counts),
            "unresolved_import_root_counts":dict(Counter(x for r in results for x in r["unresolved_import_roots"])),
            "status":"INCOMPATIBILITIES_FOUND" if counts["FAIL"] else
                     "INCOMPLETE" if counts["UNKNOWN"] or not files else "SYNTAX_PASS_ONLY",
            "runtime_compatibility_proven":False,"training_authority":False,"files":results}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PYTHON_COMPATIBILITY",json.dumps({k:v for k,v in report.items() if k!="files"},sort_keys=True))

if __name__=="__main__":
    main()
