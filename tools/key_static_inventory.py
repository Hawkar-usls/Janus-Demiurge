"""KEY R1 — static inventory of repository credential references.
No access to secret values, no provider calls, no secret environment injection.
This is a reference inventory, not the GitHub Settings secret registry.
"""
import argparse, json, re, subprocess
from pathlib import Path
DOT = re.compile(r"\bsecrets\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)", re.I)
BRACKET = re.compile(r"\bsecrets\s*\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\]", re.I)
DYNAMIC = re.compile(r"\bsecrets\s*\[(?!\s*['\"][A-Za-z_][A-Za-z0-9_]*['\"]\s*\])", re.I)
INHERIT = re.compile(r"^\s*secrets\s*:\s*inherit\s*(?:#.*)?$", re.I)
WHOLE = re.compile(r"\b(?:toJSON|toJson)\s*\(\s*secrets\s*\)", re.I)
def run(*args):
    return subprocess.check_output(["git",*args])
def collect(ref):
    sha=run("rev-parse",ref).decode().strip()
    files=run("ls-tree","-r","--name-only","-z",sha,".github/workflows",".github/actions").decode().split("\0")
    files=[p for p in files if p.endswith((".yml",".yaml"))]
    refs={}; ambiguous=[]
    for path in files:
        contents=run("show",sha+":"+path).decode("utf-8",errors="replace")
        for i,line in enumerate(contents.splitlines(),1):
            if line.lstrip().startswith("#"): continue
            for name in set(DOT.findall(line)+BRACKET.findall(line)):
                refs.setdefault(name.upper(),[]).append({"path":path,"line":i})
            for typ,pat in (("DYNAMIC_INDEX",DYNAMIC),("INHERIT",INHERIT),("WHOLE_CONTEXT",WHOLE)):
                if pat.search(line): ambiguous.append({"path":path,"line":i,"kind":typ})
    names=sorted(refs)
    return {"schema":"janus.key.static_inventory.v1","commit":sha,"files_scanned":len(files),
      "named_references":len(names),"custom_secret_references":len([x for x in names if x!="GITHUB_TOKEN"]),
      "registry_listing":False,"values_accessed":False,"provider_calls":0,
      "names":names,"references":{k:refs[k] for k in names},"ambiguous":ambiguous,
      "status":"REFERENCE_ONLY__REGISTRY_METADATA_UNVERIFIED"}
def test():
    assert DOT.findall("${{ secrets.TEST_KEY }}")==["TEST_KEY"]
    assert BRACKET.findall("${{ secrets['EXAMPLE'] }}")==["EXAMPLE"]
    assert DYNAMIC.search("${{ secrets[inputs.name] }}")
    assert not DYNAMIC.search("${{ secrets['EXAMPLE'] }}")
    assert INHERIT.search("  secrets: inherit")
    assert WHOLE.search("toJSON(secrets)")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--ref",default="HEAD");p.add_argument("--out",default="key-inventory.json");a=p.parse_args()
    test()
    d=collect(a.ref);Path(a.out).write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in d.items() if k not in ("references",)},indent=2))
