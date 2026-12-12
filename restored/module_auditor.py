from __future__ import annotations
import ast, hashlib
from typing import Any

SCHEMA="janus.module_audit.receipt.v1"
FORBIDDEN_IMPORT_ROOTS={"subprocess","socket","ctypes"}
FORBIDDEN_CALLS={
    "eval","exec","compile","__import__","input",
    "os.system","os.popen","sys.exit","shutil.rmtree",
    "subprocess.call","subprocess.Popen"
}
BARE_MARKERS={"python","py"}

def _call_name(node: ast.Call) -> str|None:
    if isinstance(node.func,ast.Name): return node.func.id
    if isinstance(node.func,ast.Attribute):
        parts=[]; cur=node.func
        while isinstance(cur,ast.Attribute):
            parts.append(cur.attr); cur=cur.value
        if isinstance(cur,ast.Name):
            parts.append(cur.id); return ".".join(reversed(parts))
    return None

def audit_source(source:str)->dict[str,Any]:
    sha=hashlib.sha256(source.encode("utf-8")).hexdigest()
    findings=[]
    try:
        tree=ast.parse(source)
    except SyntaxError as e:
        return {"schema":SCHEMA,"source_sha256":sha,"status":"REJECT","findings":[{"kind":"SYNTAX","line":e.lineno,"message":e.msg}]}
    has_async_run=False
    for node in ast.walk(tree):
        if isinstance(node,ast.AsyncFunctionDef) and node.name=="run":
            args=[a.arg for a in node.args.args]
            if args and args[0]=="core": has_async_run=True
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[]
            if isinstance(node,ast.Import): names=[a.name.split(".")[0] for a in node.names]
            elif node.module: names=[node.module.split(".")[0]]
            for name in names:
                if name in FORBIDDEN_IMPORT_ROOTS:
                    findings.append({"kind":"FORBIDDEN_IMPORT","name":name,"line":getattr(node,"lineno",None)})
        if isinstance(node,ast.Call):
            fn=_call_name(node)
            if fn in FORBIDDEN_CALLS:
                findings.append({"kind":"FORBIDDEN_CALL","name":fn,"line":getattr(node,"lineno",None)})
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Name) and node.value.id in BARE_MARKERS:
            findings.append({"kind":"BARE_LANGUAGE_MARKER","name":node.value.id,"line":getattr(node,"lineno",None)})
    if not has_async_run:
        findings.append({"kind":"ABI_MISSING","required":"async def run(core)"})
    return {"schema":SCHEMA,"source_sha256":sha,"status":"PASS_STATIC" if not findings else "REJECT",
            "findings":findings,
            "boundary":"STATIC_ANALYSIS_ONLY_NOT_RUNTIME_OR_SECURITY_PROOF"}


def inspect_inventory_source(source: str, path: str) -> dict[str, Any]:
    """Static inventory only. Never substitutes for audit_source admission.
    Path and AST evidence describe candidate roles, not runtime compatibility.
    """
    from pathlib import PurePosixPath
    p=PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.suffix!=".py":
        raise ValueError("INVENTORY_PATH")
    strict=audit_source(source)
    findings=[v for v in strict["findings"] if v["kind"]!="ABI_MISSING"]
    try:
        tree=ast.parse(source)
    except SyntaxError:
        return {"schema":"janus.module_inventory.audit.v2","path":path,"source_sha256":strict["source_sha256"],
                "role":"UNPARSEABLE","compatibility":"HOLD_PARSE","strict_audit_status":strict["status"],
                "findings":findings,"execution_authority":False}
    async_entries=[]
    updates=[]
    for n in tree.body:
        if isinstance(n,ast.AsyncFunctionDef) and n.name=="run":
            args=n.args.posonlyargs+n.args.args
            async_entries.append({"name":n.name,"line":n.lineno,"first_argument":args[0].arg if args else None})
        if isinstance(n,ast.ClassDef):
            for f in n.body:
                if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)) and f.name=="update":
                    updates.append({"class":n.name,"line":f.lineno,"async":isinstance(f,ast.AsyncFunctionDef)})
    strict_core=any(v["first_argument"]=="core" for v in async_entries)
    main_guard=any(isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and
                   isinstance(n.test.left,ast.Name) and n.test.left.id=="__name__" and
                   any(isinstance(c,ast.Constant) and c.value=="__main__" for c in n.test.comparators)
                   for n in tree.body)
    if p.parts[0]=="tests" or p.name.startswith("test_"):role="TEST"
    elif p.parts[0]=="archaeology":role="HISTORICAL_ARCHIVE"
    elif p.parts[:2]==("rex","candidates"):role="REX_CANDIDATE"
    elif strict_core:role="ASYNC_CORE_CANDIDATE"
    elif updates:role="CLASS_UPDATE_CANDIDATE"
    elif main_guard or p.parts[0]=="tools":role="TOOL_OR_ENTRYPOINT"
    elif async_entries:role="OTHER_ASYNC_CANDIDATE"
    else:role="LIBRARY_OR_UNCLASSIFIED"
    compatibility=("HOLD_STATIC_FINDINGS" if findings else
                   "REVIEW_REQUIRED" if role in {"ASYNC_CORE_CANDIDATE","CLASS_UPDATE_CANDIDATE","OTHER_ASYNC_CANDIDATE","REX_CANDIDATE"} else
                   "ABI_NOT_APPLICABLE_TO_INVENTORY_ROLE")
    return {"schema":"janus.module_inventory.audit.v2","path":path,"source_sha256":strict["source_sha256"],
            "role":role,"compatibility":compatibility,"strict_audit_status":strict["status"],
            "findings":findings,"strict_abi_missing":any(v["kind"]=="ABI_MISSING" for v in strict["findings"]),
            "abi_evidence":{"top_level_async_run":async_entries,"class_update":updates,"main_guard":main_guard},
            "execution_authority":False,"boundary":"STATIC_ROLE_HINT_ONLY__NO_IMPORT_OR_ADMISSION"}
