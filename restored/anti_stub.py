"""ANTI-STUB R1: source-bound diagnostic intake, never execution or repair admission."""
import ast
import hashlib
import json
from pathlib import PurePosixPath

SCHEMA = "janus.anti_stub.diagnostic.v1"
MAX_SOURCE = 1024 * 1024
MAX_FINDINGS = 256

def _seal(body):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return dict(body, sha256=hashlib.sha256(raw).hexdigest())

def _body(fn):
    b = fn.body
    if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
        b = b[1:]
    return b

def _decorator_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""

def _constant_return(node):
    return isinstance(node, ast.Return) and (node.value is None or
        isinstance(node.value, ast.Constant) or
        isinstance(node.value, (ast.List, ast.Tuple, ast.Set)) and not node.value.elts or
        isinstance(node.value, ast.Dict) and not node.value.keys)

def _abstract_raise(node):
    if not isinstance(node, ast.Raise):
        return False
    exc = node.exc
    if isinstance(exc, ast.Call):
        exc = exc.func
    return _decorator_name(exc) == "NotImplementedError"

def inspect_source(*, path, source_bytes):
    """Report suspects, not proven defects. Exact bytes, no imports of target."""
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or p.suffix != ".py" or str(p) != path or "\\" in path:
        raise ValueError("SOURCE_PATH")
    if not isinstance(source_bytes, bytes) or not 0 < len(source_bytes) <= MAX_SOURCE:
        raise ValueError("SOURCE_SIZE")
    digest = hashlib.sha256(source_bytes).hexdigest()
    findings = []
    scope = "TEST_OR_ARCHIVE" if (p.parts[0] in {"tests", "archaeology", "fixtures"} or p.name.startswith("test_")) else "UNRESOLVED_REACHABILITY"
    def add(node, symbol, kind, disposition):
        if len(findings) >= MAX_FINDINGS:
            return
        findings.append({"symbol": symbol, "line": node.lineno, "end_line": getattr(node, "end_lineno", node.lineno),
                         "kind": kind, "disposition": disposition})
    try:
        tree = ast.parse(source_bytes)
    except (SyntaxError, ValueError, RecursionError):
        return _seal({"schema": SCHEMA, "path": path, "source_sha256": digest,
                      "status": "HOLD_PARSE", "findings": [], "scope": scope,
                      "coverage": "PARSE_FAILED", "execution_authority": False, "patch_authority": False})
    def visit(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = _body(node)
                symbol = prefix + node.name
                abstract = any(_decorator_name(d) in {"abstractmethod", "abstractproperty"} for d in node.decorator_list)
                if abstract or len(body) == 1 and _abstract_raise(body[0]):
                    add(node, symbol, "ABSTRACT_OR_UNIMPLEMENTED", "REVIEW_CONCRETE_REACHABILITY")
                elif not body or len(body) == 1 and (isinstance(body[0], ast.Pass) or
                        isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis):
                    add(node, symbol, "EMPTY_BODY", "REVIEW_REQUIRED")
                elif len(body) == 1 and _constant_return(body[0]):
                    value = body[0].value
                    # A constant False/None can be intentional fail-closed behavior.
                    kind = "CONSTANT_SUCCESS_SUSPECT" if isinstance(value, ast.Constant) and value.value is True else "CONSTANT_RETURN"
                    add(node, symbol, kind, "REVIEW_REQUIRED_NOT_A_REPAIR_VERDICT")
                visit(node.body, symbol + ".")
    visit(tree.body)
    return _seal({"schema": SCHEMA, "path": path, "source_sha256": digest,
                  "status": "SUSPECTS_REPORTED" if findings else "NO_MATCH_IN_BOUNDED_SCAN",
                  "scope": scope, "coverage": "LIMIT_REACHED" if len(findings) >= MAX_FINDINGS else "FUNCTION_BODY_PATTERNS_ONLY",
                  "findings": findings, "execution_authority": False, "patch_authority": False,
                  "next_gates": ["ACTIVE_CALLSITE", "META_REGISTRY_LINEAGE", "INDUS", "MONKEYPATCHER_PROBATION", "INDEPENDENT_EXAM", "NIMB"]})
