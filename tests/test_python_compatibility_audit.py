from pathlib import Path
from tools.python_compatibility_audit import inspect_source

def test_syntax_does_not_execute(tmp_path):
    p=tmp_path/"example.py"
    p.write_text("raise RuntimeError('never execute')\nimport hypothetical_dependency\n")
    row=inspect_source(Path("example.py"),tmp_path,set())
    assert row["syntax"]=="PASS"
    assert row["unresolved_import_roots"]==["hypothetical_dependency"]
    assert len(row["sha256"])==64

def test_syntax_error_and_symlink(tmp_path):
    p=tmp_path/"broken.py"
    p.write_text("def incomplete(\n")
    assert inspect_source(Path("broken.py"),tmp_path,set())["syntax"]=="FAIL"
    (tmp_path/"link.py").symlink_to(p)
    assert inspect_source(Path("link.py"),tmp_path,set())["syntax"]=="UNKNOWN"
