import importlib.util
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("original_integrator",ROOT/"janus_genesis/module_integrator.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_native_relative_import_and_single_class_identity(tmp_path, monkeypatch):
    root=tmp_path/"janus_genesis"
    root.mkdir()
    (root/"helper.py").write_text("VALUE=7\n")
    (root/"engine.py").write_text("""from .helper import VALUE
class Engine:
    def __init__(self, world):
        self.world=world
        self.count=VALUE
    def update(self):
        self.count+=1
    def save_state(self):
        return {"count": self.count}
""")
    (root/"alias.py").write_text("from .engine import Engine\n")
    (root/"bad.py").write_text("raise RuntimeError('test import error')\n")
    (root/"broken.py").write_text("""class Broken:
    def __init__(self, missing):
        pass
    def update(self):
        pass
class Failing:
    def __init__(self):
        pass
    def update(self):
        raise RuntimeError('test update failure')
""")
    pkg=types.ModuleType("janus_genesis")
    pkg.__path__=[str(root)]
    monkeypatch.setitem(sys.modules,"janus_genesis",pkg)
    for name in ("helper","engine","alias","bad","broken"):
        monkeypatch.delitem(sys.modules,"janus_genesis."+name,raising=False)
    try:
        i=mod.ModuleIntegrator(str(root),world=object())
        assert i.module_files["Engine"]==str(root/"engine.py")
        assert i.module_classes["Engine"] is sys.modules["janus_genesis.engine"].Engine
        i.init_modules();i.update()
        r=i.coverage_receipt()
        assert i.modules["Engine"].count==8
        assert r["status"]["Engine"]=="UPDATED"
        assert r["status"]["Broken"]=="HOLD_MISSING_DEPENDENCY"
        assert r["status"]["Failing"]=="UPDATE_FAILED"
        assert r["import_failures"]["bad.py"]=="RuntimeError"
        assert len(r["discovered"])==3
    finally:
        for name in ("helper","engine","alias","bad","broken"):
            sys.modules.pop("janus_genesis."+name,None)

def test_cycle_does_not_initialize_or_fabricate_success(tmp_path):
    i=mod.ModuleIntegrator(str(tmp_path))
    class A:
        def __init__(self,B): pass
        def update(self): pass
    class B:
        def __init__(self,A): pass
        def update(self): pass
    i.register_module_class("A",A)
    i.register_module_class("B",B)
    i.init_modules()
    assert not i.modules
    assert i.coverage_receipt()["status"]=={"A":"HOLD_DEPENDENCY_CYCLE","B":"HOLD_DEPENDENCY_CYCLE"}
