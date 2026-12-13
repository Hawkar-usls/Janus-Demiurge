"""Load the existing reviewed facade without initializing the full Genesis world.
The trusted local facade is the same source used by Genesis. Remote sources
remain AST data only. No model or provider code is executed here.
"""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "janus_genesis" / "monkey_patcher.py"
_spec = spec_from_file_location("_janus_anti_stub_monkey_patcher", _path)
if _spec is None or _spec.loader is None:
    raise ImportError("MONKEYPATCHER_FACADE_UNAVAILABLE")
_module = module_from_spec(_spec)
_spec.loader.exec_module(_module)
MonkeyPatcher = _module.MonkeyPatcher
