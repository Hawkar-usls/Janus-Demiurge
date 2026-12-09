"""MONKEY PATCHER R2: recover the original class as bounded runtime probation.

Original git blob 610caced9544e5242890cf0d5db5a4b161183527 remains in history.
No arbitrary code loading, reload, filesystem scan, gate patch or live promotion.
"""
from contextlib import contextmanager
from collections import defaultdict
from types import MethodType
import hashlib
import inspect
import logging

logger = logging.getLogger("JANUS.MONKEY")
PATCH_HISTORY_FILE = "patches/patch_history.json"
TEST_TIMEOUT = 5.0
MAX_PATCH_TRIALS = 10
EVENT_BUS_BLOB = "1ed8b10e09c4e480ac907cfd9ce406687f9eadb6"
PATCH_ID = "event_bus_dispatch_snapshot_r2"

class BasePatch:
    name = "base"
    description = "Unimplemented legacy patch: refuse."
    def apply(self, module):
        return False
    def revert(self, module):
        return False

class OptimizeLoopPatch(BasePatch):
    name = "optimize_loops"

class CacheResultsPatch(BasePatch):
    name = "cache_results"

class ReduceComplexityPatch(BasePatch):
    name = "reduce_complexity"

def snapshot_emit(self, event_type, **payload):
    """Membership for one dispatch is frozen at its start."""
    for handler in tuple(self._subscribers.get(event_type, ())):
        handler(**payload)

def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

class MonkeyPatcher:
    def __init__(self, integrator, world=None, memory=None):
        self.integrator = integrator
        self.world = world
        self.memory = memory
        self.patch_history = {}
        self.patch_scores = defaultdict(float)
        self.patch_attempts = defaultdict(int)
        self.module_patch_log = {}
        self.available_patches = [OptimizeLoopPatch(), CacheResultsPatch(), ReduceComplexityPatch()]
        self._active = False

    def patch_module(self, module):
        # Preserve ABI, not the old unsafe reload/side-effect behavior.
        logger.info("HOLD_EXPLICIT_PROBATION_REQUIRED")
        return False

    def update(self):
        # No autonomous runtime mutation from legacy ticks.
        return None

    @contextmanager
    def reviewed_event_patch(self, module, *, source_bytes, patch_id=PATCH_ID):
        if patch_id != PATCH_ID or self._active:
            raise ValueError("PATCH_NOT_ADMITTED_OR_ALREADY_ACTIVE")
        if git_blob(source_bytes) != EVENT_BUS_BLOB:
            raise ValueError("TARGET_SOURCE_CHANGED")
        if (type(module).__name__ != "EventBus"
                or type(module).__module__ != "janus_reviewed_event_bus"
                or self.integrator.modules.get("EventBus") is not module
                or self.integrator.module_classes.get("EventBus") is not type(module)):
            raise ValueError("TARGET_NOT_EXACT_INTEGRATOR_INSTANCE")
        from pathlib import Path
        if Path(inspect.getfile(type(module))).read_bytes() != source_bytes:
            raise ValueError("TARGET_BYTES_NOT_BOUND")
        if "emit" in vars(module) or not inspect.isfunction(type(module).emit):
            raise ValueError("TARGET_ALREADY_PATCHED")
        original = type(module).emit
        replacement = MethodType(snapshot_emit, module)
        self._active = True
        module.emit = replacement
        try:
            yield module
        finally:
            # No reload; restore precisely the original descriptor binding.
            del module.emit
            self._active = False
            if type(module).emit is not original or module.emit.__func__ is not original:
                raise RuntimeError("ROLLBACK_IDENTITY_FAILED")

    def record_exam(self, before, after, restored):
        if not (type(before) is int and type(after) is int and type(restored) is bool):
            raise ValueError("INVALID_EXAM")
        accepted = after > before and restored
        key = PATCH_ID
        row = self.patch_history.setdefault(key, {"attempts":0,"successes":0,"total_improvement":0})
        row["attempts"] += 1
        row["successes"] += int(accepted)
        row["total_improvement"] += after-before if accepted else 0
        self.patch_attempts[key] = row["attempts"]
        self.patch_scores[key] = row["successes"]/row["attempts"]
        if accepted:
            self.module_patch_log["EventBus"] = key
        return accepted

    def save_state(self):
        import copy
        return copy.deepcopy({"patch_history":self.patch_history,"patch_scores":dict(self.patch_scores),
                "patch_attempts":dict(self.patch_attempts),"module_patch_log":self.module_patch_log})

    def load_state(self, state):
        import copy
        self.patch_history = copy.deepcopy(state.get("patch_history",{}))
        self.patch_scores = defaultdict(float,state.get("patch_scores",{}))
        self.patch_attempts = defaultdict(int,state.get("patch_attempts",{}))
        self.module_patch_log = copy.deepcopy(state.get("module_patch_log",{}))
