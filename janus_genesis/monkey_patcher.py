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

def list_snapshot_emit(self, event_type, **payload):
    for handler in list(self._subscribers.get(event_type, ())):
        handler(**payload)

def first_only_control(self, event_type, **payload):
    """Deliberately limited negative control; never a production candidate."""
    for handler in tuple(self._subscribers.get(event_type, ()))[:1]:
        handler(**payload)

PROBATION_CANDIDATES = {
    PATCH_ID: snapshot_emit,
    "event_bus_list_snapshot_r23": list_snapshot_emit,
    "event_bus_first_only_negative_control": first_only_control,
}
NEGATIVE_CONTROL = "event_bus_first_only_negative_control"

INTEGRATOR_BLOB = "d9418cf1b2ce70e3f9d4dd2c431b9deef67bcd99"
TRANSFER_ID = "module_integrator_update_snapshot_r24"

def snapshot_integrator_update(self):
    """Preserve original update/error handling; freeze membership for one tick."""
    for name, mod in tuple(self.modules.items()):
        if hasattr(mod, "update"):
            try:
                mod.update()
            except Exception:
                logging.getLogger("JANUS.INTEGRATOR").exception("Module update failed: %s", name)
                self._record_integration(name, False)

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
        if patch_id not in PROBATION_CANDIDATES or self._active:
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
        replacement = MethodType(PROBATION_CANDIDATES[patch_id], module)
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

    def record_candidate_trial(self, patch_id, trial, *, baseline, candidate, total, losses, rollback_exact):
        if patch_id not in PROBATION_CANDIDATES or type(trial) is not int or trial < 0:
            raise ValueError("UNKNOWN_CANDIDATE_OR_TRIAL")
        if (any(type(x) is not int for x in (baseline,candidate,total,losses))
                or not 0 <= baseline <= total or not 0 <= candidate <= total
                or not 0 <= losses <= baseline or total <= 0 or type(rollback_exact) is not bool):
            raise ValueError("INVALID_TRIAL")
        row={"trial":trial,"baseline":baseline,"candidate":candidate,"total":total,
             "losses":losses,"rollback_exact":rollback_exact}
        history=self.patch_history.setdefault("r23_candidate_trials",{}).setdefault(patch_id,[])
        if any(x["trial"]==trial for x in history):
            raise ValueError("TRIAL_REPLAY")
        history.append(row)

    def select_candidate(self, forecaster_factory):
        """Rank measured local trial history, not an external admission verdict."""
        results=[]
        history=self.patch_history.get("r23_candidate_trials",{})
        for patch_id in sorted(PROBATION_CANDIDATES):
            trials=history.get(patch_id,[])
            if len(trials)<3:
                results.append({"patch_id":patch_id,"eligible":False,"reason":"INSUFFICIENT_EXPERIENCE"})
                continue
            predictor=forecaster_factory()
            forecasts=[]
            for row in trials:
                forecasts.append(predictor.step((row["candidate"]-row["baseline"])/row["total"],
                                                row["losses"]/row["total"]))
            safe=all(x["rollback_exact"] and x["losses"]==0 and x["candidate"]>x["baseline"] for x in trials)
            eligible=safe and patch_id!=NEGATIVE_CONTROL
            estimate=max(-1.0,min(1.0,forecasts[-1]["predicted_score"]))
            results.append({"patch_id":patch_id,"eligible":eligible,"forecast_gain":estimate,
                            "forecast":forecasts[-1],"trial_count":len(trials),
                            "reason":"LOCAL_PROBATION_ONLY" if eligible else "RETENTION_OR_CONTROL_HOLD"})
        eligible=[r for r in results if r["eligible"]]
        best=min(eligible,key=lambda r:(-r["forecast_gain"],r["patch_id"]!=PATCH_ID,r["patch_id"])) if eligible else None
        return {"status":"PROPOSAL_ONLY" if best else "HOLD","selected":best["patch_id"] if best else None,
                "ranking":results,"production_admission":False,"authority_delta":0}

    def propose_membership_transfer(self, *, target_blob, forecaster_factory):
        """Transfer a narrow causal hypothesis, not an external admission."""
        if target_blob != INTEGRATOR_BLOB:
            return {"status":"HOLD_UNKNOWN_TARGET","production_admission":False}
        selection=self.select_candidate(forecaster_factory)
        if selection["selected"] not in (PATCH_ID,"event_bus_list_snapshot_r23"):
            return {"status":"HOLD_NO_SOURCE_EXPERIENCE","production_admission":False}
        return {"status":"HYPOTHESIS_ONLY","source_patch":selection["selected"],
                "target_patch":TRANSFER_ID,"target_blob":target_blob,
                "mechanism":"FREEZE_ITERATION_MEMBERSHIP_AT_ENTRY",
                "condition":"CALLBACK_ADDS_MEMBER_DURING_ITERATION",
                "prediction":"NO_NEW_MEMBER_UNTIL_NEXT_TICK_WITHOUT_LOSING_EXISTING_MEMBERS",
                "production_admission":False,"authority_delta":0}

    @contextmanager
    def reviewed_integrator_probation(self, module, *, source_bytes, forecaster_factory):
        if self._active or git_blob(source_bytes)!=INTEGRATOR_BLOB:
            raise ValueError("TRANSFER_TARGET_HOLD")
        if self.propose_membership_transfer(target_blob=INTEGRATOR_BLOB,forecaster_factory=forecaster_factory)["status"]!="HYPOTHESIS_ONLY":
            raise ValueError("TRANSFER_EXPERIENCE_HOLD")
        if (module is not self.integrator or type(module).__name__!="ModuleIntegrator"
                or type(module).__module__!="janus_reviewed_integrator"):
            raise ValueError("TRANSFER_INSTANCE_HOLD")
        from pathlib import Path
        if Path(inspect.getfile(type(module))).read_bytes()!=source_bytes:
            raise ValueError("TRANSFER_SOURCE_HOLD")
        if "update" in vars(module) or not inspect.isfunction(type(module).update):
            raise ValueError("TRANSFER_ALREADY_PATCHED")
        original=type(module).update
        self._active=True
        module.update=MethodType(snapshot_integrator_update,module)
        try:
            yield module
        finally:
            del module.update
            self._active=False
            if module.update.__func__ is not original or type(module).update is not original:
                raise RuntimeError("TRANSFER_ROLLBACK_FAILED")

    def discover_causal_rule(self, observations):
        """Infer a bounded binary effect modifier from paired intervention evidence.

        Features are supplied by instrumentation; no target name, patch name or
        predefined cause participates in ranking. This is not unrestricted discovery.
        """
        import json
        if not observations or len(observations)>512:
            raise ValueError("DISCOVERY_OBSERVATION_BOUND")
        keys=sorted(observations[0]["features"])
        if not keys or len(keys)>16 or len({r["case"] for r in observations})!=len(observations):
            raise ValueError("DISCOVERY_SCHEMA")
        for row in observations:
            if sorted(row["features"])!=keys or any(type(v) is not bool for v in row["features"].values()):
                raise ValueError("DISCOVERY_FEATURE_SCHEMA")
            if any(type(row[k]) is not bool for k in ("before","after","rollback_exact")):
                raise ValueError("DISCOVERY_OUTCOME_SCHEMA")
        if any(not r["rollback_exact"] or (r["before"] and not r["after"]) for r in observations):
            return {"status":"HOLD_RETENTION","rule":None}
        candidates=[]
        for name in keys:
            groups={v:[r for r in observations if r["features"][name] is v] for v in (False,True)}
            if min(map(len,groups.values()))<4:
                continue
            effects={v:sum(int(r["after"])-int(r["before"]) for r in rows)/len(rows) for v,rows in groups.items()}
            for active in (False,True):
                candidates.append({"feature":name,"active":active,"effect_active":effects[active],
                                   "effect_inactive":effects[not active],"contrast":effects[active]-effects[not active],
                                   "support_active":len(groups[active]),"support_inactive":len(groups[not active])})
        ranked=sorted(candidates,key=lambda r:(-r["contrast"],r["feature"],r["active"]))
        if not ranked or ranked[0]["contrast"]<0.5 or (len(ranked)>1 and ranked[0]["contrast"]<=ranked[1]["contrast"]):
            return {"status":"HOLD_AMBIGUOUS_CAUSE","rule":None,"ranking":ranked}
        best=ranked[0]
        def digest(value):
            return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        rule={"feature":best["feature"],"active":best["active"],"predicted_effect_active":best["effect_active"],
              "predicted_effect_inactive":best["effect_inactive"],"evidence_sha256":digest(observations)}
        rule["rule_id"]=digest(rule)
        return {"status":"HYPOTHESIS_ONLY","rule":rule,"ranking":ranked,"authority_delta":0,"production_admission":False}

    def remember_causal_rule(self, discovery, validation):
        """Store only a reproduced positive rule; no runtime authority is granted."""
        import copy
        if discovery.get("status")!="HYPOTHESIS_ONLY" or validation.get("status")!="HELDOUT_RULE_PASS":
            raise ValueError("CAUSAL_MEMORY_HOLD")
        rule=discovery["rule"]
        if validation.get("rule_id")!=rule["rule_id"] or validation.get("retention_losses")!=0 or validation.get("rollback_exact") is not True:
            raise ValueError("CAUSAL_VALIDATION_BINDING")
        memory=self.patch_history.setdefault("r26_causal_rules",{})
        record={"rule":copy.deepcopy(rule),"validation":copy.deepcopy(validation),"authority_delta":0}
        if rule["rule_id"] in memory and memory[rule["rule_id"]]!=record:
            raise ValueError("CAUSAL_MEMORY_CONFLICT")
        memory[rule["rule_id"]]=record
        return copy.deepcopy(record)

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
