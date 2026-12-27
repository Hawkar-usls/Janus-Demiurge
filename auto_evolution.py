#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AUTO EVOLUTION — bounded, paired local RL simulation.

This is not native neural training, SURVIVE, MAAT, or a generation admission.
Only epsilon is observable in these read-only policy rollouts. Alpha and gamma
must be compared separately using real learning transitions.
"""
import copy
import json
import logging
import math
import os
import random
from pathlib import Path
from statistics import median

from spiral_evolution import SpiralLedger, SpiralTurn, fingerprint_payload

logger = logging.getLogger("JANUS.AUTO")


class AutoEvolution:
    REPEATS = 5
    STEPS = 20
    MAX_PROPOSALS = 8
    HISTORY_WINDOW = 128
    CONSTRAINT = "DO_NOT_REPEAT_IDENTICAL_FAILED_MUTATION_WITHOUT_NEW_EVIDENCE"

    def __init__(self, ledger_path=None):
        self.ledger = SpiralLedger("JANUS_CORE")
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._custody_error = None
        if self.ledger_path is not None:
            try:
                self.ledger.turns.extend(self._read_turns())
            except (OSError, ValueError, TypeError) as exc:
                self._custody_error = type(exc).__name__
                logger.error("Local spiral custody HOLD: invalid ledger (%s)", self._custody_error)

    @property
    def history(self):
        """Recent working window; complete lineage remains in the ledger."""
        return [turn.to_dict() for turn in self.ledger.turns[-self.HISTORY_WINDOW:]]

    def _read_turns(self):
        if self.ledger_path.is_symlink():
            raise ValueError("symlink ledger is not allowed")
        if not self.ledger_path.exists():
            return []
        turns = []
        with self.ledger_path.open(encoding="utf-8") as stream:
            for line in stream:
                obj = json.loads(line)
                turn = SpiralTurn(**obj)
                digest = turn.fingerprint
                if (
                    turn.entity_id != self.ledger.entity_id
                    or turn.turn != len(turns)
                    or turn.parent_fingerprint != (turns[-1].fingerprint if turns else None)
                    or turn.seal().fingerprint != digest
                ):
                    raise ValueError("invalid spiral lineage")
                turns.append(turn)
        return turns

    def _persist(self, turn):
        if self.ledger_path is None:
            return
        path = self.ledger_path
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(path.name + ".lock")
        # No truncation/overwrite and no concurrent promotion on stale history.
        # A stale crash lock is a custody HOLD, not permission to discard it.
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.close(fd)
            disk = self._read_turns()
            if len(disk) != turn.turn or (
                disk[-1].fingerprint if disk else None
            ) != turn.parent_fingerprint:
                raise ValueError("stale local spiral ledger")
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(turn.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            try:
                lock.unlink()
            except OSError:
                logger.error("Local spiral lock cleanup failed; future appends will HOLD")

    @staticmethod
    def _parameters(core):
        return {name: float(getattr(core, name)) for name in ("alpha", "gamma", "epsilon")}

    @classmethod
    def _snapshot(cls, core):
        # Fingerprint the actual policy/replay state rather than claiming a
        # three-parameter dictionary is a recoverable runtime checkpoint.
        state = core.spiral_learning_state() if hasattr(core, "spiral_learning_state") else vars(core)
        return {
            **cls._parameters(core),
            "learning_state_sha256": fingerprint_payload(state),
            "runtime_checkpoint": False,
        }

    def mutate_core(self, core, *, rng=None, scale=1.0):
        """Propose only exploration changes measurable by this evaluator."""
        rng = random.Random() if rng is None else rng
        candidate = core.spiral_candidate_copy() if hasattr(core, "spiral_candidate_copy") else copy.deepcopy(core)
        # Log-symmetric perturbation, bounded and narrowed after real rejections.
        candidate.epsilon = min(max(core.epsilon * math.exp(rng.uniform(-1, 1) * math.log(1.3) * scale), 0.01), 0.9)
        return candidate

    def evaluate_core(self, core, janus, env, steps=20, seed=0):
        """Matched local simulation with no mutation of live state or global RNG."""
        if steps <= 0:
            raise ValueError("steps must be positive")
        test_core = core.spiral_evaluation_copy() if hasattr(core, "spiral_evaluation_copy") else copy.deepcopy(core)
        if hasattr(env, "spiral_evaluation_copy"):
            test_env, test_janus = env.spiral_evaluation_copy(janus)
        else:
            test_env, test_janus = copy.deepcopy((env, janus))
        # Per-step streams: a branch taking more draws in select_action cannot
        # shift either the environment stream or the utility stream.
        root = random.Random(seed)
        total = 0.0
        for _ in range(steps):
            action_rng, env_rng, utility_rng = (
                random.Random(root.getrandbits(128)) for _ in range(3)
            )
            action = test_core.select_action(test_janus, rng=action_rng)
            test_env.step(test_janus, action, rng=env_rng)
            score = float(test_core.compute_utility(test_janus, rng=utility_rng))
            if not math.isfinite(score):
                raise ValueError("nonfinite rollout utility")
            total += score
        if not math.isfinite(total):
            raise ValueError("nonfinite rollout total")
        return total

    def _record(self, parent, candidate, active, *, trial, improved, old=None, new=None,
                outcome=None, lesson):
        turn = self.ledger.ascend(
            state_before=self._snapshot(parent),
            candidate_state={**self._snapshot(candidate), "trial": trial},
            active_state_after=self._snapshot(active),
            lessons=[lesson],
            constraints=[self.CONSTRAINT, "LOCAL_SIMULATION_ONLY__NO_NATIVE_PROMOTION"],
            score_before=old,
            score_candidate=new,
            promoted=improved,
            outcome=outcome,
        )
        try:
            self._persist(turn)
        except (OSError, ValueError, TypeError) as exc:
            self.ledger.turns.pop()
            self._custody_error = type(exc).__name__
            logger.error("Local spiral custody HOLD: append failed (%s)", self._custody_error)
            return False
        return True

    def evolve(self, core, janus, env):
        """One bounded turn. Preserve the public (active, improved) API."""
        if self._custody_error is not None:
            return core, False
        params = self._parameters(core)
        parent_key = fingerprint_payload(params)
        # Previous simulation failures never become independent evidence merely
        # because a seed or cycle changed. No retry override is exposed here.
        rejected = {
            turn.candidate_state.get("trial", {}).get("mutation_key")
            for turn in self.ledger.turns
            if not turn.promoted
            and turn.candidate_state.get("trial", {}).get("parent_key") == parent_key
            and turn.candidate_state.get("trial", {}).get("evaluated")
        }
        scale = 0.5 ** min(len(rejected), 3)
        rejected.discard(None)
        trial = {
            "scope": "LOCAL_RL_SIMULATION_ONLY",
            "parent_key": parent_key,
            "mutation_scale": scale,
            "rejected_mutations_consulted": len(rejected),
            "skipped_proposals": [],
            "evaluated": False,
        }
        candidate = core
        for attempt in range(self.MAX_PROPOSALS):
            seed = int(fingerprint_payload([parent_key, self.ledger.parent_fingerprint,
                                           self.ledger.next_turn, attempt, "mutation"])[:16], 16)
            proposal = self.mutate_core(core, rng=random.Random(seed), scale=scale)
            candidate_params = self._parameters(proposal)
            key = fingerprint_payload([params, candidate_params])
            if candidate_params == params or key in rejected:
                trial["skipped_proposals"].append({"seed": seed, "mutation_key": key})
                continue
            candidate = proposal
            trial.update(mutation_seed=seed, mutation_key=key)
            break
        else:
            self._record(core, core, core, trial=trial, improved=False,
                         outcome="NO_ASCENT", lesson="No untried distinct mutation within bounded proposal budget.")
            return core, False

        seeds = [int(fingerprint_payload([seed, "paired-rollout", i])[:16], 16)
                 for i in range(self.REPEATS)]
        trial.update(evaluation_seeds=seeds, steps=self.STEPS)
        if hasattr(env, "spiral_evaluation_copy"):
            isolated_env, isolated_state = env.spiral_evaluation_copy(janus)
            trial["initial_conditions"] = {"environment": vars(isolated_env), "state": vars(isolated_state)}
        if hasattr(core, "spiral_learning_state") and (
            self._snapshot(core)["learning_state_sha256"] != self._snapshot(candidate)["learning_state_sha256"]
            or core.alpha != candidate.alpha or core.gamma != candidate.gamma
        ):
            self._record(core, candidate, core, trial=trial, improved=False,
                         outcome="NO_ASCENT", lesson="Mutation exceeded observable local parameter scope.")
            return core, False
        try:
            parent_scores = [self.evaluate_core(core, janus, env, self.STEPS, s) for s in seeds]
            candidate_scores = [self.evaluate_core(candidate, janus, env, self.STEPS, s) for s in seeds]
        except (ValueError, TypeError, AttributeError, ArithmeticError, copy.Error) as exc:
            trial.update(evaluation_error=type(exc).__name__)
            self._record(core, candidate, core, trial=trial, improved=False,
                         outcome="NO_ASCENT", lesson="Paired evaluation unavailable; parent preserved.")
            return core, False

        differences = [b - a for a, b in zip(parent_scores, candidate_scores)]
        tolerances = [1e-6 * max(1.0, abs(a), abs(b)) for a, b in zip(parent_scores, candidate_scores)]
        if not all(math.isfinite(v) for v in differences):
            trial.update(evaluation_error="NonfiniteDifference")
            self._record(core, candidate, core, trial=trial, improved=False,
                         outcome="NO_ASCENT", lesson="Invalid paired differences; parent preserved.")
            return core, False
        # Conservative local admission: majority of pairs must improve beyond
        # tolerance and no pair may regress beyond tolerance.
        improved = (sum(d > t for d, t in zip(differences, tolerances)) > len(seeds) // 2
                    and all(d >= -t for d, t in zip(differences, tolerances)))
        trial.update(evaluated=True, parent_scores=parent_scores, candidate_scores=candidate_scores,
                     paired_differences=differences, tolerances=tolerances,
                     median_paired_gain=median(differences))
        active = candidate if improved else core
        recorded = self._record(
            core, candidate, active, trial=trial, improved=improved,
            old=median(parent_scores), new=median(candidate_scores),
            lesson=("Paired simulations admitted a local exploration parameter; no native training or MAAT."
                    if improved else "Paired simulations rejected mutation; prohibit exact retry and narrow next proposal."),
        )
        return (active, improved) if recorded else (core, False)
