import copy
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

# species_engine only needs RAW_LOGS_DIR from the historical config module.
# The real config imports torch, which is irrelevant to these contract tests.
config_stub = types.ModuleType("config")
config_stub.RAW_LOGS_DIR = tempfile.gettempdir()
sys.modules.setdefault("config", config_stub)

from auto_evolution import AutoEvolution
from janus_core.convergence_engine import SolutionField
from janus_core.janus_core import JanusCore
from janus_environment import JanusEnvironment
from meta_goal_engine import MetaGoalEngine
from species_engine import Species, SpeciesEngine
from spiral_evolution import PreservingWindow, SpiralLedger
from swarm_optimizer import SwarmOptimizer


class FakeCore:
    def __init__(self, utility=1.0):
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.2
        self.utility = utility

    def select_action(self, _state, *, rng=None):
        return None

    def compute_utility(self, _state, *, rng=None):
        return self.utility


class FakeEnv:
    def step(self, _state, _action, *, rng=None):
        return None


class DeterministicEvolution(AutoEvolution):
    def mutate_core(self, core, *, rng=None, scale=1.0):
        candidate = copy.deepcopy(core)
        candidate.utility = core.utility - 0.25
        candidate.alpha += 0.01
        return candidate


class SpiralEvolutionTests(unittest.TestCase):
    def test_ledger_chains_parent_fingerprints(self):
        ledger = SpiralLedger("X")
        first = ledger.ascend(state_before={"v": 0}, candidate_state={"v": 1}, active_state_after={"v": 1}, promoted=True)
        second = ledger.ascend(state_before={"v": 1}, candidate_state={"v": 2}, active_state_after={"v": 1}, lessons=["not better"], promoted=False)
        self.assertEqual(second.turn, 1)
        self.assertEqual(second.parent_fingerprint, first.fingerprint)
        self.assertEqual(second.outcome, "INTEGRATED_LESSON")

    def test_preserving_window_archives_overflow(self):
        window = PreservingWindow(2)
        for value in range(5):
            window.append(value)
        self.assertEqual(list(window), [3, 4])
        self.assertEqual(window.archive, [0, 1, 2])
        self.assertEqual(window.all_items(), [0, 1, 2, 3, 4])

    def test_failed_mutation_becomes_lesson(self):
        evolution = DeterministicEvolution()
        core = FakeCore(utility=1.0)
        active, improved = evolution.evolve(core, object(), FakeEnv())
        self.assertFalse(improved)
        self.assertIs(active, core)
        self.assertEqual(len(evolution.history), 1)
        self.assertEqual(evolution.history[0]["outcome"], "INTEGRATED_LESSON")
        self.assertTrue(evolution.history[0]["lessons"])

    def test_real_paired_simulation_preserves_live_policy_environment_and_rng(self):
        class Memory:
            def record(self, *args):
                raise AssertionError("simulation wrote to live memory")

        goal = MetaGoalEngine()
        goal.current_goal = "UNDERSTAND_WORLD"
        core = JanusCore(tachyon=object(), meta_goal=goal)
        initial = types.SimpleNamespace(health=100, max_health=100, max_best=0.2, lethal_count=0)
        core.Q[core.encode_state(initial)]["EXPLORE"] = 2.0
        core.replay_buffer.append(([0.1], "EXPLORE", 0.2, [0.3]))
        env = JanusEnvironment(world_memory=Memory())
        before_state = copy.deepcopy(vars(initial))
        before_env = {k: copy.deepcopy(v) for k, v in vars(env).items() if k != "world_memory"}
        before_core = copy.deepcopy(core.spiral_learning_state())
        before_rng = random.getstate()
        evolution = AutoEvolution()
        first = evolution.evaluate_core(core, initial, env, seed=17)
        second = evolution.evaluate_core(core, initial, env, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(before_core, core.spiral_learning_state())
        self.assertEqual(before_state, vars(initial))
        self.assertEqual(before_env, {k: v for k, v in vars(env).items() if k != "world_memory"})
        self.assertEqual(before_rng, random.getstate())
        candidate = evolution.mutate_core(core, rng=random.Random(17))
        self.assertEqual((candidate.alpha, candidate.gamma), (core.alpha, core.gamma))
        self.assertIs(candidate.tachyon, core.tachyon)
        self.assertIsNot(candidate.Q, core.Q)
        self.assertIsNot(candidate.replay_buffer, core.replay_buffer)

    def test_repeated_failed_candidate_is_not_rescored_after_reload(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spiral.jsonl"
            first = DeterministicEvolution(ledger_path=path)
            core = FakeCore()
            active, improved = first.evolve(core, object(), FakeEnv())
            self.assertFalse(improved)
            self.assertIs(active, core)
            trial = first.history[0]["candidate_state"]["trial"]
            self.assertEqual(len(trial["evaluation_seeds"]), AutoEvolution.REPEATS)
            self.assertEqual(len(trial["paired_differences"]), AutoEvolution.REPEATS)
            self.assertTrue(trial["evaluated"])

            second = DeterministicEvolution(ledger_path=path)
            self.assertEqual(second.history, first.history)
            def forbidden(*args, **kwargs):
                raise AssertionError("failed candidate was evaluated again")
            second.evaluate_core = forbidden
            active, improved = second.evolve(core, object(), FakeEnv())
            self.assertIs(active, core)
            self.assertFalse(improved)
            self.assertEqual(second.history[-1]["outcome"], "NO_ASCENT")
            again = second.history[-1]["candidate_state"]["trial"]
            self.assertEqual(again["rejected_mutations_consulted"], 1)
            self.assertEqual(again["mutation_scale"], 0.5)
            self.assertEqual(len(again["skipped_proposals"]), AutoEvolution.MAX_PROPOSALS)
            self.assertEqual(second.history[-1]["parent_fingerprint"], first.history[0]["fingerprint"])
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_tiny_float_gain_does_not_promote(self):
        class TinyGain(AutoEvolution):
            def mutate_core(self, core, *, rng=None, scale=1.0):
                candidate = copy.deepcopy(core)
                candidate.epsilon += 0.01
                candidate.utility += 1e-12
                return candidate

        core = FakeCore()
        evolution = TinyGain()
        active, improved = evolution.evolve(core, object(), FakeEnv())
        self.assertFalse(improved)
        self.assertIs(active, core)

    def test_seeded_positive_local_gain_can_admit_without_mutating_parent(self):
        class Gain(AutoEvolution):
            def mutate_core(self, core, *, rng=None, scale=1.0):
                candidate = copy.deepcopy(core)
                candidate.epsilon += 0.01
                candidate.utility += 0.25
                return candidate

        core = FakeCore()
        evolution = Gain()
        active, improved = evolution.evolve(core, object(), FakeEnv())
        self.assertTrue(improved)
        self.assertIsNot(active, core)
        self.assertEqual(core.epsilon, 0.2)
        self.assertEqual(core.utility, 1.0)
        self.assertIn("LOCAL_SIMULATION_ONLY__NO_NATIVE_PROMOTION", evolution.history[-1]["constraints"])

    def test_corrupt_ledger_fails_closed_without_overwriting(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spiral.jsonl"
            path.write_text("not-json\\n")
            before = path.read_bytes()
            evo = AutoEvolution(ledger_path=path)
            core = FakeCore()
            self.assertEqual(evo.evolve(core, object(), FakeEnv()), (core, False))
            self.assertEqual(path.read_bytes(), before)

    def test_species_cull_alias_never_extinguishes_identity(self):
        with tempfile.TemporaryDirectory() as td:
            engine = SpeciesEngine(registry_path=str(Path(td) / "species.json"))
            weak = engine.create_species("weak", "transformer")
            strong = engine.create_species("strong", "transformer")
            weak.fitness_history.append(0.1)
            strong.fitness_history.append(1.0)
            affected = engine.cull_weak_species(threshold=0.5)
            self.assertIn("weak", affected)
            self.assertFalse(weak.extinct)
            self.assertIn(weak.status, {"ASCENDING", "ACTIVE"})
            self.assertTrue(weak.lineage)
            self.assertIs(engine.get_species_by_name("weak"), weak)

    def test_legacy_extinction_is_recovered_on_load(self):
        recovered = Species.from_dict({
            "name": "ancestor",
            "arch_type": "hybrid",
            "population": [],
            "fitness_history": [0.1],
            "birth_time": 1,
            "extinct": True,
        })
        self.assertFalse(recovered.extinct)
        self.assertEqual(recovered.status, "RECOVERED_FROM_LEGACY_EXTINCTION")

    def test_solution_frontier_does_not_delete_lineage(self):
        field = SolutionField(frontier_size=3)
        for i in range(10):
            field.add({"i": i}, verify_score=i / 10, compression=0.5, progress=0.5)
        self.assertEqual(len(field.pool), 3)
        self.assertEqual(len(field.lineage), 10)
        self.assertEqual(len(field.lessons_below_frontier()), 7)

    def test_particle_slot_wraps_but_spiral_turn_does_not(self):
        optimizer = SwarmOptimizer(n_particles=2)
        seen = []
        for score in [1.0, 0.5, 0.25, 2.0, 1.5]:
            _, idx = optimizer.ask()
            seen.append((optimizer.spiral_turn - 1, idx))
            optimizer.tell(idx, score)
        self.assertEqual([x[0] for x in seen], [0, 1, 2, 3, 4])
        self.assertEqual([x[1] for x in seen], [0, 1, 0, 1, 0])
        self.assertEqual(len(optimizer.lineage), 5)
        self.assertFalse(optimizer.get_spiral_state()["logical_ring"])


if __name__ == "__main__":
    unittest.main()
