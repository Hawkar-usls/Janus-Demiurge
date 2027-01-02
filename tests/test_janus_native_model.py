import hashlib
import base64
import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from janus_model.cli import _augment_prompt
from janus_model.decision import _validate_candidate_set, _verified_outcome_prior, decide
from janus_model.model import ByteTokenizer, JanusModelConfig, JanusTinyTransformer, parameter_count
from janus_model.organs import build_bicameral_context, build_modular_context
from janus_model.reflection import build_reflection
from janus_model.train_registry import promotion_gate, resolve_training_seed, save_checkpoint


class JanusNativeModelTests(unittest.TestCase):
    def test_force_source_request_cannot_bypass_descendant_method_hold(self):
        from tools.temporal_phylogenesis_r311e import native_method_allowed, ORIGIN
        parent = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
        hold = {"hold": True, "status": "HOLD_DESCENDANT_METHOD_EVIDENCE"}
        route = {"hold": False, "status": "TARGET_EVIDENCE_BOUNDED_HALF_PROBE"}
        for forced in (False, True):
            self.assertFalse(native_method_allowed(parent, True, hold, force_requested=forced))
            self.assertFalse(native_method_allowed(parent, False, route, force_requested=forced))
            self.assertFalse(native_method_allowed(parent, True, {}, force_requested=forced))
            self.assertTrue(native_method_allowed(parent, True, route, force_requested=forced))
            self.assertTrue(native_method_allowed(ORIGIN, False, {}, force_requested=forced))
            self.assertTrue(native_method_allowed(None, False, {}, force_requested=forced))

    def test_r65c_exact_scope_positive_pair_admits_only_bounded_half_lr_probe(self):
        from janus_model.extensions import temporal_address as t
        from janus_model.train_registry import promotion_gate
        from tools import temporal_phylogenesis_r311e as phylo
        BASE, HALF = phylo.BASE, phylo.HALF

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.txt"
            holdout = root / "holdout.txt"
            manifest_path = root / "corpus_manifest.json"
            train.write_bytes(b"frozen train bytes")
            holdout.write_bytes(b"frozen holdout bytes")
            parent = "a" * 64
            corpus = "b" * 64
            contract = "c" * 64
            manifest_path.write_bytes(t.canonical({
                "source_digest": corpus,
                "evaluation_contract_sha256": contract,
            }))
            source_bytes = {
                "train.txt": hashlib.sha256(train.read_bytes()).hexdigest(),
                "holdout.txt": hashlib.sha256(holdout.read_bytes()).hexdigest(),
            }
            identity = t.digest({
                "parent": parent,
                "bytes": source_bytes,
                "evaluation_contract": contract,
            })
            folder = root / "records" / identity
            folder.mkdir(parents=True)
            plan = t.seal({
                "schema": "janus.protected.exploration.plan.r65c.v1",
                "run": "100",
                "identity": identity,
                "parent": parent,
                "corpus": corpus,
                "source_bytes": source_bytes,
                "evaluation_contract_sha256": contract,
                "learning_rates": {"REFERENCE": BASE, "FEEDBACK": HALF},
                "steps_per_arm": 24,
                "maximum_updates": 48,
                "seed": 6501,
                "batch_size": 12,
                "authority": False,
                "production_promotion": False,
            })

            arms = {}
            executions = {}
            archives = {}
            for label, rate, candidate_loss in (
                ("REFERENCE", BASE, 0.98),
                ("FEEDBACK", HALF, 0.97),
            ):
                gate = promotion_gate(
                    candidate_loss=candidate_loss,
                    incumbent_loss=1.0,
                    candidate_anchor_loss=candidate_loss,
                    incumbent_anchor_loss=1.0,
                )
                continuity_payload = label.encode()
                payload_sha = hashlib.sha256(continuity_payload).hexdigest()
                continuity_identity = {
                    "parent": parent,
                    "train": source_bytes["train.txt"],
                    "holdout": source_bytes["holdout.txt"],
                    "corpus": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "anchor": "d" * 64,
                    "lr": rate,
                    "steps": 24,
                    "batch_size": 12,
                    "seed": 6501,
                }
                continuity_manifest = t.seal({
                    "schema": "janus.native.training-continuity.test",
                    "promotion_authority": False,
                    "step": 24,
                    "payload_sha256": payload_sha,
                    "payload_bytes": len(continuity_payload),
                    "identity": continuity_identity,
                })
                packed = gzip.compress(t.canonical({
                    "manifest": continuity_manifest,
                    "payload": base64.b64encode(continuity_payload).decode("ascii"),
                }))
                receipt = {
                    "parent_checkpoint_sha256": parent,
                    "source_digest": corpus,
                    "evaluation_contract_sha256": contract,
                    "anchor_sha256": "d" * 64,
                    "training_seed": 6501,
                    "evaluation_seeds": [11, 12],
                    "incumbent_eval_loss": 1.0,
                    "candidate_eval_loss": candidate_loss,
                    "incumbent_anchor_eval_loss": 1.0,
                    "candidate_anchor_eval_loss": candidate_loss,
                    "promotion_gate": gate,
                    "status": "PROMOTED" if gate["promote"] else "REJECTED",
                    "steps": 24,
                    "config": {"test": True},
                    "continuity": {"receipt": {"payload_sha256": payload_sha}},
                }
                receipt_sha = t.digest(receipt)
                losses = [candidate_loss - 1.0, candidate_loss - 1.0]
                arms[label] = {
                    "receipt_sha256": receipt_sha,
                    "batch_sha256": "e" * 64,
                    "relative_losses": losses,
                    "gate_pass": gate["promote"],
                    "utility": max(0.0, -min(losses)) if gate["promote"] else 0.0,
                }
                execution = t.seal({
                    "schema": "janus.protected.exploration.execution.r65c.v1",
                    "run": "100",
                    "identity": identity,
                    "parent": parent,
                    "plan_sha256": plan["sha256"],
                    "label": label,
                    "learning_rate": rate,
                    "steps": 24,
                    "seed": 6501,
                    "batch_size": 12,
                    "source_bytes": source_bytes,
                    "evaluation_contract_sha256": contract,
                    "receipt_sha256": receipt_sha,
                })
                executions[label] = execution
                (folder / f"{label}.training.json").write_bytes(t.canonical(receipt))
                (folder / f"execution-{label}.json").write_bytes(t.canonical(execution))
                archive_path = folder / f"{label}.continuity.json.gz"
                archive_path.write_bytes(packed)
                archives[label] = {
                    "archive_sha256": hashlib.sha256(packed).hexdigest(),
                    "payload_sha256": payload_sha,
                }

            (folder / "plan.json").write_bytes(t.canonical(plan))
            result = t.seal({
                "schema": "janus.protected.exploration.result.r65c.v1",
                "run": "100",
                "identity": identity,
                "parent": parent,
                "plan_sha256": plan["sha256"],
                "learning_rates": plan["learning_rates"],
                "gradient_updates": 48,
                "arms": arms,
                "executions": executions,
                "archives": archives,
                "production_promotion": False,
                "authority": False,
                "gs_delta": 0,
            })
            (folder / "result.json").write_bytes(t.canonical(result))
            prior = {"history": [{
                "run": "90",
                "parent": parent,
                "executed": "REFLECT",
                "steps": 24,
                "candidate_status": "REJECTED",
                "receipt_sha256": "f" * 64,
            }], "curiosity_history": []}
            planner = {
                "run": "200",
                "parent": parent,
                "corpus": "f" * 64,
                "last_native_status": "REJECTED",
            }

            pair = phylo.r65c_method_pair(
                parent, root=root / "records", manifest_path=manifest_path,
            )
            self.assertIsNotNone(pair)
            with patch.object(phylo, "r65c_method_pair", return_value=pair):
                selected = phylo.route(planner, prior)
            self.assertEqual(selected["status"], "TARGET_EVIDENCE_BOUNDED_HALF_PROBE")
            self.assertEqual(selected["lr"], HALF)
            self.assertEqual(selected["freshness"], "SAME_PARENT_SAME_EVALUATION_CONTRACT_CROSS_CORPUS_REPLICATION")
            self.assertFalse(selected["authority"])

            manifest_path.write_bytes(t.canonical({
                "source_digest": corpus,
                "evaluation_contract_sha256": "9" * 64,
            }))
            changed_pair = phylo.r65c_method_pair(
                parent, root=root / "records", manifest_path=manifest_path,
            )
            self.assertIsNone(changed_pair)
            with patch.object(phylo, "r65c_method_pair", return_value=changed_pair):
                held = phylo.route(planner, prior)
            self.assertTrue(held["hold"])

    def test_tachyon_memory_value_abstains_without_paired_evidence(self):
        from janus_model.extensions import tachyon_memory_value as m, temporal_address as t
        scope = {"schema": "janus.maat.gradient_receipt.r14b.v1",
                 "run_id": "123", "run_attempt": "1", "source_sha": "a"*40,
                 "training_identity_sha256": "b"*64, "ordinal": 1}
        pre = t.seal({**scope, "slot": "preclip", "status": "OBSERVATION_ONLY",
                      "parameters": [{"name": "weight", "state": "OBSERVED",
                                      "rms": 0.25, "small_fraction": 0.5}]})
        end = t.seal({**scope, "slot": "terminal", "status": "STEP_COMPLETED",
                      "preclip_norm": 0.5})
        archive = t.seal({"schema": "janus.nimb.maat.gradient_memory.v1",
                          "run": "123", "attempt": "1", "source_sha": "a"*40,
                          "training_identity_sha256": "b"*64, "steps": 1,
                          "rows": [pre, end], "unknown_preclip_count": 0,
                          "authority_delta": 0, "training_authority": False,
                          "promotion_authority": False})
        result = m.memory_value_status(archive, 512)
        self.assertIsNone(result["expected_utility"])
        self.assertIsNone(result["value_per_byte"])
        self.assertFalse(result["delete_authority"])
        self.assertEqual(result["feature_receipt"]["features"][2:], [1.0, 0.0, 0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            m.features(dict(archive, rows=[]), 512)
        with self.assertRaises(ValueError):
            m.features(archive, 0)
        unknown = t.seal({**scope, "slot": "preclip", "status": "UNKNOWN_OBSERVER_ERROR"})
        revised = t.seal({**{k:v for k,v in archive.items() if k != "sha256"},
                          "rows": [unknown, end], "unknown_preclip_count": 1})
        self.assertIsNone(m.features(revised, 512)["features"][2])
        self.assertIsNone(m.features(revised, 512)["features"][4])

    def test_tachyon_pinned_nimb_archive(self):
        from janus_model.extensions import tachyon_causal_memory as m
        from janus_model.extensions import nimb_gradient_memory as g, temporal_address as t
        row_scope = {"schema": "janus.maat.gradient_receipt.r14b.v1",
                     "run_id": "123", "run_attempt": "1", "source_sha": "a"*40,
                     "training_identity_sha256": "b"*64, "ordinal": 1,
                     "observed_utc_ns": 1, "authority_delta": 0,
                     "training_authority": False, "promotion_authority": False}
        pre = t.seal({**row_scope, "stage": "PRECLIP", "slot": "preclip",
                      "status": "OBSERVATION_ONLY", "parameters": [
                          {"name": "weight", "state": "OBSERVED", "rms": 0.25,
                           "small_fraction": 0.5}]})
        terminal = t.seal({**row_scope, "stage": "POST_STEP", "slot": "terminal",
                           "status": "STEP_COMPLETED", "preclip_norm": 2.0})
        scope = {"run": "123", "attempt": "1", "source_sha": "a"*40,
                 "training_identity_sha256": "b"*64,
                 "timeline_sha256": "d"*64, "training_receipt_sha256": "e"*64}
        def archive_with(rows):
            record = t.seal({**scope, "schema": "janus.nimb.maat.gradient_memory.v1",
                             "steps": 1, "rows": rows, "unknown_preclip_count": 0,
                             "training_status": "REJECTED", "authority_delta": 0,
                             "training_authority": False, "promotion_authority": False})
            payload = g.pack(record)
            return payload, {**scope, "archive_sha256": record["sha256"],
                             "payload_sha256": hashlib.sha256(payload).hexdigest()}
        def plan(payload, pins):
            return m.freeze_plan_from_pinned_archive(
                payload, expected=pins, base_lr=0.0003, parent_sha256="c"*64,
                seed=12345, steps=240)
        payload, pins = archive_with([pre, terminal])
        result = plan(payload, pins)
        self.assertTrue(t.verified(result))
        self.assertEqual(result["archive_payload_sha256"], pins["payload_sha256"])
        self.assertEqual(result["memory_lr"], result["control_lr"]*0.5)
        self.assertFalse(result["promotion_authority"])
        with self.assertRaisesRegex(ValueError, "ARCHIVE_BYTES"):
            plan(payload[:-1], pins)
        with self.assertRaisesRegex(ValueError, "ARCHIVE_SCOPE"):
            plan(payload, dict(pins, source_sha="f"*40))
        with self.assertRaisesRegex(ValueError, "ARCHIVE_PINS"):
            plan(payload, {k:v for k,v in pins.items() if k != "timeline_sha256"})
        bad = t.seal({**{k:v for k,v in terminal.items() if k != "sha256"},
                      "stage": "PRECLIP"})
        payload, pins = archive_with([pre, bad])
        with self.assertRaisesRegex(ValueError, "MAAT_RECEIPT_SLOT"):
            plan(payload, pins)

    def test_tachyon_causal_memory_pilot_plan_is_frozen_and_bounded(self):
        from janus_model.extensions import tachyon_causal_memory as m, temporal_address as t
        scope = {"schema": "janus.maat.gradient_receipt.r14b.v1",
                 "run_id": "123", "run_attempt": "1", "source_sha": "a"*40,
                 "training_identity_sha256": "b"*64, "ordinal": 1}
        pre = t.seal({**scope, "slot": "preclip", "status": "OBSERVATION_ONLY",
                      "parameters": [{"name": "weight", "state": "OBSERVED",
                                      "rms": 0.25, "small_fraction": 0.5}]})
        end = t.seal({**scope, "slot": "terminal", "status": "STEP_COMPLETED",
                      "preclip_norm": 2.0})
        archive = t.seal({"schema": "janus.nimb.maat.gradient_memory.v1",
                          "run": "123", "attempt": "1", "source_sha": "a"*40,
                          "training_identity_sha256": "b"*64, "steps": 1,
                          "rows": [pre, end], "unknown_preclip_count": 0,
                          "training_status": "REJECTED", "authority_delta": 0,
                          "training_authority": False, "promotion_authority": False})
        plan = m.freeze_plan(archive, 512, 0.0003, "c"*64, 12345, 240)
        self.assertTrue(t.verified(plan))
        self.assertEqual(plan["memory_lr"], plan["control_lr"]*0.5)
        self.assertFalse(plan["promotion_authority"])
        self.assertEqual(plan["scope"], "PILOT_POLICY_NOT_LEARNED_PREDICTION")
        with self.assertRaises(ValueError):
            m.freeze_plan(archive, 512, 0.0003, "c"*64, 1337, 240)
        with self.assertRaises(ValueError):
            m.compare_completed(dict(plan, memory_lr=0.01), "unused", "unused")
        unknown = t.seal({**scope, "slot": "preclip", "status": "UNKNOWN_OBSERVER_ERROR"})
        revised = t.seal({**{k:v for k,v in archive.items() if k != "sha256"},
                          "rows": [unknown, end], "unknown_preclip_count": 1})
        self.assertEqual(m.freeze_plan(revised, 512, 0.0003, "c"*64, 12345, 240)["status"],
                         "HOLD_PILOT_POLICY_NOT_APPLICABLE")

    def test_byte_tokenizer_roundtrip(self):
        text = "JANUS REMEMBERS THE REGISTRY"
        ids = ByteTokenizer.encode(text, bos=True, eos=True)
        self.assertEqual(ids[0], ByteTokenizer.BOS)
        self.assertEqual(ids[-1], ByteTokenizer.EOS)
        self.assertEqual(ByteTokenizer.decode(ids), text)

    def test_forward_and_loss(self):
        torch.manual_seed(7)
        model = JanusTinyTransformer(JanusModelConfig())
        x = torch.randint(0, ByteTokenizer.vocab_size, (2, 32))
        y = torch.randint(0, ByteTokenizer.vocab_size, (2, 32))
        logits, loss = model(x, y)
        self.assertEqual(tuple(logits.shape), (2, 32, ByteTokenizer.vocab_size))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parameter_count(model), 100_000)

    def test_maat_gradient_observation_is_read_only(self):
        from janus_model.train_registry import maat_gradient_observation
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.tensor([[0.0, 0.5]])
        before = model.weight.grad.clone()
        result = maat_gradient_observation(tuple(model.parameters()))
        self.assertEqual(result["status"], "OBSERVED")
        self.assertEqual(result["small_fraction"], 0.5)
        self.assertEqual(result["missing_parameter_gradients"], 1)
        self.assertTrue(torch.equal(model.weight.grad, before))
        model.weight.grad.fill_(float("nan"))
        self.assertIsNone(maat_gradient_observation(tuple(model.parameters()))["small_fraction"])

    def test_maat_r14_parameter_observation_preserves_gradients_and_unknowns(self):
        from janus_model.train_registry import maat_parameter_observation
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.tensor([[0.0, 0.5]])
        before = model.weight.grad.clone()
        rows = {row["name"]: row for row in maat_parameter_observation(model.named_parameters())}
        self.assertEqual(rows["weight"]["state"], "OBSERVED")
        self.assertAlmostEqual(rows["weight"]["rms"], (0.125 ** 0.5))
        self.assertEqual(rows["weight"]["small_fraction"], 0.5)
        self.assertEqual(rows["bias"]["state"], "MISSING")
        self.assertIsNone(rows["bias"]["rms"])
        self.assertTrue(torch.equal(model.weight.grad, before))
        model.bias.requires_grad_(False)
        model.weight.grad.fill_(float("nan"))
        rows = {row["name"]: row for row in maat_parameter_observation(model.named_parameters())}
        self.assertEqual(rows["weight"]["state"], "UNKNOWN_EMPTY_OR_NONFINITE")
        self.assertIsNone(rows["weight"]["rms"])
        self.assertEqual(rows["bias"]["state"], "FROZEN")

    def test_maat_r14_optional_observer_does_not_change_finite_update(self):
        from janus_model import train_registry as tr
        env = {"JANUS_NEURAL_ACTIVITY_DIR": "enabled",
               "GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge",
               "GITHUB_REF": "refs/heads/main"}
        for target in ("_maat_emit_r14", "maat_parameter_observation"):
            with self.subTest(target=target):
                model = torch.nn.Linear(2, 1)
                control = torch.nn.Linear(2, 1)
                control.load_state_dict(model.state_dict())
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                reference = torch.optim.AdamW(control.parameters(), lr=0.001)
                x = torch.ones(1, 2)
                with patch.dict(os.environ, {}, clear=True):
                    logits = control(x)
                    tr.maat_guarded_step(control, reference, logits, logits.square().mean(), 1)
                with patch.dict(os.environ, env, clear=True), patch.object(
                        tr, target, side_effect=OSError("observer failed")) as failed:
                    logits = model(x)
                    tr.maat_guarded_step(model, opt, logits, logits.square().mean(), 1)
                    failed.assert_called_once()
                for p, q in zip(model.parameters(), control.parameters()):
                    self.assertTrue(torch.equal(p, q))
                    for key in opt.state[p]:
                        self.assertTrue(torch.equal(opt.state[p][key], reference.state[q][key]))

    def test_maat_r14_sink_failure_preserves_original_rejection(self):
        from janus_model import train_registry as tr
        env = {"JANUS_NEURAL_ACTIVITY_DIR": "enabled",
               "GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge",
               "GITHUB_REF": "refs/heads/main"}
        for clip_failure in (False, True):
            with self.subTest(clip_failure=clip_failure):
                model = torch.nn.Linear(2, 1)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                before = [p.detach().clone() for p in model.parameters()]
                logits = model(torch.ones(1, 2))
                loss = logits.square().mean() if clip_failure else logits.sum() * float("nan")
                with patch.dict(os.environ, env, clear=True), patch.object(
                        tr, "_maat_emit_r14", side_effect=OSError("sink")) as sink, patch.object(
                        opt, "step", wraps=opt.step) as step:
                    if clip_failure:
                        with patch.object(torch.nn.utils, "clip_grad_norm_",
                                          side_effect=RuntimeError("original clip failure")):
                            with self.assertRaisesRegex(RuntimeError, "original clip failure"):
                                tr.maat_guarded_step(model, opt, logits, loss, 1)
                    else:
                        with self.assertRaisesRegex(FloatingPointError, "MAAT_NUMERIC_REJECTION:LOSS"):
                            tr.maat_guarded_step(model, opt, logits, loss, 1)
                    step.assert_not_called()
                    self.assertGreaterEqual(sink.call_count, 1)
                self.assertFalse(opt.state)
                self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), before)))

    def test_maat_r14_observer_error_emits_unknown(self):
        from janus_model import train_registry as tr
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        env = {"JANUS_NEURAL_ACTIVITY_DIR": "enabled",
               "GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge",
               "GITHUB_REF": "refs/heads/main"}
        with patch.dict(os.environ, env, clear=True), patch.object(
                tr, "maat_parameter_observation", side_effect=ValueError("budget")), patch.object(
                tr, "_maat_emit_r14") as emit:
            logits = model(torch.ones(1, 2))
            tr.maat_guarded_step(model, opt, logits, logits.square().mean(), 1)
            emit.assert_called_once_with(1, "PRECLIP", "UNKNOWN_OBSERVER_ERROR",
                                         error_type="ValueError")

    def test_maat_r14b_receipt_is_bound_and_write_once(self):
        from janus_model import train_registry as tr
        from janus_model.extensions.neural_activity import seal
        with tempfile.TemporaryDirectory() as directory:
            env = {"JANUS_NEURAL_ACTIVITY_DIR": directory,
                   "JANUS_NEURAL_ACTIVITY_SOURCE": "a" * 40,
                   "GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge",
                   "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ID": "123",
                   "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "b" * 40}
            model = torch.nn.Linear(2, 1)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            with patch.dict(os.environ, env, clear=True):
                logits = model(torch.ones(1, 2))
                tr.maat_guarded_step(model, opt, logits, logits.square().mean(), 1,
                                     training_identity="c" * 64)
                root = Path(directory) / "maat-r14b"
                paths = sorted(root.glob("*.json.gz"))
                self.assertEqual([p.name for p in paths],
                                 ["0001-preclip.json.gz", "0001-terminal.json.gz"])
                records = [tr.maat_decode_gradient_receipt(p.read_bytes(), run="123",
                           attempt="1", source="a" * 40, identity="c" * 64, ordinal=1,
                           slot=slot) for p, slot in zip(paths, ("preclip", "terminal"))]
                for p, record in zip(paths, records):
                    self.assertEqual(gzip.decompress(p.read_bytes()), (
                        json.dumps(record, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False) + "\n").encode("utf-8"))
                self.assertLess(len(paths[0].read_bytes()), len(gzip.decompress(paths[0].read_bytes())))
                with self.assertRaises(ValueError):
                    tr.maat_decode_gradient_receipt(paths[0].read_bytes(), run="124",
                        attempt="1", source="a" * 40, identity="c" * 64,
                        ordinal=1, slot="preclip")
                with self.assertRaises((ValueError, OSError, EOFError)):
                    tr.maat_decode_gradient_receipt(paths[0].read_bytes()[:-4], run="123",
                        attempt="1", source="a" * 40, identity="c" * 64,
                        ordinal=1, slot="preclip")
                with self.assertRaisesRegex(ValueError, "MAAT_EXPANSION_BOUND"):
                    tr.maat_decode_gradient_receipt(gzip.compress(b"x" * 16385), run="123",
                        attempt="1", source="a" * 40, identity="c" * 64,
                        ordinal=1, slot="preclip")
                tampered = dict(records[0], observed_utc_ns=1)
                bad = gzip.compress((json.dumps(tampered, sort_keys=True,
                        separators=(",", ":")) + "\n").encode())
                with self.assertRaisesRegex(ValueError, "MAAT_RECEIPT_DIGEST"):
                    tr.maat_decode_gradient_receipt(bad, run="123", attempt="1",
                        source="a" * 40, identity="c" * 64, ordinal=1, slot="preclip")
                for record in records:
                    self.assertEqual(record["sha256"], seal({
                        k: v for k, v in record.items() if k != "sha256"}))
                    self.assertEqual(record["source_sha"], "a" * 40)
                    self.assertEqual(record["training_identity_sha256"], "c" * 64)
                    self.assertEqual(record["run_id"], "123")
                    self.assertFalse(record["promotion_authority"])
                self.assertEqual(records[1]["status"], "STEP_COMPLETED")
                before = paths[0].read_bytes()
                tr._maat_emit_r14(1, "PRECLIP", "UNKNOWN_OBSERVER_ERROR",
                                  training_identity_sha256="c" * 64)
                self.assertEqual(paths[0].read_bytes(), before)
                logits = model(torch.ones(1, 2))
                with self.assertRaisesRegex(FloatingPointError, "MAAT_NUMERIC_REJECTION:LOSS"):
                    tr.maat_guarded_step(model, opt, logits, logits.sum() * float("nan"), 2,
                                         training_identity="c" * 64)
                rejected = tr.maat_decode_gradient_receipt((root / "0002-terminal.json.gz").read_bytes(),
                            run="123", attempt="1", source="a" * 40, identity="c" * 64,
                            ordinal=2, slot="terminal")
                self.assertEqual(rejected["status"], "NUMERIC_REJECTED")
                self.assertFalse((root / "0002-preclip.json.gz").exists())
                tr._maat_emit_r14(513, "PRECLIP", "UNKNOWN_OBSERVER_ERROR",
                                  training_identity_sha256="c" * 64)
                self.assertFalse((root / "0513-preclip.json.gz").exists())

    def test_maat_r14b_storage_failure_does_not_stop_training(self):
        from janus_model import train_registry as tr
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        env = {"JANUS_NEURAL_ACTIVITY_DIR": "enabled",
               "GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge",
               "GITHUB_REF": "refs/heads/main"}
        with patch.dict(os.environ, env, clear=True), patch.object(
                tr, "_maat_store_r14", side_effect=OSError("disk")) as sink:
            logits = model(torch.ones(1, 2))
            tr.maat_guarded_step(model, opt, logits, logits.square().mean(), 1,
                                 training_identity="c" * 64)
            self.assertEqual(sink.call_count, 2)
            self.assertTrue(opt.state)

    def test_nimb_maat_gradient_pack_preserves_full_receipt_and_budget(self):
        from janus_model.extensions import nimb_gradient_memory as g, temporal_address as t
        from janus_model.extensions import nimb_payload_durability as d
        record = t.seal({"schema": "test-only", "rows": [
            {"ordinal": 1, "loss": 0.1234567890123456, "unknown": None},
            {"ordinal": 2, "loss": 0.1234567890123457, "unknown": "MISSING"}]})
        payload = g.pack(record)
        self.assertEqual(g.unpack(payload), record)
        self.assertEqual(gzip.decompress(payload), t.canonical(record))
        with self.assertRaises(ValueError):
            g.unpack(gzip.compress(t.canonical(dict(record, rows=[]))))
        with self.assertRaises((OSError, EOFError, ValueError)):
            g.unpack(payload[:-3])
        with patch.object(g, "MAX_PACK", 1):
            with self.assertRaisesRegex(ValueError, "MAAT_ARCHIVE_PACK_BOUND"):
                g.pack(record)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dest = root / "123" / "1"
            dest.mkdir(parents=True)
            (dest / g.NAME).write_bytes(payload)
            self.assertEqual(d.usage(root), len(payload))

    def test_maat_refuses_nonfinite_loss_before_optimizer(self):
        from janus_model.train_registry import maat_guarded_step
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                model = torch.nn.Linear(2, 1)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                before = [p.detach().clone() for p in model.parameters()]
                logits = model(torch.ones(1, 2))
                loss = logits.sum() * value
                with patch.object(opt, "step", wraps=opt.step) as step:
                    with self.assertRaisesRegex(FloatingPointError, "MAAT_NUMERIC_REJECTION:LOSS"):
                        maat_guarded_step(model, opt, logits, loss, 1)
                    step.assert_not_called()
                self.assertFalse(opt.state)
                self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), before)))

    def test_maat_refuses_nonfinite_gradient_before_optimizer(self):
        from janus_model.train_registry import maat_guarded_step
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = [p.detach().clone() for p in model.parameters()]
        handle = model.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
        try:
            logits = model(torch.ones(1, 2))
            with patch.object(opt, "step", wraps=opt.step) as step:
                with self.assertRaisesRegex(FloatingPointError, "MAAT_NUMERIC_REJECTION:GRADIENT"):
                    maat_guarded_step(model, opt, logits, logits.square().mean(), 1)
                step.assert_not_called()
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), before)))
            self.assertFalse(opt.state)
        finally:
            handle.remove()

    def test_maat_finite_update_matches_existing_update(self):
        from janus_model.train_registry import maat_guarded_step
        model = torch.nn.Linear(2, 1)
        control = torch.nn.Linear(2, 1)
        control.load_state_dict(model.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        reference = torch.optim.AdamW(control.parameters(), lr=0.001)
        x = torch.ones(1, 2)
        logits = model(x)
        maat_guarded_step(model, opt, logits, logits.square().mean(), 1)
        reference.zero_grad(set_to_none=True)
        control(x).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0)
        reference.step()
        for p, q in zip(model.parameters(), control.parameters()):
            self.assertTrue(torch.equal(p, q))
            for key in opt.state[p]:
                self.assertTrue(torch.equal(opt.state[p][key], reference.state[q][key]))

    def test_maat_refuses_nonfinite_optimizer_output(self):
        from janus_model.train_registry import maat_guarded_step
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        original = opt.step
        def invalid_step():
            original()
            opt.state[model.weight]["exp_avg"].fill_(float("inf"))
        logits = model(torch.ones(1, 2))
        with patch.object(opt, "step", side_effect=invalid_step):
            with self.assertRaisesRegex(FloatingPointError, "MAAT_NUMERIC_REJECTION:OPTIMIZER_AFTER"):
                maat_guarded_step(model, opt, logits, logits.square().mean(), 1)

    def test_training_seed_is_local_deterministic_and_actions_exploratory(self):
        with patch.dict(os.environ, {}, clear=True):
            local_seed, local_source = resolve_training_seed(1337)
        self.assertEqual(local_seed, 1337)
        self.assertEqual(local_source, "CLI_EXPLICIT_OR_LOCAL_DEFAULT")

        actions_env = {
            "GITHUB_RUN_ID": "123456789",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_SHA": "a" * 40,
        }
        with patch.dict(os.environ, actions_env, clear=True):
            first_seed, first_source = resolve_training_seed(1337)
            replay_seed, replay_source = resolve_training_seed(1337)
            explicit_seed, explicit_source = resolve_training_seed(2026)
        self.assertNotEqual(first_seed, 1337)
        self.assertGreater(first_seed, 0)
        self.assertEqual(first_source, "GITHUB_RUN_ID_DERIVED")
        self.assertEqual((replay_seed, replay_source), (first_seed, first_source))
        self.assertEqual((explicit_seed, explicit_source), (2026, "CLI_EXPLICIT_OR_LOCAL_DEFAULT"))

        with patch.dict(os.environ, {**actions_env, "GITHUB_RUN_ID": "123456790"}, clear=True):
            next_seed, next_source = resolve_training_seed(1337)
        self.assertEqual(next_source, "GITHUB_RUN_ID_DERIVED")
        self.assertNotEqual(next_seed, first_seed)

    def test_r56_frozen_seed_does_not_expand_sentinel(self):
        with patch.dict(os.environ, {"GITHUB_RUN_ID":"1234","GITHUB_RUN_ATTEMPT":"1","GITHUB_SHA":"a"*40}, clear=True):
            self.assertEqual(resolve_training_seed(1337, exact=True), (1337, "CLI_FROZEN_EXACT"))
            seed, _ = resolve_training_seed(1337)
            self.assertEqual(resolve_training_seed(seed, exact=True)[0], seed)
        with self.assertRaises(ValueError):
            resolve_training_seed(-1, exact=True)

    def test_bicameral_organ_context_and_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for agent_id, repo, role, commit in [
                ("SCOUT_HRAIN_02", "Hawkar-usls/Hrain", "COGNITION_RECON", "a" * 40),
                ("SCOUT_INAIHR_03", "Hawkar-usls/iNaiHR", "REVERSE_COGNITION_RECON", "b" * 40),
            ]:
                obj = {
                    "agent_id": agent_id,
                    "role": role,
                    "created_at_utc": "2026-09-01T00:00:00Z",
                    "status": "OBSERVED_REPOSITORY_STATE",
                    "target": {"repository": repo, "ref": "main"},
                    "focus": "test",
                    "repository_snapshot": {
                        "target_repo": repo,
                        "target_commit": commit,
                        "file_count": 1,
                        "recent_commits": [],
                    },
                }
                (root / f"{agent_id}.json").write_text(json.dumps(obj), encoding="utf-8")
            ctx = build_bicameral_context(root)
            self.assertEqual(ctx["firewalls"]["terminal_authority"], "VERIFY")
            self.assertFalse(ctx["firewalls"]["bicameral_agreement_is_truth"])
            path = root / "ctx.json"
            path.write_text(json.dumps(ctx), encoding="utf-8")
            augmented = _augment_prompt("QUESTION", str(path))
            self.assertIn("HRAiN@aaaaaaaa=STRUCTURE", augmented)
            self.assertIn("iNaiHR@bbbbbbbb=ASSOCIATION", augmented)
            self.assertIn("VERIFY=DECIDES", augmented)

    def test_pnp_research_supervisor_is_hash_bound_read_only_prompt_context(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scouts = root / "scouts"
            scouts.mkdir()
            for agent_id, repo, role, commit in [
                ("SCOUT_HRAIN_02", "Hawkar-usls/Hrain", "COGNITION_RECON", "a" * 40),
                ("SCOUT_INAIHR_03", "Hawkar-usls/iNaiHR", "REVERSE_COGNITION_RECON", "b" * 40),
            ]:
                obj = {
                    "agent_id": agent_id,
                    "role": role,
                    "created_at_utc": "2026-09-20T00:00:00Z",
                    "status": "OBSERVED_REPOSITORY_STATE",
                    "target": {"repository": repo, "ref": "main"},
                    "focus": "test",
                    "repository_snapshot": {
                        "target_repo": repo,
                        "target_commit": commit,
                        "file_count": 1,
                        "recent_commits": [],
                    },
                }
                (scouts / f"{agent_id}.json").write_text(json.dumps(obj), encoding="utf-8")

            pnp = root / "pnp.json"
            pnp.write_text(json.dumps({
                "schema": "janus.pnp_autoresearch_context.v1",
                "context_sha256": "c" * 64,
                "fundamentum": {
                    "commit": "d" * 40,
                    "read_only": True,
                    "tracks": {"P_VS_NP": "OPEN"},
                },
                "authority": {
                    "truth": False,
                    "proof": False,
                    "scientific_claim_promotion": False,
                    "fundamentum_mutation": False,
                    "autonomous_merge": False,
                },
                "research_supervisor": {
                    "schema": "janus.research_supervisor_state.v1",
                    "status": "ACTIVE_FAIL_CLOSED",
                    "organ_count": 8,
                    "route_stage_count": 8,
                    "source_binding_current": True,
                    "promotion_barrier": "BLOCKED",
                    "scientific_claim_promotion": False,
                    "fundamentum_mutation": False,
                    "autonomous_merge": False,
                    "p_vs_np_auto_promotion": False,
                    "candidate_routes": [{
                        "candidate_id": "JANUS-PNP-POLY-SAT-CANDIDATE",
                        "status": "SUPERVISED_CANDIDATE",
                        "next_required_stage": "PRECOMMIT_AND_DISCRIMINATE",
                        "promotion_barrier": "BLOCKED",
                        "stages": [{
                            "stage": "PRECOMMIT_AND_DISCRIMINATE",
                            "organ": "AURA_PRECOMMIT_DISCRIMINATOR",
                            "status": "REQUIRED_NOT_RUN",
                        }],
                    }],
                },
            }), encoding="utf-8")

            ctx = build_modular_context(
                scouts,
                pnp_research_context_path=pnp,
            )
            self.assertEqual(ctx["pnp_research"]["status"], "BOUND_READ_ONLY_PNP_RESEARCH_SUPERVISOR")
            self.assertEqual(ctx["pnp_research"]["P_VS_NP"], "OPEN")
            self.assertEqual(ctx["pnp_research"]["promotion_barrier"], "BLOCKED")
            self.assertEqual(ctx["pnp_research"]["organ_count"], 8)
            self.assertFalse(ctx["pnp_research"]["grants_mutation_authority"])
            self.assertFalse(ctx["pnp_research"]["supervisor_is_proof"])
            self.assertFalse(ctx["pnp_research"]["route_assignment_is_evidence"])
            self.assertFalse(ctx["firewalls"]["pnp_research_grants_mutation"])
            self.assertFalse(ctx["firewalls"]["pnp_supervisor_is_proof"])
            self.assertFalse(ctx["firewalls"]["pnp_route_assignment_is_evidence"])
            self.assertTrue(ctx["firewalls"]["pnp_promotion_barrier_must_remain_blocked"])
            self.assertIn("SUPERVISOR=BLOCKED", ctx["native_prompt_suffix"])
            self.assertIn("JANUS-PNP-POLY-SAT-CANDIDATE", ctx["native_prompt_suffix"])
            self.assertIn("PRECOMMIT_AND_DISCRIMINATE", ctx["native_prompt_suffix"])
            self.assertIn("ROUTE!=EVIDENCE", ctx["native_prompt_suffix"])
            self.assertIn("PBLOCKED", ctx["native_prompt_compact"])
            self.assertIn("NPRECOMMIT_AN", ctx["native_prompt_compact"])
            self.assertIn("ROUTE_NO_EVID", ctx["native_prompt_compact"])

            runtime_ctx = root / "runtime-context.json"
            runtime_ctx.write_text(json.dumps(ctx), encoding="utf-8")
            packed = _augment_prompt("QUESTION", str(runtime_ctx), 128)
            self.assertIn("PBLOCKED", packed)
            self.assertIn("NPRECOMMIT_AN", packed)
            self.assertIn("ROUTE_NO_EVID", packed)
            self.assertLessEqual(len(ByteTokenizer.encode(packed, bos=True)), 128)

            tampered_ctx = dict(ctx)
            tampered_ctx["pnp_research"] = dict(ctx["pnp_research"])
            tampered_ctx["pnp_research"]["promotion_barrier"] = "PASS"
            runtime_ctx.write_text(json.dumps(tampered_ctx), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "JANUS_PNP_CONTEXT_CLAIM_BOUNDARY_FAIL"):
                _augment_prompt("QUESTION", str(runtime_ctx), 128)

            bad = json.loads(pnp.read_text(encoding="utf-8"))
            bad["research_supervisor"]["promotion_barrier"] = "PASS"
            pnp.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "ORGAN_PNP_PROMOTION_BARRIER_REJECTED"):
                build_modular_context(scouts, pnp_research_context_path=pnp)

    def test_modular_reflection_accepts_self_memory_but_never_promotes_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            checkpoint = root / "brain.pt"
            checkpoint.write_bytes(b"native-janus-checkpoint-test")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            state = root / "state.json"
            state.write_text(json.dumps({
                "checkpoint_sha256": checkpoint_sha,
                "last_source_commit": "c" * 40,
                "last_source_digest": "d" * 64,
            }), encoding="utf-8")
            context = root / "context.json"
            context.write_text(json.dumps({
                "schema": "janus.model.modular_organ_context.v2",
                "status": "READ_ONLY_MODULAR_ORGAN_CONTEXT",
                "canonical_formula": "HRAIN_GROUNDS -> EYE_BRIDGES -> INAIHR_ASSOCIATES -> HRAIN_MEDIATES -> NATIVE_MODEL_DECIDES -> VERIFY_DECIDES",
                "context_sha256": "e" * 64,
                "module_count": 17,
                "module_registry_sha256": "f" * 64,
                "organs": {
                    "HRAiN": {"target_commit": "a" * 40},
                    "iNaiHR": {"target_commit": "b" * 40},
                },
                "self_memory": {
                    "status": "BOUND_READ_ONLY_SELF_MEMORY",
                    "digest_sha256": "1" * 64,
                    "file_count": 12,
                    "raw_reflections_are_training_source": False,
                },
                "firewalls": {
                    "read_only": True,
                    "module_observation_grants_mutation": False,
                    "raw_self_reflection_is_training_source": False,
                    "terminal_authority": "VERIFY",
                },
            }), encoding="utf-8")
            inference = root / "inference.txt"
            inference.write_text("JANUS native modular reflection", encoding="utf-8")
            reflection = build_reflection(checkpoint, state, context, inference, "PROMPT", "42")
            self.assertEqual(reflection["status"], "UNVERIFIED_MODEL_REFLECTION")
            self.assertFalse(reflection["authority"]["eligible_for_training"])
            self.assertFalse(reflection["authority"]["repository_mutation"])
            self.assertEqual(reflection["provenance"]["module_count"], 17)
            self.assertEqual(reflection["provenance"]["self_memory_digest_sha256"], "1" * 64)
            self.assertEqual(reflection["provenance"]["module_registry_sha256"], "f" * 64)

    def test_closed_repair_decision_can_abstain_without_patch_authority(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            torch.manual_seed(9)
            model = JanusTinyTransformer(JanusModelConfig())
            checkpoint = root / "brain.pt"
            save_checkpoint(checkpoint, model, {"test": True})
            context = root / "context.json"
            context.write_text(json.dumps({
                "schema": "janus.model.modular_organ_context.v2",
                "status": "READ_ONLY_MODULAR_ORGAN_CONTEXT",
                "context_sha256": "2" * 64,
                "module_count": 2,
                "module_registry_sha256": "3" * 64,
                "repository_modules": {
                    "SCOUT_HRAIN_02": {"repository": "Hawkar-usls/Hrain", "target_commit": "a" * 40},
                    "SCOUT_INAIHR_03": {"repository": "Hawkar-usls/iNaiHR", "target_commit": "b" * 40},
                },
                "organs": {
                    "HRAiN": {"target_commit": "a" * 40},
                    "iNaiHR": {"target_commit": "b" * 40},
                },
                "self_memory": {"digest_sha256": "4" * 64},
                "firewalls": {
                    "terminal_authority": "VERIFY",
                    "module_observation_grants_mutation": False,
                },
            }), encoding="utf-8")
            candidates = root / "candidates.json"
            candidates.write_text(json.dumps({
                "schema": "janus.native_repair_candidate_set.v1",
                "status": "BOUNDED_PREVALIDATED_CANDIDATES",
                "candidates": [
                    {"candidate_id": "NO_ACTION", "action": "NO_ACTION", "score_text": "NO_ACTION"}
                ],
            }), encoding="utf-8")
            decision = decide(checkpoint, context, candidates)
            self.assertEqual(decision["status"], "NO_ACTION")
            self.assertEqual(decision["selected"]["candidate_id"], "NO_ACTION")
            self.assertTrue(decision["native_model_decision"])
            self.assertFalse(decision["authority"]["direct_repository_mutation"])
            self.assertFalse(decision["authority"]["autonomous_merge"])

    def test_stale_observed_candidate_is_neutralized_and_no_action_survives(self):
        context = {
            "repository_modules": {
                "SCOUT_HRAIN_02": {
                    "repository": "Hawkar-usls/Hrain",
                    "target_commit": "b" * 40,
                }
            }
        }
        candidate_set = {
            "schema": "janus.native_repair_candidate_set.v1",
            "status": "BOUNDED_PREVALIDATED_CANDIDATES",
            "candidates": [
                {"candidate_id": "NO_ACTION", "action": "NO_ACTION", "score_text": "NO_ACTION"},
                {
                    "candidate_id": "STALE_HRAIN_FIX",
                    "action": "PATCH_MODULE",
                    "score_text": "STALE_HRAIN_FIX",
                    "risk_lane": "LOW",
                    "target": {
                        "repository": "Hawkar-usls/Hrain",
                        "expected_target_commit": "a" * 40,
                    },
                    "proposal_template": {},
                    "verification_profile": "INTERHEMISPHERE_BRIDGE_TEST",
                },
            ],
        }
        validated = _validate_candidate_set(candidate_set, context)
        self.assertEqual([row["candidate_id"] for row in validated], ["NO_ACTION"])

    def test_stale_candidate_is_not_allowed_to_hide_malformed_payload(self):
        context = {
            "repository_modules": {
                "SCOUT_HRAIN_02": {
                    "repository": "Hawkar-usls/Hrain",
                    "target_commit": "b" * 40,
                }
            }
        }
        candidate_set = {
            "schema": "janus.native_repair_candidate_set.v1",
            "status": "BOUNDED_PREVALIDATED_CANDIDATES",
            "candidates": [
                {"candidate_id": "NO_ACTION", "action": "NO_ACTION", "score_text": "NO_ACTION"},
                {
                    "candidate_id": "MALFORMED_STALE_HRAIN_FIX",
                    "action": "PATCH_MODULE",
                    "score_text": "MALFORMED_STALE_HRAIN_FIX",
                    "risk_lane": "LOW",
                    "target": {
                        "repository": "Hawkar-usls/Hrain",
                        "expected_target_commit": "a" * 40,
                    },
                    "verification_profile": "INTERHEMISPHERE_BRIDGE_TEST",
                },
            ],
        }
        with self.assertRaisesRegex(RuntimeError, "DECISION_PROPOSAL_TEMPLATE_MISSING:MALFORMED_STALE_HRAIN_FIX"):
            _validate_candidate_set(candidate_set, context)

    def test_verified_outcome_prior_is_training_eligible_only_and_hard_capped(self):
        candidate = {
            "candidate_id": "HRAIN_PROTECT_MODULE_AUTHORITY_CONTRACT",
            "target": {"repository": "Hawkar-usls/Hrain"},
            "verification_profile": "INTERHEMISPHERE_BRIDGE_TEST",
        }
        records = []
        for i in range(9):
            records.append({
                "proposal_id": f"verified-{i}",
                "training_eligible": True,
                "target_repository": "Hawkar-usls/Hrain",
                "verification_profile": "INTERHEMISPHERE_BRIDGE_TEST",
            })
        records.extend([
            {
                "proposal_id": "canary-not-training",
                "training_eligible": False,
                "target_repository": "Hawkar-usls/Hrain",
                "verification_profile": "INTERHEMISPHERE_BRIDGE_TEST",
            },
            {
                "proposal_id": "other-verifier",
                "training_eligible": True,
                "target_repository": "Hawkar-usls/Hrain",
                "verification_profile": "OTHER_PROFILE",
            },
        ])
        memory = {
            "policy": {"decision_prior_cap_nll": 0.01},
            "records": records,
        }
        count, bonus = _verified_outcome_prior(candidate, memory)
        self.assertEqual(count, 9)
        self.assertEqual(bonus, 0.01)
        no_action_count, no_action_bonus = _verified_outcome_prior({"candidate_id": "NO_ACTION"}, memory)
        self.assertEqual(no_action_count, 0)
        self.assertEqual(no_action_bonus, 0.0)

    def test_dual_evaluation_requires_both_hard_gates_and_meaningful_gain(self):
        passed = promotion_gate(
            candidate_loss=1.99,
            incumbent_loss=2.00,
            candidate_anchor_loss=1.80,
            incumbent_anchor_loss=1.81,
        )
        self.assertTrue(passed["promote"])
        self.assertTrue(passed["adaptive_ok"])
        self.assertTrue(passed["anchor_ok"])
        self.assertTrue(passed["verified_improvement_gate"])
        self.assertTrue(passed["meaningful_improvement"])

        adaptive_failed = promotion_gate(
            candidate_loss=2.02,
            incumbent_loss=2.00,
            candidate_anchor_loss=1.70,
            incumbent_anchor_loss=1.81,
        )
        self.assertFalse(adaptive_failed["promote"])
        self.assertFalse(adaptive_failed["adaptive_ok"])
        self.assertTrue(adaptive_failed["anchor_ok"])
        self.assertEqual(
            adaptive_failed["reason"],
            "CANDIDATE_REJECTED_BY_ADAPTIVE_HOLDOUT_GATE",
        )

        anchor_failed = promotion_gate(
            candidate_loss=1.95,
            incumbent_loss=2.00,
            candidate_anchor_loss=1.84,
            incumbent_anchor_loss=1.80,
        )
        self.assertFalse(anchor_failed["promote"])
        self.assertTrue(anchor_failed["adaptive_ok"])
        self.assertFalse(anchor_failed["anchor_ok"])
        self.assertEqual(
            anchor_failed["reason"],
            "CANDIDATE_REJECTED_BY_FROZEN_ANCHOR_GATE",
        )

    def test_tolerated_dual_regression_cannot_silently_promote(self):
        # This challenger is inside the historical hard tolerances (0.2% adaptive,
        # 1% anchor), but both protected metrics are worse. v1 could promote it;
        # v2 must reject it to prevent cumulative random-walk degradation.
        result = promotion_gate(
            candidate_loss=2.003,
            incumbent_loss=2.000,
            candidate_anchor_loss=1.808,
            incumbent_anchor_loss=1.800,
        )
        self.assertTrue(result["adaptive_ok"])
        self.assertTrue(result["anchor_ok"])
        self.assertFalse(result["promote"])
        self.assertFalse(result["verified_improvement_gate"])
        self.assertEqual(
            result["reason"],
            "CANDIDATE_REJECTED_BY_VERIFIED_NONREGRESSION_GATE",
        )

    def test_noise_only_change_is_neutral_not_promotion(self):
        result = promotion_gate(
            candidate_loss=1.9998,
            incumbent_loss=2.0000,
            candidate_anchor_loss=1.8002,
            incumbent_anchor_loss=1.8000,
        )
        self.assertTrue(result["adaptive_ok"])
        self.assertTrue(result["anchor_ok"])
        self.assertTrue(result["adaptive_nonregression"])
        self.assertTrue(result["anchor_nonregression"])
        self.assertFalse(result["meaningful_improvement"])
        self.assertFalse(result["promote"])
        self.assertEqual(result["reason"], "CANDIDATE_NO_MEANINGFUL_VERIFIED_GAIN")

    def test_dual_evaluation_bootstrap_requires_finite_anchor(self):
        accepted = promotion_gate(
            candidate_loss=5.0,
            incumbent_loss=None,
            candidate_anchor_loss=5.1,
            incumbent_anchor_loss=None,
        )
        self.assertTrue(accepted["promote"])

        rejected = promotion_gate(
            candidate_loss=5.0,
            incumbent_loss=None,
            candidate_anchor_loss=float("inf"),
            incumbent_anchor_loss=None,
        )
        self.assertFalse(rejected["promote"])
        self.assertEqual(rejected["reason"], "BOOTSTRAP_ANCHOR_GATE_REJECTED")


class NativeTrainingPathIsolationTests(unittest.TestCase):
    """File custody policy only; no corpus construction or model training."""
    def test_isolated_paths_and_exact_resume(self):
        from types import SimpleNamespace
        from janus_model.train_registry import validate_training_paths
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            runtime=root/"runtime"
            runtime.mkdir()
            args=dict(out=runtime/"candidate.pt", receipt=runtime/"receipt.json",
                      continuity_dir=runtime/"continuity", resume_seal=None,
                      train=runtime/"train.txt", holdout=runtime/"holdout.txt",
                      corpus_manifest=runtime/"corpus.json", anchor=root/"anchor.txt",
                      incumbent=root/"janus_model/checkpoints/promoted.pt")
            def call(**kw):
                return validate_training_paths(SimpleNamespace(**{**args,**kw}),root=root)
            call()
            for changes,reason in (
                ({"out":args["incumbent"]},"OUTPUT_NOT_ISOLATED"),
                ({"receipt":root/"janus_model/state/JANUS_MODEL_STATE.json"},"OUTPUT_NOT_ISOLATED"),
                ({"out":args["train"]},"OUTPUT_ALIASES_INPUT"),
                ({"out":args["receipt"]},"OUTPUT_PATH_OVERLAP"),
                ({"out":args["continuity_dir"]/"candidate.pt"},"OUTPUT_PATH_OVERLAP"),
                ({"continuity_dir":runtime/"archive","g66_inheritance_dir":runtime/"archive"},"OUTPUT_ALIASES_INPUT"),
            ):
                with self.assertRaisesRegex(ValueError,reason):
                    call(**changes)
            args["out"].write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError,"OUTPUT_ALREADY_EXISTS"):
                call()
            self.assertEqual(args["out"].read_bytes(),b"preserve")
            args["out"].unlink()
            (runtime/"alias").symlink_to(root,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,"OUTPUT_NOT_ISOLATED"):
                call(out=runtime/"alias"/"candidate.pt")
            args["continuity_dir"].mkdir()
            latest=args["continuity_dir"]/"latest.json"
            receipt=args["continuity_dir"]/"latest-receipt.json"
            latest.write_text("{}");receipt.write_text("{}")
            with self.assertRaisesRegex(ValueError,"CONTINUITY_DIRECTORY_NOT_EMPTY"):
                call()
            call(resume_seal="test-seal-not-a-training-admission")
            latest.unlink();latest.symlink_to(receipt)
            with self.assertRaisesRegex(ValueError,"RESUME_STATE_ALIAS_OR_MISSING"):
                call(resume_seal="test-seal-not-a-training-admission")

    def test_exclusive_checkpoint_never_truncates_existing_bytes(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"existing.pt"
            path.write_bytes(b"preserve")
            model=Mock()
            with patch("janus_model.train_registry.torch.save") as save:
                with self.assertRaises(FileExistsError):
                    save_checkpoint(path,model,{},exclusive=True)
                save.assert_not_called()
            self.assertEqual(path.read_bytes(),b"preserve")


class Generation67ProofTests(unittest.TestCase):
    def test_exact_preregistered_protocol_matches_existing_contracts(self):
        from janus_model.extensions import generation67_proof as g
        plan = g.load_protocol()
        self.assertEqual(set(plan["exams"]), set(g.EXAMS))
        self.assertTrue(plan["decision"]["existing_seven_organic_continuity_exams_still_mandatory"])
        self.assertFalse(plan["decision"]["automatic_weight_promotion"])

    def test_every_exam_required(self):
        from janus_model.extensions import generation67_proof as g
        all_pass = {k: {"status": "PASS"} for k in g.EXAMS}
        self.assertEqual(g.aggregate(all_pass), "PASS")
        for k in g.EXAMS:
            self.assertEqual(g.aggregate({**all_pass, k: {"status": "HOLD"}}), "HOLD")
            self.assertEqual(g.aggregate({**all_pass, k: {"status": "FAIL"}}), "FAIL")
        with self.assertRaises(ValueError):
            g.aggregate({"ACQUISITION": {"status": "PASS"}})

    def test_local_metrics_cannot_mint_independent_development(self):
        from janus_model.extensions import generation67_proof as g
        p = g.load_protocol()
        b = p["baseline"]
        s = {"promotion_count": 66, "checkpoint_sha256": b["checkpoint_sha256"],
             "config": b["configuration"]}
        local = {"parent_checkpoint_sha256": b["checkpoint_sha256"],
                 "candidate_checkpoint_sha256": "a" * 64,
                 "incumbent_eval_loss": 1.0, "candidate_eval_loss": 0.99,
                 "incumbent_anchor_eval_loss": 1.0, "candidate_anchor_eval_loss": 0.99,
                 "exams": {k: {"status": "PASS"} for k in g.EXAMS}}
        report = g.build_status(p, s, b["checkpoint_sha256"], local)
        self.assertTrue(report["candidate_bound"])
        self.assertEqual(report["status"], "HOLD")
        self.assertFalse(report["development_proven"])
        failed = g.build_status(p, s, b["checkpoint_sha256"],
                                {**local, "candidate_anchor_eval_loss": 1.002})
        self.assertEqual(failed["exams"]["RETENTION"]["status"], "FAIL")
        self.assertEqual(failed["status"], "FAIL")
        self.assertFalse(failed["production_authority"])
        mismatch = g.build_status(p, s, "b" * 64, local)
        self.assertFalse(mismatch["baseline_bound"])
        self.assertFalse(mismatch["candidate_bound"])
        self.assertFalse(mismatch["development_proven"])

    def test_protocol_reservation_accepts_only_bound_local_candidate(self):
        from janus_model.extensions import generation67_proof as g
        from janus_model.extensions import g67_candidate_custody as custody
        p=g.load_protocol()
        b=p["baseline"]
        f=p["frozen_contracts"]
        receipt={"status":"PROMOTED","parent_checkpoint_sha256":b["checkpoint_sha256"],
                 "candidate_checkpoint_sha256":"a"*64,"config":b["configuration"],
                 "evaluation_contract_sha256":f["evaluation_contract_sha256"],"anchor_sha256":f["anchor_sha256"]}
        proof={"baseline_bound":True,"candidate_bound":True,"candidate_checkpoint_sha256":"a"*64}
        self.assertTrue(custody.local_input_eligible(p,receipt,proof,"123","1"))
        self.assertFalse(custody.local_input_eligible(p,receipt,proof,"123","2"))
        self.assertFalse(custody.local_input_eligible(p,{**receipt,"status":"REJECTED"},proof,"123","1"))
        self.assertFalse(custody.local_input_eligible(p,{**receipt,"parent_checkpoint_sha256":"b"*64},proof,"123","1"))
        self.assertFalse(custody.local_input_eligible(p,receipt,{**proof,"candidate_bound":False},"123","1"))
        self.assertIn(g.PROTOCOL_BLOB,str(custody.DEST))
        self.assertNotIn("/candidates/",str(custody.DEST))

    def test_frozen_protocol_rejects_tampering(self):
        from janus_model.extensions import generation67_proof as g
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / g.PROTOCOL
            target.parent.mkdir(parents=True)
            target.write_bytes(g.PROTOCOL.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "G67_PROTOCOL_BLOB_DRIFT"):
                g.load_protocol(root)


class ArxivDirectLearningTests(unittest.TestCase):
    # Metadata transport contract doubles only; never real training evidence.
    def test_primary_query_pack_and_holdout_overlap(self):
        from janus_model.extensions import arxiv_learning_memory as a
        from janus_model.extensions import research_spine as rs
        row={"id":"http://arxiv.org/abs/2501.12345v1","title":"Test metadata title",
             "authors":["Test Author"],"categories":["cs.LG"],"published":"2025-01-01T00:00:00Z",
             "updated":"2025-01-02T00:00:00Z","summary":"Test metadata abstract."}
        q={"query":rs.PRIMARY_LEARNING_QUERY,"status":"PASS","source":rs.ARXIV_ENDPOINT,
           "paper_count":1,"papers":[row],"response_sha256":"a"*64,"observed_at":"2025-02-01T00:00:00Z",
           "paper_set_sha256":rs.sha256_bytes(rs.canonical_bytes([row]))}
        obj={"schema":rs.SCHEMA,"claim_ceiling":{"arxiv_presence_is_truth":False},
             "research_spine":{"arxiv":{"endpoint":rs.ARXIV_ENDPOINT,
                 "authority":{"paper_claims_are_automatically_true":False},"queries":[q]}}}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"spine.json"
            def write():
                obj.pop("context_sha256",None)
                obj["context_sha256"]=rs.sha256_bytes(rs.canonical_bytes(obj))
                path.write_text(json.dumps(obj))
            write()
            out,r=a.load(path,holdout_text="",anchor_text="",sanitize=lambda x:x)
            self.assertEqual(r["status"],"READY_PRIMARY_METADATA_TRAIN_ONLY")
            self.assertIn("https://arxiv.org/abs/2501.12345v1",out)
            self.assertFalse(r["operational_label_authority"] or r["independent_exam"] or r["production_authority"])
            for protected in ("2501.12345v2","Test metadata title","Test metadata abstract."):
                self.assertEqual(a.load(path,holdout_text=protected,anchor_text="",sanitize=lambda x:x)[0],"")
            self.assertEqual(a.load(path,holdout_text="",anchor_text="2501.12345",sanitize=lambda x:x)[0],"")
            self.assertEqual(a.load(path,holdout_text="",anchor_text="",other_training_text="2501.12345",sanitize=lambda x:x)[0],"")
            q["paper_set_sha256"]="b"*64
            write()
            self.assertEqual(a.load(path,holdout_text="",anchor_text="",sanitize=lambda x:x)[1]["status"],
                             "HOLD_ARXIV_QUERY_INTEGRITY")


    def test_native_primary_fetch_does_not_depend_on_research_organs(self):
        from datetime import datetime, timezone
        from janus_model.extensions import arxiv_learning_memory as a
        from janus_model.extensions import research_spine as rs
        calls=[]
        def direct(query,**kwargs):
            calls.append((query,kwargs))
            return {"query":query,"source":rs.ARXIV_ENDPOINT,"status":"PASS",
                    "paper_count":0,"papers":[],"paper_set_sha256":rs.sha256_bytes(rs.canonical_bytes([])),
                    "response_sha256":"a"*64,"observed_at":"2026-12-21T01:00:00Z"}
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"unavailable-topa.json"
            out=Path(tmp)/"direct.json"
            stamp=datetime(2026,12,21,2,tzinfo=timezone.utc)
            mode=a.prepare_primary_snapshot(prior,out,allow_direct=True,fetch=direct,now=stamp)
            self.assertEqual(mode,"NATIVE_DIRECT_ARXIV_FETCH")
            self.assertEqual(len(calls),1)
            self.assertEqual(json.loads(out.read_text())["research_spine"]["arxiv"]["queries"][0]["query"],
                             rs.PRIMARY_LEARNING_QUERY)
            cached=Path(tmp)/"cached.json"
            self.assertEqual(a.prepare_primary_snapshot(out,cached,allow_direct=True,fetch=direct,now=stamp),
                             "REUSE_FRESH_DIRECT_ARXIV_CAPTURE")
            self.assertEqual(len(calls),1)
            self.assertEqual(a.prepare_primary_snapshot(prior,cached,allow_direct=False,fetch=direct,now=stamp),
                             "HOLD_NO_FRESH_CACHE_AND_OUTSIDE_NATIVE_SCOPE")
            self.assertEqual(len(calls),1)


class ArxivReservedSamplingTests(unittest.TestCase):
    # Sampling-contract fixtures only: no model or gradient updates.
    def test_exact_pack_reserved_row_and_resume_schedule(self):
        from janus_model.train_registry import (
            ARXIV_SAMPLING_POLICY, arxiv_sampling_streams, native_training_batch, batch_from,
        )
        records = [b"A"*80, b"B"*80]
        pack = b"".join(records)
        prefix = "проверка".encode("utf-8") + b"C"*128
        supplement = b"OTHER_ADMITTED_MEMORY"
        report = {
            "sampling_policy": ARXIV_SAMPLING_POLICY,
            "status": "READY_PRIMARY_METADATA_TRAIN_ONLY", "training_only": True,
            "adaptive_holdout_inclusion": False, "frozen_anchor_inclusion": False,
            "operational_label_authority": False, "independent_exam": False,
            "production_authority": False, "paper_count": 2, "training_bytes": len(pack),
            "training_pack_offset_bytes": len(prefix),
            "training_pack_sha256": hashlib.sha256(pack).hexdigest(),
            "papers": [
                {"id": f"https://arxiv.org/abs/2501.1234{i}v1",
                 "training_record_bytes": len(record),
                 "training_record_sha256": hashlib.sha256(record).hexdigest()}
                for i, record in enumerate(records)
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"train.txt"
            path.write_bytes(prefix+pack+supplement)
            self.assertEqual(arxiv_sampling_streams({}, path), [])
            streams = arxiv_sampling_streams({"arxiv_primary_learning": report}, path)
            general = torch.full((128,), ord("C"), dtype=torch.long)
            g = torch.Generator().manual_seed(7)
            x0, y0 = native_training_batch(general, 3, 12, g, 0, streams)
            self.assertEqual(tuple(x0.shape), (3, 12))
            self.assertTrue(torch.all(x0[:2] == ord("C")))
            self.assertTrue(torch.all(y0[-1] == ord("A")))
            resume = torch.Generator()
            resume.set_state(g.get_state())
            x1, y1 = native_training_batch(general, 3, 12, g, 1, streams)
            xr, yr = native_training_batch(general, 3, 12, resume, 1, streams)
            self.assertTrue(torch.equal(x1, xr) and torch.equal(y1, yr))
            self.assertTrue(torch.all(y1[-1] == ord("B")))
            old = torch.Generator().manual_seed(42)
            new = torch.Generator().manual_seed(42)
            legacy = batch_from(general, 3, 12, old)
            normal = native_training_batch(general, 3, 12, new, 0, [])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(legacy, normal)))
            path.write_bytes(prefix+pack[:-1]+b"X"+supplement)
            with self.assertRaisesRegex(RuntimeError, "ARXIV_SAMPLING_PACK_MISMATCH"):
                arxiv_sampling_streams({"arxiv_primary_learning": report}, path)


class G67PanelPlannerTests(unittest.TestCase):
    # Structural source-record fixtures only. No model inference, labels
    # claimed as real observations, or training/exam credit.
    def test_panels_are_balanced_temporal_group_and_family_disjoint(self):
        from janus_model.extensions import generation67_proof as g
        from janus_model.extensions import g67_prospective_panels as m
        plan=g.load_protocol()
        repo=plan["baseline"]["repository"]
        def row(i,workflow,label,day=2,feature=None,head=None):
            ident={"repository":repo,"workflow":f".github/workflows/{workflow}.yml","run":i,
                   "attempt":1,"head":head or f"{i:040x}"}
            return {**ident,"root":g.sha(ident),"task":g.sha(["task",i]),
                    "feature_sha256":feature or g.sha(["feature",i]),"target":label,
                    "created_at":f"2026-12-{day:02d}T00:00:00Z","source_receipt_sha256":g.sha(["receipt",i])}
        training=[row(1,"train","success",day=1)]
        validation=[row(2,"validation","failure",day=1)]
        spent=[row(3,"spent","success",day=1)]
        observations=[row(4,"old","failure",day=1),
                      row(5,"a","failure",feature=training[0]["feature_sha256"]),
                      row(6,"a","success",head=spent[0]["head"])]
        observations.extend(row(i,"a" if i<13 else "b","failure" if i%2 else "success") for i in range(10,16))
        observations.extend(row(i,"c" if i<23 else "d","failure" if i%2 else "success") for i in range(20,26))
        kwargs=dict(contract=plan,candidate_sha256="f"*64,candidate_published_at="2026-12-01T12:00:00Z",
                    observations=observations,training=training,validation=validation,spent=spent)
        result=m.plan(**kwargs)
        self.assertEqual(result["status"],"PANELS_SELECTED_UNSCORED__INDEPENDENT_EXECUTION_REQUIRED")
        a=result["acquisition"]["rows"];b=result["application"]["rows"]
        for panel in (a,b):
            self.assertEqual(len(panel),6)
            self.assertEqual(sum(r["target"]=="failure" for r in panel),3)
            self.assertGreaterEqual(len({r["workflow"] for r in panel}),2)
        self.assertFalse({r["workflow"] for r in a}&{r["workflow"] for r in b})
        self.assertFalse({v for r in a for v in m.keys(r)}&{v for r in b for v in m.keys(r)})
        self.assertFalse(result["independent_exam"] or result["production_authority"] or result["training_admitted"])
        self.assertEqual(result,m.plan(**{**kwargs,"observations":list(reversed(observations))}))
        with self.assertRaisesRegex(ValueError,"G67_PANEL_SOURCE_SHAPE"):
            m.plan(**{**kwargs,"observations":[{**observations[0],"candidate_score":1}]})
        hold=m.plan(**{**kwargs,"observations":observations[:3]})
        self.assertEqual(hold["status"],"HOLD_PROSPECTIVE_PANELS")
        self.assertFalse(hold["acquisition"]["rows"])

    def test_conflicting_receipt_provenance_and_validation_overlap_refused(self):
        from janus_model.extensions import generation67_proof as g
        from janus_model.extensions import g67_prospective_panels as m
        contract=g.load_protocol()
        repo=contract["baseline"]["repository"]
        def row(i,day=2):
            ident={"repository":repo,"workflow":".github/workflows/test.yml","run":i,
                   "attempt":1,"head":f"{i:040x}"}
            return {**ident,"root":g.sha(ident),"task":g.sha(["task",i]),
                    "feature_sha256":g.sha(["feature",i]),"target":"failure",
                    "created_at":f"2026-12-{day:02d}T00:00:00Z",
                    "source_receipt_sha256":g.sha(["receipt",i])}
        fit=row(1,1);val=row(2,1);fresh=row(3)
        kwargs=dict(contract=contract,candidate_sha256="f"*64,
                    candidate_published_at="2026-12-01T12:00:00Z",
                    observations=[fresh],training=[fit],validation=[val],spent=[])
        task2={**fresh,"task":g.sha(["task",4]),"feature_sha256":g.sha(["feature",4])}
        # Legitimate multiple tasks in one immutable source receipt.
        self.assertEqual(m.plan(**{**kwargs,"observations":[fresh,task2]})["status"],
                         "HOLD_PROSPECTIVE_PANELS")
        for changed in ({**task2,"created_at":"2026-12-03T00:00:00Z"},
                        {**task2,"source_receipt_sha256":g.sha("other receipt")}):
            with self.assertRaisesRegex(ValueError,"G67_PANEL_CONFLICTING_ROOT_RECEIPT"):
                m.plan(**{**kwargs,"observations":[fresh,changed]})
        with self.assertRaisesRegex(ValueError,"G67_PANEL_RECEIPT_REUSED_FOR_OTHER_ROOT"):
            m.plan(**{**kwargs,"observations":[fresh,{**row(5),"source_receipt_sha256":fresh["source_receipt_sha256"]}]})
        alternate={**fresh,"head":"a"*40,"task":g.sha("different task")}
        alternate["root"]=g.sha({k:alternate[k] for k in ("repository","workflow","run","attempt","head")})
        with self.assertRaisesRegex(ValueError,"G67_PANEL_CONFLICTING_RUN_IDENTITY"):
            m.plan(**{**kwargs,"observations":[fresh,alternate]})
        with self.assertRaisesRegex(ValueError,"G67_PANEL_CONFLICTING_TASK_RECORD"):
            m.plan(**{**kwargs,"observations":[{**fit,"target":"success"}]})
        with self.assertRaisesRegex(ValueError,"G67_PANEL_TRAIN_VALIDATION_OVERLAP"):
            m.plan(**{**kwargs,"validation":[{**val,"feature_sha256":fit["feature_sha256"]}]})


class LiveNativeSourceIsolationTests(unittest.TestCase):
    def test_curriculum_trial_gate_allows_schedule_and_explicit_dispatch_only(self):
        from tools import conductor_live_experience_train_r1 as m
        self.assertTrue(m.curriculum_trial_authorized("schedule", True))
        self.assertFalse(m.curriculum_trial_authorized("schedule", False))
        self.assertTrue(m.curriculum_trial_authorized("workflow_dispatch", True))
        self.assertFalse(m.curriculum_trial_authorized("workflow_dispatch", False))
        self.assertFalse(m.curriculum_trial_authorized("push", True))
        self.assertFalse(m.curriculum_trial_authorized("pull_request", True))

    def test_canonical_first_attempt_and_conflicting_features_fail_closed(self):
        from tools import conductor_live_experience_train_r1 as m
        repo=m.intake.DIRECT_REPO
        def obj(root,repository,attempt,entries):
            return {"root":root,"identity":{"repository":repository,"attempt":attempt,
                    "workflow":".github/workflows/a.yml"},
                    "tasks":[{"input":{"job":"job","step":f},"observed_target":y} for f,y in entries]}
        own=[obj("a",repo,1,[("ambiguous","success"),("good","success")]),
             obj("b",repo,1,[("ambiguous","failure"),("bad","failure")])]
        external=obj("c","Hawkar-usls/other",1,[("good","failure")])
        retry=obj("d",repo,2,[("bad","success")])
        selected=m.scoped_live_objects(own+[external,retry])
        self.assertEqual(selected,own)
        cached,conflicts=m.source_feature_inventory(selected,128)
        def key(step):
            return m.sha(m.feature(".github/workflows/a.yml","job",step,128))
        self.assertEqual(conflicts,{key("ambiguous")})
        self.assertEqual(cached["a"],{(key("good"),"success")})
        self.assertEqual(cached["b"],{(key("bad"),"failure")})
        with self.assertRaisesRegex(ValueError,"LIVE_SOURCE_IDENTITY"):
            m.scoped_live_objects([obj("x",repo,True,[])])
        with self.assertRaisesRegex(ValueError,"LIVE_DUPLICATE_SOURCE_ROOT"):
            m.scoped_live_objects([own[0],own[0]])


    def test_selected_cohort_has_distinct_heads_and_no_ambiguous_rows(self):
        """Exercise the actual cohort selector; fixtures never enter training."""
        from tools import conductor_live_experience_train_r1 as m
        repo=m.intake.DIRECT_REPO
        objects={}
        def add(name, family, head, label, ambiguous=False):
            root=name
            entries=[(name+" alpha",label),(name+" beta",label)]
            if ambiguous:
                entries.append(("shared check",label))
            objects[root]={"root":root,"sha256":m.sha(root),
                "identity":{"repository":repo,"workflow":f".github/workflows/{family}.yml",
                            "attempt":1,"head":f"{head:040x}"},
                "run_metadata":{"conclusion":label,"created_at":"2026-12-20T00:00:00Z"},
                "tasks":[{"input":{"job":"check","step":step},"observed_target":target}
                         for step,target in entries]}
        for family,offset in (("a",0),("b",4)):
            add(family+"a",family,offset+1,"success",ambiguous=True)
            add(family+"b",family,offset+2,"failure",ambiguous=True)
            add(family+"c",family,offset+3,"success")
            add(family+"d",family,offset+4,"failure")
        # Another workflow observed the same head: it must not inflate independence.
        add("extra","b",1,"success")
        queue={"sha256":"queue","roots":[{"root":root,"receipt_sha256":obj["sha256"]}
                                         for root,obj in objects.items()]}
        def published(path):
            return queue if path.name=="latest.json" else objects[path.stem]
        with patch.object(m.lane,"live_training_feedback",return_value={"candidate_groups":len(objects)}), \
             patch.object(m.lane,"published",side_effect=published), \
             patch.object(m.intake,"validate_candidate"), patch.object(m,"check"), \
             patch.object(m,"version",return_value="a"*40):
            result=m.cohort(128)
        self.assertIsNotNone(result)
        _,groups,rows,_=result
        self.assertEqual(len(groups),8)
        self.assertEqual(len({g["identity"]["head"] for g in groups}),len(groups))
        self.assertEqual(len({m.sha(r["feature"]) for r in rows}),len(rows))
        self.assertFalse(any(r["step"]=="shared check" for r in rows))


class R8CanonicalCohortTests(unittest.TestCase):
    def test_r8_inventory_quarantines_both_labels_before_selection(self):
        from tools import conductor_hereditary_civilization_r1 as g
        from tools import conductor_live_experience_train_r1 as m
        repo=m.intake.DIRECT_REPO
        def obj(root, repository, attempt, entries):
            return {"root":root,"identity":{"repository":repository,"attempt":attempt,
                    "workflow":".github/workflows/a.yml"},
                    "tasks":[{"input":{"job":"check","step":f},"observed_target":y}
                             for f,y in entries]}
        own=[obj("a",repo,1,[("shared","success"),("good","success")]),
             obj("b",repo,1,[("shared","failure"),("bad","failure")])]
        other=obj("c","Hawkar-usls/other",1,[("good","failure")])
        retry=obj("d",repo,2,[("bad","success")])
        for encoding in (g.VERBOSE_ENCODING,g.COMPACT_ENCODING):
            selected,conflicts=g.canonical_feature_inventory(own+[other,retry],128,m,encoding)
            self.assertEqual(set(selected),{"a","b"})
            ids,_=g.encode_feature(".github/workflows/a.yml","check","shared",m,encoding)
            self.assertEqual(conflicts,{g.lane.digest(ids)})

    def test_r8_fresh_planner_passes_canonical_scope_without_relaxing_hold(self):
        from tools import survive_fresh_paired_r7 as r7
        from tools import conductor_live_experience_train_r1 as m
        with patch.object(r7.g1,"source_rows",return_value=None) as select:
            self.assertIsNone(r7.plan_fresh(128,m,[],None,r7.g1.COMPACT_ENCODING,
                                            canonical_only=True))
        self.assertIs(select.call_args.kwargs["canonical_only"],True)


if __name__ == "__main__":
    unittest.main()
