"""Exercise the actual promoted model. No alternate checkpoint or synthetic weights."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from janus_model import cli
from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.extensions.complementarity import QuantumObserver, generate_observed
from janus_model.extensions.native_portable import verify
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint


class NativeComplementarityTests(unittest.TestCase):
    def test_pulses(self):
        o = QuantumObserver()
        o.observe_signals(transmitting=False)
        self.assertEqual(o.state, "WAVE")
        for invalid in (None, "False", 1):
            with self.assertRaises(ValueError):
                o.observe_signals(transmitting=invalid)
        with self.assertRaises(ValueError):
            o.register_observation("SCHEDULE")
        o.observe_signals(transmitting=True)
        o.observe_signals(transmitting=True)
        o.observe_signals(transmitting=False)
        self.assertEqual(o.observation_count, 1)
        o.observe_signals(warning_count=1)
        stamp = o.last_ns
        o.observe_signals(warning_count=1)
        self.assertEqual((o.last_ns, o.observation_count), (stamp, 2))

    def test_promoted_observation_and_hibernation(self):
        digest = preflight(PROMOTED)
        model, _ = load_checkpoint(PROMOTED, expected_sha256=digest)
        model.eval()
        prompt = Path("janus_model/README.md").read_text(encoding="utf-8").splitlines()[0]
        x = torch.tensor([ByteTokenizer.encode(prompt, bos=True)], dtype=torch.long)
        observer = QuantumObserver()

        def sample(strict=False):
            torch.manual_seed(20260901)
            return generate_observed(model, x, observer=observer, temperature=0.75,
                                     max_new_tokens=8, strict=strict)

        with torch.random.fork_rng(devices=[]):
            wave_ids, wave = sample()
            observer.register_observation("INPUT")
            particle_ids, particle = sample()
            strict_ids, strict = sample(strict=True)
            self.assertEqual(strict_ids, wave_ids)
            self.assertEqual(strict["top_k"], 40)
            self.assertEqual((wave["mode"], particle["mode"]), ("WAVE", "PARTICLE"))
            self.assertEqual((wave["top_k"], particle["top_k"]), (40, 10))
            self.assertLess(particle["first_step"]["support"], wave["first_step"]["support"])
            self.assertLess(particle["first_step"]["entropy_bits"], wave["first_step"]["entropy_bits"])
            for k, ids in ((40, wave_ids), (10, particle_ids)):
                torch.manual_seed(20260901)
                expected = model.generate(x, max_new_tokens=8, temperature=0.75, top_k=k)
                self.assertEqual(ids, expected[0].tolist())
            self.assertFalse(model._forward_hooks)
            if os.environ.get("JANUS_OBSERVER_REAL_IDLE") == "1":
                # Run only on the dedicated check, never in scheduled learning.
                time.sleep(max(0, 30.05 - (time.monotonic_ns() - observer.last_ns) / 1e9))
                idle_ids, idle = sample()
                self.assertEqual(idle["mode"], "WAVE")
                self.assertEqual(idle_ids, wave_ids)
                print("JANUS_OBSERVER_IDLE_RETURN=PASS", flush=True)
        self.assertEqual(preflight(PROMOTED), digest)
        print("JANUS_OBSERVER_BOUND_PAIR", json.dumps({"checkpoint_sha256": digest,
              "wave": wave, "particle": particle}, sort_keys=True), flush=True)

    def test_cli_portable_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prompt = Path("janus_model/README.md").read_text(encoding="utf-8").splitlines()[0]
            argv = ["janus", "run", "--prompt", prompt, "--portable-state-dir", tmp,
                    "--max-new-tokens", "8"]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), patch.dict(os.environ, {"REQUEST_PROMPT": prompt}), \
                    contextlib.redirect_stdout(output):
                cli.main()
            raw = (folder / "observer-receipt.json").read_bytes()
            row = json.loads(raw)
            portable = json.loads((folder / "inference-receipt.json").read_bytes())
            self.assertTrue(verify(row) and verify(portable))
            self.assertNotIn(prompt.encode(), raw)
            self.assertEqual(row["checkpoint_sha256"], preflight(PROMOTED))
            self.assertEqual(row["event"], "QUANTUM_COLLAPSE")
            self.assertEqual(row["observation_count"], 1)
            self.assertEqual(row["top_k"], 10)
            self.assertGreater(row["generated_tokens"], 0)
            self.assertFalse(row["eligible_for_training"] or row["promotion_allowed"])
            self.assertEqual(row["generation_sha256"], portable["generation_sha256"])
            self.assertEqual(row["generation_sha256"],
                             hashlib.sha256(output.getvalue().removesuffix("\n").encode()).hexdigest())
            print("JANUS_OBSERVER_CLI", raw.decode().strip(), flush=True)
            if os.environ.get("JANUS_OBSERVER_REAL_IDLE") == "1":
                root = Path("runtime/complementarity")
                root.mkdir(parents=True, exist_ok=True)
                (root / "observer-receipt.json").write_bytes(raw)
                (root / "inference-receipt.json").write_bytes((folder / "inference-receipt.json").read_bytes())
