import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import essence_historical_genome_replay as replay

class GenomeIdentityContracts(unittest.TestCase):
    def test_historical_pair_matches_original_pins(self):
        root = Path(__file__).resolve().parents[1]
        weight = (root/replay.WEIGHT).read_bytes()
        state = (root/replay.STATE).read_bytes()
        doc = replay.verify_pair(weight, state)
        self.assertEqual(doc["attempt_count"], 1930)
        self.assertEqual(doc["checkpoint_sha256"], replay.WEIGHT_SHA)
    def test_one_byte_weight_mutation_rejected(self):
        root = Path(__file__).resolve().parents[1]
        weight = (root/replay.WEIGHT).read_bytes()
        state = (root/replay.STATE).read_bytes()
        with self.assertRaisesRegex(ValueError, "HISTORICAL_WEIGHT_IDENTITY"):
            replay.verify_pair(bytes([weight[0]^1])+weight[1:], state)
    def test_one_byte_journal_mutation_rejected(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "HISTORICAL_STATE_IDENTITY"):
            replay.verify_pair((root/replay.WEIGHT).read_bytes(),(root/replay.STATE).read_bytes()+b" ")
    def test_matching_blob_but_conflicting_pair_rejected(self):
        weight = b"test"
        state = json.dumps({"checkpoint_sha256":"0"*64}).encode()
        with patch.dict(replay.PINS,{replay.WEIGHT:replay.blob(weight),replay.STATE:replay.blob(state)}), patch.object(replay,"WEIGHT_SHA",hashlib.sha256(weight).hexdigest()):
            with self.assertRaisesRegex(ValueError,"HISTORICAL_PAIR_CONFLICT"):
                replay.verify_pair(weight,state)
    def test_outside_ci_refuses_to_stage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"GITHUB_ACTIONS":"false"}):
            with self.assertRaisesRegex(ValueError,"ISOLATED_CI_CHECKOUT_REQUIRED"):
                replay.stage(Path(tmp))
    def test_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            (root/"real").write_bytes(b"x")
            (root/"link").symlink_to(root/"real")
            with self.assertRaisesRegex(ValueError,"UNSAFE_REPLAY_PATH"):
                replay.safe_file(root,"link")

if __name__ == "__main__": unittest.main()
