"""Contract tests for read-only keyed selection; no synthetic memory claims."""
import pytest

from janus_model.hrain_memory_cortex import MemoryHold, canonical_hash
from janus_model.keyed_memory_access_r1 import select_keyed_rows


def envelope():
    # Test fixture is structural only, never a training or scientific observation.
    d = {
        "schema": "janus.hrain.conversation_context.v1",
        "status": "HRAIN_QUERY_BOUND_CONTEXT_READY",
        "source_repository": "Hawkar-usls/janus-meta-registry",
        "source_commit": "a" * 40,
        "source_projection_sha256": "b" * 64,
        "hydration_performed": True,
        "selection_limit_is_target_count": False,
        "query": "Find a source",
        "selected_memories": [{"path": "data/a.json"}, {"path": "data/b.json"}],
        "selected_memory_count": 2,
        "authority": {
            "read_only": True,
            **{x: False for x in (
                "registry_write_authority", "command_authority",
                "claim_promotion_authority", "scientific_evidence_authority",
                "world_truth_authority", "external_effect_authority",
                "physical_runtime_effect_authority"
            )}
        },
    }
    d["context_hash"] = canonical_hash(d)
    return d


def test_exact_key_and_unkeyed_order():
    d = envelope()
    assert select_keyed_rows(d)["selected_paths"] == ["data/a.json", "data/b.json"]
    result = select_keyed_rows(d, "data/b.json")
    assert result["selected_paths"] == ["data/b.json"]
    assert result["gradient_updates"] == 0


def test_wrong_key_does_not_guess():
    assert select_keyed_rows(envelope(), "data/absent.json")["status"] == "KEY_NOT_FOUND"


def test_reject_tamper_and_unsafe_key():
    d = envelope()
    d["query"] = "tampered"
    with pytest.raises(MemoryHold, match="CONTEXT_DIGEST_MISMATCH"):
        select_keyed_rows(d, "data/a.json")
    with pytest.raises(MemoryHold, match="PATH_INVALID"):
        select_keyed_rows(envelope(), "../sealed.json")


def test_duplicate_key_fails_closed():
    d = envelope()
    d["selected_memories"].append({"path": "data/a.json"})
    d["selected_memory_count"] = 3
    d["context_hash"] = canonical_hash({k: v for k, v in d.items() if k != "context_hash"})
    with pytest.raises(MemoryHold, match="DUPLICATE_KEYED_SOURCE_HOLD"):
        select_keyed_rows(d, "data/a.json")
