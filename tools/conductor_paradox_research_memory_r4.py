"""Bounded read-only receipt for the recovered original PARADOX lineage.
No model, network, mutation of historical source, or autonomous authority.
"""
import ast
import asyncio
import hashlib
import json
import os
from pathlib import Path

from restored.paradox.mod_paradox import JanusParadox, CORPUS_BLOB, PROTOCOLS

ROOT = Path("demiurge/conductor/state/PARADOX_R4")
PARENTS = {
    "ancestry/paradox/mod_paradox_v2.py.source": "add4466e0ce7715364d2317b05ba91d1737412b0486f63228df528d55504c5b8",
    "ancestry/paradox/mod_paradox_v3.py.source": "de8852f8f9f79a230233decad342b66fa82aabbc5b7fd8d6e6563dbed36d39f0",
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")

async def check_hold(module):
    try:
        await module.solve_impossible("PARADOX")
    except PermissionError:
        return True
    return False

def main():
    require(os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
            and os.environ.get("GITHUB_REF") == "refs/heads/main", "PARADOX_SCOPE")
    for name, expected in PARENTS.items():
        require(digest(Path(name).read_bytes()) == expected, "PARENT_BYTES_MISMATCH")
    ast.parse(Path("ancestry/paradox/mod_paradox_v3.py.source").read_text(encoding="utf-8"))
    # None is intentional: this test uses no simulated core or privileged service.
    # Only the original class's new read-only historical-memory interface is exercised.
    module = JanusParadox(None)
    ids = module.research_topics()
    require(len(ids) == len(set(ids)) == 70, "CORPUS_ID_COUNT")
    rows = [module.research_lookup(key) for key in ids]
    require(all(len(result) == 1 and result[0]["id"] == key
                for key, result in zip(ids, rows)), "CORPUS_LOOKUP_FAILURE")
    require(set(PROTOCOLS) == {"SCHRODINGER", "FERMI", "TWINS", "HAWKING", "ENTROPY"},
            "HISTORICAL_PROTOCOL_LOSS")
    require(module.research_lookup("Парадокс Ферми")[0]["id"] == "fermi", "ALIAS_FERMI")
    require(module.research_lookup("JACP")[0]["id"] == "atlas:JACP", "ALIAS_JACP")
    require(module.research_lookup("Корабль Тесея")[0]["id"] == "ship-of-theseus", "ALIAS_THESEUS")
    variants = sum(len(result[0]["variants"]) for result in rows)
    refs = sum(len(v["sources"]) for result in rows for v in result[0]["variants"])
    require(variants == 94 and refs == 100, "VARIANT_COUNT")
    require(asyncio.run(check_hold(module)), "LEGACY_SIDE_EFFECT_GATE")
    descendant = digest(Path("restored/paradox/mod_paradox.py").read_bytes())
    probe = digest(Path(__file__).read_bytes())
    key = digest(canonical({"corpus": CORPUS_BLOB, "descendant": descendant, "probe": probe}))
    out = ROOT / key / "result.json"
    if out.exists():
        prior = json.loads(out.read_bytes())
        old_digest = prior.pop("receipt_sha256")
        require(digest(canonical(prior)) == old_digest and prior["key"] == key
                and prior["authority"] is False, "PRIOR_RECEIPT_INVALID")
        print("PARADOX_R4_REUSE_VERIFIED", key)
        return
    receipt = {
        "schema": "janus.paradox.research_memory.receipt.v1",
        "run": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "revision": os.environ.get("CYCLE_SOURCE_SHA", ""),
        "key": key, "corpus_git_blob": CORPUS_BLOB,
        "descendant_sha256": descendant, "probe_sha256": probe,
        "parents_sha256": PARENTS,
        "source_lookup_pass": len(ids), "source_lookup_total": len(ids),
        "historical_protocols": sorted(PROTOCOLS),
        "variant_payloads": variants, "provenance_occurrences": refs,
        "legacy_side_effect_gate": "PASS",
        "scope": "actual historical corpus and original class; no operational core or model training",
        "authority": False, "production_admission": False,
        "gradient_updates": 0, "gs_delta": 0
    }
    receipt["receipt_sha256"] = digest(canonical(receipt))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    print("PARADOX_R4_RESEARCH_MEMORY", receipt["receipt_sha256"])

if __name__ == "__main__":
    main()
