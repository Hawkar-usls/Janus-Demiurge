"""Fail-closed provenance boundary for optimizer proxy and sealed MAAT exam.

No exam examples or outcomes are returned to the optimizer. This is a gate,
not evidence that a real MAAT exam was executed or that its seal is authentic.
"""
import hashlib
import json
from pathlib import Path


class IsolationError(ValueError):
    pass


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _check_records(records, role):
    if not isinstance(records, list) or not records:
        raise IsolationError(role + ": records required")
    hashes, sources, families = set(), set(), set()
    for record in records:
        if not isinstance(record, dict) or set(record) != {"example", "source_id", "origin_family"}:
            raise IsolationError(role + ": exact example/source_id/origin_family required")
        if not isinstance(record["source_id"], str) or not record["source_id"].strip():
            raise IsolationError(role + ": missing source")
        if not isinstance(record["origin_family"], str) or not record["origin_family"].strip():
            raise IsolationError(role + ": missing origin family")
        h = canonical_hash(record["example"])
        if h in hashes:
            raise IsolationError(role + ": duplicate example")
        hashes.add(h)
        sources.add(record["source_id"])
        families.add(record["origin_family"])
    return hashes, sources, families


def verify_isolation(proxy_records, exam_records, *, exam_to_proxy_transformations=()):
    """Reject exact overlap, shared sources, shared derivation families and transforms.

    Similarity/near-duplicate screening and historical data leakage still require
    independent provenance audit; this gate must not be called a MAAT seal.
    """
    if not isinstance(exam_to_proxy_transformations, (list, tuple)) or exam_to_proxy_transformations:
        raise IsolationError("exam-derived transformations prohibited")
    p_hash, p_sources, p_families = _check_records(proxy_records, "proxy")
    e_hash, e_sources, e_families = _check_records(exam_records, "exam")
    if p_hash & e_hash:
        raise IsolationError("example overlap")
    if p_sources & e_sources:
        raise IsolationError("source overlap")
    if p_families & e_families:
        raise IsolationError("derivative/origin family overlap")
    return {"intersection_count": 0, "sources_intersection": [],
            "origin_families_intersection": [],
            "proxy_example_hash_set_sha256": canonical_hash(sorted(p_hash)),
            "exam_example_hash_set_sha256": canonical_hash(sorted(e_hash))}


class ProxyExamBoundary:
    """Only proxy records are accessible to the optimizer; exam held privately."""
    def __init__(self, proxy_records, sealed_exam_records, *, transformations=()):
        self._isolation = verify_isolation(proxy_records, sealed_exam_records,
                                            exam_to_proxy_transformations=transformations)
        self._proxy = tuple(json.loads(json.dumps(x)) for x in proxy_records)
        self._exam = tuple(json.loads(json.dumps(x)) for x in sealed_exam_records)

    def optimizer_examples(self):
        return [json.loads(json.dumps(x["example"])) for x in self._proxy]

    def isolation_receipt(self):
        return dict(self._isolation)

    def evaluate_sealed(self, evaluator):
        """Evaluator is invoked inside exam boundary; only coarse status returned.

        Real MAAT must run in separate permissions/process, with no optimizer
        callback, output channel, gradients, scores or per-example feedback.
        """
        raise IsolationError("sealed exam requires independent MAAT runner; not wired")
