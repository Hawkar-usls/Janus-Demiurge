"""Boundary contract tests; fixtures are NOT training or MAAT evidence."""
import unittest
from tools.exam_isolation import IsolationError, ProxyExamBoundary, verify_isolation


def record(example, source, family):
    return {"example": example, "source_id": source, "origin_family": family}


class IsolationContract(unittest.TestCase):
    def setUp(self):
        self.proxy = [record({"text": "proxy"}, "training-source", "family-a")]
        self.exam = [record({"text": "exam"}, "sealed-source", "family-b")]

    def test_disjoint(self):
        receipt = verify_isolation(self.proxy, self.exam)
        self.assertEqual(receipt["intersection_count"], 0)
        boundary = ProxyExamBoundary(self.proxy, self.exam)
        self.assertEqual(boundary.optimizer_examples(), [{"text": "proxy"}])
        self.assertNotIn("exam", str(boundary.optimizer_examples()))
        with self.assertRaises(IsolationError):
            boundary.evaluate_sealed(lambda x: x)

    def test_exact_overlap_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation(self.proxy, [record({"text": "proxy"}, "other", "other")])

    def test_shared_source_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation(self.proxy, [record({"text": "exam"}, "training-source", "other")])

    def test_derived_example_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation(self.proxy, [record({"text": "modified"}, "other", "family-a")])

    def test_transforms_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation(self.proxy, self.exam, exam_to_proxy_transformations=["paraphrase"])

    def test_missing_provenance_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation([{"example": "x"}], self.exam)

    def test_empty_exam_rejected(self):
        with self.assertRaises(IsolationError):
            verify_isolation(self.proxy, [])

    def test_optimizer_copy_not_mutable_internal_state(self):
        boundary = ProxyExamBoundary(self.proxy, self.exam)
        a = boundary.optimizer_examples()
        a[0]["text"] = "modified"
        self.assertEqual(boundary.optimizer_examples(), [{"text": "proxy"}])


if __name__ == "__main__":
    unittest.main()
