"""Engineering-only negative tests; no research outcomes or training data."""
import json
import unittest
from tools.check_jsonnet_organ_fabric import SOURCE, POLICY, render, check


class JsonnetOrganFabricTests(unittest.TestCase):
    def test_existing_policy_exact_semantics(self):
        current = json.loads(POLICY.read_text(encoding="utf-8"))
        rendered = render(SOURCE.read_text(encoding="utf-8"))
        self.assertEqual(len(check(rendered, current)), 64)
        self.assertEqual(len(rendered["organs"]), 8)
        self.assertEqual(len(rendered["route"]), 8)
        self.assertEqual(rendered["promotion_barrier"]["default"], "BLOCKED")
        self.assertTrue(all(v is False for o in rendered["organs"] for v in o["authority"].values()))

    def test_drift_rejected_including_numeric_boolean(self):
        for new in ({"authority": True}, {"authority": 0}, {"authority": False, "extra": 1}):
            with self.subTest(new=new):
                with self.assertRaisesRegex(ValueError, "JSONNET_POLICY_DRIFT_HOLD"):
                    check(new, {"authority": False})

    def test_import_forms_denied(self):
        for op in ("import", "importstr", "importbin"):
            with self.subTest(op=op):
                with self.assertRaisesRegex(ValueError, "JSONNET_EVALUATION_HOLD"):
                    render('{ leak: ' + op + ' "not-authorized" }')

    def test_invalid_template_and_non_object_fail_closed(self):
        for source in ("{", "[]"):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    render(source)


if __name__ == "__main__":
    unittest.main()
