import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from janus_genesis.module_integrator import ModuleIntegrator

class Good:
    def __init__(self):
        pass
    def update(self):
        pass

class Broken:
    def __init__(self):
        pass
    def update(self):
        pass

class TestSignatureIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.integrator = ModuleIntegrator(root_dir=self.tmp.name)

    def test_invalid_update_signature_is_rejected(self):
        with patch.object(Broken.update, "__signature__", 7, create=True):
            self.assertFalse(self.integrator._is_valid_module(Broken))

    def test_bad_registration_rolls_back(self):
        with patch.object(Broken.__init__, "__signature__", 7, create=True):
            self.integrator.register_module_class("broken", Broken)
        self.assertNotIn("broken", self.integrator.module_classes)
        self.assertNotIn("broken", self.integrator.module_files)
        self.assertNotIn("broken", self.integrator.dependencies)

    def test_initialization_continues_after_signature_failure(self):
        self.integrator.register_module_class("broken", Broken)
        self.integrator.register_module_class("good", Good)
        with patch.object(Broken.__init__, "__signature__", 7, create=True):
            self.integrator.init_modules()
        self.assertNotIn("broken", self.integrator.modules)
        self.assertIn("good", self.integrator.modules)
        self.assertEqual(self.integrator.integration_history["broken"]["fail"], 1)
        self.assertLess(self.integrator.module_order.index("broken"), self.integrator.module_order.index("good"))

    def test_scan_continues_after_bad_constructor_signature(self):
        source = "class Bad:\n    def __init__(self): pass\n    def update(self): pass\nBad.__init__.__signature__ = 7\nclass Good:\n    def __init__(self): pass\n    def update(self): pass\n"
        (Path(self.tmp.name) / "fixture.py").write_text(source, encoding="utf-8")
        self.integrator._scan_modules()
        self.assertNotIn("Bad", self.integrator.module_classes)
        self.assertNotIn("Bad", self.integrator.module_files)
        self.assertNotIn("Bad", self.integrator.dependencies)
        self.assertIn("Good", self.integrator.module_classes)
        self.assertEqual(self.integrator.integration_history["Bad"]["fail"], 1)
        self.integrator.init_modules()
        self.assertIn("Good", self.integrator.modules)
        
