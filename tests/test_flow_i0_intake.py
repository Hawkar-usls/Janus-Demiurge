import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from test_flow_i0_wave import summary,state
import i0_measurement_adapter as i0
import flow_i0_wave as flow
from flow_i0_intake import accept_shadow

class IntakeTests(unittest.TestCase):
    def test_replay_no_dispatch(self):
        s=summary(); r=i0.build_receipt(s); st=state(); h=[]
        p=flow.build_packet(s,r,st,h)
        out=accept_shadow(s,r,st,h,p)
        self.assertEqual(out["status"],"SHADOW_ADVICE_REPLAYED")
        self.assertFalse(out["scheduler_dispatched"])
        self.assertFalse(out["weights_changed"])
        p["decision"]["execution_permitted"]=True
        with self.assertRaises(ValueError): accept_shadow(s,r,st,h,p)
