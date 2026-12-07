import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import flow_i0_wave as flow
import i0_measurement_adapter as i0

def state(**kw):
    return dict(dict(epoch=12, available="OBSERVED", quota=8, free_confirmed=True,
                     authorized=True, cancelled=False, in_flight=0, drained=True), **kw)

def feedback(epoch,size,useful,cost=None,status="FINALIZED"):
    return dict(epoch=epoch,size=size,cost=cost if cost is not None else size,useful=useful,
                status=status,receipt_sha256=f"{epoch+1:064x}")

def summary():
    return dict(schema=i0.INPUT_SCHEMA,measurement_id="synthetic-flow",
                source_bundle_sha256="a"*64,status="OBSERVATION_ONLY",integrity_valid=True,
                comparability_valid=False,holdout_replication=False,independent_replications=0,
                overlapping_views_counted_as_independent=False,
                exposure={"known":False,"checked_hashes":None},
                facts={"wall_power_w":{"state":"UNKNOWN","current":False,"value":None,"unit":"W"}},
                derived_metrics={},claim_flags={k:False for k in i0.FORBIDDEN_CLAIMS})

class FlowWaveTests(unittest.TestCase):
    def test_probe(self):
        self.assertEqual(flow.choose(state(),[])["suggested_batch"],1)
        self.assertEqual(flow.choose(state(quota=2),[feedback(0,1,1)])["suggested_batch"],2)
    def test_hold_drain_and_stop(self):
        for kw, action in [({"quota":None,"available":"UNKNOWN"},"HOLD"),
                           ({"quota":0},"HOLD"),({"in_flight":1},"DRAIN"),
                           ({"drained":False},"DRAIN"),({"cancelled":True},"STOP"),
                           ({"free_confirmed":False},"STOP"),({"authorized":False},"STOP")]:
            r=flow.choose(state(**kw),[])
            self.assertEqual((r["action"],r["suggested_batch"],r["execution_permitted"]),(action,0,False))
    def test_adaptation(self):
        h=[feedback(0,1,0,status="FAILED"),feedback(1,2,2),feedback(2,4,1),feedback(3,8,1)]
        self.assertEqual(flow.choose(state(),h)["suggested_batch"],2)
        h += [feedback(i,2,0,status="FAILED") for i in range(4,8)]
        h += [feedback(i,4,4) for i in range(8,12)]
        self.assertEqual(flow.choose(state(),h)["suggested_batch"],4)
    def test_unknown_not_zero_and_future_rejected(self):
        h=feedback(0,1,None,status="UNKNOWN")
        self.assertEqual(flow.choose(state(quota=1),[h])["action"],"HOLD")
        with self.assertRaises(ValueError): flow.choose(state(),[dict(h,useful=0)])
        with self.assertRaises(ValueError): flow.choose(state(),[feedback(12,1,1)])
    def test_quality_input_and_duplicate_rejected(self):
        h=feedback(0,1,1)
        with self.assertRaises(ValueError): flow.choose(state(),[dict(h,hash_quality=1)])
        with self.assertRaises(ValueError): flow.choose(state(),[h,dict(h,epoch=1)])
    def test_packet_replay(self):
        s=summary(); r=i0.build_receipt(s); st=state(); h=[]
        p=flow.build_packet(s,r,st,h)
        self.assertTrue(flow.verify_packet(s,r,st,h,p))
        self.assertFalse(p["scientific_claim_promotion"])
        self.assertFalse(p["live_delivery_established"])
        bad=copy.deepcopy(p); bad["decision"]["suggested_batch"]=8
        bad.pop("packet_sha256"); bad["packet_sha256"]=flow.digest(bad)
        self.assertFalse(flow.verify_packet(s,r,st,h,bad))
        self.assertFalse(flow.verify_packet(s,r,state(quota=0),h,p))
        r["facts"]["wall_power_w"]["value"]=0
        self.assertFalse(flow.verify_packet(s,r,st,h,p))
    def test_bad_measurement_blocked(self):
        s=summary(); s["integrity_valid"]=False
        with self.assertRaises(ValueError): flow.build_packet(s,i0.build_receipt(s),state(),[])

if __name__ == "__main__": unittest.main()
