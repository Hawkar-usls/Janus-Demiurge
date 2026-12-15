"""Transport-only contract tests; these fixtures never enter training."""
import copy
import tempfile
import unittest
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_survive_r6d_exchange_r1 as x

class ExchangeContracts(unittest.TestCase):
    def test_independent_recipient_readiness(self):
        a,b=x.AGENTS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(x.ready_tasks(root),[{"kind":"packet","agent":a},{"kind":"packet","agent":b}])
            p=root/"packets"/a/"packet.json"
            p.parent.mkdir(parents=True);p.touch()
            self.assertEqual(x.ready_tasks(root),[{"kind":"packet","agent":b},{"kind":"learn","agent":b}])
            p=root/"packets"/b/"packet.json"
            p.parent.mkdir(parents=True);p.touch()
            for agent in x.AGENTS:
                p=root/"learners"/agent/"receipt.json"
                p.parent.mkdir(parents=True);p.touch()
            self.assertEqual(x.ready_tasks(root),[{"kind":"collect","agent":"ALL"}])
            p=root/"comparison"/"result.json"
            p.parent.mkdir();p.touch()
            self.assertEqual(x.ready_tasks(root),[])
    def test_packet_rejects_wrong_recipient_or_nonfit_feature(self):
        a,b=x.AGENTS
        plan={"sha256":"plan","source":"source","parents":{a:{"tensor":"parent","archive":{"manifest":"archive"}}},
              "fit":[{"task":str(i),"feature_sha256":"f"+str(i)} for i in range(6)]}
        body={"schema":"janus.survive.async.r6d.packet.v1","plan":"plan","source":"source",
              "sender":a,"recipient":b,"sender_tensor":"parent","archive":"archive",
              "authority":False,"production_promotion":False,"independent_exam":False,
              "rows":[{"task":str(i),"feature":"f"+str(i),"logits":["0x0.0p+0","0x1.0p+0"]} for i in range(6)]}
        x.bind_packet(lane.sealed(body),plan,a)
        bad=copy.deepcopy(body);bad["recipient"]=a
        with self.assertRaisesRegex(ValueError,"R6D_PACKET_BIND"):
            x.bind_packet(lane.sealed(bad),plan,a)
        bad=copy.deepcopy(body);bad["rows"][0]["feature"]="held"
        with self.assertRaisesRegex(ValueError,"R6D_PACKET_FEATURE"):
            x.bind_packet(lane.sealed(bad),plan,a)

if __name__=="__main__":
    unittest.main()
