"""Fail-closed tests for fresh NIMB source discovery (no GitHub network)."""
import unittest
from unittest.mock import patch
from tools import nimb_intake_reconciliation as m

SHA="a"*40
PATH=".github/workflows/janus-demiurge-conductor.yml"
REPO="Hawkar-usls/Janus-Demiurge"
def run(number,conclusion="success"):
    return {"id":number,"path":PATH,"head_branch":"main","run_attempt":1,
            "status":"completed","conclusion":conclusion,"head_sha":SHA,
            "repository":{"full_name":REPO},"head_repository":{"full_name":REPO}}
class FreshStagedSelectionTests(unittest.TestCase):
    def test_only_staged_first_attempt_conductor(self):
        rows=[run(101),run(102,"failure"),run(103,"failure"),run(104)]
        rows[-1]["run_attempt"]=2
        def staged(number,attempt,path):
            return {"janus/nimb-review/conductor/"+number+"-1":"b"*40} if number=="102" else {}
        with patch.object(m.admission,"ancestor",return_value=True):
            selected=m.discover_fresh_staged_sources(SHA,read_api=lambda _:{"workflow_runs":rows},staged=staged)
        self.assertEqual(selected,["102"])
    def test_no_staged_source_holds(self):
        with patch.object(m.admission,"ancestor",return_value=True):
            with self.assertRaisesRegex(RuntimeError,"NO_FRESH_STAGED_CONDUCTOR_SOURCE"):
                m.discover_fresh_staged_sources(SHA,read_api=lambda _:{"workflow_runs":[run(101)]},staged=lambda *args:{})
    def test_newest_bounded(self):
        rows=[run(n) for n in range(110,100,-1)]
        with patch.object(m.admission,"ancestor",return_value=True):
            selected=m.discover_fresh_staged_sources(SHA,read_api=lambda _:{"workflow_runs":rows},
                staged=lambda n,a,p:{"janus/nimb-review/conductor/"+n+"-1":"b"*40})
        self.assertEqual(selected,["110","109","108","107"])
if __name__=="__main__":unittest.main()
