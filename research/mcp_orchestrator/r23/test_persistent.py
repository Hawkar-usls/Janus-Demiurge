import unittest
from research.mcp_orchestrator.r23 import persistent as p
class T(unittest.TestCase):
 def test_terminal(self):
    m={"producer":{"run":7,"head":"a"*40,"attempt":1}}
    api={"id":7,"head_sha":"a"*40,"run_attempt":1,"head_repository":{"full_name":"Hawkar-usls/Janus-Demiurge"},"status":"completed","conclusion":"cancelled"}
    p.check_terminal(api,m,8)
    for k,v in (("id",8),("head_sha","b"*40),("run_attempt",2),("status","in_progress"),("conclusion","success"),("head_repository",{})):
        with self.assertRaises(ValueError):p.check_terminal({**api,k:v},m,8)
    with self.assertRaises(ValueError):p.check_terminal(api,m,7)
if __name__=="__main__":unittest.main()
