import unittest,datetime as dt,json,math
from tools.steam_observatory_r23_archive import parse,assess,UTC
T=dt.datetime(2026,11,1,tzinfo=UTC)
def fixture(n,step=1):
    return [[int((T+dt.timedelta(hours=i*step)).timestamp()*1000),round(10000*(1+.2*math.sin(i*math.pi/12)))] for i in range(n)]
class Exam(unittest.TestCase):
    def test_hourly(self):self.assertEqual(len(parse(json.dumps(fixture(48)),T+dt.timedelta(days=2))),48)
    def test_realistic_poll_offset(self):
        rows=fixture(48)
        for i,r in enumerate(rows):r[0]+=(60+i%120)*1000
        self.assertEqual(len(parse(json.dumps(rows),T+dt.timedelta(days=2))),48)
    def test_late_excluded(self):
        rows=fixture(48)
        for r in rows:r[0]+=600000
        self.assertEqual(parse(json.dumps(rows),T+dt.timedelta(days=2)),{})
    def test_daily_excluded(self):self.assertEqual(parse(json.dumps(fixture(20,24)),T+dt.timedelta(days=25)),{})
    def test_duplicates(self):
        r=fixture(72);r.append(r[24]);self.assertEqual(len(parse(json.dumps(r),T+dt.timedelta(days=3))),71)
    def test_sparse(self):self.assertEqual(parse(json.dumps(fixture(12)),T+dt.timedelta(days=1)),{})
    def test_forecast(self):
        r=assess(parse(json.dumps(fixture(336)),T+dt.timedelta(days=14)));self.assertEqual(r["forecast"]["same_hour_mae"],0);self.assertEqual(r["candidate_hours"],0)
    def test_no_attribution(self):
        r=fixture(336);r[-1][1]*=5
        a=assess(parse(json.dumps(r),T+dt.timedelta(days=14)));self.assertGreater(a["candidate_hours"],0);self.assertEqual(a["bot_attribution"],"UNDETERMINED")
