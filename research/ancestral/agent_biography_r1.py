"""Agent biography: evidence-backed profile GS + historical PvP selection, non-destructive.
Pure reference logic. No promotion, training, execution of uploaded PvP source or global ranking."""
import hashlib,json,pathlib,sys,unittest,copy
from fractions import Fraction
ROOT=pathlib.Path(__file__).resolve().parents[2]
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(x):return hashlib.sha256(canon(x)).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def new(identity,kind,origin,born=None):
    return {"id":identity,"uuid":identity if kind=="ORIGINAL_AGENT_UUID" else None,"kind":kind,
       "born_utc":born,"origin":origin,"events":[],"gs_profiles":{},"elo":None,
       "gs":{"status":"UNMEASURED","value":None},"initial_elo_policy":1000,"last_verified":None,"current_presence":"UNKNOWN",
       "weights":None,"teachers":None,"students":None,"migration_history":None,
       "generation":None,"status":"REFERENCE_ONLY"}
def append(b,event):
    require(event["evidence"] and event["event_id"],"missing evidence")
    require(all(x["event_id"]!=event["event_id"] for x in b["events"]),"duplicate event")
    r=copy.deepcopy(event);r["parent"]=b["events"][-1]["sha256"] if b["events"] else None
    r["sha256"]=sha(r);b["events"].append(r);b["last_verified"]=r["sha256"]
def metric(b,suite,correct,total,award,receipt):
    require(type(correct)==type(total)==type(award)==int and 0<=correct<=total and total>0 and award>0,"counts")
    require(len(receipt)==64 and all(c in "0123456789abcdef" for c in receipt),"receipt")
    require(suite not in b["gs_profiles"],"duplicate metric")
    b["gs_profiles"][suite]={"exact":str(Fraction(award*correct,total)),
        "correct":correct,"total":total,"award":award,"receipt":receipt,"status":"REFERENCE_MEASUREMENT"}
def duel(a,b):
    # Each row represents independent verifier-admitted results on identical frozen work.
    require(a["suite"]==b["suite"] and a["budget"]==b["budget"],"incomparable")
    require(a["id"]!=b["id"],"self match")
    require(all(type(x["cost"]) is int and 0<=x["cost"]<=x["budget"] and type(x["verified"]) is bool and type(x["solved"]) is bool for x in (a,b)),"invalid measurement")
    if not all(x["verified"] for x in (a,b)):return None
    if a["solved"]!=b["solved"]:return (a if a["solved"] else b)["id"]
    if not a["solved"] or a["cost"]==b["cost"]:return None
    return min((a,b),key=lambda x:x["cost"])["id"]
def elo(ra,rb,winner):
    require(winner in (None,"A","B"),"result")
    if winner is None:return ra,rb
    expected=1/(1+10**((rb-ra)/400))
    delta=32*((1 if winner=="A" else 0)-expected)
    return ra+delta,rb-delta
def build(topa=None):
    scout=ROOT/"scout_swarm/outbox/runs/48137462853"
    s=json.loads((scout/"SWARM_SUMMARY.json").read_bytes())
    obs=json.loads((ROOT/"research/ancestral/population_observations_r13.json").read_bytes())
    out=[]
    for r in obs["agents"]:
        b=new(r["agent_id"],"ORIGINAL_AGENT_UUID",{"source_run":r["source_birth_run"],"repository":"Hawkar-usls/Janus-Demiurge"})
        b["generation"]=r["generation"];b["migration_history"]=[{"destination":r["repo"],"receipt_run":r["run"]}]
        append(b,{"event_id":str(r["run"]),"kind":"RESIDENCE_REFERENCE","evidence":r})
        if r["organ"]=="TOPA" and topa is not None:
            raw=topa.read_bytes();t=json.loads(raw)
            require(t["status"]=="PASS_RESIDENCE_REFERENCE" and t["same_uuid"] is True and t["cache_replay"] is True,"TOPA receipt")
            require(t["descendant_genome_sha"]==r["genome_sha256"] and t["experience_updates"]==16,"TOPA lineage")
            require(t["finite_holdout_optimal"]==3 and t["finite_holdout_total"]==3 and t["p_vs_np"]=="OPEN","TOPA scope")
            metric(b,"TOPA_FINITE_POLICY_REFERENCE_3",3,3,1000,hashlib.sha256(raw).hexdigest())
            b["gs"]={"status":"REFERENCE_PROFILE_MEASURED","value":None}
            b["weights"]={"learned_policy_parameters":t["learned_policy_parameters"],"scope":"two-parameter finite policy, not full neural model","checkpoint_sha256":r["cache_sha256"]}
        out.append(b)
    for aid in s["agents_snapshot_observed_ids"]:
        p=scout/(aid+".json");r=json.loads(p.read_bytes());assert r["agent_id"]==aid
        b=new(aid,"SCOUT_PROTOCOL_ID",{"repository":"Hawkar-usls/Janus-Demiurge","source_run":48137462853})
        b["role"]=r["role"]
        append(b,{"event_id":"48137462853:"+aid,"kind":"SNAPSHOT_REFERENCE",
           "evidence":{"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
             "target":r["target"],"target_commit":r["repository_snapshot"]["target_commit"],
             "file_count":r["repository_snapshot"]["file_count"],"focus":r["focus"],
             "reported_turns":s["agent_spiral_turns"][aid],"synthesis_failure_reason":r["synthesis_failure_reason"],
             "ascent":s["agent_ascent_status"][aid]}})
        out.append(b)
    assert len(out)==20 and len({x["id"] for x in out})==20
    return {"schema":"janus.agent.biography.r1","agents":out,"gs_status":"PER_PROFILE_ONLY",
      "source_pvp":"user library pvp.py; winner success, then cost, no fallback credit",
      "gs_ancestry":"GEAR SCORE R3 exact fraction award*correct/total; distinct profiles",
      "no_deletion":True,"production_admission":"HOLD","p_vs_np":"OPEN"}
class Tests(unittest.TestCase):
    def setUp(self):
        self.a={"id":"a","suite":"fixture","budget":10,"cost":9,"solved":True,"verified":True}
        self.b=dict(self.a,id="b",cost=2,solved=False)
    def test_success(self):self.assertEqual(duel(self.a,self.b),"a")
    def test_speed(self):self.assertEqual(duel(self.a,dict(self.b,solved=True)),"b")
    def test_failure(self):self.assertIsNone(duel(dict(self.a,solved=False),self.b))
    def test_tie(self):self.assertIsNone(duel(self.a,dict(self.b,solved=True,cost=9)))
    def test_unverified(self):self.assertIsNone(duel(self.a,dict(self.b,verified=False)))
    def test_incomparable(self):
        with self.assertRaises(ValueError):duel(self.a,dict(self.b,suite="other"))
    def test_elo(self):self.assertEqual(elo(1000,1000,"A"),(1016,984))
    def test_no_win_no_elo(self):self.assertEqual(elo(1000,1000,None),(1000,1000))
    def test_gs(self):
        b=new("x","SCOUT_PROTOCOL_ID",{});metric(b,"test",3,4,1000,"a"*64)
        self.assertEqual(b["gs_profiles"]["test"]["exact"],"750")
        with self.assertRaises(ValueError):metric(b,"test",3,4,1000,"a"*64)
    def test_no_unknown_score(self):self.assertEqual(new("x","SCOUT_PROTOCOL_ID",{})["gs_profiles"],{})
    def test_replay(self):
        b=new("x","SCOUT_PROTOCOL_ID",{});e={"event_id":"1","evidence":{"source":"fixture"}};append(b,e)
        with self.assertRaises(ValueError):append(b,e)
    def test_uncapped(self):
        b=new("x","SCOUT_PROTOCOL_ID",{});metric(b,"test",1,1,25000,"a"*64);self.assertEqual(b["gs_profiles"]["test"]["exact"],"25000")
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]],verbosity=2)
    else:
        r=build(pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else None);pathlib.Path("agent-biographies.json").write_bytes(canon(r))
        print("BIOGRAPHY_R1_RESULT",json.dumps({"agents":len(r["agents"]),"gs_measured":sum(bool(x["gs_profiles"]) for x in r["agents"]),"gs_unmeasured":sum(not x["gs_profiles"] for x in r["agents"]),"p_vs_np":"OPEN"}))
