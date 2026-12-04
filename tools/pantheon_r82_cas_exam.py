"""Real CAS race on a disposable two-slot GitHub branch, never production."""
from concurrent.futures import ThreadPoolExecutor
import json,threading,urllib.request
from urllib.parse import quote
from tools import pantheon_rowan_global as rowan
from tools.pantheon_r8 import Hold,NoRedirect
rowan.REF="probe/pantheon-r82-ledger"
opener=urllib.request.build_opener(NoRedirect())
barrier=threading.Barrier(4,timeout=45)
def race_transport(req,timeout):
    response=opener.open(req,timeout=timeout)
    if req.get_method()=="GET":
        barrier.wait()
    return response
def worker(_):
    try:return {"commit":rowan.GlobalBudget(race_transport).reserve()}
    except Hold:return {"hold":True}
    except threading.BrokenBarrierError:return {"barrier_failed":True}
with ThreadPoolExecutor(max_workers=4) as pool:
    results=list(pool.map(worker,range(4)))
winners=[x["commit"] for x in results if "commit" in x]
print("R82 "+json.dumps({"track":"rowan","race_winners":len(winners),"holds":sum("hold" in x for x in results),"commits":winners}),flush=True)
assert len(winners)==1 and sum("hold" in x for x in results)==3
g=rowan.GlobalBudget()
second=g.reserve()
try:
    g.reserve()
except Hold:
    print("R82 "+json.dumps({"track":"rowan","status":"CAS_LIVE_PASS","second_commit":second,"third_reservation":"BLOCKED","limit":2}),flush=True)
else:raise AssertionError("overspent")
