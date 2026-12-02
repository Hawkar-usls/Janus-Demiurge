"""Score only the openly authored development cases; not the 120-case exam."""
import argparse, collections, json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("rows",type=Path);a=p.parse_args()
key=json.loads(Path(__file__).with_name("development_key.json").read_text())
rows=[json.loads(l) for l in a.rows.read_text().splitlines() if l.strip()]
assert len({(r["task_id"],r["arm"]) for r in rows})==len(rows)
assert len({r["model_digest"] for r in rows})==1
out={}
for arm in "ABCD":
    rr=[r for r in rows if r["arm"]==arm];ok=[r for r in rr if r["status"]=="OK"]
    out[arm]=dict(n=len(rr),correct=sum(r["output"]["answer"]==key[r["task_id"]] for r in ok),failed=len(rr)-len(ok),tokens=sum(r["cost"]["tokens_total"] for r in rr),wall_seconds=sum(r["cost"]["wall_seconds"] for r in rr))
print(json.dumps(dict(status="DEVELOPMENT_ONLY_NOT_CONFIRMATORY",complete=len(rows)==4*len(key),rows=len(rows),arms=out),indent=2))
