"""Read known successful R2 run via authenticated GitHub API; no writes."""
import json,os,urllib.request
from pathlib import Path
import recovery_policy as p
RUN=47647160181
HEAD="76ff5665da94631c12e737f539c469c2090ec7c4"
req=urllib.request.Request("https://api.github.com/repos/Hawkar-usls/Janus-Demiurge/actions/runs/"+str(RUN),headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","User-Agent":"janus-r21"})
with urllib.request.urlopen(req,timeout=20) as resp:run=json.load(resp)
assert run["id"]==RUN and run["head_repository"]["full_name"]=="Hawkar-usls/Janus-Demiurge"
root=Path("prior/research/mcp_orchestrator/r2_ledger/47647160181/1")
lease=json.loads((root/"lease.json").read_text());final=json.loads((root/"final.json").read_text())
result=p.reconcile_known(lease,final,run,HEAD)
assert result["status"]=="FINALIZED_NO_REPLAY",result
report=p.seal({"schema":"janus.mcp.r21.live_reconcile","run":RUN,"attempt":run["run_attempt"],"head":run["head_sha"],"github_status":run["status"],"github_conclusion":run["conclusion"],"archive_commit":"a352c1ea3077a3ceabec6caba074dc2ca2acfc67","result":result,"production_authority":False})
Path("live.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
print("MCP_R21_LIVE="+json.dumps(report,sort_keys=True))
