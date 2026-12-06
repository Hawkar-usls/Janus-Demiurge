"""Validate prior HOLD evidence and SQLite integrity before archival."""
import hashlib,json,sqlite3,sys
from pathlib import Path
from research.mcp_orchestrator.r21.recovery_policy import verify,seal,canonical
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
r=json.loads((root/"report.json").read_text())
assert verify(r) and r["sha256"]=="37dae311fb35d1e03c631a7401d0e541e4bb6f50d19763a9d6bd9951691658b9" and r["status"]=="HOLD" and r["matched_steps"]==15
files={}
for n in ("report.json","nimb.sqlite"):
    p=root/n;assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<2000000
    raw=p.read_bytes();files[n]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    (out/n).write_bytes(raw)
with sqlite3.connect("file:"+str((out/"nimb.sqlite").resolve())+"?mode=ro",uri=True) as c:assert c.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
m=seal({"schema":"janus.mcp.r23a.negative_archive","run":47655796058,"artifact":15990495823,"report_sha256":r["sha256"],"files":files,"status":"HOLD_PRESERVED","production_authority":False})
(out/"manifest.json").write_bytes(canonical(m)+b"\n");print("MCP_R23A_NEGATIVE="+canonical(m).decode())
