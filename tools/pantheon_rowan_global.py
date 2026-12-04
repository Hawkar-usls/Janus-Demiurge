"""Candidate shared quota via a single GitHub contents CAS ledger.
All workers must use the same protected ledger and token authority.
No retry, no initialization/reset by worker, fail closed on stale SHA.
"""
import base64,json,os,urllib.request,urllib.error
from tools.pantheon_r8 import Hold,NoRedirect

URL="https://api.github.com/repos/Hawkar-usls/Janus-Demiurge/contents/pantheon/ROWAN_GLOBAL.json"
REF="pantheon/rowan-global-ledger"
MAX=16

class GlobalBudget:
    def __init__(self, transport=None):
        self.transport=transport or urllib.request.build_opener(NoRedirect()).open
    def _call(self,url,method,body=None):
        token=os.getenv("JANUS_ROWAN_GITHUB_TOKEN")
        if not token: raise Hold("ROWAN global token unavailable")
        req=urllib.request.Request(url,method=method,data=None if body is None else json.dumps(body).encode(),headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","Content-Type":"application/json","X-GitHub-Api-Version":"2022-11-28"})
        try:
            with self.transport(req,timeout=15) as r:
                raw=r.read(100001)
            if len(raw)>100000: raise Hold("ROWAN oversized ledger")
            return json.loads(raw)
        except Hold: raise
        except (OSError,ValueError,TypeError): raise Hold("ROWAN ledger unavailable or CAS rejected") from None
    def reserve(self):
        from urllib.parse import quote
        try:
            current=self._call(URL+"?ref="+quote(REF,safe=""),"GET")
            sha=current["sha"]
            import re
            if not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{40}",sha): raise Hold("ROWAN invalid revision")
            if current.get("encoding")!="base64": raise Hold("ROWAN invalid encoding")
            state=json.loads(base64.b64decode("".join(current["content"].split()),validate=True))
            if set(state)!={"schema","limit","used"} or state["schema"]!="pantheon.rowan.global.v1" or type(state["limit"]) is not int or type(state["used"]) is not int or not 0<=state["used"]<=state["limit"]<=MAX:
                raise Hold("ROWAN invalid ledger")
            if state["used"]>=state["limit"]: raise Hold("ROWAN global quota exhausted")
            state["used"]+=1
            data=base64.b64encode(json.dumps(state,sort_keys=True,separators=(",",":")).encode()).decode()
            receipt=self._call(URL,"PUT",{"message":"Reserve one bounded NVIDIA request","content":data,"sha":sha,"branch":REF})
            if not isinstance(receipt.get("commit"),dict) or not re.fullmatch(r"[0-9a-f]{40}",str(receipt["commit"].get("sha",""))): raise Hold("ROWAN no commit receipt")
            return receipt["commit"]["sha"]
        except Hold: raise
        except (KeyError,TypeError,ValueError,AttributeError): raise Hold("ROWAN malformed ledger") from None
