"""R8 typed NVIDIA gateway candidate. All responses are external, unverified.
No local GPU, no arbitrary URLs, no automatic retries or paid fallback.
A shared SQLite file bounds requests on ONE host/filesystem; not a distributed quota.
"""
import hashlib
import json
import math
import os
import re
import sqlite3
import urllib.request
import urllib.error

BASE = "https://integrate.api.nvidia.com/v1"
SPECIAL = "https://ai.api.nvidia.com/v1"
PROVENANCE = "external_model_output_unverified"
ROUTES = {
    "TACHYON.tabular": ("kumo-tabular", SPECIAL+"/structured-data/nvidia/kumo-tabular/predictions"),
    "TACHYON.relational": ("kumo-relational", SPECIAL+"/structured-data/nvidia/kumo-relational/predictions"),
    "MEMORY_CORTEX.embed": ("nvidia/nemotron-3.5-embed-1b", BASE+"/embeddings"),
    "MEMORY_CORTEX.embed_large": ("nvidia/nemotron-3.5-embed-8b", BASE+"/embeddings"),
    "MEMORY_CORTEX.rerank": ("nvidia/nemotron-3.5-rerank-1b", SPECIAL+"/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"),
    "MEMORY_CORTEX.rerank_large": ("nvidia/nemotron-3.5-rerank-8b", SPECIAL+"/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"),
    "RUBICON.suggest": ("poolside/laguna-xs-2.1", BASE+"/chat/completions"),
    "VOICE.translate": ("nvidia/riva-translate-4b-instruct-v2", BASE+"/chat/completions"),
}
class Hold(RuntimeError):
    pass
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

class Budget:
    """Persistent, atomic lifetime cap per explicitly shared database.
    Reserve before transport; failures consume a slot. Never auto-reset.
    """
    def __init__(self, path, limit=8):
        if not path or str(path)==":memory:" or type(limit) is not int or not 1<=limit<=16:
            raise ValueError("persistent budget path and limit 1..16 required")
        self.path=str(path)
        with sqlite3.connect(self.path,timeout=10) as c:
            c.execute("CREATE TABLE IF NOT EXISTS cap (id INTEGER PRIMARY KEY CHECK(id=1), remaining INTEGER NOT NULL)")
            c.execute("INSERT OR IGNORE INTO cap VALUES (1, ?)", (limit,))
            c.execute("UPDATE cap SET remaining=MIN(remaining, ?) WHERE id=1",(limit,))
    def reserve(self):
        with sqlite3.connect(self.path,timeout=10) as c:
            r=c.execute("UPDATE cap SET remaining=remaining-1 WHERE id=1 AND remaining>0")
            if r.rowcount!=1: raise Hold("ROWAN local budget exhausted")

def text(v):
    if not isinstance(v,str) or not v.strip() or len(v)>4000:
        raise Hold("invalid text")
    return v

def texts(v):
    if not isinstance(v,list) or not 1<=len(v)<=8: raise Hold("invalid text batch")
    return [text(x) for x in v]

class Gateway:
    def __init__(self,budget,transport=None):
        self.budget=budget
        self.transport=transport or urllib.request.build_opener(NoRedirect()).open

    def call(self,route,data,*,public_synthetic=False):
        if os.getenv("JANUS_NVIDIA_ENABLED")!="1" or os.getenv("JANUS_NVIDIA_FREE_ONLY_VERIFIED")!="1":
            raise Hold("provider disabled or nonbillable terms not verified")
        if public_synthetic is not True: raise Hold("only reviewed public/synthetic input")
        key=os.getenv("NVIDIA_API_KEY")
        if not key: raise Hold("missing credential")
        if route not in ROUTES or not isinstance(data,dict): raise Hold("unapproved route or input")
        model,url=ROUTES[route]
        if route.startswith("TACHYON."):
            required={"task","schema","context","predict","output"}
            if set(data)!=required or not all(isinstance(data[k],dict) for k in required):
                raise Hold("invalid Kumo contract")
            payload={**data,"model":model}
        elif ".embed" in route:
            if set(data)!={"texts"}: raise Hold("invalid embedding contract")
            payload={"model":model,"input":texts(data["texts"]),"input_type":"passage","encoding_format":"float"}
        elif ".rerank" in route:
            if set(data)!={"query","passages"}: raise Hold("invalid ranking contract")
            payload={"model":model,"query":{"text":text(data["query"])},"passages":[{"text":p} for p in texts(data["passages"])]}
        elif route=="RUBICON.suggest":
            if set(data)!={"prompt"}: raise Hold("invalid engineering contract")
            payload={"model":model,"messages":[{"role":"user","content":text(data["prompt"])}],"max_tokens":256,"stream":False}
        else:
            allowed_directions={"en-fr"}
            if os.getenv("JANUS_PANTHEON_R82_TRANSLATION_TRIAL")=="1":
                allowed_directions.update({"ru-en","en-ru"})
            if set(data)!={"text","direction"} or data["direction"] not in allowed_directions:
                raise Hold("translation direction not admitted")
            payload={"model":model,"messages":[{"role":"system","content":data["direction"]},{"role":"user","content":text(data["text"])}],"max_tokens":256,"stream":False}
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        if len(raw)>24000 or key.encode() in raw or re.search(rb"(?:nvapi-|ghp_|github_pat_|sk-)[A-Za-z0-9_-]{12,}",raw):
            raise Hold("input size or credential gate")
        reservation = self.budget.reserve()
        req=urllib.request.Request(url,data=raw,headers={"Authorization":"Bearer "+key,"Content-Type":"application/json","Accept":"application/json"})
        try:
            with self.transport(req,timeout=90) as r:
                output=r.read(4_000_001)
            if len(output)>4_000_000: raise Hold("response too large")
            d=json.loads(output)
            if not isinstance(d,dict) or "error" in d: raise Hold("provider error")
            if route.startswith("TACHYON."):
                result=d["predictions"]
                if not isinstance(result,(list,dict)) or not result: raise Hold("invalid predictions")
            elif ".embed" in route:
                result=[x["embedding"] for x in d["data"]]
                dim=4096 if route.endswith("large") else 2048
                if len(result)!=len(payload["input"]) or any(len(v)!=dim or any(type(x) not in (int,float) or not math.isfinite(x) for x in v) for v in result): raise Hold("invalid vectors")
            elif ".rerank" in route:
                result=d.get("rankings",d.get("results"))
                if not isinstance(result,list) or len(result)!=len(payload["passages"]) or sorted(x["index"] for x in result)!=list(range(len(result))): raise Hold("invalid ranks")
            else:
                result=d["choices"][0]["message"]["content"]
                if not isinstance(result,str) or not result.strip(): raise Hold("empty model output")
        except urllib.error.HTTPError as exc:
            raise Hold("NVIDIA HTTP "+str(exc.code)) from None
        except Hold:
            raise
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            raise Hold("transport or response schema") from None
        return {"route":route,"model":model,"input_sha256":hashlib.sha256(raw).hexdigest(),"response_sha256":hashlib.sha256(output).hexdigest(),"provenance":PROVENANCE,"admission":"HOLD_EXTERNAL_UNVERIFIED","reservation_commit":reservation,"result":result}
