"""Cognitive Innervation R2: instrument real native forward passes over verified memory pages.
No weight updates, graph mutation, or production promotion.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import struct

import torch
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED, sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.hrain_memory_cortex import build_packet, load_exact, sha256, utf8_prefix

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def seal(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

class NeuralReceptors:
    def __init__(self,model,checkpoint):
        self.model=model
        self.checkpoint=checkpoint
        self.handles=[]
        self.rows=[]
    def __enter__(self):
        modules=[("token",self.model.token),("position",self.model.pos)]
        modules.extend((f"block.{i}",m) for i,m in enumerate(self.model.blocks.layers))
        modules.extend([("norm",self.model.norm),("lm_head",self.model.lm_head)])
        for name,module in modules:
            def hook(_m,_x,out,name=name):
                x=out.detach().float()
                if len(self.rows)>=64 or x.numel()>1000000 or not bool(torch.isfinite(x).all()):
                    raise RuntimeError("NEURAL_RECEPTOR_BUDGET_OR_NONFINITE")
                self.rows.append({"layer":name,"samples":x.numel(),"rms":float(x.square().mean().sqrt()),"peak":float(x.abs().max()),"shape":list(x.shape)})
            self.handles.append(module.register_forward_hook(hook))
        return self
    def __exit__(self,*_):
        for h in self.handles:h.remove()
        self.handles.clear()

@torch.no_grad()
def measure(model,ids,checkpoint):
    if not 1<=len(ids)<=model.config.context_length:
        raise ValueError("PHYSICAL_WINDOW_EXCEEDED")
    model.eval()
    x=torch.tensor([ids],dtype=torch.long)
    started=time.perf_counter()
    with NeuralReceptors(model,checkpoint) as sensors:
        logits,_=model(x)
    elapsed=time.perf_counter()-started
    expected=4+model.config.n_layers
    if len(sensors.rows)!=expected or not bool(torch.isfinite(logits).all()):
        raise RuntimeError("NATIVE_HOOK_COVERAGE_HOLD")
    return {"checkpoint_sha256":checkpoint,"input_tokens":len(ids),"layers":sensors.rows,
            "native_forward_executed":True,"elapsed_seconds":elapsed,
            "logits_sha256":hashlib.sha256(struct.pack('<'+'f'*logits.numel(), *logits.detach().cpu().float().reshape(-1).tolist())).hexdigest(),
            "attention_pair_upper_bound":len(ids)**2}

def page(query,text,window):
    prefix="Q:"+query+"\nD:"
    suffix="\nA:"
    limit=window-1-len((prefix+suffix).encode())
    if limit<8:raise ValueError("QUERY_TOO_LONG")
    excerpt=utf8_prefix(text,limit)
    return ByteTokenizer.encode(prefix+excerpt+suffix,bos=True),len(excerpt.encode())

def packet(side,nodes,links):
    # Deliberately a derived view of retrieved sources, not a live browser export.
    return {"schema":"janus.demihead.hemisphere_packet.v1","hemisphere":side,
            "source":{"repository":"Hawkar-usls/Hrain" if side=="LEFT_HRAIN" else "Hawkar-usls/iNaiHR"},
            "control":{"read_only_transfer":True,"direct_cross_hemisphere_mutation":False,"authority_delta":0,"mass_effect_budget_delta":0},
            "graph":{"nodes":nodes,"links":links}}

def run(context,root,out):
    from cognitive_skin import CognitiveSkin
    torch.set_num_threads(2)
    checkpoint=sha256_file(PROMOTED)
    model,_=load_checkpoint(PROMOTED,expected_sha256=checkpoint)
    query=context["query"]
    _,receipt=build_packet(context,root,max_text_bytes=4096,max_memories=2)
    sources=receipt["selected_sources"]
    if not sources:raise RuntimeError("NO_VERIFIED_SOURCE")
    nodes=[{"id":"query","origin":"LEGACY_UNKNOWN"}]+[{"id":r["source_sha256"],"origin":"LEGACY_UNKNOWN"} for r in sources]
    links=[{"source":"query","target":r["source_sha256"]} for r in sources]
    # Left source identity is checked by build_packet. Right projection represents
    # query co-retrieval only; no assertion that iNaiHR itself authored these edges.
    skin=CognitiveSkin([packet("LEFT_HRAIN",nodes,links),packet("RIGHT_INAIHR",nodes,links)],"r2-native-canary")
    baseline,_=page(query,"",model.config.context_length)
    observations=[]
    parent=None
    seq=0
    for r in sources:
        raw=load_exact(root,r["path"])
        if sha256(raw)!=r["source_sha256"]:raise RuntimeError("SOURCE_DRIFT")
        ids,used=page(query,raw.decode("utf-8"),model.config.context_length)
        if used<=0:raise RuntimeError("PAGE_EMPTY")
        seq+=1
        left=skin.touch("LEFT_HRAIN",r["source_sha256"],"RETRIEVE",seq,seq)
        signal=measure(model,ids,checkpoint)
        seq+=1
        right=skin.touch("RIGHT_INAIHR",r["source_sha256"],"ASSOCIATE",seq,seq)
        row={"source_sha256":r["source_sha256"],"source_commit":r["source_commit"],
             "source_path":r["path"],"memory_bytes_used":used,"source_total_bytes":len(raw),
             "left_graph_frame":left,"right_association_frame":right,"neural":signal,
             "association_proof":"CO_RETRIEVAL_CANDIDATE_NOT_VERIFIED_DEMIHEAD_EDGE",
             "parent_observation_sha256":parent}
        row["sha256"]=seal(row);parent=row["sha256"]
        observations.append(row)
    control=measure(model,baseline,checkpoint)
    if sha256_file(PROMOTED)!=checkpoint:raise RuntimeError("CHECKPOINT_CHANGED")
    result={"schema":"janus.cognitive_innervation.r2","status":"NATIVE_SENSOR_CANARY_COMPLETE",
            "checkpoint_sha256":checkpoint,"physical_context":model.config.context_length,
            "memory_receipt_sha256":receipt["receipt_sha256"],"observations":observations,
            "no_memory_control":control,"verified_source_count":len(sources),
            "distinct_neural_trace_from_control":sum(x["neural"]["logits_sha256"]!=control["logits_sha256"] for x in observations),
            "graph_projection_is_live_browser":False,"native_answer_quality_proven":False,
            "cross_hemisphere_edge_verified":False,"training_performed":False,"promoted":False,
            "external_model_calls":0,"paid_provider_calls":0,"raw_source_logged":False}
    result["sha256"]=seal(result)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({"status":result["status"],"sources":len(sources),"physical_context":result["physical_context"],
                      "native_hooks_per_page":[len(x["neural"]["layers"]) for x in observations],
                      "page_tokens":[x["neural"]["input_tokens"] for x in observations],
                      "source_bytes":[x["source_total_bytes"] for x in observations],
                      "memory_bytes_used":[x["memory_bytes_used"] for x in observations],
                      "neural_traces_differ":result["distinct_neural_trace_from_control"],
                      "control_rms":{r["layer"]:r["rms"] for r in control["layers"]},
                      "page_rms":[{r["layer"]:r["rms"] for r in x["neural"]["layers"]} for x in observations],
                      "receipt_sha256":result["sha256"]},sort_keys=True))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--context",type=Path,required=True)
    p.add_argument("--registry-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(json.loads(a.context.read_text()),a.registry_root,a.out)
