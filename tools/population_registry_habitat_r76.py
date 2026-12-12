"""R7.6: original G3 agents enter GENESIS/HRAiN full registry habitat.
All catalog metadata is accessible; bounded real-document neural read probes.
No gradient updates, no policy admission, no source mutations.
"""
import hashlib,importlib.util,json,math,os,re,subprocess,time
from pathlib import Path
from tools import demiurge_population_r7 as pop,population_knowledge_r74 as q,demiurge_agent_r52a as p
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
import torch
GENESIS="2632bf906476900444762e3afebbe69773aba961"
ROOT=Path("runtime/registry-habitat")
DEST=Path("janus_model/state/population-r76")
TOPICS={"SCOUT_HRAIN_02":("structural","hrain","memory","knowledge","attention","context"),"SCOUT_GENESIS_17":("genesis","agape","symbiosis","population","agent","neural")}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R76_SCOPE")
    need(subprocess.check_output(["git","-C","genesis-r76","rev-parse","HEAD"],text=True).strip()==GENESIS,"R76_GENESIS")
    path=Path("genesis-r76/tools/population_registry_habitat_r76.py")
    spec=importlib.util.spec_from_file_location("genesis_registry_habitat",path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    started=time.process_time();hab=mod.RegistryHabitat("registry-r76");catalog=hab.census()
    head=pop.head();need(head and head["cycle"]==3,"R76_PARENT")
    identity=hashlib.sha256((catalog["catalog_digest"]+head["sha256"]).encode()).hexdigest()
    dest=DEST/identity
    if (dest/"result.json").exists():print("R76_HOLD_ALREADY_OBSERVED",flush=True);return
    ROOT.mkdir(parents=True,exist_ok=True);pop.c.configure()
    result={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];need(entry is not None,"R76_WORKING")
        model,m,state=pop.unpack(pop.ROOT,entry,ROOT/(a+"-parent"))
        # Metadata discovery is whole-catalog; only bounded scientific JSON
        # gets a neural diagnostic, never operational instructions or secrets.
        eligible=[o for o in hab.objects.values() if o["extension"]==".json" and o["size_bytes"]>=512 and o["size_bytes"]<=65536 and (o["path"].startswith("data/JANUS-") or o["path"].startswith("JANUS-")) and not re.search(r"(?i)(keymaster|key-|token|secret|credential|security|guestbook|dossier|personal|population-r7|continuous-neural-population)",o["path"])]
        selected=[];seen=set();seen_hash=set()
        for term in TOPICS[a]:
            matches=[o for o in eligible if term in o["path"].casefold() and o["path"] not in seen and o["sha256"] not in seen_hash]
            matches.sort(key=lambda o:hashlib.sha256((identity+a+term+o["path"]).encode()).hexdigest())
            for o in matches[:2]:
                seen.add(o["path"]);seen_hash.add(o["sha256"]);selected.append(o)
        need(len(selected)>=4,"R76_POOL")
        rows=[]
        for i,o in enumerate(selected):
            raw=hab.read(o["path"],65536)
            obj=json.loads(raw);need(isinstance(obj,(dict,list)),"R76_JSON")
            text=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)
            stream=q.tokens(text,ROOT/f"{a}-{i}.txt")
            ctx=model.config.context_length
            if len(stream)<=ctx+1:continue
            xy=n.batch_from(stream,4,ctx,torch.Generator().manual_seed(57601+i))
            with torch.no_grad():_,loss=model(*xy)
            loss=float(loss);need(math.isfinite(loss),"R76_LOSS")
            rows.append({"path":o["path"],"source_sha256":o["sha256"],"git_blob_sha":o["git_blob_sha"],"source_bytes":len(raw),"probe_batch_sha256":pop.c.batch_digest(*xy),"diagnostic_nll":loss})
        need(len(rows)>=4,"R76_READS")
        result[a]={"working_tensor":entry["tensor_sha256"],"optimizer_steps":m["identity"].get("optimizer_step_offset",0)+m["step"],"accessible_catalog_objects":len(hab.objects),"eligible_scientific_json":len(eligible),"read_probes":rows,"proposal":max(rows,key=lambda v:v["diagnostic_nll"])["path"],"proposal_reason":"HIGH_NLL_DIAGNOSTIC_NOT_VALIDATED_VALUE","authority":False}
        print("R76_AGENT_READ",a,len(rows),flush=True)
    need(pop.head()["sha256"]==head["sha256"],"R76_PARENT_CHANGED")
    rec=seal({"schema":"janus.population.registry_habitat.r76.v1","run":os.environ["GITHUB_RUN_ID"],"catalog":catalog,"parent":head["sha256"],"genesis_commit":GENESIS,"genesis_module_sha256":pop.c.filehash(path),"agents":result,"gradient_updates":0,"read_probes":sum(len(v["read_probes"]) for v in result.values()),"cpu_seconds":time.process_time()-started,"scope":"full current HRAiN metadata and bounded blob retrieval; topic routing is deterministic, neural NLL is a diagnostic only; not full-content assimilation or learned knowledge value","production_promotion":False,"authority":False,"gs_delta":0})
    dest.mkdir(parents=True,exist_ok=False);pop.write(dest/"result.json",rec);pop.write(ROOT/"persist.json",{"path":str(dest)})
    print("R76_CATALOG",catalog["objects"],catalog["extensions"].get(".json"),rec["sha256"],flush=True)
if __name__=="__main__":main()
