"""Pinned real-module fixture smoke; never an end-to-end or LLM benchmark."""
import hashlib, importlib.util, json, subprocess, sys, tempfile, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CONTRACT=json.loads((ROOT/"research/publication_r4/contract.json").read_text())
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def fetch(key,tmp):
    c=CONTRACT["components"][key]
    url=f"https://raw.githubusercontent.com/{c['repo']}/{c['commit']}/{c['path']}"
    with urllib.request.urlopen(url,timeout=30) as res: raw=res.read(1_000_001)
    check(len(raw)<=1_000_000 and blob(raw)==c["blob"],"BLOB_MISMATCH:"+key)
    path=tmp/(key+".py");path.write_bytes(raw)
    spec=importlib.util.spec_from_file_location(key,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[key]=mod;spec.loader.exec_module(mod)
    return mod
def main():
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        m=CONTRACT["components"]["memory"]
        check(blob((ROOT/m["path"]).read_bytes())==m["blob"],"MEMORY_BLOB_MISMATCH")
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_janus_hrain_memory_cortex.py","-v"],cwd=ROOT,check=True,timeout=90)
        topa=fetch("topa",tmp);topa.self_test()
        aura=fetch("aura",tmp)
        a=aura.build_response(dict(schema=aura.REQUEST_SCHEMA,mode=aura.MODE,request_id="r4-smoke",speaker="R4",topic="uncertainty",question="What observation would distinguish the alternatives?",context="synthetic fixture only",constraints=dict(advisory_only=True,no_authority=True,no_prediction_claim=True,no_professional_advice=True)))
        check(a["status"]=="HEURISTIC_ONLY" and a["evidence_upgrade"] is False and a["permission_granted"] is False,"AURA_BOUNDARY")
        retina=fetch("retina",tmp);check(retina.self_test()==0,"RETINA_FIXTURE")
        watch=fetch("smotryashchiy",tmp)
        def record(i,root,domain):
            return dict(id=i,claim="X",root=root,domain=domain,value=True,kind="measurement",valid=True,fresh=True,observed_at=1,corrects=None)
        a,b=record("a","r1","d1"),record("b","r2","d2")
        catalog={x["id"]:watch.digest(x) for x in [a,b]}
        check(watch.assess([a,b],claim="X",trusted_catalog=catalog)["verdict"]=="SUPPORTED_WITHIN_SYNTHETIC_SCOPE","WATCH_POSITIVE")
        check(watch.assess([a,b],claim="X",trusted_catalog={"a":catalog["a"]})["verdict"]=="HOLD","WATCH_UNTRUSTED")
        print("R4_NATIVE_COMPONENT_FIXTURES_PASS 5/5; NO_INTEGRATED_MODEL_OR_EXTERNAL_HOLDOUT")
if __name__=="__main__":main()
