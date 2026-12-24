#!/usr/bin/env python3
"""Integration contract test of actual Research Spine output, offline and read-only."""
from __future__ import annotations
import importlib.util,json,pathlib,tempfile,subprocess,unittest.mock,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("research_spine",ROOT/"janus_model/extensions/research_spine.py")
sp=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(sp)
def fixture(parent,name,files):
    p=parent/name;p.mkdir()
    subprocess.run(["git","init","-q",str(p)],check=True)
    for file in files:
        target=p/file;target.parent.mkdir(parents=True,exist_ok=True);target.write_text("fixture only\n")
    subprocess.run(["git","-C",str(p),"-c","user.name=CI","-c","user.email=ci@example.invalid","add","."],check=True)
    subprocess.run(["git","-C",str(p),"-c","user.name=CI","-c","user.email=ci@example.invalid","commit","-qm","fixture"],check=True)
    return p
def main():
    with tempfile.TemporaryDirectory() as d:
        root=pathlib.Path(d)
        topa=fixture(root,"TOPA",["protocols/TOPA_FOUNDATION.json","data/TOPA-MATHEMATICAL-RESEARCH-MODE-2026-08-24-v1.1.json",sp.TOPA_ROUTER.as_posix()])
        demi=fixture(root,"Demi_Head",["README.md","PROJECT_STATUS.json"])
        fund=fixture(root,"Fundamentum",["README.md","docs/CURRENT_RESEARCH_STATUS.md"])
        # Router's own self-test is separately required in production; this fixture isolates the route.
        with unittest.mock.patch.object(sp,"run_topa_self_test",return_value={"status":"PASS","fixture_mock":True}):
            output=sp.build_research_spine(topa,demi,fund,[],enable_arxiv=False)
        m=output["research_spine"]["myth_buster"]
        raw=(ROOT/"research/myth_buster/core_challenge_contract.json").read_bytes()
        assert m["status"]=="SHADOW_RESEARCH_CONTEXT",m
        assert m["contract_sha256"]==hashlib.sha256(raw).hexdigest()
        assert m["route"]=="EXISTING_TOPA_FUNDAMENTUM"
        assert m["enabled_for_training"] is False and m["auto_promote"] is False
        assert output["status"]=="READY_WITH_ARXIV_DEGRADED",output["status"]
        assert output["improvement_policy"]["autonomous_merge"] is False
        assert output["context_sha256"]==sp.sha256_bytes(sp.canonical_bytes({k:v for k,v in output.items() if k!="context_sha256"}))
        receipt={"schema":"janus.myth_buster.research_spine_integration_test.v1","status":"PASS_OFFLINE_FIXTURE_ONLY","route":m["route"],"contract_sha256":m["contract_sha256"],"spine_status":output["status"],"fixture_router_mocked":True,"live_upstream_verified":False,"production_execution_proven":False,"model_learning_proven":False}
        dest=ROOT/"runtime/myth_buster/research_spine_integration_receipt.json"
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
