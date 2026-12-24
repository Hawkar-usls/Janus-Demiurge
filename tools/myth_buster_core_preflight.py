#!/usr/bin/env python3
"""YOLO read-only myth-buster integration preflight; not a model activation."""
import hashlib,json,pathlib,subprocess,datetime
P=pathlib.Path("research/myth_buster/core_challenge_contract.json")
LOCAL=["tools/janus_river_confluence.py","janus_model/extensions/research_spine.py"]
def main():
    c=json.loads(P.read_text())
    assert c["schema"]=="janus.myth_buster.core_challenge.v1"
    assert c["guards"]["read_only"] and not c["guards"]["auto_promotion"]
    assert c["guards"]["G66"]=="CHAMPION" and c["guards"]["G67"]=="HOLD"
    assert c["guards"]["MAAT"]=="INDEPENDENT" and c["guards"]["SURVIVE"]=="REQUIRED"
    refs=[]
    for name in LOCAL:
        p=pathlib.Path(name)
        if not p.is_file():raise FileNotFoundError(name)
        refs.append({"path":name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    receipt={"schema":"janus.myth_buster.preflight_receipt.v1","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"git_sha":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"contract_sha256":hashlib.sha256(P.read_bytes()).hexdigest(),"local_reuse_verified":refs,"external_repos_live_verified":False,"core_model_wired":False,"science_result":"NONE","status":"SHADOW_CONTRACT_PREFLIGHT_PASS"}
    out=pathlib.Path("runtime/myth_buster/preflight_receipt.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
