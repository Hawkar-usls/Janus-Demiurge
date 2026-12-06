"""Content-addressed preservation of known public research artifacts, never execute them."""
import base64,hashlib,json,os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from tools.algorithmic_r21_queue import request
from tools.key_cat_log_daily import REPO,BRANCH,sha,write_once
PINS=[
("r16","semantic_adapter.pt","9c50ac0dd4a9d35d011c77ba2beae5b6ae4bd18bab55c670255fed4edbcb5018",47709137751),
("r19","student.pt","27dabcff370b5135cda380770cbe39ac912e8d513c63ace64fc45866ae84c0bf",47712395818),
("r20","student.pt","e0985e7a4839c7e724d4a185bb65cbf7d14855e50e305152d193e2b51a3be473",47713136079),
("r21","student.pt","82a49586cb0c101cbaa1dda254c6745ec3effeabd9cd40889d3f0554e66de636",47713923120)]
def save(raw,expected,token):
    if len(raw)>750000 or hashlib.sha256(raw).hexdigest()!=expected:raise ValueError("artifact pin or bound")
    path="key-history/genome-vault/"+expected+".pt";url="https://api.github.com/repos/"+REPO+"/contents/"+path
    ref="?ref="+quote(BRANCH,safe="")
    try:obj=json.loads(request(url+ref,token))
    except HTTPError as e:
        if e.code!=404:raise
        request(url,token,"PUT",{"message":"NIMB vault "+expected,"branch":BRANCH,"content":base64.b64encode(raw).decode()})
        obj=json.loads(request(url+ref,token))
    restored=base64.b64decode(obj["content"])
    if restored!=raw or hashlib.sha256(restored).hexdigest()!=expected:raise ValueError("roundtrip")
    return {"path":path,"sha256":expected,"git_blob":obj["sha"],"bytes":len(raw),"roundtrip":True}
def main():
    token=os.environ["KEY_HISTORY_WRITE_TOKEN"];rows=[]
    for tag,name,expected,run in PINS:
        raw=(Path("runtime/r22-input")/tag/name).read_bytes()
        rows.append({"generation":tag,"source_run":run,**save(raw,expected,token)})
    d={"schema":"janus.nimb.adapter_vault.v1","run_id":os.environ["GITHUB_RUN_ID"],"entries":rows,"scope":"four known research adapters, original bytes preserved, not promoted","home":False,"paid_budget":0}
    d["receipt_sha256"]=sha(d);print("VAULT",json.dumps(d));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r22-vault-"+d["run_id"],d,token))
if __name__=="__main__":main()
