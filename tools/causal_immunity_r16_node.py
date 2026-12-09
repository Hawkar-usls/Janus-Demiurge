"""R1.6 original node evidence; no code execution from remote data."""
import hashlib,json,os,re,subprocess,sys,zipfile,io,pathlib
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def api(path):
    return json.loads(subprocess.check_output(["gh","api","--method","GET",path],timeout=25))
def raw(path):
    return subprocess.check_output(["gh","api","--method","GET",path],timeout=25)
def canon(v):return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def main():
    repo=os.environ["GITHUB_REPOSITORY"];req(re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo),"OWNER")
    meta=api("repos/"+repo);req(meta["private"] is False and meta["archived"] is False,"PUBLIC_ACTIVE")
    import base64
    root="Hawkar-usls/Janus";h=api(f"repos/{root}/commits/main")["sha"]
    m=json.loads(base64.b64decode(api(f"repos/{root}/contents/organism/JANUS_ORGANISM_v1.json?ref={h}")["content"]))
    keys=[k for k,v in m["members"].items() if v.get("repo")==repo and v["class"]!="PRIVATE_GATED"];req(len(keys)==1,"MEMBERSHIP")
    # Read bounded recent actual successful workflow runs, not a synthetic receipt.
    runs=api(f"repos/{repo}/actions/runs?per_page=100")["workflow_runs"]
    eligible=[r for r in runs if r["status"]=="completed" and r["conclusion"]=="success" and r["event"] in ("push","schedule","workflow_dispatch") and "conductor" in r["name"].lower() and "R1.6" not in r["name"] and r.get("path","").endswith("conductor-repository-node.yml")]
    found=None
    for r in eligible[:5]:
        a=api(f"repos/{repo}/actions/runs/{r['id']}/artifacts?per_page=30")["artifacts"]
        for v in a:
            if v["name"]==f"conductor-node-r23-{r['id']}-{r['run_attempt']}" and not v["expired"] and v.get("size_in_bytes",0)<=262144 and re.fullmatch(r"sha256:[a-f0-9]{64}",v.get("digest","")):
                found=(r,v);break
        if found:break
    req(found is not None,"NO_ORIGINAL_NODE_ARTIFACT")
    r,a=found;z=raw(f"repos/{repo}/actions/artifacts/{a['id']}/zip")
    req(0<len(z)<=262144 and "sha256:"+sha(z)==a["digest"],"ORIGINAL_HASH")
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        req(f.namelist()==["state.json"] and f.getinfo("state.json").file_size<=65536,"ZIP_LAYOUT");b=f.read("state.json")
    n=json.loads(b)
    req(n["schema"]=="janus.conductor.node_observation.v1" and n["repository"]==repo and n["organ_key"]==keys[0] and n["run_id"]==str(r["id"]) and n["run_attempt"]==str(r["run_attempt"]) and n["execution_sha"]==r["head_sha"] and n["authority_delta"]==0 and n["dispatch_count"]==0 and n["paid_allowed"] is False,"NODE_BINDING")
    req(a["workflow_run"]["id"]==r["id"] and a["workflow_run"]["head_sha"]==r["head_sha"],"ARTIFACT_BINDING")
    out=pathlib.Path(os.environ["RUNNER_TEMP"])/"causal-r16";out.mkdir()
    receipt={"schema":"janus.causal_homeostasis.node_archive.v1","repository":repo,"organ_key":keys[0],"source_run":r["id"],"source_attempt":r["run_attempt"],"source_head":r["head_sha"],"source_artifact":a["id"],"original_zip_sha256":sha(z),"state_sha256":sha(b),"membership_sha":h,"archive_run":os.environ["GITHUB_RUN_ID"],"authority":False,"learning_authorized":False,"scientific_status":"HOLD","gs_delta":0}
    (out/"original.zip").write_bytes(z);(out/"state.json").write_bytes(b);(out/"receipt.json").write_bytes(canon(receipt)+b"\n")
    total=sum(p.stat().st_size for p in out.iterdir());used=api(f"repos/{repo}/actions/cache/usage")["active_caches_size_in_bytes"]
    req(type(used) is int and used>=0 and total<=524288,"KEY_ROWAN_BOUND")
    transport="cache" if used+total+1048576<=9000000000 else "artifact"
    print("KEY_ROWAN_TRANSPORT",transport,"cache_bytes",used,"payload_bytes",total)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("sha="+sha((out/"receipt.json").read_bytes())+"\ntransport="+transport+"\n")
    print("R16_ORIGINAL_NODE_CAPTURE=PASS",keys[0],r["id"],a["id"])
if __name__=="__main__":main()
