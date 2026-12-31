"""Replay only the independent grader over already-sealed R1 observations.
No model load, inference, training, access to protected state or next lesson.
"""
import json
import os
from pathlib import Path
import subprocess
from urllib.request import Request, build_opener
from urllib.error import HTTPError

from tools import chosen_one_frame_r1 as r1

ORIGIN = "52926836175"
ORIGIN_COMMIT = "00468103d87e7c4d1a090bf2169e21048b9e4e2e"
ORIGIN_BLOB = "a3974b0ec1db9968f7598dc6b1fd2fd810207e6b"
PINNED = {"chosen-one-r1-predictions":{"id":18314356558,"digest":"sha256:1677af21ab8dcb7f82b2967083184b12e1ff903361047ab10f4f480b1a7a1625"},"chosen-one-r1-source":{"id":18313747405,"digest":"sha256:295ca5385d666180932a4020459e34cf3f42cb46e620d7b22c309a35a7a0213b"},"chosen-one-r1-inputs":{"id":18313199041,"digest":"sha256:6cb8e3cb9c7f5387e17a97e93a2da175560f972f98fe28313a0d21222be89655"}}
SEALS = {"source.json":"2f7c74b9d20de13b781fc1112397f3b8b5ee91c8b9f1406bd238c3185724332a","inputs.json":"546172aae0815a76ee20812c6ed7ff7a4f6cacae006f3c8ff476eed2024982a6",
         "predictions.json":"3e927f45cc0e4b77656e4da16ed1e810d0b23914a4e4a8e438696592be8ccce1"}

def origin_context():
    return {"repository":r1.REPO,"run_id":ORIGIN,"commit":ORIGIN_COMMIT,
            "checkpoint_sha256":r1.CHECKPOINT,"stage":0}

def refetch(repo,path,query=None):
    if repo==r1.REPO:
        return r1.api(path,query)
    r1.need(repo==r1.META and query is None and path.startswith("runs/") and path[5:].isdecimal(),"REFETCH_SCOPE")
    url="https://api.github.com/repos/"+repo+"/actions/"+path
    # Use the existing read-only GitHub Actions token for public API reads.
    # A public unauthenticated retry is permitted only on auth scope rejection;
    # neither response is accepted without exact field-by-field revalidation.
    headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-CHOSEN-ONE-REPLAY",
             "X-GitHub-Api-Version":"2022-11-28","Authorization":"Bearer "+os.environ["GH_TOKEN"]}
    try:
        response=build_opener(r1.NoRedirect()).open(Request(url,headers=headers),timeout=25)
    except HTTPError as exc:
        if exc.code not in (401,403): raise
        headers.pop("Authorization")
        response=build_opener(r1.NoRedirect()).open(Request(url,headers=headers),timeout=25)
    with response:
        r1.need(response.geturl()==url,"SOURCE_REDIRECT")
        raw=response.read(2_000_001)
    r1.need(0<len(raw)<=2_000_000,"SOURCE_BOUND")
    return json.loads(raw)

def main():
    r1.need(os.getenv("GITHUB_REPOSITORY")==r1.REPO and os.getenv("GITHUB_REF")=="refs/heads/main"
            and os.getenv("GITHUB_EVENT_NAME")=="push" and os.getenv("GITHUB_RUN_ATTEMPT")=="1",
            "FIRST_TRUSTED_MAIN_REPLAY_ONLY")
    r1.need(subprocess.check_output(["git","hash-object","tools/chosen_one_frame_r1.py"],text=True).strip()==ORIGIN_BLOB,
            "ORIGINAL_GRADER_BLOB_DRIFT")
    run=r1.api("runs/"+ORIGIN)
    r1.need(str(run["id"])==ORIGIN and run["head_sha"]==ORIGIN_COMMIT and run["head_branch"]=="main"
            and run["event"]=="push" and run["run_attempt"]==1 and run["status"]=="completed"
            and run["conclusion"]=="failure","ORIGIN_RUN_BINDING")
    jobs=r1.api("runs/"+ORIGIN+"/jobs",{"per_page":100})["jobs"]
    expected={"contract":"success","prepare":"success","predict":"success","grade":"failure"}
    r1.need({j["name"]:j["conclusion"] for j in jobs}==expected,"ORIGIN_JOB_BINDING")
    artifacts=r1.api("runs/"+ORIGIN+"/artifacts",{"per_page":100})["artifacts"]
    actual={a["name"]:{"id":a["id"],"digest":a["digest"]} for a in artifacts if not a["expired"]}
    r1.need(actual==PINNED,"ARTIFACT_ID_OR_DIGEST_DRIFT")
    for name,sha in SEALS.items():
        doc=r1.read(name)
        r1.need(doc["sha256"]==sha and all(doc[k]==v for k,v in origin_context().items()),"ORIGIN_SEAL_"+name)
    r1.need(all(r["id"]!=int(ORIGIN) for r in r1.read("source.json")["records"]),"SELF_SOURCE")
    r1.context=origin_context
    r1.source_api=refetch
    # Exactly the original frozen rubric, with freshly fetched source records.
    r1.grade()
    report=r1.read("report.json")
    r1.save("replay_attestation.json",{"schema":"janus.chosen-one.r1.grade-replay",
             "origin_run":ORIGIN,"origin_commit":ORIGIN_COMMIT,
             "replay_run":os.environ["GITHUB_RUN_ID"],"replay_commit":os.environ["GITHUB_SHA"],
             "report_sha256":report["sha256"],"status":report["status"],
             "source_refetch":report["source_refetch"],"native_inference_repeated":False,
             "training":False,"stage_1_release":False,"ocean":"HOLD","survive":"UNCHANGED","maat":"UNCHANGED"})
    print("GRADE_REPLAY",json.dumps(r1.read("replay_attestation.json"),sort_keys=True),flush=True)

if __name__=="__main__":
    main()
