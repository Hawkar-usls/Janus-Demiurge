"""Forward bounded, real MAAT post-step measurements to a dedicated telemetry branch.
No optimizer, training data, model parameters or admission policy are modified.
"""
import base64
import datetime as dt
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "Hawkar-usls/Janus-Demiurge"
BRANCH = "janus/terminal-training-telemetry"
PATH = "terminal-live/native-training.json"
PREFIX = "MAAT_R14_OBSERVATION="
URL = "https://api.github.com/repos/" + REPO + "/contents/" + PATH


def event_from_line(line, total, lr):
    if not line.startswith(PREFIX):
        return None
    try:
        d = json.loads(line[len(PREFIX):])
        if (d.get("schema") != "janus.maat.parameter_observation.r14.v1" or
            d.get("stage") != "POST_STEP" or d.get("status") != "STEP_COMPLETED" or
            d.get("authority_delta") != 0 or
            str(d.get("run_id")) != os.environ.get("GITHUB_RUN_ID") or
            str(d.get("run_attempt")) != os.environ.get("GITHUB_RUN_ATTEMPT")):
            return None
        step, loss, grad = d["ordinal"], d["train_loss"], d["preclip_norm"]
        if type(step) is not int or not 1 <= step <= total:
            return None
        if any(type(v) not in (float,int) or not math.isfinite(v) or v < 0 for v in (loss,grad)):
            return None
        return {"schema":"janus.terminal.native_training_progress.v1",
                "run_id":str(d["run_id"]), "run_attempt":str(d["run_attempt"]),
                "event_sha":d["github_event_sha"], "training_identity_sha256":d["training_identity_sha256"],
                "observed_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "step":step,"total_steps":total,"train_loss":loss,"preclip_grad_norm":grad,
                "learning_rate":lr,"authority_delta":0}
    except (ValueError,TypeError,KeyError):
        return None


def request(token, method, url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization":"Bearer "+token, "Accept":"application/vnd.github+json",
        "X-GitHub-Api-Version":"2022-11-28", "User-Agent":"JANUS-terminal-observer",
        "Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=8) as res:
        return json.load(res)


def publish(token, d):
    payload = {"branch":BRANCH,"message":"Terminal training observation "+d["run_id"]+"/"+str(d["step"]),
               "content":base64.b64encode(json.dumps(d,sort_keys=True,allow_nan=False).encode()).decode()}
    try:
        old=request(token,"GET",URL+"?ref="+urllib.parse.quote(BRANCH,safe=""))
        prior=json.loads(base64.b64decode(old["content"]))
        old_key=(int(prior["run_id"]),int(prior["run_attempt"]),int(prior["step"]))
        key=(int(d["run_id"]),int(d["run_attempt"]),int(d["step"]))
        if key<=old_key:
            return
        payload["sha"]=old["sha"]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    request(token,"PUT",URL,payload)


def main():
    # Existing trainer command is forwarded byte-for-byte after "--".
    total=int(sys.argv[1])
    lr=float(sys.argv[2])
    if sys.argv[3]!="--":
        raise SystemExit("expected --")
    token=os.getenv("GH_TOKEN")
    enabled=(bool(token) and os.getenv("GITHUB_REPOSITORY")==REPO and
             os.getenv("GITHUB_REF")=="refs/heads/main")
    events=queue.Queue(maxsize=1)
    def worker():
        while True:
            d=events.get()
            try:
                publish(token,d)
            except Exception as exc:
                print("TERMINAL_LIVE_TELEMETRY_UNAVAILABLE:"+type(exc).__name__,flush=True)
            finally:
                events.task_done()
    if enabled:
        threading.Thread(target=worker,daemon=True).start()
    def offer(d):
        try:
            events.put_nowait(d)
        except queue.Full:
            try:
                events.get_nowait()
                events.task_done()
            except queue.Empty:
                pass
            try:
                events.put_nowait(d)
            except queue.Full:
                pass
    env=dict(os.environ,PYTHONUNBUFFERED="1")
    # The optional observer token is not needed by the trainer itself.
    env.pop("GH_TOKEN",None)
    proc=subprocess.Popen(sys.argv[4:],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf-8",errors="replace",bufsize=1,env=env)
    latest=None
    last_sent=-1e20
    for line in proc.stdout:
        print(line,end="",flush=True)
        if enabled:
            d=event_from_line(line,total,lr)
            if d:
                latest=d
                now=time.monotonic()
                if now-last_sent>=15:
                    offer(d)
                    last_sent=now
    rc=proc.wait()
    if enabled and latest:
        offer(latest)
        deadline=time.monotonic()+12
        while events.unfinished_tasks and time.monotonic()<deadline:
            time.sleep(0.1)
    return rc if rc>=0 else 128-rc


if __name__=="__main__":
    sys.exit(main())
