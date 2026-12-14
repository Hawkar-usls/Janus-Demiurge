"""Exact historical corpus recovery for the R60 Atlas exam only.

The active KEYMASTER resolver is not modified by this command.  All historic
packs are reconstructed from pinned source bytes, never executed.  A mismatch
blocks training.  The original manifest is copied only after the entire corpus
matches the previously sealed plan.
"""
import hashlib,json,os,subprocess,tempfile
from pathlib import Path
from janus_model import keymaster

ROOT=Path("janus_model/state/counterfactual-r311i/candidates/48990852779/1/r60-gradient")
LIVE=Path("runtime/r60-corpus")
OLD=Path("runtime/r60-original/runtime/r60-corpus/corpus_manifest.json")
CONFIG=Path("janus_model/keymaster/PRIMARY_REPOSITORY_CONTRIBUTORS-v2.json")
SOURCE="6fafa6ebec12a619018d63dc0a1441a86df857ac"
PLAN_SEAL="4385e6b8eda22277a475926222654959633a24c3e94796b010e230a730d114b1"
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    from janus_model.extensions.native_portable import verify as verified
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","ARCHIVE_SCOPE")
    plan=json.loads((ROOT/"plan.json").read_bytes())
    need(verified(plan) and plan["sha256"]==PLAN_SEAL and plan["source"]==SOURCE
         and plan["authority"] is False,"ARCHIVE_PLAN")
    historical=OLD.read_bytes()
    need(sha(historical)==plan["manifest_sha256"],"ARCHIVE_ORIGINAL_MANIFEST")
    orig=json.loads(historical)
    current_raw=(LIVE/"corpus_manifest.json").read_bytes()
    cur=json.loads(current_raw)
    source_config=subprocess.check_output(["git","show",SOURCE+":"+str(CONFIG)],timeout=20)
    need(CONFIG.read_bytes()==source_config,"ARCHIVE_CONFIG")
    config=json.loads(source_config)
    contributors,_=keymaster._validate_config(config)
    need(len(contributors)==len(orig["keymaster_contributors"])==8,"ARCHIVE_CONTRIBUTORS")
    # All non-KEYMASTER provenance must remain identical, including EYE split,
    # frontier, anchor exclusions and evaluation contract.
    variable={"source_digest","keymaster_contribution_sha256","keymaster_training_pack_sha256","keymaster_contributors"}
    need(set(orig)==set(cur) and all(orig[k]==cur[k] for k in orig if k not in variable),"ARCHIVE_NON_KEYMASTER_DRIFT")
    live=(LIVE/"train.txt").read_bytes()
    prefix=(LIVE/"registry_train.txt").read_bytes()
    split=cur["registry_train_bytes"]+cur["keymaster_training_bytes"]
    need(len(prefix)==cur["registry_train_bytes"] and live.startswith(prefix)
         and len(live)==cur["train_bytes"]
         and sha(live[len(prefix):split])==cur["keymaster_training_pack_sha256"],"ARCHIVE_CURRENT_LAYOUT")
    tail=live[split:]
    frontier=orig["frontier_memory"]
    need((not tail and not frontier["enabled"]) or (len(tail)==frontier["training_bytes"]
         and sha(tail)==frontier["training_pack_sha256"]),"ARCHIVE_FRONTIER")
    need(sha((LIVE/"holdout.txt").read_bytes())==plan["holdout_sha256"],"ARCHIVE_HOLDOUT")
    with tempfile.TemporaryDirectory(prefix="r60-pinned-keymaster-") as td:
        packs=[];evidence=[]
        for c,row in zip(contributors,orig["keymaster_contributors"],strict=True):
            metadata,pack=keymaster.collect_repository(c,int(config["max_bytes_per_contributor"]),Path(td),archived=row)
            data=pack.encode("utf-8")
            need(sha(data)==row["training_pack_sha256"],"ARCHIVE_PACK")
            packs.append(data)
            evidence.append({"id":row["id"],"head":row["head_sha"],"pack_sha256":sha(data),
                             "changed_since_original":next(v for v in cur["keymaster_contributors"] if v["id"]==row["id"])["head_sha"]!=row["head_sha"]})
    training=b"".join(packs)
    need(sha(training)==orig["keymaster_training_pack_sha256"],"ARCHIVE_PACK_AGGREGATE")
    restored=prefix+training+tail
    need(len(restored)==orig["train_bytes"] and sha(restored)==plan["train_sha256"],"ARCHIVE_TRAIN_EXACT")
    # Temporary runner workspace only. No promoted weights, repository state
    # or historical artifacts are modified.
    (LIVE/"observed_live_manifest.json").write_bytes(current_raw)
    (LIVE/"train.txt").write_bytes(restored)
    (LIVE/"corpus_manifest.json").write_bytes(historical)
    need(sha((LIVE/"train.txt").read_bytes())==plan["train_sha256"]
         and sha((LIVE/"corpus_manifest.json").read_bytes())==plan["manifest_sha256"],"ARCHIVE_READBACK")
    report={"schema":"janus.atlas.r9.exact_corpus_recovery.v1","run":os.environ["GITHUB_RUN_ID"],
            "source_plan":plan["sha256"],"train_sha256":sha(restored),
            "manifest_sha256":sha(historical),"contributors":evidence,
            "authority":False,"production_promotion":False,"new_gradient_updates":0}
    (LIVE/"archive_recovery.json").write_text(json.dumps(report,sort_keys=True,allow_nan=False)+"\n")
    print("ATLAS_ARCHIVE_CORPUS EXACT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
