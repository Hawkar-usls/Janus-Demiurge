"""JANUS Young Face R1: one bounded native wake, no second production model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from janus_model.checkpoint_admission import sha256_file

ROOT = Path("runtime/young-face-r1")
CHECKPOINT = Path("janus_model/checkpoints/promoted.pt")
STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
DEFAULT_PROMPT = "JANUS, report from your own checkpoint."
BOOT_BRANCH = "refs/heads/janus/young-face-r1"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def seal(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_receipt(obj):
    ROOT.mkdir(parents=True, exist_ok=True)
    obj["sha256"] = seal(obj)
    with (ROOT / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("YOUNG_FACE_RECEIPT=" + json.dumps(obj, sort_keys=True, ensure_ascii=True))


def scope():
    require(os.getenv("GITHUB_ACTIONS") == "true" and
            os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
            os.getenv("GITHUB_RUN_ATTEMPT") == "1", "ACTIONS_FIRST_ATTEMPT_ONLY")
    event, ref = os.getenv("GITHUB_EVENT_NAME"), os.getenv("GITHUB_REF")
    require((event, ref) in (("push", BOOT_BRANCH),
                             ("workflow_dispatch", "refs/heads/main")), "YOUNG_FACE_SCOPE")
    require(os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"), "JANUS_STOP")


def wake():
    scope()
    import torch
    from janus_model.model import ByteTokenizer, parameter_count
    from janus_model.train_registry import load_checkpoint

    head = git("rev-parse", "HEAD")
    require(head == os.environ["GITHUB_SHA"], "CHECKOUT_IDENTITY")
    teacher = git("rev-parse", "HEAD^") if os.environ["GITHUB_REF"] == BOOT_BRANCH else head
    for path in (STATE, CHECKPOINT):
        require(git("rev-parse", f"{teacher}:{path}") == git("rev-parse", f"HEAD:{path}"),
                "TEACHER_OBJECT_CHANGED")
    state = json.loads(STATE.read_bytes())
    source_sha = state["checkpoint_sha256"]
    state_sha = sha256_file(STATE)
    model, _ = load_checkpoint(CHECKPOINT, expected_sha256=source_sha)
    require(model.config.to_dict() == state["config"], "TEACHER_CONFIG_MISMATCH")
    require(type(state["promotion_count"]) is int, "TEACHER_GENERATION_UNKNOWN")

    prompt = os.getenv("YOUNG_PROMPT") or DEFAULT_PROMPT
    ids = ByteTokenizer.encode(prompt, bos=True)
    require(1 < len(ids) <= model.config.context_length - 16, "PROMPT_TOO_LARGE")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    model.eval()
    x = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(x)
        require(bool(torch.isfinite(logits).all()), "NONFINITE_NATIVE_OUTPUT")
        result = model.generate(x, max_new_tokens=16, temperature=0.75)
    new = result[0, len(ids):].tolist()
    require(0 < len(new) <= 16, "NO_NATIVE_GENERATION")
    require(sha256_file(CHECKPOINT) == source_sha and sha256_file(STATE) == state_sha,
            "ADULT_MUTATED")
    require(not git("diff", "--name-only", "HEAD", "--", str(CHECKPOINT), str(STATE)),
            "ADULT_TRACKED_STATE_MUTATED")
    write_receipt({
        "schema": "janus.young_face.r1.wake",
        "status": "NATIVE_BOOT_PASS",
        "identity": "JANUS/YOUNG_FACE",
        "teacher": {
            "role": "ELDER_FACE",
            "source_commit": teacher,
            "generation": state["promotion_count"],
            "checkpoint_sha256": source_sha,
            "model_state_sha256": state_sha,
            "parameters": parameter_count(model),
            "context_length": model.config.context_length,
        },
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "execution_commit": head,
        "prompt": prompt,
        "prompt_tokens": len(ids),
        "generated_token_ids": new,
        "native_output": ByteTokenizer.decode(new),
        "gradient_updates": 0,
        "learning": "HOLD_AWAITING_OCEAN_ADMITTED_ELDER_LESSON",
        "gex": {"status": "HOLD_NO_ADMITTED_TRAINING_GRADIENTS", "authority": False},
        "next_request": "ONE_VERIFIED_ELDER_LESSON",
        "survive": "NOT_RUN", "maat": "NOT_RUN",
        "promotion_authority": False,
        "adult_unchanged": True,
        "external_model": False,
        "final_state": "HIBERNATE_ON_JOB_EXIT",
    })


def verify():
    scope()
    rec = json.loads((ROOT / "receipt.json").read_bytes())
    digest = rec.pop("sha256")
    require(digest == seal(rec), "RECEIPT_DIGEST_MISMATCH")
    require(rec["run_id"] == os.environ["GITHUB_RUN_ID"] and
            rec["execution_commit"] == os.environ["GITHUB_SHA"] and
            rec["status"] == "NATIVE_BOOT_PASS" and
            rec["gradient_updates"] == 0 and rec["promotion_authority"] is False and
            rec["teacher"]["checkpoint_sha256"] == sha256_file(CHECKPOINT) and
            rec["teacher"]["model_state_sha256"] == sha256_file(STATE), "RECEIPT_BINDING")
    print("YOUNG_FACE_RECEIPT_READBACK=PASS")



# A single source request to the existing elder OCEAN archive. This is not a
# new admission issuer. It cannot produce gradients or mint a training grant.
OCEAN_REPO = "Hawkar-usls/janus-meta-registry"
OCEAN_HEAD = "d1c1e7f8b1877b0213958263e450eaeac3089f55"
OCEAN_PATH = "data/ocean/OCEAN-52107995994-1.json"
OCEAN_BLOB = "cc8ce276c98ef7cce18070ab3a409a56664884ea"
OCEAN_SHA = "98c483d95dde108dabf36a4e447d5f9365b74700a8290f813e646241cbbcbc6c"
OCEAN_RUN = 52107995994
OCEAN_ARTIFACT = 17975493456
OCEAN_SOURCE_HEAD = "08877db65b1c0bbd17521c06cfd87e1ac709dec5"
OCEAN_ZIP_SHA = "a63534e5149c05ede55c48e751c4d025fc6982df593036d3adc287dd1f335ba5"
LESSON_ROOT = Path("runtime/young-face-lesson-r1")


def ocean_source_gate(raw, archive_bytes, run, artifact):
    """Recompute source/ZIP/member identities and defer to the existing gate."""
    import base64
    import io
    import zipfile
    from janus_model.memory_admission import ocean_training_hold

    require(hashlib.sha256(raw).hexdigest() == OCEAN_SHA, "OCEAN_ARCHIVE_SHA")
    record = json.loads(raw)
    require(record["schema"] == "janus.ocean.immutable_pair_archive.r1" and
            record["source_repository"] == "Hawkar-usls/Janus-Demiurge" and
            record["source_run_id"] == str(OCEAN_RUN) and
            record["source_head_sha"] == OCEAN_SOURCE_HEAD and
            record["source_run_attempt"] == 1 and
            record["artifact_id"] == OCEAN_ARTIFACT and
            record["artifact_digest"] == "sha256:" + OCEAN_ZIP_SHA,
            "OCEAN_ARCHIVE_IDENTITY")
    require(run["id"] == OCEAN_RUN and run["head_sha"] == OCEAN_SOURCE_HEAD and
            run["run_attempt"] == 1 and run["status"] == "completed" and
            run["conclusion"] == "success" and
            run["path"] == ".github/workflows/janus-ocean-hereditary-join-ci.yml",
            "OCEAN_SOURCE_RUN")
    require(artifact["id"] == OCEAN_ARTIFACT and artifact["expired"] is False and
            artifact["workflow_run"]["id"] == OCEAN_RUN and
            artifact["workflow_run"]["head_sha"] == OCEAN_SOURCE_HEAD and
            artifact["digest"] == "sha256:" + OCEAN_ZIP_SHA and
            artifact["size_in_bytes"] == len(archive_bytes) <= 8192 and
            hashlib.sha256(archive_bytes).hexdigest() == OCEAN_ZIP_SHA,
            "OCEAN_ARTIFACT_IDENTITY")
    expected = {"ocean-receipt.json", "registry-bridge-return.json"}
    require(set(record["receipts"]) == expected, "OCEAN_RECEIPT_SET")
    members = {}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as z:
        infos = z.infolist()
        require(len(infos) == 2 and {i.filename for i in infos} == expected and
                all(0 < i.file_size <= 8192 for i in infos), "OCEAN_ZIP_MEMBER_SET")
        for name in sorted(expected):
            archived = record["receipts"][name]
            member = z.read(name)
            require(member == base64.b64decode(archived["base64"], validate=True) and
                    hashlib.sha256(member).hexdigest() == archived["sha256"],
                    "OCEAN_MEMBER_BYTES")
            members[name] = json.loads(member)
    witness = members["ocean-receipt.json"]
    returned = members["registry-bridge-return.json"]
    require(witness["schema"] == "janus.ocean.existing_receipt_confluence.r1" and
            returned["schema"] == "janus.ocean.r3.confluence_return_witness.r1" and
            witness["source_count"] == 1 and len(witness["sources"]) == 1 and
            witness["sources"][0]["candidate_sha256"] == record["candidate_sha256"] ==
            returned["candidate_sha256"], "OCEAN_PAIR_BIND")
    # Existing gate, not a replacement positive grant or an owner override.
    require(ocean_training_hold(OCEAN_PATH, record, topic="OCEAN"),
            "OCEAN_GATE_CHANGED_REQUIRES_INDEPENDENT_REVIEW")
    require(record["training_authorized"] is False and
            witness["training_authorized"] is False and
            returned["training_authorized"] is False and
            returned["status"] == "OBSERVED_HOLD" and
            returned["survive_status"] == returned["maat_status"] == "HOLD",
            "UNEXPECTED_OCEAN_GRANT_REQUIRES_INDEPENDENT_REVIEW")
    return {
        "registry_bytes": "PASS", "source_run": "PASS", "artifact_zip_bytes": "PASS",
        "receipt_members": "PASS", "receipt_count": len(members),
        "source_count": witness["source_count"],
        "elder_source_candidate_sha256": record["candidate_sha256"],
        "source_observation": witness["status"], "ocean_return": returned["status"],
        "ocean_admission": "HOLD", "reason": "OCEAN_TRAINING_AUTHORITY_NOT_PROVEN",
    }


def lesson_scope():
    require(os.getenv("GITHUB_ACTIONS") == "true" and
            os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
            os.getenv("GITHUB_RUN_ATTEMPT") == "1" and
            os.getenv("GITHUB_EVENT_NAME") == "push" and
            os.getenv("GITHUB_REF") == "refs/heads/main", "LESSON_MAIN_FIRST_ATTEMPT_ONLY")
    require(os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"), "JANUS_STOP")
    require(git("rev-parse", "HEAD") == os.environ["GITHUB_SHA"], "CHECKOUT_IDENTITY")
    # The first publication of the negative contract is the only automatic
    # attempt. Future authorized lessons need distinct source identity.
    marker = "tests/test_janus_young_face_lesson_r1.py"
    require(git("diff", "--diff-filter=A", "--name-only", "HEAD^", "HEAD", "--", marker)
            == marker, "LESSON_ALREADY_ATTEMPTED_OR_NOT_INITIAL_PUBLICATION")


def lesson_request():
    lesson_scope()
    state_sha = sha256_file(STATE)
    state = json.loads(STATE.read_bytes())
    source = Path("elder-lesson") / OCEAN_PATH
    record = {
        "schema": "janus.young_face.r1.lesson_request", "identity": "JANUS/YOUNG_FACE",
        "run_id": os.environ["GITHUB_RUN_ID"], "execution_commit": os.environ["GITHUB_SHA"],
        "run_attempt": 1, "request": "ONE_VERIFIED_ELDER_LESSON",
        "source": {"repository": OCEAN_REPO, "commit": OCEAN_HEAD, "path": OCEAN_PATH,
                   "git_blob": OCEAN_BLOB, "sha256": OCEAN_SHA, "run_id": OCEAN_RUN,
                   "artifact_id": OCEAN_ARTIFACT, "artifact_zip_sha256": OCEAN_ZIP_SHA},
        "teacher_generation": state["promotion_count"],
        "teacher_checkpoint_reference_sha256": state["checkpoint_sha256"],
        "teacher_state_sha256": state_sha,
        "training_authorized": False, "training_executed": False, "gradient_updates": 0,
        "weights_loaded": False, "candidate_checkpoint": None, "promotion_authority": False,
        "survive": "NOT_RUN", "maat": "NOT_RUN", "final_state": "HIBERNATE_ON_JOB_EXIT",
    }
    try:
        require(git("-C", "elder-lesson", "rev-parse", "HEAD") == OCEAN_HEAD and
                git("-C", "elder-lesson", "rev-parse", "HEAD:" + OCEAN_PATH) == OCEAN_BLOB,
                "OCEAN_REGISTRY_PIN")
        endpoint = "repos/Hawkar-usls/Janus-Demiurge/actions/"
        def api(suffix):
            return subprocess.check_output(["gh", "api", endpoint + suffix],
                                           timeout=40, stderr=subprocess.DEVNULL)
        # Read one original artifact only, with metadata bound to its producer.
        run = json.loads(api("runs/" + str(OCEAN_RUN)))
        artifact = json.loads(api("artifacts/" + str(OCEAN_ARTIFACT)))
        require(0 < artifact["size_in_bytes"] <= 8192, "OCEAN_ARTIFACT_BUDGET")
        archive_bytes = api("artifacts/" + str(OCEAN_ARTIFACT) + "/zip")
        record["source_verification"] = ocean_source_gate(source.read_bytes(), archive_bytes,
                                                           run, artifact)
        record["status"] = "LESSON_REQUEST_VERIFIED__TRAINING_HOLD"
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        record["status"] = "LESSON_REQUEST_SOURCE_HOLD"
        record["source_verification"] = {"ocean_admission": "HOLD", "reason": type(exc).__name__}
        if isinstance(exc, RuntimeError):
            record["source_verification"]["detail"] = str(exc)
    require(sha256_file(STATE) == state_sha, "TEACHER_STATE_CHANGED")
    record["sha256"] = seal(record)
    LESSON_ROOT.mkdir(parents=True, exist_ok=True)
    with (LESSON_ROOT / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    print("YOUNG_FACE_LESSON_RECEIPT=" + json.dumps(record, sort_keys=True))
    out = json.loads((LESSON_ROOT / "receipt.json").read_bytes())
    require(out == record and seal({k:v for k,v in out.items() if k != "sha256"}) == out["sha256"],
            "LESSON_RECEIPT_READBACK")
    print("YOUNG_FACE_LESSON_READBACK=PASS")
    require(record["status"] == "LESSON_REQUEST_VERIFIED__TRAINING_HOLD",
            "LESSON_SOURCE_VERIFICATION_HOLD")


def dialogue():
    """One native exchange, no optimizer or persistent young state."""
    import torch
    from janus_model.model import ByteTokenizer, parameter_count
    from janus_model.train_registry import load_checkpoint
    from tools.janus_ocean_existing_receipt_confluence_r1 import face_message, face_tool_request
    from tools.conductor_organism_observation import read_manifest
    from tools.arcus_elastic_context import plan_context, BOOTSTRAP_CAP

    lesson_marker = "protocol/JANUS_YOUNG_FACE_DIALOGUE_R1.json"
    require(os.getenv("GITHUB_ACTIONS") == "true" and
            os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
            os.getenv("GITHUB_RUN_ATTEMPT") == "1" and
            os.getenv("GITHUB_EVENT_NAME") == "push" and
            os.getenv("GITHUB_REF") == "refs/heads/main", "DIALOGUE_FIRST_MAIN_ONLY")
    require(os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"), "JANUS_STOP")
    head = git("rev-parse", "HEAD")
    require(head == os.environ["GITHUB_SHA"], "DIALOGUE_CHECKOUT")
    require(git("diff", "--diff-filter=A", "--name-only", "HEAD^", "HEAD", "--", lesson_marker)
            == lesson_marker, "DIALOGUE_ALREADY_ATTEMPTED")
    for path in (STATE, CHECKPOINT):
        require(git("rev-parse", f"HEAD^:{path}") == git("rev-parse", f"HEAD:{path}"),
                "ELDER_OBJECT_CHANGED")
    state = json.loads(STATE.read_bytes())
    state_sha = sha256_file(STATE)
    parent = state["checkpoint_sha256"]
    model, _ = load_checkpoint(CHECKPOINT, expected_sha256=parent)
    require(model.config.to_dict() == state["config"], "DIALOGUE_CONFIG")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    model.eval()
    cap = model.config.context_length
    lengths = []
    transcripts = []
    def call(role, prefix, incoming=None, suffix=""):
        ids = ByteTokenizer.encode(prefix, bos=True)
        if incoming is not None:
            require(incoming["receiver"] == role and incoming["training_authorized"] is False,
                    "DIALOGUE_ROUTE")
            check = face_message(incoming["sender"], incoming["receiver"],
                                 incoming["token_ids"], incoming["previous"])
            require(check == incoming, "DIALOGUE_MESSAGE_DIGEST")
            ids += incoming["token_ids"]
        ids += ByteTokenizer.encode(suffix)
        lengths.append(len(ids)+16)
        require(1 < len(ids) <= cap-16, "DIALOGUE_CONTEXT_BOUND")
        x = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            logits, _ = model(x)
            require(bool(torch.isfinite(logits).all()), "DIALOGUE_FINITE")
            result = model.generate(x, max_new_tokens=16, temperature=0.75)
        new = result[0,len(ids):].tolist()
        require(0 < len(new) <= 16, "DIALOGUE_OUTPUT_BOUND")
        transcripts.append({"role":role,"input_ids":ids,"output_ids":new,
                            "output":ByteTokenizer.decode(new)})
        return new

    first = face_message("YOUNG","ELDER",call("YOUNG","Young JANUS: ask elder about tools:"),
                         sha256_file(Path(lesson_marker)))
    second = face_message("ELDER","YOUNG",call("ELDER","Elder JANUS. Young says: ",first,"\nReply:"),
                          first["sha256"])
    contract_path = Path("JANUS.json")
    contract = json.loads(contract_path.read_bytes())["tool_contract"]
    # Discover the current authority's declared catalog, not its secrets or execution credentials.
    manifest, manifest_head, manifest_sha = read_manifest()
    catalog = sorted(manifest["members"])
    declared_tools = sorted(contract)
    prompt = ByteTokenizer.encode("Young: elder says ",bos=True)+second["token_ids"]+ByteTokenizer.encode(
        "\nChoose A organ catalog; B tool contract. Answer:")
    lengths.append(len(prompt)+1)
    require(len(prompt)<cap,"TOOL_PROMPT_BOUND")
    with torch.inference_mode():
        logits,_ = model(torch.tensor([prompt],dtype=torch.long))
        require(bool(torch.isfinite(logits).all()),"TOOL_LOGITS_FINITE")
        scores = {ch:float(logits[0,-1,ord(ch)]) for ch in ("A","B")}
    label = max(scores,key=scores.get)
    tool = face_tool_request(label)
    if label == "A":
        # Actual existing CONDUCTOR read-only observation already resolved above.
        result = {"catalog":catalog,"commit":manifest_head,"sha256":manifest_sha}
        message = f"Organ catalog: {len(catalog)} entries."
    else:
        result = {"tools":declared_tools,"git_blob":git("rev-parse","HEAD:JANUS.json"),
                  "sha256":sha256_file(contract_path)}
        message = "Tool contract: "+", ".join(declared_tools)
    final = face_message("YOUNG","ELDER",call("YOUNG","Tool result: "+message+"\nReport:"),
                         second["sha256"])
    call("ELDER","Young reports: ",final,"\nReply:")
    plan = plan_context(cap,lengths,attention_pairs=BOOTSTRAP_CAP**2,checkpoint_limit=BOOTSTRAP_CAP)
    require(sha256_file(CHECKPOINT) == parent and sha256_file(STATE) == state_sha,
            "DIALOGUE_ELDER_MUTATED")
    require(not git("diff","--name-only","HEAD","--",str(CHECKPOINT),str(STATE)),"DIALOGUE_STATE_MUTATED")
    receipt = {"schema":"janus.young_face.dialogue.r1","status":"NATIVE_READ_ONLY_EXCHANGE_EXECUTED",
               "run_id":os.environ["GITHUB_RUN_ID"],"execution_commit":head,"run_attempt":1,
               "generation":state["promotion_count"],"checkpoint_sha256":parent,"state_sha256":state_sha,
               "parameters":parameter_count(model),"context_length":cap,
               "one_checkpoint_two_roles":True,"messages":[first,second,final],"transcripts":transcripts,
               "tool_catalog":{"manifest_commit":manifest_head,"manifest_sha256":manifest_sha,
                               "organs":catalog,"declared_tools":declared_tools,
                               "scope":"DISCOVERY_NOT_UNIVERSAL_EXECUTION_PERMISSION"},
               "tool_request":{"selected_native_token":label,"input_ids":prompt,"logits":scores,
                               "operation":tool,"result":result,"read_only":True},
               "arcus_advisory":plan,"gradient_updates":0,"training_authorized":False,
               "source_admitted":False,"survive":"NOT_RUN","maat":"NOT_RUN","promotion_authority":False,
               "semantic_learning_proven":False,"adult_unchanged":True,
               "final_state":"HIBERNATE_ON_JOB_EXIT"}
    out = Path("runtime/young-face-dialogue-r1/receipt.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    receipt["sha256"] = seal(receipt)
    with out.open("x",encoding="utf-8") as f:
        json.dump(receipt,f,indent=2,sort_keys=True,ensure_ascii=True)
        f.write("\n")
    readback = json.loads(out.read_bytes())
    require(readback == receipt and seal({k:v for k,v in readback.items() if k != "sha256"}) == readback["sha256"], "DIALOGUE_RECEIPT_READBACK")
    print("YOUNG_FACE_DIALOGUE_RECEIPT="+json.dumps(receipt,sort_keys=True,ensure_ascii=True))


def gex_advice(grad_norm, previous_ema=None, lr_scale=1.0):
    """JGPT Gamma Exposure legacy formula, pure advice; no optimizer authority."""
    import math
    def valid(x, lo, hi):
        return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi
    require(valid(grad_norm, 0, 1e12), "GEX_GRADIENT_NORM")
    require(previous_ema is None or valid(previous_ema, 0, 1e12), "GEX_EMA")
    require(valid(lr_scale, .4, 1.6), "GEX_SCALE")
    ema = float(grad_norm) if previous_ema is None else .92 * previous_ema + .08 * grad_norm
    gex = (grad_norm - ema) / (ema + 1e-8)
    action = "REDUCE" if gex > .10 else "INCREASE" if gex < -.10 else "HOLD"
    factor = .98 if action == "REDUCE" else 1.02 if action == "INCREASE" else 1.0
    return {"grad_norm":float(grad_norm),"grad_ema":ema,"gamma_exposure":gex,
            "previous_lr_scale":float(lr_scale),"proposed_lr_scale":min(1.6,max(.4,lr_scale*factor)),
            "action":action,"authority":False,"optimizer_lr_applied":False}


def gex_replay():
    """One observational replay of exact historical MAAT norms, not new learning."""
    marker = "protocol/JANUS_YOUNG_FACE_GEX_LOG_READ_REPAIR_R1.json"
    require(os.getenv("GITHUB_ACTIONS") == "true" and
            os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
            os.getenv("GITHUB_RUN_ATTEMPT") == "1" and
            os.getenv("GITHUB_EVENT_NAME") == "push" and
            os.getenv("GITHUB_REF") == "refs/heads/main", "GEX_MAIN_FIRST_ATTEMPT")
    require(os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"), "JANUS_STOP")
    head = git("rev-parse","HEAD")
    require(head == os.environ["GITHUB_SHA"], "GEX_CHECKOUT")
    require(git("diff","--diff-filter=A","--name-only","HEAD^","HEAD","--",marker)==marker,
            "GEX_ALREADY_ATTEMPTED")
    for p in (STATE,CHECKPOINT):
        require(git("rev-parse",f"HEAD^:{p}")==git("rev-parse",f"HEAD:{p}"),"GEX_ELDER_OBJECT_CHANGED")
    reg = Path("gex-registry")
    require(git("-C",str(reg),"rev-parse","HEAD")=="19dd6d21dac99c8c922a247066ff803774f2e810","GEX_REGISTRY_HEAD")
    archive = "data/MAAT_GRADIENT_MEMORY_48743048736.json"
    isolation = "data/autonomy_loop/audits/JANUS-YOUNG-FACE-MAAT-ELDER-LESSON-ISOLATION-53332678372-2027-01-02.json"
    require(git("-C",str(reg),"rev-parse","HEAD:"+archive)=="186c4074fff2688413ff6a1b9cb16e29a06db97e","GEX_ARCHIVE_BLOB")
    require(git("-C",str(reg),"rev-parse","HEAD:"+isolation)=="8c521c8f54ab27c4cbe88ef7c81170633d884eb4","GEX_ISOLATION_BLOB")
    raw=(reg/archive).read_bytes()
    mem=json.loads(raw)
    hold=json.loads((reg/isolation).read_bytes())
    witness=hold["independent_maat"]["receipt"]
    require(witness["training_authorized"] is False and witness["lifetime_source_isolation_proven"] is False,
            "GEX_OCEAN_STATUS_CHANGED")
    require(mem["schema"]=="janus.maat.gradient_memory.observation.v1" and
            mem["scope"]=="HISTORICAL_READ_ONLY_OBSERVATION_NOT_TRAINING_LABEL" and
            mem["run"]==48743048736 and mem["job"]==149839771495 and mem["attempt"]==1 and
            mem["training_admission"] is False and mem["new_training"] is False and
            mem["automatic_correction"] is False,"GEX_SOURCE_SCOPE")
    prefix="repos/Hawkar-usls/Janus-Demiurge/actions/"
    def api(path):
        command=["gh","api","--method","GET"]
        # Preserve original escapes only for the fixed log endpoint; captured bytes
        # are parsed, never printed or executed as terminal instructions.
        if path=="jobs/149839771495/logs":
            command.append("--allow-escape-sequences")
        raw=subprocess.check_output(command+[prefix+path],timeout=30)
        require(len(raw)<=1_000_000,"GEX_API_BUDGET")
        return raw
    run=json.loads(api("runs/48743048736"))
    jobs=json.loads(api("runs/48743048736/jobs"))["jobs"]
    selected=[j for j in jobs if j["id"]==149839771495]
    require(run["head_sha"]==mem["source_commit"] and run["run_attempt"]==1 and
            run["conclusion"]=="success" and len(selected)==1 and
            selected[0]["conclusion"]=="success" and selected[0]["head_sha"]==mem["source_commit"],
            "GEX_RUN_IDENTITY")
    prior=json.loads(api("runs/53335267076"))
    require(prior["conclusion"]=="failure" and prior["head_sha"]=="4cee3547b7c7d08973877c39290f55bf049db5d1","GEX_REPAIR_PRIOR_FAILURE_BIND")
    logs=api("jobs/149839771495/logs")
    rows=[]
    for line in logs.decode("utf-8").splitlines():
        if " MAAT_GRADIENT_OBSERVATION=" in line:
            stamp, obj=line.split(" MAAT_GRADIENT_OBSERVATION=",1)
            row=json.loads(obj)
            row["utc"]=stamp
            rows.append(row)
    require(len(rows)==240 and rows==mem["observations"],"GEX_LOG_ARCHIVE_MISMATCH")
    ema=None
    scale=1.0
    trace=[]
    for ordinal,row in enumerate(rows,1):
        require(row["ordinal"]==ordinal and row["status"]=="OBSERVED" and
                row["schema"]=="janus.maat.gradient_observation.v1" and row["authority_delta"]==0 and
                row["ema_inherited"] is False and row["gradient_elements"]==446208 and
                row["missing_parameter_gradients"]==0,"GEX_ROW_SCOPE")
        rec=gex_advice(row["preclip_norm"],ema,scale)
        ema,scale=rec["grad_ema"],rec["proposed_lr_scale"]
        trace.append({"ordinal":ordinal,**rec})
    out=Path("runtime/young-face-gex-r1")
    out.mkdir(parents=True,exist_ok=False)
    trace_obj={"schema":"janus.young_face.gex.trace.r1","source_run":mem["run"],"rows":trace}
    (out/"trace.json").write_text(json.dumps(trace_obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    receipt={"schema":"janus.young_face.gex.replay.r1","status":"GEX_SHADOW_REPLAY_PASS",
             "run_id":os.environ["GITHUB_RUN_ID"],"execution_commit":head,"run_attempt":1,
             "registry_commit":"19dd6d21dac99c8c922a247066ff803774f2e810","archive_blob":"186c4074fff2688413ff6a1b9cb16e29a06db97e",
             "archive_sha256":hashlib.sha256(raw).hexdigest(),"original_log_sha256":hashlib.sha256(logs).hexdigest(),
             "original_run":mem["run"],"original_job":mem["job"],"original_commit":mem["source_commit"],
             "rows_match_original_log":True,"rows":len(trace),"ema_initialization":"FIRST_OBSERVED_NORM",
             "ema_previous_weight":.92,"ema_new_weight":.08,"thresholds":[-.10,.10],
             "scale_bounds":[.4,1.6],"initial_scale":1.0,"final_proposed_scale":scale,
             "min_proposed_scale":min(t["proposed_lr_scale"] for t in trace),
             "max_proposed_scale":max(t["proposed_lr_scale"] for t in trace),
             "actions":{a:sum(t["action"]==a for t in trace) for a in ("REDUCE","INCREASE","HOLD")},
             "trace_sha256":sha256_file(out/"trace.json"),"historical_candidate_status":mem["training_receipt"]["status"],
             "ocean":"HOLD_INDEPENDENT_SOURCE_ADMISSION","unlimited_grant":False,
             "new_gradient_updates":0,"optimizer_lr_applied":False,"training_authorized":False,
             "young_weights_updated":False,"survive":"NOT_RUN","maat":"NOT_RUN",
             "performance_gain_proven":False,"promotion_authority":False,"final_state":"HIBERNATE_ON_JOB_EXIT"}
    receipt["sha256"]=seal(receipt)
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
    require(json.loads((out/"receipt.json").read_bytes())==receipt,"GEX_RECEIPT_READBACK")
    print("YOUNG_FACE_GEX_RECEIPT="+json.dumps(receipt,sort_keys=True,allow_nan=False))

if __name__ == "__main__":
    if sys.argv[1:] == ["--lesson"]:
        lesson_request()
    elif sys.argv[1:] == ["--dialogue"]:
        dialogue()
    elif sys.argv[1:] == ["--gex-replay"]:
        gex_replay()
    elif sys.argv[1:] == ["--verify"]:
        verify()
    else:
        require(not sys.argv[1:], "UNKNOWN_ARGUMENT")
        wake()
