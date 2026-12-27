from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import torch

from janus_model import train_registry as native
from janus_model.extensions import native_continuity as continuity
from janus_model.extensions import native_portable as portable

EXPECTED_RUN = "49035906207"
EXPECTED_G66 = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
EXPECTED_PARENT = "2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"


def sha(value) -> str:
    return hashlib.sha256(value).hexdigest()


def runtime_match(expected: dict, actual: dict) -> bool:
    keys = ("torch", "python", "machine", "threads", "interop_threads",
            "deterministic", "mkldnn")
    return all(expected.get(k) == actual.get(k) for k in keys) and expected.get("cpu") == actual.get("cpu")


def verify_survive_maps(root: Path, model, *, return_maps: bool = False):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("G66_SURVIVE_CAPSULE_ROOT")
    capsule_path = root / "capsule.json"
    source_path = root / "source-manifest.json"
    receipt_path = root / "receipt.json"
    for path in (capsule_path, source_path, receipt_path):
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 2_000_000:
            raise ValueError("G66_SURVIVE_CAPSULE_FILE")
    capsule = json.loads(capsule_path.read_bytes())
    source = json.loads(source_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    if (not portable.verify(capsule)
            or capsule.get("schema") != "janus.native.g66.survive.protection.capsule.r1"
            or capsule.get("authority") is not False
            or capsule.get("production_promotion") is not False
            or capsule.get("training_started") is not False
            or capsule.get("gradient_updates") != 0):
        raise ValueError("G66_SURVIVE_CAPSULE_MANIFEST")
    identity = capsule.get("identity")
    if (not isinstance(identity, dict)
            or identity.get("parent_checkpoint_sha256") != EXPECTED_G66
            or identity.get("repository") != "Hawkar-usls/Janus-Demiurge"
            or not re.fullmatch(r"[0-9a-f]{40}", identity.get("source_head", ""))
            or identity.get("algorithm") != "DIAGONAL_FISHER_AND_MAS__REAL_MAIN_REPOSITORY_TEXT"
            or capsule.get("source") != source
            or portable.digest(portable.canonical(source)) != identity.get("source_manifest_sha256")
            or source.get("repository") != "Hawkar-usls/Janus-Demiurge"
            or source.get("source_head") != identity.get("source_head")
            or source.get("parent_checkpoint_sha256") != EXPECTED_G66
            or source.get("source_scope") != "MAIN_REPOSITORY_ONLY__REAL_TRACKED_SOURCE_TEXT"):
        raise ValueError("G66_SURVIVE_SOURCE_BINDING")
    named = dict(model.named_parameters())
    schema = capsule.get("parameter_schema")
    if (not isinstance(schema, dict) or set(schema) != set(named)
            or any(schema[k] != {"shape": list(v.shape), "dtype": str(v.dtype)}
                   for k, v in named.items())):
        raise ValueError("G66_SURVIVE_PARAMETER_SCHEMA")
    if set(capsule.get("maps", {})) != {"fisher", "mas", "combined", "anchor"}:
        raise ValueError("G66_SURVIVE_MAP_INDEX")
    decoded = {}
    maps_dir = root / "maps"
    for kind, record in capsule["maps"].items():
        path = maps_dir / (kind + ".json.gz")
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 10_000_000:
            raise ValueError("G66_SURVIVE_MAP_FILE")
        packed = path.read_bytes()
        if hashlib.sha256(packed).hexdigest() != record.get("archive_sha256"):
            raise ValueError("G66_SURVIVE_MAP_ARCHIVE_HASH")
        with gzip.GzipFile(fileobj=__import__("io").BytesIO(packed), mode="rb") as stream:
            wrapper_raw = stream.read(16_000_001)
        if not 0 < len(wrapper_raw) <= 16_000_000:
            raise ValueError("G66_SURVIVE_MAP_EXPANSION")
        wrapper = json.loads(wrapper_raw)
        manifest = wrapper.get("manifest")
        if (not portable.verify(manifest)
                or manifest.get("schema") != "janus.native.g66.survive.map.r1"
                or manifest.get("kind") != kind
                or manifest.get("identity") != identity
                or manifest.get("sha256") != record.get("manifest_sha256")):
            raise ValueError("G66_SURVIVE_MAP_MANIFEST")
        raw = base64.b64decode(wrapper.get("payload", ""), validate=True)
        if (len(raw) != record.get("payload_bytes")
                or len(raw) != manifest.get("payload_bytes")
                or portable.digest(raw) != record.get("payload_sha256")
                or portable.digest(raw) != manifest.get("payload_sha256")):
            raise ValueError("G66_SURVIVE_MAP_PAYLOAD")
        decoded[kind] = portable.unpack(manifest["tree"], raw)
        if set(decoded[kind]) != set(named):
            raise ValueError("G66_SURVIVE_MAP_COVERAGE")
        for key, value in decoded[kind].items():
            if not isinstance(value, torch.Tensor) or value.shape != named[key].shape:
                raise ValueError("G66_SURVIVE_MAP_TENSOR")
            if kind == "anchor":
                if value.dtype != named[key].dtype or not torch.equal(value, named[key].detach()):
                    raise ValueError("G66_SURVIVE_ANCHOR_NOT_G66")
            elif value.dtype != torch.float64 or not torch.isfinite(value).all().item() or (value < 0).any().item():
                raise ValueError("G66_SURVIVE_IMPORTANCE_MAP")
    def normalize(values):
        return {k: ((v / float(v.mean())).clamp(max=10.0) if float(v.mean()) > 0
                    else torch.zeros_like(v)) for k, v in values.items()}
    fisher_n, mas_n = normalize(decoded["fisher"]), normalize(decoded["mas"])
    if any(not torch.equal(decoded["combined"][k], (fisher_n[k] + mas_n[k]) * 0.5)
           for k in named):
        raise ValueError("G66_SURVIVE_COMBINED_BINDING")
    if (not portable.verify(receipt)
            or receipt.get("schema") != "janus.native.g66.survive.protection.receipt.r1"
            or receipt.get("capsule_sha256") != capsule["sha256"]
            or receipt.get("parent_checkpoint_sha256") != EXPECTED_G66
            or receipt.get("source_head") != identity["source_head"]
            or receipt.get("source_repository") != "Hawkar-usls/Janus-Demiurge"
            or receipt.get("gradient_updates") != 0
            or receipt.get("training_started") is not False):
        raise ValueError("G66_SURVIVE_PROTECTION_RECEIPT")
    info = {
        "maps_bound_to_g66": True,
        "capsule_sha256": capsule["sha256"],
        "source_head": identity["source_head"],
        "source_manifest_sha256": identity["source_manifest_sha256"],
        "source_records": source.get("record_count"),
        "source_bytes": source.get("source_bytes"),
        "map_steps": capsule.get("map_steps"),
        "parameter_tensors": len(named),
        "map_roundtrip": "EXACT",
        "scope": "G66_SENSITIVITY_SNAPSHOT_ON_REAL_MAIN_REPO_SOURCE__NOT_ALL_PRIOR_SKILLS_PROOF",
    }
    return (info, decoded) if return_maps else info


def audit(artifact_root: Path, output: Path, run_id: str = EXPECTED_RUN, survive_map_dir: Path | None = None) -> dict:
    # Recreate the deterministic execution profile used by the G66 continuity run.
    continuity.configure()
    if run_id != EXPECTED_RUN:
        raise ValueError("G66_SOURCE_RUN_NOT_ALLOWLISTED")
    runtime = artifact_root / "runtime"
    training_path = runtime / "training-receipt.json"
    continuity_path = runtime / "native-continuity" / "latest.json"
    continuity_receipt_path = runtime / "native-continuity" / "latest-receipt.json"
    brain_base_path = runtime / "brain-base.json"
    for path in (training_path, continuity_path, continuity_receipt_path, brain_base_path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            raise ValueError("G66_ARTIFACT_FILE_MISSING:" + str(path))
    training = json.loads(training_path.read_bytes())
    wrapper = json.loads(continuity_path.read_bytes())
    receipt = json.loads(continuity_receipt_path.read_bytes())
    brain_base = json.loads(brain_base_path.read_bytes())
    manifest = wrapper.get("manifest")
    if not isinstance(manifest, dict) or not portable.verify(manifest):
        raise ValueError("G66_CONTINUITY_MANIFEST_INVALID")
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("G66_CONTINUITY_IDENTITY_MISSING")
    if (training.get("schema") != "janus.model.training_receipt.v2"
            or training.get("status") != "PROMOTED"
            or training.get("candidate_checkpoint_sha256") != EXPECTED_G66
            or training.get("parent_checkpoint_sha256") != EXPECTED_PARENT
            or training.get("continuity", {}).get("receipt", {}).get("manifest_sha256") != manifest.get("sha256")
            or training.get("continuity", {}).get("receipt", {}).get("step") != 24
            or training.get("continuity", {}).get("new_steps") != 12
            or training.get("continuity", {}).get("resumed_from_step") != 12):
        raise ValueError("G66_TRAINING_RECEIPT_BINDING")
    if (manifest.get("schema") != continuity.SCHEMA
            or manifest.get("step") != 24
            or identity.get("parent") != EXPECTED_PARENT
            or identity.get("steps") != 24
            or identity.get("lr") != 7.5e-6
            or identity.get("config") != training.get("config")
            or brain_base.get("checkpoint_sha256") != EXPECTED_PARENT):
        raise ValueError("G66_CONTINUITY_PARENT_OR_STEP_BINDING")
    if (not portable.verify(receipt)
            or receipt.get("schema") != "janus.native.training-continuity.receipt.v1"
            or receipt.get("manifest_sha256") != manifest.get("sha256")
            or receipt.get("payload_sha256") != manifest.get("payload_sha256")
            or receipt.get("step") != 24
            or receipt.get("target") != 24):
        raise ValueError("G66_CONTINUITY_RECEIPT_BINDING")

    state, decoded_manifest = continuity.read(
        continuity_path.parent, identity, manifest["sha256"])
    if decoded_manifest != manifest:
        raise ValueError("G66_CONTINUITY_READBACK_BINDING")
    if set(state) != {"model", "optimizer", "python_rng", "torch_rng", "batch_rng", "trace"}:
        raise ValueError("G66_CONTINUITY_STATE_SCHEMA")
    if sha(portable.canonical(state["trace"])) != receipt.get("trace_sha256"):
        raise ValueError("G66_CONTINUITY_TRACE_HASH")

    model_path = Path("janus_model/checkpoints/promoted.pt")
    model_sha = native.sha256_file(model_path)
    if model_sha != EXPECTED_G66:
        raise ValueError("G66_CURRENT_CHECKPOINT_CHANGED")
    incumbent, _ = native.load_checkpoint(model_path, expected_sha256=EXPECTED_G66)
    current = incumbent.state_dict()
    archived = state["model"]
    if (set(current) != set(archived)
            or any(not torch.equal(current[k], archived[k]) for k in current)):
        raise ValueError("G66_ARCHIVED_MODEL_DOES_NOT_MATCH_PROMOTED_CHECKPOINT")

    # Rehydrate the exact historical AdamW state into an isolated model copy.
    candidate = type(incumbent)(incumbent.config)
    candidate.load_state_dict(current, strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=identity["lr"], weight_decay=0.01)
    batch_generator = torch.Generator()
    trace = continuity.restore(continuity_path.parent, identity, manifest["sha256"],
                               candidate, optimizer, batch_generator)
    if (len(trace) != 24
            or any(not torch.equal(candidate.state_dict()[k], current[k]) for k in current)
            or random.getstate() != state["python_rng"]
            or not torch.equal(torch.get_rng_state(), state["torch_rng"])
            or not torch.equal(batch_generator.get_state(), state["batch_rng"])):
        raise ValueError("G66_EXACT_MODEL_OR_RNG_RESTORE")
    opt_state = optimizer.state_dict()
    if (len(opt_state["state"]) != len(list(candidate.parameters()))
            or any(set(v) != {"step", "exp_avg", "exp_avg_sq"} for v in opt_state["state"].values())):
        raise ValueError("G66_ADAMW_STATE_SHAPE")
    steps = {int(v["step"].item()) for v in opt_state["state"].values()}
    if steps != {24}:
        raise ValueError("G66_ADAMW_STEP_INCONSISTENT")
    if not all(torch.isfinite(v).all().item()
               for row in opt_state["state"].values() for v in row.values()):
        raise ValueError("G66_ADAMW_NONFINITE")
    # The historical native continuity state did not include SURVIVE maps.
    # Do not fabricate or substitute scout-agent maps for the native model.
    historical_survive_maps = all(k in state for k in ("survive_fisher", "survive_mas",
                                                        "survive_combined", "survive_anchor"))
    survive_info = verify_survive_maps(survive_map_dir, incumbent) if survive_map_dir else None
    survive_maps_present = historical_survive_maps or survive_info is not None
    actual_runtime = continuity.fingerprint()
    compatible = runtime_match(identity.get("runtime", {}), actual_runtime)
    result = {
        "schema": "janus.native.g66.state_recovery.audit.r1",
        "status": ("G66_STATE_AND_NATIVE_SURVIVE_MAPS_RECOVERED"
                   if survive_maps_present and compatible
                   else "G66_STATE_AND_SURVIVE_MAPS_RECOVERED__BITWISE_REPLAY_NOT_PROVEN"
                   if survive_maps_present
                   else "PARTIAL_RECOVERY__SURVIVE_MAPS_REQUIRED"),
        "run_id": run_id,
        "parent_checkpoint_sha256": EXPECTED_PARENT,
        "g66_checkpoint_sha256": EXPECTED_G66,
        "continuity_manifest_sha256": manifest["sha256"],
        "continuity_receipt_sha256": receipt["sha256"],
        "optimizer": {
            "restored_exactly": True,
            "kind": "AdamW",
            "parameter_states": len(opt_state["state"]),
            "optimizer_steps": sorted(steps),
            "state_sha256": sha(portable.canonical(portable.pack(opt_state)[0]) + portable.pack(opt_state)[1]),
        },
        "rng": {
            "python_state_valid": True,
            "torch_state_sha256": sha(bytes(state["torch_rng"].tolist())),
            "batch_state_sha256": sha(bytes(state["batch_rng"].tolist())),
            "python_state_sha256": sha(repr(state["python_rng"]).encode()),
            "restored_exactly": True,
        },
        "model": {
            "tensor_count": len(current),
            "exact_match_to_promoted_g66": True,
        },
        "survive": {
            "maps_present_in_historical_capsule": historical_survive_maps,
            "maps_bound_from_main_repo_snapshot": survive_info,
            "maps_present_and_verified": survive_maps_present,
            "status": ("VERIFIED_G66_MAIN_REPO_PROTECTION_SNAPSHOT"
                       if survive_info else "HOLD_NATIVE_G66_SURVIVE_MAPS_NOT_ARCHIVED"),
            "scout_agent_maps_substituted": False,
        },
        "runtime": {
            "historical_fingerprint": identity.get("runtime"),
            "current_fingerprint": actual_runtime,
            "exact_replay_runtime_compatible": compatible,
        },
        "training_started": False,
        "candidate_created": False,
        "champion_modified": False,
        "maat_changed": False,
        "survive_gate_changed": False,
        "production_promotion": False,
        "candidate_training_admission": False,
        "authority": False,
    }
    result["sha256"] = portable.digest(portable.canonical(result))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result



# Exact archive identities established by recovery run 50774519602.
EXPECTED_MANIFEST = "4e34304657bf9ac829adf6dfa352c6fa1346c804352ca90c53eda0f07dc6cc2c"
EXPECTED_SURVIVE = "2164abda5d90a79061b0b904e75a08625c44c11b65059409d3c4482e2da64c51"
EXPECTED_SURVIVE_HEAD = "0f041c3caa26868dbafd6b29a72496c290866ee4"
EXPECTED_OPTIMIZER = "411f9fd873aea1f995dc7f55aed0d52604272a45af7b9156f3481da3390d2243"
EXPECTED_RNG = {
    "python": "a91554edfa67c35a7a2b2959a06b6597f7ce46ae837cda90c172596d3670e4d4",
    "torch": "4abf31c72feeecce563473fe3dffdd84686a92c077f444440628b8f84fb9687d",
    "batch": "d722811954dfd8c347fd35359661855a45f7456295aad783d11fd42f6541154b",
}


def restore_for_research(args, candidate, optimizer, generator, incumbent, parent_sha):
    """Restore exact parent state; return only a bounded research gradient transform.

    New training starts with an empty trace. The historical trace is hash-bound
    evidence, never reclassified as part of the new corpus.
    """
    import shutil
    if incumbent is None or parent_sha != EXPECTED_G66:
        raise ValueError("G66_RESEARCH_PARENT")
    root = Path(args.g66_inheritance_dir)
    for path in (root/"latest.json", root/"latest-receipt.json"):
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= continuity.MAX_FILE:
            raise ValueError("G66_RESEARCH_ARCHIVE_BOUND")
    manifest = json.loads((root/"latest.json").read_bytes())["manifest"]
    receipt = json.loads((root/"latest-receipt.json").read_bytes())
    identity = manifest["identity"]
    if (not portable.verify(manifest) or manifest["sha256"] != EXPECTED_MANIFEST
            or identity["parent"] != EXPECTED_PARENT or manifest["step"] != 24
            or identity["steps"] != 24 or identity["lr"] != args.lr
            or identity["config"] != candidate.config.to_dict()
            or not portable.verify(receipt) or receipt["manifest_sha256"] != EXPECTED_MANIFEST
            or receipt["payload_sha256"] != manifest["payload_sha256"]
            or receipt["step"] != 24 or receipt["target"] != 24
            or receipt["identity_sha256"] != portable.digest(portable.canonical(identity))):
        raise ValueError("G66_RESEARCH_ARCHIVE_IDENTITY")
    now = continuity.fingerprint()
    if any(identity["runtime"].get(k) != now.get(k) for k in
           ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")):
        raise ValueError("G66_RESEARCH_RUNTIME_SEMANTICS")
    trace = continuity.restore(root, identity, EXPECTED_MANIFEST, candidate, optimizer, generator)
    trace_sha = sha(portable.canonical(trace))
    if (len(trace) != 24 or trace_sha != receipt["trace_sha256"]
            or any(not torch.equal(v, incumbent.state_dict()[k]) for k,v in candidate.state_dict().items())):
        raise ValueError("G66_RESEARCH_PARENT_OR_TRACE")
    tree, raw = portable.pack(optimizer.state_dict())
    optimizer_sha = sha(portable.canonical(tree)+raw)
    rng_sha = {"python": sha(repr(random.getstate()).encode()),
               "torch": sha(bytes(torch.get_rng_state().tolist())),
               "batch": sha(bytes(generator.get_state().tolist()))}
    if optimizer_sha != EXPECTED_OPTIMIZER or rng_sha != EXPECTED_RNG:
        raise ValueError("G66_RESEARCH_EXACT_MOMENTS_OR_RNG")
    source = Path(args.g66_survive_map_dir)
    if (source/"maps").is_symlink():
        raise ValueError("G66_RESEARCH_SURVIVE_ALIAS")
    info, maps = verify_survive_maps(source, candidate, return_maps=True)
    if info["capsule_sha256"] != EXPECTED_SURVIVE or info["source_head"] != EXPECTED_SURVIVE_HEAD:
        raise ValueError("G66_RESEARCH_SURVIVE_PIN")
    destination = Path(args.continuity_dir)
    if destination.exists() or destination.is_symlink():
        raise ValueError("G66_RESEARCH_STATE_NOT_NEW")
    (destination/"survive-maps"/"maps").mkdir(parents=True, exist_ok=False)
    for name in ("capsule.json","source-manifest.json","receipt.json",
                 "maps/fisher.json.gz","maps/mas.json.gz","maps/combined.json.gz","maps/anchor.json.gz"):
        shutil.copyfile(source/name, destination/"survive-maps"/name)
    importance = maps["combined"]
    def attenuation(model):
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise ValueError("G66_SURVIVE_MISSING_GRADIENT")
            parameter.grad.mul_(torch.reciprocal(1.0 + importance[name].to(parameter.grad)))
    return {
        "source_run": EXPECTED_RUN, "recovery_run": "50774519602",
        "source_manifest_sha256": EXPECTED_MANIFEST,
        "source_receipt_sha256": receipt["sha256"],
        "source_trace_sha256": trace_sha, "source_optimizer_sha256": optimizer_sha,
        "source_rng_sha256": rng_sha, "source_seed": identity["seed"],
        "optimizer_steps_before": [24], "survive": info,
        "implementation_sha256": continuity.filehash(Path(__file__)),
        "historical_optimizer_and_rng_restored": True,
        "bitwise_cross_hardware_replay_claimed": False,
        "historical_survive_maps_present": False,
        "survive_scope": "DERIVED_G66_PROTECTION_CAPSULE_NOT_INDEPENDENT_RETENTION_PASS",
        "production_authority": False,
    }, attenuation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", default=EXPECTED_RUN)
    parser.add_argument("--survive-map-dir", type=Path)
    args = parser.parse_args()
    result = audit(args.artifact_dir, args.out, args.run_id, args.survive_map_dir)
    print("G66_STATE_RECOVERY_AUDIT=" + json.dumps(result, sort_keys=True), flush=True)
    if result["survive"]["maps_present_and_verified"] is not True:
        print("G66_HEREDITARY_TRAINING_HOLD=SURVIVE_MAPS_NOT_VERIFIED", flush=True)
    else:
        print("G66_SURVIVE_MAPS_BOUND_TO_G66=PASS", flush=True)
    if result["runtime"]["exact_replay_runtime_compatible"] is not True:
        print("G66_EXACT_REPLAY_RUNTIME=HOLD", flush=True)


if __name__ == "__main__":
    main()
