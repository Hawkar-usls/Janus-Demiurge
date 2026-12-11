"""Preserve the original AKINATOR research artifacts in existing NIMB custody.
Archive identity and deserialization are not model admission or a learned skill.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from janus_model.extensions.nimb_river_custody import BUDGET, MAX_FILE, require

PINS = (
    ("r14", 48108141811, 16188937608, "akinator-r14-candidate",
     "6232e77fa1ac82387dcf759281aad87071ea4e2d",
     "07f18a11b10ea30cbf6d5846f1dba85a5833f932b85492890a17b803487231a8",
     1023267, "97c666282e14f697fb2ff72e09ee61b659675bc0beb26c804dc64f819f302c0f"),
    ("r15", 48110710332, 16191855563, "akinator-r15-candidate",
     "f88ea4356a2d6f5ca92c473990d0d3b8029a14d4",
     "088596a21d98eb8fa096b80316c8223bd7e00123647a98310f4106077dfe27bb",
     1031804, "edc5139b4cf753c69b37f57aa8efca1b0ac6a9127aa23b8551dc45a050cf2fa3"),
)
DEST = "akinator-r1d-original"
RAW_LIMIT = 32 * 1024 * 1024

def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read(path):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_FILE, "FILE_BOUND")
    return path.read_bytes()

def verify(root):
    import torch
    from safetensors.torch import load
    rows = []
    for name, run, artifact, artifact_name, head, expected, size, historical in PINS:
        raw = read(root / (name + ".zip"))
        require(len(raw) == size and sha(raw) == expected, "PINNED_ARCHIVE_BYTES")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            members = z.infolist()
            require(0 < len(members) <= 512 and sum(m.file_size for m in members) <= RAW_LIMIT, "ZIP_BOUND")
            names = [m.filename for m in members]
            require(len(set(names)) == len(names), "ZIP_DUPLICATE")
            for m in members:
                p = PurePosixPath(m.filename)
                require(not p.is_absolute() and ".." not in p.parts and chr(92) not in m.filename
                        and (m.external_attr >> 16) & 0o170000 != 0o120000, "ZIP_PATH")
            require(z.testzip() is None, "ZIP_CRC")
            reports = [n for n in names if n == "report.json" or n.endswith("/report.json")]
            weights = [n for n in names if n.endswith("/candidate/adapter_model.safetensors")]
            configs = [n for n in names if n.endswith("/candidate/adapter_config.json")]
            require(len(reports) == len(weights) == len(configs) == 1, "ARTIFACT_LAYOUT")
            report = json.loads(z.read(reports[0]))
            if name == "r14":
                require(report["weight_after"] == historical and report["weights_changed"] is True
                        and report["candidate_gate"] is True, "R14_LINEAGE")
            else:
                require(report["parent"] == PINS[0][-1] and report["candidate"] == historical
                        and report["weights_changed"] is True, "R15_LINEAGE")
            require(report["production_admission"] is False and report["steps"] == 96, "RESEARCH_SCOPE")
            tensor_bytes = z.read(weights[0])
            require(0 < len(tensor_bytes) <= MAX_FILE, "TENSOR_BOUND")
            tensors = load(tensor_bytes)
            require(bool(tensors) and len(tensors) <= 512 and all(
                v.numel() > 0 and bool(torch.isfinite(v).all()) for v in tensors.values()), "TENSOR_VALIDITY")
            config = json.loads(z.read(configs[0]))
            require(config.get("peft_type") == "LORA", "ADAPTER_CONFIG")
            h = hashlib.sha256()
            for k, v in sorted(tensors.items()):
                h.update(canonical([k, str(v.dtype), list(v.shape)]))
                h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            rows.append({"generation":name,"run":run,"artifact":artifact,"artifact_name":artifact_name,
                "head":head,"zip_sha256":expected,"zip_bytes":size,"weights_member":weights[0],
                "weight_file_sha256":sha(tensor_bytes),"tensor_digest":h.hexdigest(),
                "tensor_count":len(tensors),"parameter_count":sum(v.numel() for v in tensors.values()),
                "historical_reported_training_hash":historical,
                "report_sha256":sha(z.read(reports[0])),"config_sha256":sha(z.read(configs[0]))})
    return {"schema":"janus.nimb.akinator.original_custody.v1","generations":rows,
            "scope":"EXACT_ORIGINAL_ZIP_AND_DESERIALIZED_LORA_TENSORS_RESEARCH_ONLY",
            "historical_training_hash_recomputed":False,"full_base_model_restore":False,
            "production_promotion":False,"training_authority":False,"gs_delta":0}

def stage(download, root):
    manifest = verify(download)
    encoded = canonical(manifest)+bytes([10])
    require(root.is_dir() and not root.is_symlink(), "EXISTING_ARCHIVE_REQUIRED")
    dest = root / DEST
    require(not dest.is_symlink(), "SYMLINK")
    if dest.exists():
        require(verify(dest)==manifest and read(dest/"manifest.json")==encoded,"IMMUTABLE")
        return manifest
    used=0
    for p in root.rglob("*"):
        require(not p.is_symlink(),"SYMLINK")
        if p.is_file(): used += p.stat().st_size
    require(used+sum(x["zip_bytes"] for x in manifest["generations"])+len(encoded)<=BUDGET,"HOLD_BYTE_BUDGET")
    with tempfile.TemporaryDirectory(dir=root) as td:
        tmp=Path(td)/DEST
        tmp.mkdir()
        for row in manifest["generations"]:
            n=row["generation"]+".zip"
            shutil.copyfile(download/n,tmp/n)
        require(verify(tmp)==manifest,"COPY_VERIFY")
        (tmp/"manifest.json").write_bytes(encoded)
        require(not dest.exists(),"IMMUTABLE_RACE")
        os.rename(tmp,dest)
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    if a.verify_only:
        dest=a.root/DEST
        manifest=verify(dest)
        require(read(dest/"manifest.json")==canonical(manifest)+bytes([10]),"MANIFEST_READBACK")
    else:
        require(a.input is not None,"INPUT")
        manifest=stage(a.input,a.root)
    print("NIMB_AKINATOR_CUSTODY="+canonical(manifest).decode(),flush=True)

if __name__=="__main__": main()
