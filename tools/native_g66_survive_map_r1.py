from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path

import torch

from janus_model import train_registry as native
from janus_model.extensions import native_continuity as continuity
from janus_model.extensions import native_portable as portable

REPOSITORY = "Hawkar-usls/Janus-Demiurge"
G66_SHA256 = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
MAX_SOURCE_BYTES = 1_500_000
MAP_STEPS = 16
BATCH_SIZE = 4
SECRETISH = re.compile(r"(?:^|[._-])(env|secret|token|credential|password|private[_-]?key)(?:$|[._-])", re.I)
TOKEN_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{20,}"),
]
EXTENSIONS = {
    ".py", ".md", ".markdown", ".txt", ".yml", ".yaml", ".toml", ".ini",
    ".cfg", ".csv", ".tsv", ".html", ".htm", ".js", ".ts", ".tsx", ".jsx",
    ".css", ".scss", ".sh", ".xml", ".json", ".jsonl", ".ndjson",
}
EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", "runtime", "dist", "build", "site-packages",
}
EXCLUDED_PREFIXES = (
    "janus_model/checkpoints/", "janus_model/state/", "janus_model/receipts/",
    "janus_model/outbox/", "scout_swarm/state/", "demiurge/conductor/state/",
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def scrub(text: str) -> str:
    for pattern in TOKEN_PATTERNS:
        text = pattern.sub("[REDACTED_SECRET]", text)
    return text


def source_corpus(root: Path, cap: int = MAX_SOURCE_BYTES):
    root = root.resolve()
    if not root.is_dir() or root.is_symlink():
        raise ValueError("G66_SURVIVE_SOURCE_ROOT")
    chunks = []
    records = []
    used = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        parts = path.relative_to(root).parts
        if any(part in EXCLUDED_DIRS for part in parts):
            continue
        if rel.startswith(EXCLUDED_PREFIXES) or SECRETISH.search(path.name):
            continue
        if path.suffix.lower() not in EXTENSIONS:
            continue
        raw = path.read_bytes()
        if not raw or len(raw) > 2_000_000:
            continue
        file_sha = digest(raw)
        text = scrub(raw.decode("utf-8", errors="replace"))
        envelope = (
            f'\n<JANUS_MAIN_REPOSITORY_SOURCE path={json.dumps(rel)} '
            f'sha256="{file_sha}" authority="SOURCE_REQUIRES_VERIFICATION">\n'
            f"{text}\n</JANUS_MAIN_REPOSITORY_SOURCE>\n"
        ).encode("utf-8")
        remaining = cap - used
        if remaining <= 0:
            break
        selected = envelope[:remaining]
        chunks.append(selected.decode("utf-8", errors="ignore"))
        records.append({
            "path": rel,
            "sha256": file_sha,
            "source_bytes": len(raw),
            "selected_envelope_bytes": len(selected),
        })
        used += len(selected)
        if used >= cap:
            break
    text = "".join(chunks)
    if used < 50_000:
        raise ValueError("G66_SURVIVE_MAIN_REPO_CORPUS_TOO_SMALL")
    manifest = {
        "schema": "janus.native.g66.main_repo_protection_source.r1",
        "repository": REPOSITORY,
        "source_bytes": used,
        "record_count": len(records),
        "records": records,
        "source_records_sha256": digest(portable.canonical(records)),
        "source_text_sha256": digest(text.encode("utf-8")),
        "source_scope": "MAIN_REPOSITORY_ONLY__REAL_TRACKED_SOURCE_TEXT",
        "training_updates": 0,
        "authority": False,
    }
    return text, manifest


def normalized(values):
    result = {}
    for name, value in values.items():
        mean = float(value.mean())
        result[name] = (value / mean).clamp(max=10.0) if mean > 0 else torch.zeros_like(value)
    return result


def write_map(path: Path, kind: str, values: dict, identity: dict):
    tree, raw = portable.pack(values)
    manifest = portable.seal({
        "schema": "janus.native.g66.survive.map.r1",
        "kind": kind,
        "identity": identity,
        "tree": tree,
        "payload_sha256": portable.digest(raw),
        "payload_bytes": len(raw),
    })
    wrapper = portable.canonical({
        "manifest": manifest,
        "payload": base64.b64encode(raw).decode("ascii"),
    }) + b"\n"
    packed = gzip.compress(wrapper, compresslevel=6, mtime=0)
    path.write_bytes(packed)
    return {
        "archive_sha256": digest(packed),
        "manifest_sha256": manifest["sha256"],
        "payload_sha256": manifest["payload_sha256"],
        "payload_bytes": len(raw),
    }


def verify_map(path: Path, kind: str, identity: dict, expected: dict):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 10_000_000:
        raise ValueError("G66_SURVIVE_MAP_FILE_BOUND")
    packed = path.read_bytes()
    if digest(packed) != expected["archive_sha256"]:
        raise ValueError("G66_SURVIVE_MAP_ARCHIVE_HASH")
    wrapper = json.loads(gzip.decompress(packed))
    manifest = wrapper.get("manifest")
    if (not portable.verify(manifest)
            or manifest.get("schema") != "janus.native.g66.survive.map.r1"
            or manifest.get("kind") != kind
            or manifest.get("identity") != identity):
        raise ValueError("G66_SURVIVE_MAP_IDENTITY")
    raw = base64.b64decode(wrapper["payload"], validate=True)
    if (len(raw) != manifest["payload_bytes"]
            or len(raw) != expected["payload_bytes"]
            or portable.digest(raw) != manifest["payload_sha256"]
            or manifest["payload_sha256"] != expected["payload_sha256"]
            or manifest["sha256"] != expected["manifest_sha256"]):
        raise ValueError("G66_SURVIVE_MAP_PAYLOAD")
    return portable.unpack(manifest["tree"], raw)


def build(source_root: Path, output: Path, source_head: str):
    if os.environ.get("GITHUB_REPOSITORY") not in (None, REPOSITORY):
        raise ValueError("G66_SURVIVE_WRONG_REPOSITORY")
    if not re.fullmatch(r"[0-9a-f]{40}", source_head):
        raise ValueError("G66_SURVIVE_SOURCE_HEAD")
    if output.exists():
        raise ValueError("G66_SURVIVE_OUTPUT_ALREADY_EXISTS")

    continuity.configure()
    source_text, source_manifest = source_corpus(source_root)
    source_head_manifest = {
        **source_manifest,
        "source_head": source_head,
        "parent_checkpoint_sha256": G66_SHA256,
    }
    source_sha = digest(portable.canonical(source_head_manifest))
    output.mkdir(parents=True)
    (output / "source-manifest.json").write_text(
        json.dumps(source_head_manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    checkpoint = Path("janus_model/checkpoints/promoted.pt")
    model_sha = native.sha256_file(checkpoint)
    if model_sha != G66_SHA256:
        raise ValueError("G66_SURVIVE_PARENT_CHECKPOINT_CHANGED")
    model, _ = native.load_checkpoint(checkpoint, expected_sha256=G66_SHA256)
    model.eval()
    params = list(model.named_parameters())
    if not params:
        raise ValueError("G66_SURVIVE_NO_PARAMETERS")
    names = [name for name, _ in params]
    fisher = {name: torch.zeros_like(param, dtype=torch.float64) for name, param in params}
    mas = {name: torch.zeros_like(param, dtype=torch.float64) for name, param in params}
    generator_seed = int(source_sha[:8], 16) or 1
    generator = torch.Generator().manual_seed(generator_seed)

    with tempfile.TemporaryDirectory(prefix="g66-survive-") as temp:
        corpus_path = Path(temp) / "main-repository-source.txt"
        corpus_path.write_text(source_text, encoding="utf-8")
        stream = native.tokens(corpus_path)
        if stream.numel() <= model.config.context_length + 2:
            raise ValueError("G66_SURVIVE_TOKEN_STREAM_TOO_SMALL")
        with torch.random.fork_rng(devices=[]):
            for _ in range(MAP_STEPS):
                x, y = native.batch_from(stream, BATCH_SIZE, model.config.context_length, generator)
                logits, loss = model(x, y)
                grads = torch.autograd.grad(loss, [param for _, param in params], allow_unused=False)
                for (name, _), grad in zip(params, grads, strict=True):
                    fisher[name].add_(grad.detach().double().square())
                logits, _ = model(x, y)
                mas_objective = logits.float().square().mean()
                mas_grads = torch.autograd.grad(
                    mas_objective, [param for _, param in params], allow_unused=False
                )
                for (name, _), grad in zip(params, mas_grads, strict=True):
                    mas[name].add_(grad.detach().double().abs())

    fisher = {k: v / MAP_STEPS for k, v in fisher.items()}
    mas = {k: v / MAP_STEPS for k, v in mas.items()}
    if any(not torch.isfinite(v).all().item() or (v < 0).any().item()
           for group in (fisher, mas) for v in group.values()):
        raise ValueError("G66_SURVIVE_MAP_NONFINITE")
    fisher_n = normalized(fisher)
    mas_n = normalized(mas)
    combined = {k: (fisher_n[k] + mas_n[k]) * 0.5 for k in names}
    anchor = {name: param.detach().clone() for name, param in params}
    identity = {
        "parent_checkpoint_sha256": G66_SHA256,
        "repository": REPOSITORY,
        "source_head": source_head,
        "source_manifest_sha256": source_sha,
        "algorithm": "DIAGONAL_FISHER_AND_MAS__REAL_MAIN_REPOSITORY_TEXT",
        "map_steps": MAP_STEPS,
        "batch_size": BATCH_SIZE,
        "context_length": model.config.context_length,
        "parameter_count": sum(p.numel() for _, p in params),
        "runtime": continuity.fingerprint(),
    }
    maps_dir = output / "maps"
    maps_dir.mkdir()
    values = {"fisher": fisher, "mas": mas, "combined": combined, "anchor": anchor}
    records = {}
    for kind, tensors in values.items():
        records[kind] = write_map(maps_dir / (kind + ".json.gz"), kind, tensors, identity)
    capsule = portable.seal({
        "schema": "janus.native.g66.survive.protection.capsule.r1",
        "identity": identity,
        "parameter_schema": {
            name: {"shape": list(param.shape), "dtype": str(param.dtype)}
            for name, param in params
        },
        "maps": records,
        "source": source_head_manifest,
        "map_steps": MAP_STEPS,
        "batch_size": BATCH_SIZE,
        "gradient_updates": 0,
        "training_started": False,
        "authority": False,
        "production_promotion": False,
    })
    (output / "capsule.json").write_text(
        json.dumps(capsule, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    decoded = {
        kind: verify_map(maps_dir / (kind + ".json.gz"), kind, identity, records[kind])
        for kind in values
    }
    if (set(decoded["anchor"]) != set(anchor)
            or any(not torch.equal(decoded["anchor"][k], anchor[k]) for k in anchor)):
        raise ValueError("G66_SURVIVE_ANCHOR_ROUNDTRIP")
    for kind in ("fisher", "mas", "combined"):
        if set(decoded[kind]) != set(anchor):
            raise ValueError("G66_SURVIVE_PARAMETER_COVERAGE")
        if any(v.dtype != torch.float64 or not torch.isfinite(v).all().item()
               for v in decoded[kind].values()):
            raise ValueError("G66_SURVIVE_MAP_SCHEMA")
    expected_combined = {
        k: (normalized(decoded["fisher"])[k] + normalized(decoded["mas"])[k]) * 0.5
        for k in names
    }
    if any(not torch.equal(decoded["combined"][k], expected_combined[k]) for k in names):
        raise ValueError("G66_SURVIVE_COMBINED_MAP")
    receipt = portable.seal({
        "schema": "janus.native.g66.survive.protection.receipt.r1",
        "parent_checkpoint_sha256": G66_SHA256,
        "capsule_sha256": capsule["sha256"],
        "source_head": source_head,
        "source_manifest_sha256": source_sha,
        "source_repository": REPOSITORY,
        "source_records": source_manifest["record_count"],
        "source_bytes": source_manifest["source_bytes"],
        "parameter_tensors": len(params),
        "map_steps": MAP_STEPS,
        "map_roundtrip": "EXACT",
        "gradient_updates": 0,
        "training_started": False,
        "authority": False,
        "production_promotion": False,
    })
    (output / "receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-head", required=True)
    args = parser.parse_args()
    result = build(args.source_root, args.out, args.source_head)
    print("G66_SURVIVE_MAP_RECEIPT=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
