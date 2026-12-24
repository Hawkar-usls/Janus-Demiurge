"""Read-only adapter: existing Desert Rose R1.2 receipt -> bounded R1.3 handoff."""
import argparse
import hashlib
import json
from pathlib import Path
from tools.desert_rose_context_spine_r13 import build, ALLOWED_REPOS

def adapt(rose, main_sha):
    if rose.get("schema") != "janus.desert_rose.homeostasis.v1" or rose.get("authority_delta") != 0 or rose.get("write_count") != 0 or rose.get("external_ai_calls") != 0:
        raise ValueError("INVALID_DESERT_ROSE_SOURCE")
    manifest = rose.get("manifest_sha")
    if not isinstance(manifest, str) or len(manifest) != 40:
        raise ValueError("INVALID_MANIFEST")
    rows = rose.get("repositories")
    if not isinstance(rows, list):
        raise ValueError("MISSING_REPOSITORIES")
    records = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("INVALID_REPOSITORY")
        repo, sha = row.get("repository"), row.get("head_sha")
        if repo not in ALLOWED_REPOS:
            continue
        if not isinstance(sha, str) or len(sha) != 40:
            raise ValueError("INVALID_HEAD")
        # Only fixed-format, source-bound metadata. No untrusted free-text.
        records.append({"kind":"observation","repository":repo,"source":"commit/"+sha,"source_sha":sha,
                        "status":"UNKNOWN","summary":"Desert Rose R1.2 observed exact revision; capability not independently attested"})
    return build({"main_sha":main_sha,"context_manifest_sha":manifest,"generation":66,"records":records})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rose",required=True)
    p.add_argument("--main-sha",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    source=Path(args.rose)
    if source.stat().st_size > 1024*1024: raise SystemExit("SOURCE_TOO_LARGE")
    result=adapt(json.loads(source.read_text()),args.main_sha)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("DESERT_ROSE_R13_HANDOFF="+result["sha256"])
if __name__=="__main__":main()
