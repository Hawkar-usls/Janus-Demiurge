"""Build a lossless, integrity-bound registry candidate from an original receipt.

This creates a candidate JSON; it does not attest independent verification,
authorize training, or claim that the candidate was published to Meta Registry.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path


def build(original: bytes, *, source_repo: str, run_id: str, run_attempt: str, artifact_name: str) -> dict:
    if not original or len(original) > 786432:
        raise ValueError("ORIGINAL_BYTES_MISSING_OR_OVERSIZE")
    if not source_repo or not run_id.isdigit() or not run_attempt.isdigit() or not artifact_name:
        raise ValueError("INVALID_SOURCE_IDENTITY")
    try:
        state = json.loads(original)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("INVALID_ORIGINAL_JSON") from exc
    if not isinstance(state, dict):
        raise ValueError("INVALID_ORIGINAL_OBJECT")
    for key, expected in (("repository", source_repo), ("run_id", run_id), ("run_attempt", run_attempt)):
        if key in state and str(state[key]) != expected:
            raise ValueError("SOURCE_IDENTITY_MISMATCH_" + key)
    return {
        "schema": "janus.conductor.registry_receipt.v1",
        "status": "ORIGINAL_BYTES_PRESERVED_NOT_INDEPENDENTLY_ATTESTED",
        "source": {"repository": source_repo, "run_id": run_id,
                   "run_attempt": run_attempt, "artifact_name": artifact_name},
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "identity_basis": "WORKFLOW_CONTEXT_AND_ORIGINAL_BYTES",
        "original_size_bytes": len(original),
        "original_base64": base64.b64encode(original).decode("ascii"),
        "authority": "ARCHIVE_CANDIDATE_ONLY",
        "training_admission": "HOLD_PENDING_SOURCE_AND_EXAM_ISOLATION",
        "independent_maat": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original")
    p.add_argument("output")
    p.add_argument("--source-repo", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--run-attempt", required=True)
    p.add_argument("--artifact-name", required=True)
    args = p.parse_args()
    result = build(Path(args.original).read_bytes(), source_repo=args.source_repo,
                   run_id=args.run_id, run_attempt=args.run_attempt,
                   artifact_name=args.artifact_name)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
