"""Read-only G68 historical ZIP inventory. Never trains, evaluates sealed tasks or promotes."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

EXPECTED_CANDIDATE = "02fac827d51efabaa5849ed14e37ab67ba982cf3ff8af1588feb70e6d0f5b685"
EXPECTED_FOUNDER = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"


def inspect(archive):
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        required = {"candidate.pt", "generation-receipt.json", "corpus/corpus_manifest.json"}
        if not required <= names:
            return {"status": "HOLD", "reasons": ["REQUIRED_ARTIFACT_FILES_MISSING"]}
        receipt = json.loads(z.read("generation-receipt.json"))
        manifest = json.loads(z.read("corpus/corpus_manifest.json"))
        actual = hashlib.sha256(z.read("candidate.pt")).hexdigest()
        reasons = []
        if actual != EXPECTED_CANDIDATE or receipt.get("candidate_sha256") != actual:
            reasons.append("CANDIDATE_BYTES_MISMATCH")
        if receipt.get("founder_sha256") != EXPECTED_FOUNDER:
            reasons.append("FOUNDER_IDENTITY_MISMATCH")
        if not isinstance(manifest.get("records"), list) or not manifest.get("source_commit"):
            reasons.append("CORPUS_PROVENANCE_INCOMPLETE")
        if "corpus/train.txt" not in names:
            reasons.append("TRAINING_CORPUS_BYTES_NOT_ARCHIVED")
        if not any("trace" in n.lower() for n in names):
            reasons.append("BATCH_TRACE_NOT_ARCHIVED")
        if not any("survive-maat" in n.lower() for n in names):
            reasons.append("INDEPENDENT_EXAM_RECEIPT_NOT_ARCHIVED")
        return {"schema": "janus.g68.historical_zip_inventory.r1",
                "status": "HOLD", "reasons": reasons,
                "candidate_sha256": actual,
                "founder_sha256": receipt.get("founder_sha256"),
                "source_repository": manifest.get("source_repository"),
                "source_commit": manifest.get("source_commit"),
                "training_corpus_claim_sha256": receipt.get("training_corpus_sha256"),
                "files": sorted(names), "training_authorized": False,
                "production_promotion": False, "new_scheduler": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    try:
        result = inspect(args.artifact)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError, TypeError) as exc:
        result = {"status": "HOLD", "reasons": ["INVALID_ARTIFACT:" + type(exc).__name__],
                  "training_authorized": False, "production_promotion": False,
                  "new_scheduler": False}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
