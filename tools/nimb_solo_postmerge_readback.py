"""Independent read-only NIMB research-spine merged-tree observation.

No merge authorization, review substitution, training, or promotion.
"""
import json
import os
import sys
from tools import nimb_review_admission as a

def observe(pr, main, *, merge_tree_sha, changed_paths, source_verified=False):
    a.need(source_verified, "READBACK_SOURCE_UNVERIFIED")
    a.need(pr.get("merged") is True and pr.get("state") == "closed",
           "READBACK_NOT_MERGED")
    original, lane, run, attempt, transport = a.review_identity(pr["head"]["ref"])
    a.need(lane == "research-spine" and not transport, "READBACK_LANE")
    a.need(pr["head"]["sha"] and pr["merge_commit_sha"], "READBACK_IDENTITY")
    a.need(merge_tree_sha == main, "READBACK_MAIN_MOVED")
    allowed = set(a.n.SCOPES["research-spine"])
    a.need(set(changed_paths) == allowed and len(changed_paths) == len(allowed),
           "READBACK_SCOPE")
    return {"status": "POSTMERGE_READBACK_OBSERVED_NO_PROMOTION",
            "pr": pr["number"], "main_sha": main, "source_run": run,
            "source_attempt": attempt, "main_admitted": False,
            "promotion_authority": False}

def main():
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main",
           "READBACK_TRUSTED_MAIN_ONLY")
    a.need(len(sys.argv) == 2, "READBACK_PR_REQUIRED")
    # Discovery must not guess which historical PR caused a push.
    a.need(sys.argv[1] != "--discover", "READBACK_EXPLICIT_PR_REQUIRED")
    number = sys.argv[1]
    a.need(a.n.ID.fullmatch(number), "READBACK_PR_ID")
    current = a.current_main()
    pr = a.api("pulls/" + number)
    original, lane, run, attempt, transport = a.review_identity(pr["head"]["ref"])
    a.need(lane == "research-spine" and not transport, "READBACK_LANE")
    row = a.receipts(run, attempt, current).get(original)
    a.need(row is not None, "READBACK_RECEIPT")
    # Existing independent source validator, without invoking human-review
    # requirement or the learning wake/dispatch side effects.
    changed = a.validate(row, current)
    a.need(pr.get("head", {}).get("sha") == row["proposal_sha"],
           "READBACK_SOURCE_SHA")
    a.merged_readback(row, pr.get("merge_commit_sha") or "", current, changed)
    result = observe(pr, current, merge_tree_sha=a.current_main(),
                     changed_paths=changed, source_verified=True)
    print("NIMB_SOLO_READBACK " + json.dumps(result, sort_keys=True))

if __name__ == "__main__":
    main()
