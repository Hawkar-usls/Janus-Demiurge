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
    a.need(a.n.SHA.fullmatch(pr["head"]["sha"])
           and a.n.SHA.fullmatch(pr["merge_commit_sha"])
           and a.n.SHA.fullmatch(main)
           and pr["base"]["ref"] == "main"
           and pr["base"]["repo"]["full_name"] == a.n.REPO
           and pr["head"]["repo"]["full_name"] == a.n.REPO, "READBACK_IDENTITY")
    a.need(merge_tree_sha == main, "READBACK_MAIN_MOVED")
    allowed = set(a.n.SCOPES["research-spine"])
    a.need(set(changed_paths) == allowed and len(changed_paths) == len(allowed),
           "READBACK_SCOPE")
    return {"status": "POSTMERGE_READBACK_OBSERVED_NO_PROMOTION",
            "pr": pr["number"], "main_sha": main, "head_sha": pr["head"]["sha"],
            "merge_sha": pr["merge_commit_sha"], "source_run": run,
            "source_attempt": attempt, "main_admitted": False,
            "promotion_authority": False}

def discover_readback(run, attempt):
    """Discovery only from exact successful canonical push CI, not PR inputs."""
    ci = a.ci_run(run, attempt, "push")
    merge = ci["head_sha"]
    candidates = a.pages("commits/" + merge + "/pulls")
    matches = [p for p in candidates if p.get("state") == "closed"
               and p.get("merged_at") and p.get("merge_commit_sha") == merge
               and ((p.get("base") or {}).get("repo") or {}).get("full_name") == a.n.REPO
               and (p.get("base") or {}).get("ref") == "main"
               and str((p.get("head") or {}).get("ref", "")).startswith(
                   "janus/nimb-review/research-spine/")]
    if not matches:
        return None
    a.need(len(matches) == 1, "READBACK_CI_MERGE_AMBIGUOUS")
    return str(matches[0]["number"]), merge

def main():
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main",
           "READBACK_TRUSTED_MAIN_ONLY")
    current = a.current_main()
    a.need(os.environ.get("GITHUB_SHA") == current
           and a.n.out("rev-parse", "HEAD") == current, "READBACK_VERIFIER_MOVED")
    expected_merge = None
    event = os.environ.get("GITHUB_EVENT_NAME")
    if event == "workflow_run":
        a.need(len(sys.argv) == 4 and sys.argv[1] == "--ci", "READBACK_CI_ARGS")
        found = discover_readback(sys.argv[2], sys.argv[3])
        if found is None:
            print("NIMB_SOLO_READBACK_NO_RESEARCH_SPINE_MERGE")
            return
        number, expected_merge = found
    else:
        a.need(event == "workflow_dispatch" and len(sys.argv) == 2, "READBACK_PR_REQUIRED")
        number = sys.argv[1]
    a.need(a.n.ID.fullmatch(number), "READBACK_PR_ID")
    pr = a.api("pulls/" + number)
    a.need(expected_merge is None or pr.get("merge_commit_sha") == expected_merge,
           "READBACK_CI_MERGE_MOVED")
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
    if a.approved(pr, a.pages("pulls/" + number + "/reviews")):
        authorization = {"kind": "independent-human-review"}
    else:
        from tools import nimb_solo_publication as publication
        authorization = publication.admitted_after_merge(pr, row, current)
    latest = a.api("pulls/" + number)
    a.need(latest.get("head", {}).get("sha") == pr["head"]["sha"]
           and latest.get("merge_commit_sha") == pr["merge_commit_sha"]
           and latest.get("state") == pr["state"] and latest.get("merged") is True,
           "READBACK_PR_MOVED")
    result = observe(latest, current, merge_tree_sha=a.current_main(),
                     changed_paths=changed, source_verified=True)
    result.update({"source_sha": row["source_sha"], "source_tree_sha": row["tree_sha"],
                   "verifier_sha": current, "publication_verification": authorization})
    print("NIMB_SOLO_READBACK " + json.dumps(result, sort_keys=True))

if __name__ == "__main__":
    main()
