"""Read-only independent verification from a trusted main event.

The PR is never checked out or executed. The existing exact source
reobservation verifier performs all producer, provenance, payload and
staleness checks. No authority to admit training or merge is granted.
"""
import json
import os
from pathlib import Path

from tools import nimb_intake_reconciliation as r

REQUEST = "tools/nimb_intake_verify_request.json"


def bind_pr(request, pr):
    r.need(set(request) == {"pr", "head", "producer"}
           and type(request["pr"]) is int and request["pr"] > 0
           and isinstance(request["head"], str) and r.n.SHA.fullmatch(request["head"])
           and isinstance(request["producer"], str) and r.n.ID.fullmatch(request["producer"]),
           "TRUSTED_REQUEST")
    head, base = pr.get("head") or {}, pr.get("base") or {}
    r.need(pr.get("number") == request["pr"] and pr.get("state") == "open"
           and pr.get("draft") is False
           and (head.get("repo") or {}).get("full_name") == r.n.REPO
           and (base.get("repo") or {}).get("full_name") == r.n.REPO
           and base.get("ref") == "main"
           and head.get("ref") == r.REF.removeprefix("refs/heads/") + request["producer"] + "-1"
           and head.get("sha") == request["head"], "TRUSTED_PR_BINDING")


def main():
    r.need(os.environ.get("GITHUB_ACTIONS") == "true"
           and os.environ.get("GITHUB_REPOSITORY") == r.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
           and os.environ.get("GITHUB_EVENT_NAME") in ("push", "workflow_dispatch")
           and os.environ.get("GITHUB_WORKFLOW_REF") ==
               r.n.REPO + "/.github/workflows/nimb-intake-verify-main.yml@refs/heads/main",
           "TRUSTED_MAIN_SCOPE")
    base = r.n.out("rev-parse", "HEAD")
    r.need(base == os.environ.get("GITHUB_SHA") == r.admission.current_main(),
           "TRUSTED_MAIN_FRESHNESS")
    request = json.loads(Path(REQUEST).read_bytes(), object_pairs_hook=r.att.pairs)
    r.need(type(request) is dict and type(request.get("pr")) is int
           and request["pr"] > 0, "TRUSTED_REQUEST")
    endpoint = "pulls/" + str(request["pr"])
    bind_pr(request, r.admission.api(endpoint))
    r.verify(request["head"], request["producer"])
    bind_pr(request, r.admission.api(endpoint))
    r.need(r.admission.current_main() == base, "TRUSTED_MAIN_RACE")
    print("NIMB_TRUSTED_MAIN_PR_VERIFIED", request["pr"], request["head"],
          "training_authority=false", flush=True)


if __name__ == "__main__":
    main()
