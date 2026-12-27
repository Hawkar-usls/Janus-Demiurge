"""Bounded source-only live intake independent of SENSE/THINK/VERIFY.

Run the existing collector exactly once. Preserve its original sealed bytes;
only canonical first-attempt observations enter the live projection. A second
trusted read-only Actions run rebuilds the proposal and reobserves every new
canonical attempt. Neither runner executes training, grants review, or merges.
"""
import argparse
import json
import os
import re
from pathlib import Path

from tools import nimb_intake_reconciliation as r

n, a, att, intake = r.n, r.admission, r.att, r.intake
ROOT, CANDIDATE = r.ROOT, r.CANDIDATE
ARCHIVE = r.ARCHIVE + "bounded-live/"
REF = "refs/heads/janus/nimb-bounded-live/"
WORKFLOW = ".github/workflows/nimb-bounded-live-intake.yml"
VERIFY_WORKFLOW = ".github/workflows/nimb-bounded-live-verify.yml"
CODE_WAKE = {WORKFLOW, VERIFY_WORKFLOW, "tools/nimb_bounded_live_intake.py",
             "tools/nimb_r8_targeted_intake.py"}
ROUTING = ("fresh_source_next", "control_probe_cutoff", "control_probe_epoch",
           "control_probe_history", "reverse_control_history", "pagume_probes",
           "fleet_discovery", "direct_fresh_last_probe")


def need(ok, why):
    if not ok:
        raise RuntimeError("NIMB_BOUNDED_LIVE_HOLD:" + why)


def parse(data):
    need(0 < len(data) <= att.MAX_BLOB, "BLOB")
    obj = json.loads(data, object_pairs_hook=att.pairs)
    need(type(obj) is dict, "OBJECT")
    r.check(obj)
    return obj


def rootset(report):
    roots = report["new_roots"]
    need(type(roots) is list and len(roots) <= att.MAX_ROOTS
         and all(type(k) is str and att.HEX.fullmatch(k) for k in roots)
         and len(roots) == len(set(roots)), "ROOT_SET")
    return set(roots)


def canonical(obj):
    ident = obj["identity"]
    return ident.get("repository") == n.REPO and type(ident.get("attempt")) is int and ident["attempt"] == 1


def queue_refs(objects):
    active = sorted(objects, key=lambda k: (intake.event_time(
        objects[k]["run_metadata"]["created_at"]), k), reverse=True)[:intake.LIMIT]
    return [{"root": k, "receipt_sha256": objects[k]["sha256"],
             "tasks": len(objects[k]["tasks"]), "repository": objects[k]["identity"]["repository"],
             "run": objects[k]["identity"]["run"]} for k in sorted(active)]


def bundle(base, producer, prior, objects, source_bytes, raw_candidates):
    """Pure deterministic projection. Excluded custody is archived, not admitted."""
    source = parse(source_bytes)
    need(n.SHA.fullmatch(base) and n.ID.fullmatch(producer)
         and source["schema"] == prior["schema"] == "janus.live_experience.intake.r1"
         and source["run"] == producer and source["attempt"] == "1"
         and all(source.get(k) is False and prior.get(k) is False
                 for k in ("authority", "training_admitted", "independent_exam"))
         and all(source.get(k) == 0 for k in ("gradient_updates_new", "complete_cycles_credited", "gs_delta")),
         "SOURCE_SCOPE")
    need(rootset(source) == set(raw_candidates) and not set(objects).intersection(raw_candidates),
         "APPEND_ONLY")
    folder = ARCHIVE + producer + "-1/"
    files = {folder + "source.json": source_bytes}
    all_observed, admitted = dict(objects), dict(objects)
    roots, custody = [], []
    for root, data in sorted(raw_candidates.items()):
        obj = parse(data)
        intake.validate_candidate(obj, root)
        need(type(obj["identity"]["run"]) is int and 0 < obj["identity"]["run"] < int(producer)
             and obj.get("novelty_verified") is False and obj.get("gs_delta") == 0,
             "OBSERVATION_SCOPE")
        files[folder + "candidates/" + root + ".json"] = data
        all_observed[root] = obj
        if canonical(obj):
            admitted[root] = obj
            files[CANDIDATE + root + ".json"] = data
            roots.append(root)
        else:
            custody.append({"root": root, "receipt": obj["sha256"],
                            "independently_attested": False,
                            "reason": "NONCANONICAL_OR_RETRY_ARCHIVE_ONLY"})
    refs = queue_refs(all_observed)
    need(source["roots"] == refs and source["candidate_groups"] == len(refs)
         and source["candidate_tasks"] == sum(x["tasks"] for x in refs)
         and source["archived_candidate_groups"] == len(all_observed), "COLLECTOR_QUEUE_BIND")
    if not roots:
        return {}, None
    proof = {"source_run": producer, "original_report": source["sha256"],
             "canonical_roots": roots, "archive_only": custody,
             "scope": "RAW_CANDIDATE_CUSTODY__NO_TRAINING_DECISION"}
    report = r.projection(admitted, prior, [proof], roots, [], producer)
    # Preserve the normal collector's bounded routing cursor, not its data
    # authority; live roots/counts are independently reconstructed above.
    report = r.check(report)
    for key in ROUTING:
        if key in source:
            report[key] = source[key]
    report = r.seal(report)
    manifest = r.seal({"schema": "janus.nimb.bounded_live_intake.r1", "base": base,
        "producer": producer, "source_report": source["sha256"], "queue": report["sha256"],
        "new_canonical_roots": roots, "archive_only": custody, "authority": False,
        "training_admitted": False, "independent_exam": False, "promotion_authority": False})
    files[ROOT + "latest.json"] = r.encoded(report)
    files[ROOT + producer + "-1.json"] = r.encoded(report)
    files[folder + "manifest.json"] = r.encoded(manifest)
    need(sum(map(len, files.values())) <= r.MAX_ARCHIVE_BYTES and len(files) <= 150, "BUDGET")
    return files, manifest


def load_base(base):
    prior = parse(r.raw(base, ROOT + "latest.json"))
    objects = {}
    for p in n.git("ls-tree", "-r", "--name-only", "-z", base, "--", CANDIDATE).stdout.split(b"\0"):
        if not p:
            continue
        path = p.decode()
        match = re.fullmatch(re.escape(CANDIDATE) + r"([0-9a-f]{64})\.json", path)
        need(match is not None, "BASE_PATH")
        root = match[1]
        obj = parse(r.raw(base, path))
        intake.validate_candidate(obj, root)
        objects[root] = obj
    for ref in prior["roots"]:
        obj = objects.get(ref["root"])
        need(obj is not None and obj["sha256"] == ref["receipt_sha256"]
             and len(obj["tasks"]) == ref["tasks"], "BASE_QUEUE")
    return prior, objects


def safe_path(name):
    p = Path(name)
    need(not p.is_symlink() and all(not x.is_symlink() for x in p.parents)
         and p.resolve().is_relative_to(Path.cwd().resolve()), "WORKTREE_PATH")
    return p


def scope(event, workflow):
    need(os.environ.get("GITHUB_ACTIONS") == "true"
         and os.environ.get("GITHUB_REPOSITORY") == n.REPO
         and os.environ.get("GITHUB_REF") == "refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
         and os.environ.get("GITHUB_EVENT_NAME") in event
         and os.environ.get("GITHUB_WORKFLOW_REF") == n.REPO + "/" + workflow + "@refs/heads/main",
         "WORKFLOW_SCOPE")


def previous_target(base, prior):
    """Read the exact committed raw report referenced by the latest queue."""
    run = prior["run"]
    if type(run) is not str or not n.ID.fullmatch(run):
        return None, None
    folder = ARCHIVE + run + "-1/"
    if not n.git("ls-tree", base, "--", folder + "manifest.json").stdout:
        return None, None
    manifest = parse(r.raw(base, folder + "manifest.json"))
    source = parse(r.raw(base, folder + "source.json"))
    need(manifest["producer"] == source["run"] == run
         and manifest["queue"] == prior["sha256"]
         and manifest["source_report"] == source["sha256"]
         and all(v.get(k) is False for v in (manifest, source)
                 for k in ("authority", "training_admitted", "independent_exam")),
         "COMMITTED_SOURCE_BIND")
    proofs = source.get("source_proofs", [])
    proof = proofs[0] if len(proofs) == 1 else None
    if not isinstance(proof, dict) or proof.get("scope") != "EXACT_R8_SOURCE_ROUTING_ONLY":
        return manifest, None
    return manifest, proof


def progress_needed(proof):
    """A finite automatic wake only after a strictly decreasing unmet bound."""
    if not proof or proof.get("scope") != "EXACT_R8_SOURCE_ROUTING_ONLY":
        return False
    if any(proof.get(k) is not False for k in
           ("authority", "training_admitted", "independent_exam")):
        return False
    try:
        before, after = proof["before"], proof["after"]
        old, new = before["failure"]["at_least_missing"], after["failure"]["at_least_missing"]
        old_s, new_s = before["success"]["at_least_missing"], after["success"]["at_least_missing"]
        return (all(type(x) is int for x in (old, new, old_s, new_s))
                and 0 < new < old <= 6 and 0 <= new_s <= old_s
                and after["matched_workflows"] >= before["matched_workflows"])
    except (KeyError, TypeError):
        return False


def wake_mode(parent, changed, prior, manifest, proof):
    """No automatic data wake for no progress, unrelated paths or stale queue."""
    manifests = {p for p in changed if p.startswith(ARCHIVE) and p.endswith("/manifest.json")}
    if changed & CODE_WAKE:
        return "hold" if manifests else "code"
    if not manifest or not progress_needed(proof):
        return "hold"
    run = prior["run"]
    if not n.ID.fullmatch(run):
        return "hold"
    folder = ARCHIVE + run + "-1/"
    roots = manifest["new_canonical_roots"]
    if (manifest["base"] != parent or manifest["producer"] != run
            or manifest["queue"] != prior["sha256"] or manifest["archive_only"]
            or not roots or sorted(roots) != sorted(prior["new_roots"])):
        return "hold"
    expected = {ROOT + "latest.json", ROOT + run + "-1.json",
                folder + "manifest.json", folder + "source.json"}
    for root in roots:
        if not att.HEX.fullmatch(root):
            return "hold"
        expected.update((CANDIDATE + root + ".json", folder + "candidates/" + root + ".json"))
    return "data" if changed == expected else "hold"


def stage():
    scope(("push", "workflow_dispatch"), WORKFLOW)
    base, producer = n.out("rev-parse", "HEAD"), os.environ["GITHUB_RUN_ID"]
    need(base == os.environ.get("GITHUB_SHA") == a.current_main(), "STALE_BASE")
    prior, objects = load_base(base)
    manifest, previous = previous_target(base, prior)
    mode = "manual"
    if os.environ["GITHUB_EVENT_NAME"] == "push":
        parent = n.out("rev-parse", "HEAD^")
        mode = wake_mode(parent, a.paths(parent, base), prior, manifest, previous)
    if mode == "hold":
        print("NIMB_BOUNDED_LIVE_WAKE_HOLD_NO_PROGRESS_OR_SCOPE", flush=True)
        print("NIMB_BOUNDED_LIVE_NO_NEW_CANONICAL_ROOTS", flush=True)
        return
    # R8 source-only deficit routing within existing read allowances. If no
    # unresolved R8 count target exists, retain the ordinary bounded collector.
    from tools import nimb_r8_targeted_intake as targeted
    selected = targeted.collect(prior, objects, producer, previous=previous)
    if selected is None and mode == "data":
        # Counts already met, or the independent R8 plan exists: never turn
        # an automatic targeted continuation into an unrelated collection.
        print("NIMB_BOUNDED_LIVE_NO_NEW_CANONICAL_ROOTS", flush=True)
        return
    if selected is None:
        intake.main()
        original_path = ROOT + producer + "-1.json"
        source_bytes = safe_path(original_path).read_bytes()
        report = parse(source_bytes)
        need(safe_path(ROOT + "latest.json").read_bytes() == source_bytes, "SOURCE_LATEST")
        raw_candidates = {k: safe_path(CANDIDATE + k + ".json").read_bytes() for k in rootset(report)}
        # Remove only newly collected files in the ephemeral checkout.
        for root in raw_candidates:
            safe_path(CANDIDATE + root + ".json").unlink()
        safe_path(original_path).unlink()
    else:
        source_bytes, raw_candidates = selected
    files, manifest = bundle(base, producer, prior, objects, source_bytes, raw_candidates)
    need(set(n.git("diff", "--name-only", "-z", base).stdout.decode().split("\0")) <= {"", ROOT + "latest.json"},
         "COLLECTOR_TRACKED_SCOPE")
    if manifest is None:
        print("NIMB_BOUNDED_LIVE_NO_NEW_CANONICAL_ROOTS", flush=True)
        return
    need(a.current_main() == base, "MAIN_MOVED")
    for path, data in files.items():
        p = safe_path(path)
        need(not p.exists() or path == ROOT + "latest.json", "IMMUTABLE_PATH")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    n.git("add", "-f", "--", *sorted(files))
    n.git("-c", "user.name=janus-nimb-raw-intake", "-c", "user.email=actions@users.noreply.github.com",
          "commit", "-m", "NIMB: bounded canonical source observation " + producer)
    head = n.out("rev-parse", "HEAD")
    ref = REF + producer + "-1"
    need(a.paths(base, head) == set(files) and a.current_main() == base and n.remote_head(ref) is None,
         "STAGE_SCOPE")
    n.git("push", "--force-with-lease=" + ref + ":", "origin", head + ":" + ref)
    need(n.remote_head(ref) == head, "REF_READBACK")
    print("NIMB_BOUNDED_LIVE_STAGED", json.dumps({"head": head, "manifest": manifest["sha256"],
          "queue": manifest["queue"], "roots": len(manifest["new_canonical_roots"]),
          "ref": ref, "training_authority": False}, sort_keys=True), flush=True)


def stage_marker(producer):
    packet = a.api("actions/runs/" + producer + "/attempts/1/jobs?per_page=100")
    jobs = packet["jobs"]
    need(packet["total_count"] == len(jobs), "JOB_LIST")
    stages = [j for j in jobs if j["name"] == "stage" and j["conclusion"] == "success"]
    need(len(stages) == 1, "STAGE_JOB")
    log = a.download_job_log(str(stages[0]["id"]))
    rows = [json.loads(m[1], object_pairs_hook=att.pairs) for line in log.splitlines()
            if (m := re.fullmatch(r"(?:\S+ )?NIMB_BOUNDED_LIVE_STAGED (\{.*\})", line))]
    if not rows:
        need(any(re.fullmatch(r"(?:\S+ )?NIMB_BOUNDED_LIVE_NO_NEW_CANONICAL_ROOTS", s)
                 for s in log.splitlines()), "MISSING_STAGE_MARKER")
        return None
    need(len(rows) == 1, "AMBIGUOUS_STAGE_MARKER")
    return rows[0]


def verify(producer):
    scope(("workflow_run",), VERIFY_WORKFLOW)
    need(n.ID.fullmatch(producer) and int(producer) < int(os.environ["GITHUB_RUN_ID"]), "PRODUCER_ID")
    data = a.api("actions/runs/" + producer)
    need(str(data.get("id")) == producer and data.get("run_attempt") == 1
         and data.get("status") == "completed" and data.get("conclusion") == "success"
         and data.get("path") == WORKFLOW and data.get("head_branch") == "main"
         and data.get("event") in ("push", "workflow_dispatch")
         and (data.get("repository") or {}).get("full_name") == n.REPO
         and (data.get("head_repository") or {}).get("full_name") == n.REPO, "PRODUCER_SCOPE")
    marker = stage_marker(producer)
    if marker is None:
        print("NIMB_BOUNDED_LIVE_HOLD_NO_NEW_CANONICAL_ROOTS", flush=True)
        return
    base, main = data["head_sha"], a.current_main()
    head, ref = marker["head"], REF + producer + "-1"
    need(n.SHA.fullmatch(head) and marker["ref"] == ref and marker["training_authority"] is False
         and a.ancestor(base, main), "STAGE_MARKER")
    n.git("fetch", "--no-tags", "origin", ref)
    need(n.out("rev-parse", "FETCH_HEAD") == n.remote_head(ref) == head
         and n.out("rev-list", "--parents", "-n", "1", head).split() == [head, base], "EXACT_HEAD")
    folder = ARCHIVE + producer + "-1/"
    source = r.raw(head, folder + "source.json")
    raws = {k: r.raw(head, folder + "candidates/" + k + ".json") for k in rootset(parse(source))}
    prior, objects = load_base(base)
    files, manifest = bundle(base, producer, prior, objects, source, raws)
    need(manifest is not None and marker["manifest"] == manifest["sha256"]
         and marker["queue"] == manifest["queue"] and marker["roots"] == len(manifest["new_canonical_roots"])
         and a.paths(base, head) == set(files), "EXACT_SCOPE")
    for path, value in files.items():
        need(r.raw(head, path) == value and a.entry(base, path) == a.entry(main, path), "EXACT_PAYLOAD_OR_STALE")
    for root in manifest["new_canonical_roots"]:
        proof = att.candidate(parse(raws[root]), root, lambda path: json.loads(a.gh(path)))
        need(proof["canonical_first_attempt"] is True, "EXACT_CANONICAL")
    need(a.current_main() == main and n.remote_head(ref) == head, "VERIFY_RACE")
    print("NIMB_BOUNDED_LIVE_INDEPENDENT_PASS", head, manifest["sha256"], manifest["queue"],
          "training_authority=false", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("stage")
    v = sub.add_parser("verify")
    v.add_argument("producer")
    args = p.parse_args()
    stage() if args.mode == "stage" else verify(args.producer)
