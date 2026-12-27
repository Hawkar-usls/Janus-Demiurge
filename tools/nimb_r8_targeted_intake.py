"""Targeted R8 source discovery (not admission, training, or exam selection).

Uses the existing exact R8 encoder/aliases/conflict inventory only to identify
families with eligible opposite-outcome controls. Reads real completed first attempts
under the existing combined intake allowance. All reobserved receipts are
preserved, even repeats/conflicts that later cannot enter a cohort.
"""
import subprocess

from tools import nimb_intake_reconciliation as r

i = r.intake
BUDGET = i.READ_LIMIT + i.SUCCESS_READ_LIMIT + i.ARCHIVE_READ_LIMIT
MAX_PROBES = 4
MAX_CAPTURE = 7
MAX_PAGE = 5


def need(ok, why):
    if not ok:
        raise RuntimeError("NIMB_R8_TARGETED_HOLD:" + why)


def previous_probes(proof):
    """Prior committed source-only cursor, not an admission result."""
    if not proof or proof.get("scope") != "EXACT_R8_SOURCE_ROUTING_ONLY":
        return {}
    cursor = proof.get("probe_cursor", proof.get("probes", []))
    if type(cursor) is not list:
        return {}
    out = {}
    for row in cursor[:64]:
        if type(row) is not dict or type(row.get("workflow")) is not str:
            continue
        page = row.get("page", 1)
        if type(page) is int and 1 <= page <= MAX_PAGE:
            out[row["workflow"]] = {"workflow":row["workflow"], "page":page,
                "has_more":row.get("has_more", True) is True,
                "last_run":str(row.get("last_run", "0")) if str(row.get("last_run", "0")).isdigit() else "0"}
    return out


def next_page(cursor, workflow):
    row = cursor.get(workflow)
    if not row or not row["has_more"] or row["page"] >= MAX_PAGE:
        return 1
    return row["page"] + 1


def probe_priority(workflow, preferred, cursor, count):
    return (workflow not in preferred, workflow in cursor,
            int(cursor.get(workflow, {}).get("last_run", "0")), count, workflow)


def unpaired_failure_features(failures, successes):
    """Existing clean failure evidence not yet matched to a distinct success head.

    Counts are for routing only, not cohort admission. Do not synthesize a
    failure or a control and do not access training losses or sealed exams.
    """
    return {workflow:len(set().union(*(fs for _, fs in rows)))
            for workflow, rows in failures.items()
            if not any(f["identity"]["head"] != s["identity"]["head"]
                       for f, _ in rows for s in successes.get(workflow, ()))}


def success_probe_priority(workflow, gains, cursor):
    key = "SUCCESS:" + workflow
    return (-gains[workflow], key in cursor,
            int(cursor.get(key, {}).get("last_run", "0")), workflow)


def task_pairs(obj, fingerprint):
    out = set()
    for task in obj["tasks"]:
        raw = task["input"]
        key = fingerprint(obj["identity"]["workflow"], raw["job"], raw["step"])
        if key is not None:
            out.add((key, task["observed_target"]))
    return out


def packet_pairs(packet, row, fingerprint):
    """Inspect actual attempt job metadata with the same step scope as capture."""
    jobs = packet["jobs"]
    need(type(jobs) is list and packet["total_count"] == len(jobs)
         and 0 < len(jobs) <= 50, "JOB_LIST")
    label, run, wf = row["source_conclusion"], row["run_id"], row["workflow"]
    need(label in ("success", "failure"), "LABEL")
    observed, pairs, count, labels, job_ids = [], set(), 0, set(), set()
    for job in jobs:
        if job["conclusion"] != label:
            continue
        jid, name, steps = job["id"], i.short(job["name"]), job["steps"]
        need(type(jid) is int and jid > 0 and jid not in job_ids
             and job["run_id"] == run and job["status"] == "completed"
             and type(steps) is list and 0 < len(steps) <= 100, "JOB_BIND")
        job_ids.add(jid)
        numbers = set()
        for step in steps:
            outcome = step["conclusion"]
            if outcome not in ("success", "failure"):
                continue
            number, step_name = step["number"], i.short(step["name"])
            need(type(number) is int and number > 0 and number not in numbers
                 and step["status"] == "completed", "STEP_BIND")
            numbers.add(number)
            count += 1
            labels.add(outcome)
            if outcome == label:
                observed.append({"job_id":jid, "job":name, "step":step_name})
            key = fingerprint(wf, name, step_name)
            if key is not None:
                pairs.add((key, outcome))
    need(0 < count <= 256 and bool(observed) and labels ==
         ({"success", "failure"} if label == "failure" else {"success"}), "LABEL_COVERAGE")
    return pairs, observed


def clean_failures(pairs, archive, old):
    return {key for key, label in pairs if label == "failure" and key not in old
            and (key, "success") not in archive and (key, "success") not in pairs}


def signature_capture(pairs, archive, matched, old, *, feature_only, label):
    """Skip only signatures already fully represented by published evidence.

    A new label pair (including an opposite label that creates a conflict)
    ALWAYS requires a complete independent source receipt. A previously
    archived failure can still be new to the fresh matched active set.
    """
    if not feature_only or label != "failure":
        return True
    return bool(pairs - archive or clean_failures(pairs, archive, old) - matched)


def collect(prior, objects, producer, previous=None):
    basis = i.r8_discovery_basis()
    if basis is None or basis["plan_exists"]:
        return None
    from tools import conductor_hereditary_civilization_r1 as g1
    context, cutoff, t = basis["context"], basis["cutoff"], basis["intake"]
    def encode(w, j, s):
        return g1.encode_feature(w, j, s, t, g1.COMPACT_ENCODING)[0]
    def fingerprint(w, j, s):
        ids = encode(w, j, s)
        return g1.lane.digest(ids) if ids is not None and len(ids) <= context else None
    def inventory(values, ctx):
        return g1.canonical_feature_inventory(values, ctx, t, g1.COMPACT_ENCODING)
    def routing(values):
        return i.r8_routing_inventory(values, basis, encode=encode,
            inventory=inventory, digest=g1.lane.digest)
    before = routing(objects)
    if (before["balance_bound"]["matched_workflows"] >= 2
        and all(before["balance_bound"][label]["at_least_missing"] == 0
                for label in ("failure", "success"))):
        # Necessary count bound already met; use ordinary intake for any
        # remaining temporal/partition feasibility rather than claim a pass.
        return None
    canonical, conflicts = inventory(list(objects.values()), context)
    controls = {}
    failures = {}
    covered_heads = set()
    active = sorted(objects, key=lambda k:(i.event_time(objects[k]["run_metadata"]["created_at"]), k),
                    reverse=True)[:i.LIMIT]
    for root in active:
        obj = canonical.get(root)
        if obj is None or root in basis["old_roots"]:
            continue
        ident = obj["identity"]
        if (ident["repository"] != i.DIRECT_REPO or ident["attempt"] != 1
            or (ident["repository"], ident["head"]) in basis["old_heads"]
            or i.event_time(obj["run_metadata"]["created_at"]) <= cutoff
            or obj["run_metadata"]["conclusion"] not in ("success", "failure")):
            continue
        label = obj["run_metadata"]["conclusion"]
        features = set()
        for task in obj["tasks"]:
            if task["observed_target"] != label:
                continue
            row = task["input"]
            ids = encode(ident["workflow"], row["job"], row["step"])
            if ids is None or len(ids) > context:
                continue
            h = g1.lane.digest(ids)
            if h not in basis["old_features"] and h not in conflicts:
                features.add(h)
        if features:
            covered_heads.add(ident["head"])
            if label == "success":
                controls.setdefault(ident["workflow"], []).append(obj)
            else:
                failures.setdefault(ident["workflow"], []).append((obj, features))

    preferred = set(before["preferred_failure_workflows"])
    unlock = unpaired_failure_features(failures, controls)
    bound = before["balance_bound"]
    feature_only = (bound["failure"]["roots"] >= 6 and bound["failure"]["heads"] >= 6
                    and bound["failure"]["features"] < 6 and bound["success"]["at_least_missing"] == 0
                    and bound["matched_workflows"] >= 2 and not unlock)
    # Exclude the oldest MAX_CAPTURE groups from the skip witness: they
    # might leave the active window when the bounded batch is appended.
    stable = set(active[:max(0, i.LIMIT-MAX_CAPTURE)])
    archive_pairs = set().union(*(task_pairs(obj, fingerprint) for obj in canonical.values()))
    witnessed = [(wf, obj, features) for wf, rows in failures.items()
                 for obj, features in rows if obj["root"] in stable]
    stable_floor = min(((i.event_time(objects[k]["run_metadata"]["created_at"]), k)
                        for k in stable), default=None)
    stable_controls = {wf:[(obj["identity"]["head"], task_pairs(obj, fingerprint))
                          for obj in rows if obj["root"] in stable]
                       for wf, rows in controls.items()}
    def represented():
        return {key for wf, obj, features in witnessed
                if any(head != obj["identity"]["head"] and
                       any(label == "success" and h not in basis["old_features"]
                           and (h, "failure") not in archive_pairs for h, label in pairs)
                       for head, pairs in stable_controls.get(wf, ()))
                for key in features if (key, "success") not in archive_pairs}
    matched_features = represented()
    opposite = {"failure":controls, "success":{
        wf:[obj for obj, _ in failures[wf]] for wf in unlock}}
    ledger = i.read(i.SOURCE)
    reads, holds, probes = 0, [], []
    options, seen = {}, dict(objects)
    new = {}
    cursor = previous_probes(previous)

    def get(endpoint):
        nonlocal reads
        need(reads < BUDGET, "READ_BUDGET")
        reads += 1
        return i.gh_read(endpoint)

    def listing(endpoint, workflow=None, size=100, label="failure"):
        key = ("SUCCESS:" + workflow) if label == "success" else (workflow or "CANONICAL_WIDE")
        control_families = opposite[label]
        page = next_page(cursor, key)
        packet = get(endpoint + "&page=" + str(page))
        rows = packet["workflow_runs"]
        total = packet["total_count"]
        need(type(rows) is list and len(rows) <= size and type(total) is int
             and total >= len(rows), "LIST_BOUND")
        proof = i.sha(packet)
        for start in range(0, len(rows), i.DIRECT_LIMIT):
            for row in i.recent_hints({"workflow_runs": rows[start:start+i.DIRECT_LIMIT]},
                                      i.DIRECT_REPO, label, cutoff):
                ident = i.identity(row)
                root = i.sha(ident)
                if (workflow is not None and row["workflow"] != workflow
                    or row["workflow"] not in control_families or root in objects
                    or root in basis["old_roots"] or (i.DIRECT_REPO, row["head"]) in basis["old_heads"]
                    or row["run_id"] >= int(producer)):
                    continue
                eligible = [v for v in control_families[row["workflow"]]
                            if v["identity"]["head"] != row["head"]]
                if eligible:
                    control = min(eligible, key=lambda v:(v["run_metadata"]["created_at"], v["root"]))
                    options.setdefault(root, (row, control, proof))
        item = {"workflow":key, "page":page,
                "has_more":len(rows) == size and total > page * size,
                "last_run":producer, "source_conclusion":label}
        cursor[key] = item
        probes.append({**item, "listing_sha256":proof})

    endpoints = "repos/" + i.DIRECT_REPO + "/actions/"
    try:
        listing(endpoints + "runs?branch=main&status=failure&per_page=100")
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        holds.append({"scope":"wide_listing", "reason":type(exc).__name__})
    # Prioritize feasible success-only families whose recent failures are
    # underrepresented on the global page. No workflow runs are dispatched.
    def count(workflow):
        return len({row["head"] for row, _, _ in options.values()
                    if row["workflow"] == workflow and row["source_conclusion"] == "failure"})
    # Use at most three exact-workflow probes for successful controls of
    # already-observed unpaired failure features; reserve at least one for
    # failure discovery. Both directions use the same read budget and scope.
    success_wfs = sorted(unlock, key=lambda w:success_probe_priority(w, unlock, cursor))[:MAX_PROBES-1]
    for wf in success_wfs:
        try:
            listing(endpoints + "workflows/" + wf.rsplit("/", 1)[-1] +
                    "/runs?branch=main&status=success&per_page=30", wf, 30, "success")
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            holds.append({"scope":wf, "label":"success", "reason":type(exc).__name__})
    for wf in sorted(controls, key=lambda w:probe_priority(w, preferred, cursor, count(w)))[:MAX_PROBES-len(success_wfs)]:
        if reads >= 1 + MAX_PROBES:
            break
        try:
            listing(endpoints + "workflows/" + wf.rsplit("/", 1)[-1] +
                    "/runs?branch=main&status=failure&per_page=30", wf, 30)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            holds.append({"scope":wf, "reason":type(exc).__name__})

    used_heads, used_workflows = set(covered_heads), {}
    attempted, signature_probes = [], []
    captures = 0
    while options and captures < MAX_CAPTURE and reads+3 <= BUDGET:
        root, (row, control, list_proof) = min(options.items(),
            key=lambda item: bidirectional_priority(item[1][0], used_heads, used_workflows,
                                                   preferred, unlock))
        del options[root]
        ident = i.identity(row)
        used_heads.add(ident["head"])
        used_workflows[ident["workflow"]] = used_workflows.get(ident["workflow"], 0)+1
        run = row["run_id"]
        attempted.append(run)
        label = row["source_conclusion"]
        required = False
        try:
            jobs = get(endpoints + f"runs/{run}/attempts/1/jobs?per_page=50")
            pairs, observed = packet_pairs(jobs, row, fingerprint)
            required = signature_capture(pairs, archive_pairs, matched_features, basis["old_features"],
                                         feature_only=feature_only, label=label)
            probe = {"run":run, "root":root, "head":ident["head"], "workflow":ident["workflow"],
                     "label":label, "first_jobs_sha256":i.sha(jobs),
                     "pairs_sha256":i.sha(sorted(pairs)), "new_label_pairs":len(pairs-archive_pairs),
                     "possible_new_failure_features":
                        sorted(clean_failures(pairs, archive_pairs, basis["old_features"])-matched_features),
                     "decision":"FULL_REOBSERVE" if required else "REPEATED_PUBLISHED_SIGNATURE_ONLY"}
            signature_probes.append(probe)
            if not required:
                continue
            captures += 1
            exact = dict(row)
            if label == "failure":
                exact["job_observation"] = {"state":"OBSERVED", "run_attempt":1,
                                            "steps":observed[:12]}
            # Re-read metadata AND exact jobs again with the unchanged
            # collector. Independent workflow_run subsequently reobserves
            # every captured canonical receipt a third time.
            obj = i.capture(exact, ledger, read_api=get, archive_provenance={
                "manifest_sha256":list_proof,
                "discovery_reference":f"https://github.com/{i.DIRECT_REPO}/actions/runs/{run}",
                "first_jobs_observation_sha256":i.sha(jobs), "rubicon_selected":False,
                "control_root":control["root"], "control_receipt":control["sha256"],
                "policy":("R8_TARGETED_REAL_SUCCESS_CONTROL_R1" if label == "success"
                          else "R8_TARGETED_REAL_FAILURE_CONTROL_R1")})
            i.validate_candidate(obj, root)
            need(obj["identity"]["repository"] == i.DIRECT_REPO
                 and obj["identity"]["attempt"] == 1, "CANONICAL_SCOPE")
            confirmed = task_pairs(obj, fingerprint)
            need(confirmed == pairs, "SIGNATURE_REOBSERVATION")
            seen[root] = obj
            new[root] = r.encoded(obj)
            archive_pairs.update(confirmed)
            # A newly captured root only helps skip later repeats if it
            # cannot leave the bounded active window and its distinct-head
            # success control is still clean after every observed label.
            if label == "failure" and (stable_floor is None or
                    (i.event_time(obj["run_metadata"]["created_at"]), root) > stable_floor):
                witnessed.append((ident["workflow"], obj,
                                  clean_failures(confirmed, archive_pairs, basis["old_features"])))
            matched_features = represented()
        except (ValueError, KeyError, TypeError, AttributeError, OSError,
                subprocess.SubprocessError, RuntimeError) as exc:
            # Never omit a discovered potential new/conflicting signature from
            # a published batch merely because exact rereading failed.
            if required:
                raise RuntimeError("NIMB_R8_TARGETED_HOLD:REOBSERVATION_INCOMPLETE") from exc
            holds.append({"run":run, "reason":type(exc).__name__})
    after = routing(seen)
    proof = {"scope":"EXACT_R8_SOURCE_ROUTING_ONLY", "before":before["balance_bound"],
             "after":after["balance_bound"], "cutoff":cutoff.isoformat(), "reads":reads,
             "budget":BUDGET, "attempted_actual_runs":attempted, "probes":probes,
             "probe_cursor":sorted(cursor.values(), key=lambda x:(-int(x["last_run"]), x["workflow"]))[:64],
             "unpaired_clean_failure_families":unlock, "success_control_probes":success_wfs,
             "signature_only_routing":feature_only, "signature_probes":signature_probes,
             "full_capture_attempts":captures,
             "authority":False, "training_admitted":False, "independent_exam":False}
    print("NIMB_R8_TARGETED_ROUTING", r.json.dumps(proof, sort_keys=True), flush=True)
    report = r.projection(seen, prior, [proof], sorted(new), holds, producer)
    return r.encoded(report), new


def priority(row, used_heads, used_workflows, preferred):
    """Metadata-only breadth across source heads/families; no score selection."""
    return (row["head"] in used_heads, used_workflows.get(row["workflow"], 0),
            row["workflow"] not in preferred, row["created_at"],
            row["workflow"], row["run_id"])


def bidirectional_priority(row, used_heads, used_workflows, preferred, gains):
    """Prefer unlocking a real unmatched family, never model or exam scores."""
    gain = gains.get(row["workflow"], 0) if row["source_conclusion"] == "success" else 0
    used = used_workflows.get(row["workflow"], 0)
    return (used > 0, -gain, row["head"] in used_heads, used,
            row["workflow"] not in preferred, row["created_at"],
            row["workflow"], row["run_id"])
