"""Resource-aware registry curriculum. Admission is not evidence of assimilation."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from janus_model.reflection_firewall import is_reflection_control_path


def resource_headroom(out_dir):
    """Use measured runner headroom, including container limits when present."""
    free = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError):
        pass
    for limit, usage in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            cap = int(Path(limit).read_text().strip())
            used = int(Path(usage).read_text().strip())
            if 0 < cap < 2**60:
                free.append(max(0, cap - used))
        except (OSError, ValueError):
            pass
    # If memory cannot be measured, stay at a conservative resource envelope,
    # not an archival cap. Byte tokenization materializes Python and torch data.
    available = min(free) if free else 256 * 1024**2
    disk = shutil.disk_usage(out_dir).free
    return {"memory_available_bytes": available, "disk_available_bytes": disk,
            "memory_measured": bool(free)}


def load_feedback(manifest_path, state_path):
    """Only inherit a manifest bound to a persisted, completed native attempt."""
    if manifest_path is None or state_path is None:
        return {}, {}
    if not manifest_path.is_file() or not state_path.is_file():
        return {}, {}
    old = json.loads(manifest_path.read_text())
    state = json.loads(state_path.read_text())
    name = Path(str(state.get("last_training_receipt", ""))).name
    if (not name.startswith("training-") or not name.endswith(".json")
            or old.get("source_digest") != state.get("last_source_digest")):
        return {}, {}
    receipt_path = state_path.parent.parent / "receipts" / name
    if not receipt_path.is_file():
        return {}, {}
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("source_digest") != old.get("source_digest")
            or receipt.get("status") not in ("PROMOTED", "REJECTED")
            or type(receipt.get("steps")) is not int or receipt["steps"] <= 0):
        return {}, {}
    previous = old.get("adaptive_registry_curriculum", {})
    if previous.get("schema") != "janus.adaptive_registry_curriculum.v1":
        previous = {}
    return previous, receipt


def choose_budget(total_bytes, unoffered_bytes, resources, receipt):
    """Size the working set by observed dose, backlog, and current headroom."""
    context = int(receipt.get("config", {}).get("context_length", 128))
    steps = int(receipt.get("steps", 24))
    observed_window = max(1, context) * 12 * max(1, steps)
    backlog_fraction = min(1.0, unoffered_bytes / max(1, total_bytes))
    retention_loss = (
        isinstance(receipt.get("candidate_anchor_eval_loss"), (float, int))
        and isinstance(receipt.get("incumbent_anchor_eval_loss"), (float, int))
        and receipt["candidate_anchor_eval_loss"] >
        receipt["incumbent_anchor_eval_loss"] * 1.0005
    )
    # Broader coverage when backlog is large; more replay when retention suffers.
    multiple = 4 + 12 * backlog_fraction
    if retention_loss:
        multiple *= 0.75
    target = int(observed_window * multiple)
    resource_budget = min(resources["memory_available_bytes"] // 96,
                          resources["disk_available_bytes"] // 8)
    budget = max(0, min(total_bytes, target, resource_budget))
    return budget, {"observed_steps": steps, "context_length": context,
                    "observed_dose_assumed": not bool(receipt),
                    "backlog_fraction": backlog_fraction,
                    "retention_alarm": bool(retention_loss),
                    "dose_target_bytes": target,
                    "resource_budget_bytes": resource_budget,
                    "budget_bytes": budget}


def select_sources(registry, sources, out_dir, scrub, previous, receipt, resources=None):
    """Offer complete source envelopes; never treat an offer as a gradient update.

    One rolling cursor per unique content hash, in scrubbed UTF-8 byte space.
    New JSONs have a reserved lane, old backlog has its own fair lane, and
    previously fully offered sources are revisited for replay.
    """
    base = Path(registry).resolve(strict=True)
    unique = {}
    for row in sources:
        if is_reflection_control_path(row["path"]):
            continue
        # An identical file at two paths is one content source, not two votes.
        unique.setdefault(row["sha256"], row)
    eligible = list(unique.values())
    prior_known = set(previous.get("known_sha256", []))
    prior = previous.get("coverage", {})
    coverage = {}
    for sha in unique:
        row = prior.get(sha)
        if (isinstance(row, list) and len(row) == 3
                and all(type(v) is int and v >= 0 for v in row)):
            coverage[sha] = list(row)
    round_id = int(previous.get("round", 0)) + 1
    def state(row):
        return coverage.get(row["sha256"], [0, 0, 0])
    def fairness(row):
        return (state(row)[2], row["sha256"])
    backlog = [r for r in eligible if state(r)[1] == 0]
    replay = [r for r in eligible if state(r)[1] > 0]
    new_json = [r for r in backlog if r["sha256"] not in prior_known
                and Path(r["path"]).suffix.lower() in (".json", ".jsonl", ".ndjson")]
    new_json_hashes = {r["sha256"] for r in new_json}
    resources = resources if resources is not None else resource_headroom(out_dir)
    total = sum(r["bytes"] + 512 + len(r["path"].encode()) for r in eligible)
    unoffered = sum(r["bytes"] for r in backlog)
    budget, policy = choose_budget(total, unoffered, resources, receipt)
    # A per-offer quantum grows with the actual working set; a large file cannot
    # monopolize an entire cycle, and its remaining bytes survive for later.
    quantum = max(512, int((max(1, budget) * max(1, receipt.get("config", {}).get("context_length", 128))) ** 0.5))
    output, records, chosen = [], [], set()
    used = 0

    def offer(rows, allowance):
        nonlocal used
        stop = min(budget, used + max(0, allowance))
        for row in sorted(rows, key=fairness):
            sha, rel = row["sha256"], row["path"]
            if sha in chosen:
                continue
            room = stop - used
            if room < 256:
                break
            candidate = base / rel
            resolved = candidate.resolve(strict=True)
            if (resolved != candidate or not resolved.is_relative_to(base)
                    or is_reflection_control_path(resolved.relative_to(base).as_posix())):
                raise RuntimeError("REGISTRY_SOURCE_PATH_FIREWALL")
            raw = resolved.read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise RuntimeError("REGISTRY_SOURCE_CHANGED_DURING_SELECTION")
            clean = scrub(raw.decode("utf-8", errors="replace")).encode("utf-8")
            offset, passes, _ = state(row)
            if offset >= len(clean):
                offset = 0
            header = (f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={sha} '
                      f'offset_utf8={offset} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n')
            footer = '\n</JANUS_REGISTRY_RECORD>\n'
            overhead = len((header + footer).encode())
            n = min(quantum, room - overhead)
            if n <= 0:
                continue
            end = min(len(clean), offset + n)
            chunk = clean[offset:end].decode("utf-8", errors="ignore")
            payload_bytes = len(chunk.encode())
            if payload_bytes == 0:
                continue
            end = offset + payload_bytes
            complete = end == len(clean)
            item = header + chunk + footer
            size = len(item.encode())
            if size > room:
                raise RuntimeError("REGISTRY_CURRICULUM_BUDGET_EXCEEDED")
            output.append(item)
            records.append({**row, "split": "train", "offered_utf8_start": offset,
                            "offered_utf8_end": end, "offered_bytes": payload_bytes,
                            "envelope_bytes": size, "offer_kind": "REPLAY" if passes else "COVERAGE"})
            coverage[sha] = [0 if complete else end, passes + int(complete), round_id]
            chosen.add(sha)
            used += size

    replay_fraction = (0.5 if policy["retention_alarm"] else 0.25) if replay and backlog else 0.0
    fresh_budget = int(budget * (1 - replay_fraction))
    offer(new_json, fresh_budget // 3)
    offer(backlog, fresh_budget - used)
    offer(replay, budget - used)
    offer(backlog, budget - used)
    selected = "".join(output)
    policy.update({"schema": "janus.adaptive_registry_curriculum.v1",
                   "round": round_id, "resource_headroom": resources,
                   "known_sha256": sorted(unique), "coverage": coverage,
                   "eligible_unique_train_sources": len(eligible),
                   "eligible_train_paths": len(sources),
                   "unoffered_sources_before": len(backlog),
                   "new_json_sources_before": len(new_json),
                   "selected_unique_sources": len(chosen),
                   "selected_new_json": sum(r["sha256"] in new_json_hashes for r in records),
                   "selected_replay_sources": sum(r["offer_kind"] == "REPLAY" for r in records),
                   "fully_offered_sources_after": sum(v[1] > 0 for v in coverage.values()),
                   "replay_budget_fraction": replay_fraction, "offer_quantum_bytes": quantum,
                   "selected_bytes": used,
                   "selected_sha256": hashlib.sha256(selected.encode()).hexdigest(),
                   "scope": "CORPUS_OFFER_ONLY_NOT_GRADIENT_EXPOSURE_OR_ACQUIRED_KNOWLEDGE"})
    return selected, records, policy
