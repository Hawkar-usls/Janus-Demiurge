"""Retrospective native optimal stopping. No generation, gradient or promotion rights."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import torch

from janus_model.checkpoint_admission import PROMOTED, preflight
from janus_model.extensions.complementarity import CUTS, WIDTHS, QuantumObserver, evidence_stream
from janus_model.extensions.temporal_address import canonical, digest, seal, verified
from janus_model.train_registry import load_checkpoint

ROOT = Path("runtime/observer-r2")
ANCHOR = "c9ddda7d45bc29de7695b8bcee3386f40047d8ff"
CHECKPOINT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
START, CUT = "2026-12-13", "2026-12-22"
WAIT = 3  # hundredths of a point per extra look


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(name, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / name).open("xb") as f:
        f.write(canonical(data) + b"\n")


def read(name):
    row = json.loads((ROOT / name).read_bytes())
    require(verified(row), "BAD_SEAL")
    return row


TRANSFER = "d1a9817771e3bb3bf7dc78f2d3bebdb09e717720"  # Meta Registry commit headers only
FROZEN = "cfcf826e3c533e902dcd8cfd43ff0b2c9a0d5f1cc2b8be3c50e06ba7f04be809"  # run 52817176119
TRANSFER_MODE = len(sys.argv) == 3 and sys.argv[2] == "--transfer"
if TRANSFER_MODE:
    ROOT = Path("runtime/observer-transfer")


def cohort(anchor, seen=None):
    seen = set() if seen is None else seen
    # Use only public subject bytes. Do not check out or execute historical code.
    raw = subprocess.check_output(["git", "log", "--no-merges", "--since=2026-12-12",
                                   "--format=%ct%x09%H%x09%s", anchor])
    from datetime import datetime, timezone
    prefixes = set()
    train, exam = [], []
    for line in sorted(raw.split(b"\n")):
        if not line:
            continue
        stamp, commit, subject = line.split(b"\t", 2)
        day = datetime.fromtimestamp(int(stamp), timezone.utc).date().isoformat()
        if day < START or len(subject) <= WIDTHS[-1]:
            continue
        prefix = subject[:WIDTHS[-1]]
        # Cohort membership and deduplication never depend on target bytes.
        norm = re.sub(rb"[a-f0-9]{7,}|[0-9]+", b"#", prefix.lower())
        norm = b" ".join(norm.split())
        if norm in seen or prefix in prefixes:
            continue
        seen.add(norm)
        prefixes.add(prefix)
        row = (commit.decode(), day, prefix, subject[WIDTHS[-1]])
        (train if day < CUT else exam).append(row)
    return train, exam


def corpus():
    seen = set()
    train, exam = cohort(ANCHOR, seen)
    if TRANSFER_MODE:
        other_train, other_exam = cohort(TRANSFER, seen)
        exam = other_train + other_exam
    require(len(train) >= 60 and len(exam) >= 60, "INSUFFICIENT_DISTINCT_PREFIXES")
    return train, exam


def identity(rows):
    return digest([[key, day, hashlib.sha256(x).hexdigest()] for key, day, x, _ in rows])


def reward(pred, actual):
    return 100 if pred == actual else -200


def fit(histories, labels):
    """Backward induction by leader stability. Prefer deferral on equal scores."""
    future = [0] * len(labels)
    cuts, counts = {}, {}
    for stage in reversed(range(len(WIDTHS))):
        width = str(WIDTHS[stage])
        cuts[width], counts[width] = [], []
        defer = [v - WAIT if stage < len(WIDTHS) - 1 else 0 for v in future]
        for stable in (False, True):
            ids = [i for i, h in enumerate(histories) if h[stage]["stable"] == stable]

            def value(i, threshold):
                p = histories[i][stage]
                if p["gap"] > 0 and p["confidence"] >= threshold:
                    return reward(p["best"], labels[i])
                return defer[i]

            def objective(t):
                n = sum(histories[i][stage]["confidence"] >= t for i in ids)
                return (sum(value(i, t) for i in ids) if n >= 8 or not n else -10**9, t)

            best = max(CUTS, key=objective)
            for i in ids:
                future[i] = value(i, best)
            cuts[width].append(best)
            counts[width].append(len(ids))
    return cuts, counts


def fixed(h, threshold):
    for p in h:
        if p["gap"] > 0 and p["confidence"] >= threshold:
            return p["width"], p["best"]
    return WIDTHS[-1], None


def utility(decision, y):
    width, choice = decision
    return (reward(choice, y) if choice is not None else 0) - WAIT * WIDTHS.index(width)


def native():
    torch.set_num_threads(1)
    require(preflight(PROMOTED) == CHECKPOINT, "R2_CHECKPOINT_DRIFT")
    return load_checkpoint(PROMOTED, expected_sha256=CHECKPOINT)[0]


def stream(model, prefix):
    return [point for _, point, _ in evidence_stream(model, prefix)]


def transfer_rule():
    # Threshold learned once on 618 earlier subjects, frozen before transfer.
    parent = json.loads((Path(__file__).with_name("observer_r2_calibration.json")).read_bytes())
    require(verified(parent) and parent["sha256"] == FROZEN and
            parent["checkpoint"] == CHECKPOINT, "FROZEN_CALIBRATION_DRIFT")
    t = parent["fixed_threshold"]
    return {"schema": parent["schema"], "checkpoint": CHECKPOINT, "frozen_parent": FROZEN,
            "fixed_threshold": t, "cuts": {str(w): [t, t] for w in WIDTHS},
            "scope": "NEXT_BYTE_SHADOW_ONLY", "promotion_allowed": False,
            "training_authorized": False}


def observe():
    # One bounded read-only call. Never route this into action selection.
    prefix = sys.stdin.buffer.read(WIDTHS[-1] + 1)
    require(len(prefix) == WIDTHS[-1], "EXACTLY_32_PREFIX_BYTES_REQUIRED")
    result = QuantumObserver().assess_next_byte(native(), prefix, seal(transfer_rule()))
    print(json.dumps(seal({"scope": "SHADOW_ONLY", "checkpoint": CHECKPOINT,
                          "frozen_parent": FROZEN, "promotion_allowed": False, **result})))


def prepare():
    train, exam = corpus()
    # The prediction process only reads prefix bytes, never the history or answers.
    save("prefixes.json", seal({"prefixes": [x.hex() for _, _, x, _ in exam]}))
    if TRANSFER_MODE:
        save("rule.json", seal({**transfer_rule(), "anchor": TRANSFER,
             "fit_identity": identity(train), "exam_identity": identity(exam),
             "fit_n": len(train), "exam_n": len(exam)}))
        return
    model = native()
    histories = [stream(model, x) for _, _, x, _ in train]
    labels = [y for _, _, _, y in train]
    cuts, counts = fit(histories, labels)
    naive = max(CUTS, key=lambda t: (sum(utility(fixed(h, t), y)
                    for h, y in zip(histories, labels)), t))
    save("rule.json", seal({"schema": "janus.observer.stop.v2", "checkpoint": CHECKPOINT,
         "anchor": ANCHOR, "fit_identity": identity(train), "exam_identity": identity(exam),
         "fit_n": len(train), "exam_n": len(exam), "cuts": cuts, "bucket_counts": counts,
         "fixed_threshold": naive, "fit_labels_sha256": digest(labels),
         "fit_signals_sha256": digest(histories), "source_cut_utc": CUT,
         "rewards": [100, -200, -WAIT], "training_authorized": False,
         "promotion_allowed": False, "scope": "NEXT_BYTE_SHADOW_ONLY"}))


def predict():
    rule = read("rule.json")
    require(rule["checkpoint"] == CHECKPOINT, "POLICY_DRIFT")
    observer, model = QuantumObserver(), native()
    rows = []
    for encoded in read("prefixes.json")["prefixes"]:
        x = bytes.fromhex(encoded)
        answer = observer.assess_next_byte(model, x, rule)
        if answer["mode"] == "WAVE":
            require(answer["byte"] is None and len(answer["alternatives"]) == 256 and
                    abs(sum(answer["alternatives"]) - 1) < 1e-8, "ALTERNATIVES_LOST")
        # Keep distributions private. The digest is part of each step.
        del answer["alternatives"]
        rows.append({"input_sha256": hashlib.sha256(x).hexdigest(), **answer})
    save("predictions.json", seal({"rule_sha256": rule["sha256"], "rows": rows}))

def metrics(decisions, full, labels):
    n = len(labels)
    good = bad = early_error = delayed = missed = 0
    histogram = {str(w): 0 for w in WIDTHS}
    total = 0
    for (w, choice), h, y in zip(decisions, full, labels):
        k = WIDTHS.index(w)
        total += utility((w, choice), y)
        if choice is None:
            missed += int(any(p["best"] == y for p in h))
            continue
        histogram[str(w)] += 1
        if choice == y:
            good += 1
            delayed += int(k > 0 and h[k-1]["best"] == y)
        else:
            bad += 1
            early_error += int(any(p["best"] == y for p in h[k+1:]))
    return {"correct": good, "wrong": bad, "unresolved": n-good-bad, "decided_at": histogram,
            "accuracy_if_decided": good/(good+bad) if good+bad else None,
            "coverage": (good+bad)/n, "mean_utility": total/(100*n),
            "early_errors_correctable_later": early_error,
            "correct_but_already_right_previous_step": delayed,
            "unresolved_with_some_correct_leader": missed}


def grade():
    train, exam = corpus()
    rule, predictions = read("rule.json"), read("predictions.json")
    rows = predictions["rows"]
    require(rule["fit_identity"] == identity(train) and rule["exam_identity"] == identity(exam)
            and predictions["rule_sha256"] == rule["sha256"] and len(rows) == len(exam),
            "COHORT_DRIFT")
    model = native()
    full, decisions = [], []
    for row, (_, _, x, _) in zip(rows, exam):
        require(hashlib.sha256(x).hexdigest() == row["input_sha256"], "REPLAY")
        h = stream(model, x)
        full.append(h)
        chosen = (WIDTHS[-1], None)
        for p in h:
            cut = rule["cuts"][str(p["width"])][int(p["stable"])]
            if p["gap"] > 0 and p["confidence"] >= cut:
                chosen = (p["width"], p["best"])
                break
        require(row["trace"] == h[:WIDTHS.index(chosen[0])+1] and
                (row["width"], row["byte"]) == chosen and
                row["mode"] == ("WAVE" if chosen[1] is None else "PARTICLE"), "REPLAY_MISMATCH")
        decisions.append(chosen)
    labels = [y for _, _, _, y in exam]
    arms = {"learned": decisions, "immediate": [(4, h[0]["best"]) for h in full],
            "full": [(32, h[-1]["best"]) for h in full],
            "fixed": [fixed(h, rule["fixed_threshold"]) for h in full]}
    results = {name: metrics(values, full, labels) for name, values in arms.items()}
    # Reject a gain explained by a single time cluster. This is a screening
    # condition, not an independence claim or an inferential significance test.
    days = sorted({day for _, day, _, _ in exam})
    day_scores = {}
    for day in days:
        idx = [i for i, row in enumerate(exam) if row[1] == day]
        day_scores[day] = {k: sum(utility(v[i], labels[i]) for i in idx)/(100*len(idx))
                           for k, v in arms.items()}
    base = max(("immediate", "full", "fixed"), key=lambda k: results[k]["mean_utility"])
    wins = sum(d["learned"] > d[base] for d in day_scores.values())
    learned = results["learned"]
    ok = (learned["mean_utility"] > max(0, results[base]["mean_utility"]) and
          learned["coverage"] >= .10 and len(days) >= 5 and wins > len(days)/2 and
          sum(n > 0 for n in learned["decided_at"].values()) >= 2)
    status = "SHADOW_ADVANTAGE" if ok else "HOLD_NO_ROBUST_ADVANTAGE"
    if TRANSFER_MODE:
        require(decisions == arms["fixed"], "FROZEN_POLICY_MISMATCH")
        base = max(("immediate", "full"), key=lambda k: results[k]["mean_utility"])
        wins = sum(d["learned"] > max(0, d["immediate"], d["full"]) for d in day_scores.values())
        ok = (learned["mean_utility"] > max(0, results[base]["mean_utility"]) and
              learned["coverage"] >= .10 and len(days) >= 5 and wins > len(days)/2)
        status = "SHADOW_TRANSFER_ADVANTAGE" if ok else "HOLD_TRANSFER"
    require(preflight(PROMOTED) == CHECKPOINT, "WEIGHTS_CHANGED")
    # Original data only for negative checks.
    try:
        QuantumObserver().assess_next_byte(model, exam[0][2], {**rule, "cuts": {}})
    except ValueError as exc:
        require(str(exc) == "OBSERVER_RULE_HOLD", "WRONG_REJECTION")
    else:
        raise ValueError("TAMPER_ACCEPTED")
    save("report.json", seal({"schema": "janus.observer.exam.v2", "source": rule["anchor"], "transfer": TRANSFER_MODE,
         "run_id": os.environ["GITHUB_RUN_ID"], "tested_commit": os.environ["GITHUB_SHA"],
         "checkpoint": CHECKPOINT, "fit_n": len(train), "exam_n": len(exam),
         "exam_labels_sha256": digest(labels), "rule_sha256": rule["sha256"],
         "predictions_sha256": predictions["sha256"], "metrics": results,
         "best_comparator": base, "wins": wins, "daily": day_scores,
         "status": status,
         "replay": "PASS", "training_authorized": False, "promotion_allowed": False,
         "limitations": "Retrospective Git subjects, one target per prefix. No general reasoning claim."}))
    print("OBSERVER_R2", json.dumps(read("report.json"), sort_keys=True))


if __name__ == "__main__":
    {"prepare": prepare, "predict": predict, "grade": grade, "observe": observe}[sys.argv[1]]()
