"""One retrospective, fit-only R6C readout per frozen agent. No native transfer."""
import gzip
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as g2
from tools.conductor_live_experience_train_r1 import LABEL
from tools.demiurge_agent_r53 import tensors

SOURCE = Path("demiurge/conductor/state/SURVIVE_PARETO_R6C/abeb053833e39675b94c6dcb33be1b0e692ffe269955866ef39398793de60b76/3cff547ffed0d1e1733e8d462a01b16ae8b6cf9a77a641294e904806b1188328")
PLAN = "d4e8e8580a5d89abd57dda495407df2425e6dec28ef11ad30e285d715eb9aaee"
DEST = lane.STATE / "SURVIVE_R6C_READOUT" / PLAN / "result.json"


def read(path):
    obj = lane.published(path)
    lane.verify(obj)
    return obj


def parent(agent, rec, plan):
    file = g1.ROOT / (agent + "-" + rec["arm"] + ".continuity.json.gz")
    lane.require(not file.is_symlink() and 0 < file.stat().st_size <= g1.CAP
                 and c.filehash(file) == rec["archive_sha256"], "ARCHIVE")
    with gzip.open(file, "rb") as stream:
        raw = stream.read(c.MAX_FILE + 1)
    lane.require(len(raw) <= c.MAX_FILE, "SIZE")
    ident = json.loads(raw)["manifest"]["identity"]
    lane.require(ident["agent"] == agent and ident["arm"] == rec["arm"]
                 and ident["plan"] == plan and ident["steps"] == g1.STEPS, "IDENTITY")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "latest.json").write_bytes(raw)
        state, _ = c.read(tmp, ident, rec["manifest"])
    model = n.JanusTinyTransformer(n.JanusModelConfig.from_dict(ident["config"]))
    model.load_state_dict(state["model"], strict=True)
    lane.require(tensors(model) == rec["tensor"], "PARENT")
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def margin(model, feature):
    # Only the original token sequence enters inference. Positive means failure.
    logits, _ = model(torch.tensor([feature], dtype=torch.long))
    pair = logits[0, -1, [LABEL["success"], LABEL["failure"]]]
    value = float(pair[1] - pair[0])
    lane.require(math.isfinite(value), "LOGIT")
    return value


def fit(scores, targets):
    # One ReLU residual on a separable, inverted tail. Abstain on overlap.
    low = max(x for x, y in zip(scores, targets, strict=True) if y == "failure")
    high = min(x for x, y in zip(scores, targets, strict=True) if y == "success")
    if not high > low > 0:
        return None
    knee = (high + low) / 2
    scale = (high + 1.0) / (high - knee)
    return dict(knee=knee, scale=scale) if math.isfinite(scale) else None


def apply_head(x, head):
    return x if head is None else x - head["scale"] * max(0., x - head["knee"])


def assess(scores, rows, head):
    adjusted = [apply_head(x, head) for x in scores]
    checks = []
    for x, z, row in zip(scores, adjusted, rows, strict=True):
        failure = row["target"] == "failure"
        def loss(v):
            v = -v if failure else v
            return max(0., v) + math.log1p(math.exp(-abs(v)))
        before, after = loss(x), loss(z)
        checks.append(dict(root=row["root"], target=row["target"], original=x,
                           adjusted=z, before=(x > 0) == failure, after=(z > 0) == failure,
                           parent_nll=before, nll=after, retained=after <= before * (1 + g1.RISK)))
    return dict(before=sum(r["before"] for r in checks), after=sum(r["after"] for r in checks),
                lost=sum(r["before"] and not r["after"] for r in checks),
                regressed=sum(not r["retained"] for r in checks), rows=checks)


def main():
    lane.require(os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
                 and os.getenv("GITHUB_JOB") == "readout" and os.getenv("GITHUB_RUN_ATTEMPT") == "1"
                 and os.getenv("GITHUB_REF") == "refs/heads/main", "SCOPE")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    p, q = read(g1.ROOT / "plan.json"), read(g2.ROOT / "plan.json")
    frozen, plan = read(g2.ROOT / "result.json"), read(SOURCE / "plan.json")
    lane.require(plan["sha256"] == PLAN and plan["source_g2"] == frozen["sha256"]
                 and frozen["plan"] == q["sha256"] and q["parent_plan"] == p["sha256"]
                 and plan["agents"] == q["agents"] and len(plan["agents"]) == 2
                 and plan["risk"] == g1.RISK == .0005, "LINEAGE")
    train, validation = plan["fit"], plan["validation"]
    old = p["train"] + p["held"] + q["train"] + q["held"]
    for rows, count in ((train, 3), (validation, 1)):
        lane.require(len(rows) == count * 2 and all(sum(r["target"] == label for r in rows)
                     == count for label in g1.LABELS), "BALANCE")
    for key in ("root", "task", "feature_sha256"):
        selected = [r[key] for r in train + validation]
        lane.require(len(set(selected)) == 8 and not set(selected) & {r[key] for r in old}, "OVERLAP")
    results = {}
    for a in plan["agents"]:
        rec = q["parents"][a]
        model = parent(a, rec, p["sha256"])
        def forward(rows):
            return [margin(model, r["feature"]) for r in rows]
        scores = forward(train)
        head = fit(scores, [r["target"] for r in train])
        # No search or re-fit after this point. R6C held rows are never scored.
        val = assess(forward(validation), validation, head)
        memory = assess(forward(old), old, head)
        lane.require(tensors(model) == rec["tensor"], "MUTATION")
        results[a] = dict(parent=rec["tensor"], manifest=rec["manifest"], head=head,
                          fit=assess(scores, train, head), validation=val, memory=memory,
                          local_only=bool(head and val["after"] == 2 and val["before"] < 2
                                          and not val["lost"] and not memory["lost"]
                                          and not memory["regressed"]))
    DEST.parent.mkdir(parents=True, exist_ok=True)
    receipt = g1.save_json(DEST, dict(schema="janus.survive.r6c.readout.v1",
        plan=PLAN, run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
        method="FROZEN_PARENT_LOGIT_RELU_RESIDUAL", agents=results, risk=g1.RISK,
        scope="RETROSPECTIVE_VALIDATION_ONLY__FRESH_MAAT_REQUIRED", runtime=c.fingerprint(),
        base_gradient_updates=0, r6c_held_evaluations=0, production_promotion=False,
        independent_exam=False, authority=False, gs_delta=0))
    print("R6C_READOUT", receipt["sha256"])


if __name__ == "__main__":
    main()
