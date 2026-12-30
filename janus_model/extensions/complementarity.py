"""JANUS Complementarity + QuantumObserver, adapted for one-shot native inference.

Heritage: mod_complementarity.py (d03b64153a42), corrected Alien Rex
(acf161ae67a1), mod_quantum_observer.py (71f8fe85f0e6). No daemon, mood
randomization, synthetic activity, training labels or global settings mutation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time


class QuantumObserver:
    """A request is a pulse. Old warning counts are not new observations."""

    def __init__(self):
        self.last_ns = None
        self.observation_count = 0
        self.source = None
        self._warning_count = 0
        self._transmitting = False

    def register_observation(self, source="USER"):
        if source not in ("USER", "INPUT", "EXTERNAL"):
            raise ValueError("JANUS_OBSERVER_SOURCE_HOLD")
        self.last_ns = time.monotonic_ns()
        self.source = source
        self.observation_count += 1

    def observe_signals(self, *, transmitting=False, warning_count=0):
        if type(transmitting) is not bool or type(warning_count) is not int or warning_count < 0:
            raise ValueError("JANUS_OBSERVER_SIGNAL_HOLD")
        if warning_count > self._warning_count or (transmitting and not self._transmitting):
            self.register_observation("EXTERNAL")
        elif transmitting or self._transmitting:
            # Keep a live transmission active, start cooldown on its falling edge.
            self.last_ns = time.monotonic_ns()
        self._warning_count = warning_count
        self._transmitting = transmitting

    @property
    def state(self):
        if self._transmitting or (self.last_ns is not None and
                                  time.monotonic_ns() - self.last_ns <= 30_000_000_000):
            return "PARTICLE"
        return "WAVE"

    def policy(self, *, strict=False):
        mode = self.state
        active = mode == "PARTICLE"
        # Preserve the legacy indices as metadata, not as temperatures.
        return {"mode": mode, "entropy_index": 10 if active else 80,
                "top_k": 10 if active and not strict else 40,
                "strict_passthrough": strict, "observation_count": self.observation_count,
                "source": self.source if active else None}


    def revise(self, epoch_ns, evidence_id, votes, policy):
        """One instance per episode. Only fresh, contiguous evidence advances it.

        Hypothesis state is distinct from the R1 request/activity clock.
        A revoked choice must spend at least one observation in WAVE.
        """
        from tools.chronos_inversions import H

        policy = tuple(policy)
        start, release, decay, volatility, interval = policy
        if not (0 < release <= start <= 1 and 0 <= decay < 1 and
                0 <= volatility <= 1 and type(interval) is int and interval > 0):
            raise ValueError("R3_POLICY")
        if (type(epoch_ns) is not int or epoch_ns <= 0 or not isinstance(evidence_id, str)
                or not evidence_id or not isinstance(votes, tuple) or len(votes) < 2
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in votes)
                or abs(sum(votes) - 1) > 1e-6):
            raise ValueError("R3_EVIDENCE")
        old = getattr(self, "_hypotheses", None)
        if old:
            last, seen, prior, choice, history, frozen = old
            if (epoch_ns != last + interval or evidence_id in seen or policy != frozen
                    or len(votes) != len(prior)):
                raise ValueError("R3_CLOCK_REPLAY_OR_DRIFT")
            scores = tuple(decay*a + (1-decay)*b for a, b in zip(prior, votes))
        else:
            seen, choice, history, scores = set(), None, (), votes
        history = (*history[-3:], votes.index(max(votes)))
        uncertainty = H(history)
        leader = scores.index(max(scores))
        tied = scores.count(scores[leader]) > 1
        previous = choice
        if choice is not None:
            if tied or leader != choice or scores[choice] < release:
                choice = None
        elif not tied and scores[leader] >= start + volatility * uncertainty:
            choice = leader
        seen.add(evidence_id)
        self._hypotheses = (epoch_ns, seen, scores, choice, history, tuple(policy))
        return {"mode": "WAVE" if choice is None else "PARTICLE",
                "choice": choice, "revoked": previous is not None and choice is None,
                "scores": scores, "leader_entropy_bits": uncertainty}

    def assess_next_byte(self, model, prefix, rule):
        """Read-only R2. One fixed target, newest four bytes first, then older context.

        This decision is independent of request activity. A WAVE retains the
        full conditional distribution. PARTICLE returns just one byte.
        """
        from janus_model.extensions.temporal_address import verified
        if not verified(rule) or rule.get("schema") != "janus.observer.stop.v2":
            raise ValueError("OBSERVER_RULE_HOLD")
        trace = []
        for width, point, probs in evidence_stream(model, prefix):
            trace.append(point)
            threshold = rule["cuts"][str(width)][int(point["stable"])]
            if threshold not in CUTS:
                raise ValueError("OBSERVER_THRESHOLD_HOLD")
            if point["confidence"] >= threshold and point["gap"] > 0:
                return {"mode": "PARTICLE", "byte": point["best"], "width": width,
                        "trace": trace, "alternatives": None}
        return {"mode": "WAVE", "byte": None, "width": width,
                "trace": trace, "alternatives": probs.tolist()}


WIDTHS = (4, 12, 32)
CUTS = tuple(i / 20 for i in range(21)) + (1.01,)  # 1.01 means always defer


def evidence_stream(model, prefix):
    """Only the revealed suffix enters the forward pass. No future byte or label."""
    import torch
    from janus_model.model import ByteTokenizer

    if not isinstance(prefix, bytes) or len(prefix) != WIDTHS[-1]:
        raise ValueError("OBSERVER_PREFIX_HOLD")
    previous = None
    model.eval()
    for width in WIDTHS:
        with torch.inference_mode():
            x = torch.tensor([[ByteTokenizer.BOS, *prefix[-width:]]], dtype=torch.long)
            logits, _ = model(x)
            # Known in-document target. BOS and EOS are not byte hypotheses.
            probs = logits[0, -1, :256].double().softmax(0)
            if not torch.isfinite(probs).all():
                raise ValueError("OBSERVER_NONFINITE_HOLD")
            values, indices = probs.topk(2)
            best = int(indices[0])
            point = {"width": width, "best": best, "confidence": float(values[0]),
                     "stable": best == previous, "gap": float(values[0] - values[1]),
                     "distribution_sha256": _hash(_canonical(probs.tolist()))}
        previous = best
        yield width, point, probs


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def generate_observed(model, x, *, observer, temperature, max_new_tokens, strict=False):
    """Observe the actual first forward result after any calibrated output hook."""
    import torch

    if not math.isfinite(temperature):
        raise ValueError("JANUS_OBSERVER_TEMPERATURE_HOLD")
    policy = observer.policy(strict=strict)
    first = []

    def capture(_module, _args, output):
        if not first:
            first.append(output[0][0, -1].detach().clone())

    handle = model.register_forward_hook(capture)
    try:
        tokens = model.generate(x, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_k=policy["top_k"])[0].tolist()
    finally:
        handle.remove()
    prefix = x[0].tolist()
    suffix = tokens[len(prefix):]
    if tokens[:len(prefix)] != prefix or bool(suffix) != bool(first):
        raise RuntimeError("JANUS_OBSERVER_GENERATION_BINDING_HOLD")
    stats = None
    if first:
        logits = first[0] / max(0.05, float(temperature))
        threshold = logits.topk(policy["top_k"]).values[-1]
        filtered = logits.masked_fill(logits < threshold, float("-inf"))
        probs = filtered.softmax(dim=-1)
        if not bool(torch.isfinite(probs).all()) or not float(probs[suffix[0]]) > 0:
            raise RuntimeError("JANUS_OBSERVER_SELECTION_HOLD")
        stats = {"support": int((probs > 0).sum()),
                 "selected_probability": float(probs[suffix[0]]),
                 "entropy_bits": float(torch.special.entr(probs).sum() / math.log(2)),
                 "distribution_sha256": _hash(_canonical(probs.tolist()))}
    return tokens, {**policy, "temperature": max(0.05, float(temperature)),
                    "first_step": stats, "generated_tokens": len(suffix),
                    "token_ids_sha256": _hash(_canonical(suffix))}


def record(path: Path, event, *, prompt, answer, checkpoint, calibrated, portable):
    row = {**event, "schema": "janus.native.complementarity.v1",
           "event": "QUANTUM_COLLAPSE" if event["mode"] == "PARTICLE" else "WAVE",
           "checkpoint_sha256": checkpoint, "calibrated": calibrated, "portable": portable,
           "packed_prompt_sha256": _hash(prompt.encode("utf-8")),
           "generation_sha256": _hash(answer.encode("utf-8")),
           "run_id": os.getenv("GITHUB_RUN_ID"), "attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
           "source_sha": os.getenv("JANUS_NEURAL_ACTIVITY_SOURCE") or os.getenv("GITHUB_SHA"),
           "eligible_for_training": False, "promotion_allowed": False}
    row["sha256"] = _hash(_canonical(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(_canonical(row) + b"\n")
