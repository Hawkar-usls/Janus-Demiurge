"""Research-only layer-selective gradient protection for SURVIVE R6C.

Fit-only gradient references. This module never reads heldout tasks, changes
SURVIVE risk limits, writes model weights, or grants admission authority.
"""
import math


def select_layer_scales(layer_gradients, memory_gradients, *, minimum=0.125):
    """Return conservative per-layer scales from fit-only gradient conflicts.

    All inputs are named-layer scalar summaries of gradients measured on fit
    rows. Positive dot products preserve the layer; negative conflicts reduce
    the proposed displacement. No heldout metrics are accepted as inputs.
    """
    if not (0 < minimum <= 1):
        raise ValueError("INVALID_MINIMUM_SCALE")
    if not layer_gradients or set(layer_gradients) != set(memory_gradients):
        raise ValueError("LAYER_BIND_MISMATCH")
    result = {}
    for layer in sorted(layer_gradients):
        proposal = layer_gradients[layer]
        refs = memory_gradients[layer]
        if not proposal or not refs or any(len(v) != len(proposal) for v in refs):
            raise ValueError("GRADIENT_SHAPE_MISMATCH")
        if any(not math.isfinite(float(x)) for v in (proposal, *refs) for x in v):
            raise ValueError("NONFINITE_GRADIENT")
        norm = sum(float(x) ** 2 for x in proposal)
        if norm == 0:
            result[layer] = 1.0
            continue
        worst = min(sum(float(x) * float(y) for x, y in zip(proposal, ref))
                    / (math.sqrt(norm * sum(float(y) ** 2 for y in ref)) + 1e-30)
                    for ref in refs)
        result[layer] = max(minimum, 1.0 + min(0.0, worst))
    return {"scales": result, "authority": False, "independent_exam": False,
            "production_promotion": False, "uses_heldout": False}


def test_selective():
    r = select_layer_scales({"layer_a": [1., 0.], "layer_b": [0., 1.]},
                            {"layer_a": [[-1., 0.]], "layer_b": [[0., 1.]]})
    assert r["scales"] == {"layer_a": 0.125, "layer_b": 1.0}
    assert not r["uses_heldout"] and not r["authority"]
    try:
        select_layer_scales({"a": [float("nan")]}, {"a": [[1.]]})
    except ValueError:
        pass
    else:
        raise AssertionError("NONFINITE_NOT_REJECTED")


if __name__ == "__main__":
    test_selective()
    print("SURVIVE_SELECTIVE_FIT_ONLY_PASS")
