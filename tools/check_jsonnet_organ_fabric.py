"""Render the trusted static research-organ policy without changing runtime receipts."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "janus_model/policy/JANUS_RESEARCH_ORGAN_FABRIC.json"
SOURCE = POLICY.with_suffix(".jsonnet")
MAX_SOURCE = 65536
MAX_OUTPUT = 262144


def reject_import(_directory, _relative):
    raise RuntimeError("JSONNET_IMPORTS_DISABLED")


def render(source):
    if len(source.encode("utf-8")) > MAX_SOURCE:
        raise ValueError("JSONNET_SOURCE_LIMIT")
    import _jsonnet
    try:
        result = _jsonnet.evaluate_snippet(
            SOURCE.name, source, import_callback=reject_import, max_stack=200
        )
    except RuntimeError:
        raise ValueError("JSONNET_EVALUATION_HOLD") from None
    if len(result.encode("utf-8")) > MAX_OUTPUT:
        raise ValueError("JSONNET_OUTPUT_LIMIT")
    value = json.loads(result)
    if not isinstance(value, dict):
        raise ValueError("JSONNET_EXPECTED_OBJECT")
    return value


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def check(rendered, existing):
    if canonical(rendered) != canonical(existing):
        raise ValueError("JSONNET_POLICY_DRIFT_HOLD")
    return hashlib.sha256(canonical(rendered)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true",
                        help="Print generated configuration only; never write a file.")
    args = parser.parse_args()
    material = render(SOURCE.read_text(encoding="utf-8"))
    if args.emit:
        print(json.dumps(material, indent=2, ensure_ascii=False, sort_keys=True))
        return
    digest = check(material, json.loads(POLICY.read_text(encoding="utf-8")))
    print("JANUS_JSONNET_POLICY_PARITY_PASS sha256=" + digest)


if __name__ == "__main__":
    main()
