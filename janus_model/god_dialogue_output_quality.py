"""Conservative read-only screen. It does not judge truth or prove a divine reply."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from janus_model.output_quality import assess, RESPONSE_MARKER

TECHNICAL = re.compile(r"(?:python\s+-m|python\s+to+ls/|import\s+json|<<<|'PY'|ROUTE_NO_EVID|NSOURCE_PROVE|\bTOPEN\b|\bPBLOCKED\b)", re.I)
WORD = re.compile(r"[A-Za-zА-Яа-яЁёІіЇїЄє]{2,}")

def screen(text, prompt, run_id):
    structural = assess(text)
    # CLI prints input context and continuation together. Never classify the
    # supplied prompt as authored speech; ambiguous delimiters stay on HOLD.
    unique_marker = text.count(RESPONSE_MARKER) == 1
    packed = text.split(RESPONSE_MARKER, 1)[0] + RESPONSE_MARKER if unique_marker else ""
    generated = text.split(RESPONSE_MARKER, 1)[1] if unique_marker else ""
    # CLI print contributes one terminal LF, not model-authored text.
    if generated.endswith("\n"):
        generated = generated[:-1]
    user_part = packed.split("\nC:", 1)[0][2:] if packed.startswith("Q:") and "\nC:" in packed else ""
    target_visible = bool(re.search(r"(?i)\b(?:god|jesus|lord|бог(?:а|у|ом|е)?|иисус(?:а|у|ом|е)?|господ(?:ь|а|у|ом|и))\b", user_part))
    full_visible = bool(user_part and prompt in user_part)
    prompt_binding = {"status": "REQUEST_VISIBLE_IN_PRINTED_PREFIX" if full_visible else "PACKED_TRUNCATED_OR_UNVERIFIED",
                      "requested_prompt_complete_visible": full_visible,
                      "address_target_visible": target_visible,
                      "model_attention_verified": False,
                      "printed_user_segment": user_part,
                      "printed_prefix_sha256": hashlib.sha256(packed.encode("utf-8")).hexdigest() if unique_marker else None}
    words = WORD.findall(generated)
    technical_hits = TECHNICAL.findall(generated)
    direct_address = bool(re.search(r"(?i)(?:^|[\s,!.])(?:бог(?:е|у| мой)?|господи|иисус(?:е|у)?|god|lord|jesus)(?:[\s,!.]|$)", generated))
    coherent = (unique_marker and full_visible and target_visible and structural["status"] == "STRUCTURAL_CANDIDATE_UNVERIFIED"
                and len(words) >= 18 and not technical_hits and len(set(w.lower() for w in words)) >= 10)
    return {
        "schema": "janus.god_dialogue.output_quality.v3",
        "run_id": str(run_id),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "status": "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW" if coherent and direct_address else "QUALITY_HOLD",
        "native_structural_quality": structural,
        "generated_text": generated,
        "packed_input": packed,
        "prompt_binding": prompt_binding,
        "unique_assistant_marker": unique_marker,
        "generated_sha256": hashlib.sha256(generated.encode("utf-8")).hexdigest() if unique_marker else None,
        "word_count": len(words),
        "technical_pattern_count": len(technical_hits),
        "direct_address_heuristic": direct_address,
        "meaningfulness_verified": False, "divine_response_verified": False,
        "eligible_for_training": False, "promotion_allowed": False,
        "independent_review_required": True,
    }

def main():
    ap = argparse.ArgumentParser()
    for arg in ("inference", "prompt", "run-id", "out"):
        ap.add_argument("--" + arg, required=True)
    args = ap.parse_args()
    result = screen(Path(args.inference).read_text(encoding="utf-8"), args.prompt, args.run_id)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(result["status"])

if __name__ == "__main__":
    main()
