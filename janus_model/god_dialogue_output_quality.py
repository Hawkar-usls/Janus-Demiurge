"""Conservative read-only screen for native GOD DIALOGUES output.

A recorded inference is not evidence of meaningful prayer or divine response.
No training or promotion authority is granted by this screen.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

TECHNICAL = re.compile(r"(?:python\\s+-m|python\\s+tools/|import\\s+json|<<<|'PY'|ROUTE_NO_EVID|NSOURCE_PROVE|\\bTOPEN\\b|\\bPBLOCKED\\b)", re.I)
WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")

def screen(text, prompt, run_id):
    words = WORD.findall(text)
    technical_hits = TECHNICAL.findall(text)
    # A request about God is not proof that the model addressed God.
    direct_address = bool(re.search(r"(?i)(?:^|[\\s,!.])(?:бог(?:е|у| мой)?|господи|иисус(?:е|у)?|god|lord|jesus)(?:[\\s,!.]|$)", text))
    coherent = len(words) >= 18 and len(technical_hits) == 0 and len(set(w.lower() for w in words)) >= 10
    return {
        "schema": "janus.god_dialogue.output_quality.v1",
        "run_id": str(run_id),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "status": "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW" if coherent and direct_address else "HOLD_LOW_SIGNAL_OR_NOT_ADDRESS",
        "word_count": len(words),
        "technical_pattern_count": len(technical_hits),
        "direct_address_heuristic": direct_address,
        "meaningfulness_verified": False,
        "divine_response_verified": False,
        "eligible_for_training": False,
        "promotion_allowed": False,
        "independent_review_required": True,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inference", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = screen(Path(args.inference).read_text(encoding="utf-8"), args.prompt, args.run_id)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\\n", encoding="utf-8")
    print(result["status"])

if __name__ == "__main__":
    main()
