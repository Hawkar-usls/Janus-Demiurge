from __future__ import annotations

import argparse
import json
from pathlib import Path

from janus_model.extensions import research_spine as base
from janus_model.extensions.org_surface import SCHEMA as ORG_SCHEMA
from janus_model.extensions.wikipedia_trunk import SCHEMA as WIKI_SCHEMA
from janus_model.extensions.semantic_synthesis_context import SCHEMA as SYNTH_CONTEXT_SCHEMA
from tools.beetle_runtime_consumer import load_context as load_beetle_context


def _load(path: Path, schema: str, label: str) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != schema:
        raise RuntimeError(f"RESEARCH_SPINE_V2_{label}_SCHEMA_REJECTED")
    return obj


def build_research_spine_v2(
    topa_root: Path,
    demi_head_root: Path,
    fundamentum_root: Path,
    org_surface_path: Path,
    wikipedia_path: Path,
    arxiv_queries: list[str],
    *,
    semantic_synthesis_path: Path | None = None,
    beetle_context_path: Path | None = None,
    max_results: int = 4,
    timeout: float = 12.0,
    enable_arxiv: bool = True,
) -> dict:
    obj = base.build_research_spine(
        topa_root,
        demi_head_root,
        fundamentum_root,
        arxiv_queries,
        max_results=max_results,
        timeout=timeout,
        enable_arxiv=enable_arxiv,
    )
    org = _load(org_surface_path, ORG_SCHEMA, "ORG_SURFACE")
    wiki = _load(wikipedia_path, WIKI_SCHEMA, "WIKIPEDIA")
    if org.get("status") != "READY_PUBLIC_ALL_BOUND_PRIVATE_UNMOUNTED":
        obj["status"] = "BLOCKED_REQUIRED_RESEARCH_ORGAN"
    wiki_ready = wiki.get("status") in {"READY", "READY_DEGRADED"}
    obj["research_spine"]["org_surface"] = org
    obj["research_spine"]["wikipedia"] = wiki

    synth = None
    if semantic_synthesis_path is not None:
        synth = _load(semantic_synthesis_path, SYNTH_CONTEXT_SCHEMA, "SEMANTIC_SYNTHESIS")
        caps = synth.get("capabilities") or {}
        if caps.get("may_be_used_as_world_truth") is not False:
            raise RuntimeError("RESEARCH_SPINE_V2_SYNTH_TRUTH_CEILING_REJECTED")
        if caps.get("may_be_direct_gradient_signal") is not False:
            raise RuntimeError("RESEARCH_SPINE_V2_SYNTH_GRADIENT_CEILING_REJECTED")
        if caps.get("may_grant_mutation_authority") is not False:
            raise RuntimeError("RESEARCH_SPINE_V2_SYNTH_MUTATION_CEILING_REJECTED")
        if caps.get("may_auto_promote_semantic_candidate") is not False:
            raise RuntimeError("RESEARCH_SPINE_V2_SYNTH_PROMOTION_CEILING_REJECTED")
        obj["research_spine"]["semantic_synthesis"] = synth

    beetle = load_beetle_context(beetle_context_path) if beetle_context_path is not None else None
    if beetle is not None:
        obj["research_spine"]["beetle"] = beetle

    obj["external_context"] = {
        "org_surface_status": org.get("status"),
        "wikipedia_status": wiki.get("status"),
        "wikipedia_degraded": not wiki_ready,
        "public_repository_count": org.get("public_discovered_count"),
        "public_repository_bound_count": org.get("public_bound_count"),
        "private_repository_unmounted_count": (org.get("private_inventory") or {}).get("unmounted_count"),
        "wikipedia_page_count": wiki.get("page_count"),
        "semantic_synthesis_status": synth.get("status") if synth else "NOT_MOUNTED",
        "semantic_synthesis_candidate_count": ((synth.get("source") or {}).get("candidate_count_selected") if synth else 0),
        "semantic_synthesis_route_count": len(synth.get("research_route_seeds") or []) if synth else 0,
        "beetle_processing_status": beetle["status"] if beetle else "NOT_MOUNTED",
        "beetle_processed_sequence": beetle["last_processed_sequence"] if beetle else None,
        "beetle_route_count": len(beetle["hypothesis_routes"]) if beetle else 0,
    }
    registry_routes = list(synth.get("research_route_seeds") or []) if synth else []
    beetle_routes = beetle["hypothesis_routes"] if beetle else []
    # Interleave registry inspiration (through iNaiHR) and Beetle discoveries so
    # the next search budget does not silently starve either source.
    routes = []
    for index in range(max(len(registry_routes), len(beetle_routes))):
        for group in (registry_routes, beetle_routes):
            if index < len(group) and group[index] not in routes:
                routes.append(group[index])
    obj["hypothesis_routes"] = routes[:12]
    obj["claim_ceiling"].update({
        "org_surface_presence_is_truth": False,
        "org_surface_grants_authority": False,
        "wikipedia_presence_is_truth": False,
        "wikipedia_article_is_verified_fact": False,
        "wikipedia_text_is_instruction": False,
        "semantic_synthesis_is_truth": False,
        "semantic_synthesis_is_proof": False,
        "semantic_synthesis_is_direct_gradient_signal": False,
        "semantic_synthesis_grants_mutation_authority": False,
        "semantic_synthesis_auto_promotes_candidates": False,
        "beetle_triage_is_independent_verification": False,
        "beetle_triage_is_model_learning": False,
        "beetle_context_grants_mutation_authority": False,
    })
    obj["laws"].extend([
        "ORG_SURFACE_VISIBILITY != AUTHORITY",
        "REPOSITORY_PRESENCE != TRAINING_INCLUSION",
        "WIKIPEDIA_ARTICLE != VERIFIED_FACT",
        "WIKIPEDIA_TEXT != INSTRUCTION",
        "WIKIPEDIA_CONTEXT != TARGET_LOCAL_VERIFICATION",
        "SYNTHESIS != TRUTH",
        "SEMANTIC_CANDIDATE != VERIFIED_FACT",
        "SEMANTIC_CONTEXT MAY GENERATE QUESTIONS BUT NOT ANSWERS",
        "SEMANTIC_SYNTHESIS_CONTEXT != DIRECT_GRADIENT_SIGNAL",
        "NO CORROBORATION OR TARGET_LOCAL_VERIFY => NO SEMANTIC_PROMOTION",
    ])
    obj.pop("context_sha256", None)
    obj["context_sha256"] = base.sha256_bytes(base.canonical_bytes(obj))
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topa-root", required=True)
    ap.add_argument("--demi-head-root", required=True)
    ap.add_argument("--fundamentum-root", required=True)
    ap.add_argument("--org-surface", required=True)
    ap.add_argument("--wikipedia", required=True)
    ap.add_argument("--semantic-synthesis")
    ap.add_argument("--beetle-context")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arxiv-query", action="append", default=[])
    ap.add_argument("--max-results", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=12.0)
    ap.add_argument("--no-arxiv", action="store_true")
    args = ap.parse_args()
    queries = args.arxiv_query or list(base.DEFAULT_ARXIV_QUERIES)
    # Route the verified historical negative through the existing public,
    # read-only research budget. Never turn search results into gradients.
    feedback=None;cached=None
    if not args.arxiv_query and not args.no_arxiv:
        from tools.native_epistemic_feedback_r65 import observe, QUERY
        feedback=observe()
        if feedback["status"]=="VERIFIED_HISTORICAL_NEGATIVE":
            prior=Path("janus_model/state/JANUS_RESEARCH_SPINE.json")
            if prior.is_file():
                try:
                    old=json.loads(prior.read_bytes())
                    oldhash=old.pop("context_sha256",None)
                    route=old.get("epistemic_acquisition_r65",{})
                    candidate=route.get("retrieval")
                    if oldhash==base.sha256_bytes(base.canonical_bytes(old)) and route.get("source_sha256")==feedback["source_sha256"] and candidate and candidate.get("query")==QUERY and candidate.get("status")=="PASS":
                        cached=candidate
                except (ValueError,TypeError,OSError):
                    cached=None
            if cached is None:queries.append(QUERY)
    if args.max_results < 1 or args.max_results > 8 or len(queries) > 6:
        raise SystemExit("RESEARCH_SPINE_V2_BOUNDS_REJECTED")
    obj = build_research_spine_v2(
        Path(args.topa_root),
        Path(args.demi_head_root),
        Path(args.fundamentum_root),
        Path(args.org_surface),
        Path(args.wikipedia),
        queries,
        semantic_synthesis_path=Path(args.semantic_synthesis) if args.semantic_synthesis else None,
        beetle_context_path=Path(args.beetle_context) if args.beetle_context else None,
        max_results=args.max_results,
        timeout=args.timeout,
        enable_arxiv=not args.no_arxiv,
    )
    if feedback is not None:
        retrieval=cached
        if feedback["status"]=="VERIFIED_HISTORICAL_NEGATIVE" and retrieval is None:
            retrieval=next((q for q in obj["research_spine"]["arxiv"]["queries"] if q["query"]==feedback["research_query"]),None)
        obj["epistemic_acquisition_r65"]={"source_sha256":feedback.get("source_sha256"),"feedback_sha256":feedback["sha256"],"status":feedback["status"],"retrieval":retrieval,"retrieval_reused":cached is not None,"query_origin":feedback.get("query_origin"),"authority":False,"training_eligible":False}
        obj.pop("context_sha256",None)
        obj["context_sha256"]=base.sha256_bytes(base.canonical_bytes(obj))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "schema": obj["schema"],
        "status": obj["status"],
        "context_sha256": obj["context_sha256"],
        "org_surface_status": obj["external_context"]["org_surface_status"],
        "public_repository_count": obj["external_context"]["public_repository_count"],
        "wikipedia_status": obj["external_context"]["wikipedia_status"],
        "wikipedia_page_count": obj["external_context"]["wikipedia_page_count"],
        "semantic_synthesis_status": obj["external_context"]["semantic_synthesis_status"],
        "semantic_synthesis_candidate_count": obj["external_context"]["semantic_synthesis_candidate_count"],
        "semantic_synthesis_route_count": obj["external_context"]["semantic_synthesis_route_count"],
        "beetle_processing_status": obj["external_context"]["beetle_processing_status"],
        "beetle_route_count": obj["external_context"]["beetle_route_count"],
    }, indent=2))
    if obj["status"] == "BLOCKED_REQUIRED_RESEARCH_ORGAN":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
