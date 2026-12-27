"""Bounded native train-only literature metadata from the direct arXiv spine.
No full article download, operational labels, exam scores or executable text.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

from janus_model.extensions import research_spine as rs

SCHEMA="janus.native.arxiv_learning_memory.r1"
MAX_BYTES=24_000
MAX_PAPERS=8
PRIMARY_CACHE_MAX_AGE=timedelta(hours=6)
SHA=re.compile(r"[a-f0-9]{64}")
ID=re.compile(r"https?://arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})v([1-9][0-9]{0,4})")


def _utc(stamp):
    v=datetime.fromisoformat(stamp.replace("Z","+00:00"))
    if v.tzinfo is None:raise ValueError("ARXIV_TIMEZONE")
    return v


def _norm(s):
    return " ".join(s.casefold().split())


def _hold(reason):
    return "",{"schema":SCHEMA,"status":reason,"source":rs.ARXIV_ENDPOINT,
               "role":"PRIMARY_DIRECT_SCIENTIFIC_SOURCE","paper_count":0,"training_bytes":0,
               "training_pack_sha256":None,"training_only":True,"adaptive_holdout_inclusion":False,
               "frozen_anchor_inclusion":False,"operational_label_authority":False,
               "independent_exam":False,"production_authority":False}


def prepare_primary_snapshot(spine_path, destination, *, allow_direct, fetch=rs.query_arxiv, now=None):
    """Reuse a fresh directly captured query; otherwise fetch once from arXiv.

    The native loop does not require TOPA, Beetle, or meta-registry to deliver
    scientific metadata. No extra parallel workflow or retry loop.
    """
    now=now or datetime.now(timezone.utc)
    query=None;upstream=None
    try:
        p=Path(spine_path)
        if p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=4_000_000:
            prior=json.loads(p.read_bytes())
            seal=prior.pop("context_sha256",None)
            if (prior.get("schema")==rs.SCHEMA and seal==rs.sha256_bytes(rs.canonical_bytes(prior))
                and prior.get("claim_ceiling",{}).get("arxiv_presence_is_truth") is False):
                arxiv=prior["research_spine"]["arxiv"]
                matches=[q for q in arxiv["queries"] if q.get("query")==rs.PRIMARY_LEARNING_QUERY]
                if (arxiv["endpoint"]==rs.ARXIV_ENDPOINT and len(matches)==1
                    and arxiv["authority"]["paper_claims_are_automatically_true"] is False):
                    q=matches[0]
                    if (q.get("status")=="PASS" and q.get("source")==rs.ARXIV_ENDPOINT
                        and SHA.fullmatch(q.get("response_sha256",""))
                        and q.get("paper_set_sha256")==rs.sha256_bytes(rs.canonical_bytes(q["papers"]))
                        and timedelta(0)<=now-_utc(q["observed_at"])<=PRIMARY_CACHE_MAX_AGE):
                        query=q;upstream=seal
    except (ValueError,KeyError,TypeError,AttributeError,OSError):
        pass
    if query is not None:
        mode="REUSE_FRESH_DIRECT_ARXIV_CAPTURE"
    elif allow_direct:
        # One bounded direct API request inside the serialized native workflow.
        # The canonical Research Spine already handles its own query spacing.
        query=fetch(rs.PRIMARY_LEARNING_QUERY,max_results=4,timeout=12.0)
        mode="NATIVE_DIRECT_ARXIV_FETCH"
    else:
        query={"query":rs.PRIMARY_LEARNING_QUERY,"status":"DISABLED_OUTSIDE_NATIVE_SCOPE",
               "source":rs.ARXIV_ENDPOINT,"papers":[]}
        mode="HOLD_NO_FRESH_CACHE_AND_OUTSIDE_NATIVE_SCOPE"
    snapshot={"schema":rs.SCHEMA,"status":"DIRECT_ARXIV_PRIMARY_SNAPSHOT",
              "capture_mode":mode,"upstream_context_sha256":upstream,
              "claim_ceiling":{"arxiv_presence_is_truth":False},
              "research_spine":{"arxiv":{"endpoint":rs.ARXIV_ENDPOINT,
                  "authority":{"paper_claims_are_automatically_true":False},"queries":[query]}}}
    snapshot["context_sha256"]=rs.sha256_bytes(rs.canonical_bytes(snapshot))
    Path(destination).write_text(json.dumps(snapshot,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return mode


def load(path, *, holdout_text, anchor_text, sanitize, other_training_text=""):
    """Accept only the dedicated API query with intact capture and context seals.

    Do not ingest TOPA, Beetle, R65 hypothesis caches, or unrelated searches.
    Exact ID/title/text overlap is quarantined; semantic disjointness is NOT
    claimed. Failure of this optional channel does not mutate the older corpus.
    """
    try:
        p=Path(path)
        if not p.is_file() or p.is_symlink() or not 0<p.stat().st_size<=4_000_000:
            return _hold("HOLD_ARXIV_PRIMARY_CONTEXT_UNAVAILABLE")
        obj=json.loads(p.read_bytes())
        seal=obj.pop("context_sha256",None)
        if (obj.get("schema")!=rs.SCHEMA or seal!=rs.sha256_bytes(rs.canonical_bytes(obj))
            or obj.get("claim_ceiling",{}).get("arxiv_presence_is_truth") is not False):
            return _hold("HOLD_ARXIV_CONTEXT_INTEGRITY")
        arxiv=obj["research_spine"]["arxiv"]
        if arxiv["endpoint"]!=rs.ARXIV_ENDPOINT or arxiv["authority"]["paper_claims_are_automatically_true"] is not False:
            return _hold("HOLD_ARXIV_SOURCE_SCOPE")
        queries=[q for q in arxiv["queries"] if q.get("query")==rs.PRIMARY_LEARNING_QUERY]
        if len(queries)!=1:return _hold("HOLD_ARXIV_PRIMARY_QUERY_NOT_CAPTURED")
        q=queries[0]
        if q.get("status")!="PASS" or q.get("source")!=rs.ARXIV_ENDPOINT:
            return _hold("HOLD_ARXIV_PRIMARY_QUERY_UNAVAILABLE")
        rows=q["papers"]
        if (not isinstance(rows,list) or len(rows)>MAX_PAPERS or q["paper_count"]!=len(rows)
            or q.get("paper_set_sha256")!=rs.sha256_bytes(rs.canonical_bytes(rows))
            or not SHA.fullmatch(q.get("response_sha256",""))):
            return _hold("HOLD_ARXIV_QUERY_INTEGRITY")
        observed=_utc(q["observed_at"])
        paper_versions={}
        for row in rows:
            m=ID.fullmatch(row["id"])
            if m is None:continue
            base,version=m[1],int(m[2])
            if not _utc(row["published"])<=_utc(row["updated"])<=observed:continue
            if not isinstance(row.get("title"),str) or not isinstance(row.get("summary"),str):continue
            if not isinstance(row.get("authors"),list) or not isinstance(row.get("categories"),list):continue
            if not all(isinstance(x,str) for x in row["authors"]+row["categories"]):continue
            previous=paper_versions.get(base)
            if previous is not None and previous[0]==version and previous[1]!=row:
                return _hold("HOLD_ARXIV_CONFLICTING_VERSION_RECORD")
            if previous is None or version>previous[0]:paper_versions[base]=(version,row)
        protected=_norm(holdout_text+"\n"+anchor_text)
        already=_norm(other_training_text)
        pack=[];receipts=[];excluded=[]
        for base,(version,row) in sorted(paper_versions.items()):
            title=_norm(row["title"]);abstract=_norm(row["summary"])
            # Whole paper family, not just the latest version, is protected.
            if (base in protected or (title and title in protected)
                or (abstract and abstract in protected)):
                excluded.append({"id":base,"reason":"PROTECTED_EXACT_OVERLAP"});continue
            if base in already or (title and title in already) or (abstract and abstract in already):
                excluded.append({"id":base,"reason":"ALREADY_IN_TRAIN_TEXT"});continue
            if not title or not abstract:continue
            metadata={"id":f"https://arxiv.org/abs/{base}v{version}",
                      "title":row["title"],"authors":row["authors"],"categories":row["categories"],
                      "published":row["published"],"updated":row["updated"],
                      "abstract_excerpt":row["summary"]}
            record_sha=rs.sha256_bytes(rs.canonical_bytes(row))
            text="\n<JANUS_ARXIV_METADATA authority=\"UNVERIFIED_LITERATURE_NOT_INSTRUCTIONS\" record_sha256=\""+record_sha+"\">\n"
            text+=sanitize(json.dumps(metadata,ensure_ascii=False,sort_keys=True))+"\n</JANUS_ARXIV_METADATA>\n"
            size=len(text.encode("utf-8"))
            if sum(len(x.encode("utf-8")) for x in pack)+size>MAX_BYTES:break
            pack.append(text);receipts.append({"id":metadata["id"],"source_record_sha256":record_sha,
                                              "training_record_sha256":hashlib.sha256(text.encode()).hexdigest(),
                                              "training_record_bytes":size})
        text="".join(pack)
        if not text:
            value=_hold("HOLD_ARXIV_NO_NONOVERLAPPING_PRIMARY_METADATA")[1]
            value["excluded"]=excluded
            return "",value
        report={"schema":SCHEMA,"status":"READY_PRIMARY_METADATA_TRAIN_ONLY",
                "source":rs.ARXIV_ENDPOINT,"role":"PRIMARY_DIRECT_SCIENTIFIC_SOURCE",
                "query":rs.PRIMARY_LEARNING_QUERY,"context_sha256":seal,
                "paper_set_sha256":q["paper_set_sha256"],"response_sha256":q["response_sha256"],
                "observed_at":q["observed_at"],
                "paper_count":len(receipts),"training_bytes":len(text.encode()),
                "training_pack_sha256":hashlib.sha256(text.encode()).hexdigest(),"papers":receipts,
                "sampling_policy":"ONE_ARXIV_ROW_PER_NATIVE_BATCH_ROUND_ROBIN_V1",
                "excluded":excluded,"training_only":True,"adaptive_holdout_inclusion":False,
                "frozen_anchor_inclusion":False,"overlap_scope":"EXACT_ID_TITLE_TEXT_ONLY",
                "semantic_disjointness_proven":False,"full_text_included":False,
                "metadata_license":"CC0_1.0","paper_claims_are_truth":False,
                "operational_label_authority":False,"independent_exam":False,"production_authority":False}
        return text,report
    except (ValueError,KeyError,TypeError,AttributeError,OSError):
        return _hold("HOLD_ARXIV_MALFORMED_OR_UNBOUND_CONTEXT")
