"""Read-only external provenance intake. NOT MAAT scoring or operational outcome evidence."""
import hashlib
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("runtime/g67-external-provenance-r1/receipt.json")
UA = "JANUS-G67-Provenance-Audit/1.0 (research; read-only)"
ATOM = "{http://www.w3.org/2005/Atom}"
def sha(data):
    return hashlib.sha256(data).hexdigest()
def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json, application/atom+xml"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError("EXTERNAL_SOURCE_SIZE_LIMIT")
        return data

def main():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("ACTIONS_ONLY")
    if os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("REPOSITORY_MISMATCH")
    if os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise RuntimeError("MAIN_ONLY")
    report = {"schema":"janus.g67.external_provenance_quarantine.r1",
              "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),
              "training_admitted":False, "exam_admitted":False,
              "operational_success":0, "operational_failure":0,
              "no_candidate_scoring":True,"production_authority":False,
              "disjointness_proven":False,"maat_status":"HOLD",
              "sources":[],"errors":[]}
    try:
        query = urllib.parse.urlencode({"action":"query","format":"json","formatversion":"2",
                "prop":"revisions","titles":"Machine learning",
                "rvprop":"ids|timestamp|sha1","rvlimit":"1"})
        url = "https://en.wikipedia.org/w/api.php?" + query
        data = fetch(url)
        pages = json.loads(data)["query"]["pages"]
        page = pages[0]
        revision = page["revisions"][0]
        if not all(k in revision for k in ("revid","timestamp","sha1")):
            raise ValueError("WIKIPEDIA_REVISION_PROVENANCE_MISSING")
        report["sources"].append({"provider":"wikipedia","url":url,
            "pageid":page["pageid"],"title":page["title"],
            "revid":revision["revid"],"revision_timestamp":revision["timestamp"],
            "revision_sha1":revision["sha1"],"response_sha256":sha(data),
            "role":"QUARANTINE_UNLABELLED_EXTERNAL_SOURCE"})
    except Exception as exc:
        report["errors"].append({"provider":"wikipedia","error":type(exc).__name__ + ":" + str(exc)[:160]})
    try:
        query = urllib.parse.urlencode({"search_query":"cat:cs.LG","start":"0","max_results":"3",
                                         "sortBy":"submittedDate","sortOrder":"descending"})
        url = "https://export.arxiv.org/api/query?" + query
        data = fetch(url)
        root = ET.fromstring(data)
        entries = []
        for item in root.findall(ATOM+"entry"):
            identifier = item.findtext(ATOM+"id")
            updated = item.findtext(ATOM+"updated")
            published = item.findtext(ATOM+"published")
            if not all((identifier,updated,published)) or not identifier.startswith("http"):
                raise ValueError("ARXIV_ENTRY_PROVENANCE_MISSING")
            entries.append({"id":identifier,"updated":updated,"published":published})
        if not entries:
            raise ValueError("ARXIV_NO_ENTRIES")
        report["sources"].append({"provider":"arxiv","url":url,
            "response_sha256":sha(data),"entries":entries,
            "role":"QUARANTINE_UNLABELLED_EXTERNAL_SOURCE"})
    except Exception as exc:
        report["errors"].append({"provider":"arxiv","error":type(exc).__name__ + ":" + str(exc)[:160]})
    report["source_count"] = len(report["sources"])
    report["sha256"] = sha(json.dumps(report,sort_keys=True,ensure_ascii=False).encode())
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    print("G67_EXTERNAL_PROVENANCE="+json.dumps(report,sort_keys=True))
    if report["errors"]:
        raise RuntimeError("EXTERNAL_PROVENANCE_INCOMPLETE")
if __name__ == "__main__":
    main()
