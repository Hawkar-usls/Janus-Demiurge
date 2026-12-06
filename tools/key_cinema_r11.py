"""R1.1 central cinema broker: public direct intake; paid routes fail closed."""
import hashlib, json, os, re, unittest
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.request import Request, build_opener
from urllib.error import HTTPError
from tools.key_cat_log_daily import Hold, NoRedirect, canon, sha, safe_call, write_once
REPO="Hawkar-usls/Janus-Demiurge"
HISTORY="janus/key-observation-history"
CAT="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/8efcc95efb4dad390cc20d1095d3192620ee999a/data/JANUS_FILMS_LIBRARY.json"
ROUTES="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/main/data/JANUS-KEY-R32-RESOURCE-FEDERATION-RAW-RECEIPT.json"
PRIORITY=(1048,1015,1825)
def get(url,limit=600000):
    if url not in (CAT,ROUTES) and not re.fullmatch(r"https://www\.janusfilms\.com/films/[0-9]+",url) and not re.fullmatch(r"https://raw\.githubusercontent\.com/Hawkar-usls/Janus-Demiurge/janus/key-observation-history/key-history/metabolism/cinema-r11-[0-9]+\.json",url):raise Hold("source_denied")
    with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"JANUS-CINEMA-R1.1 bibliographic research"}),timeout=25) as r:
        raw=r.read(limit+1)
    if len(raw)>limit:raise Hold("response_bound")
    return raw
def project(cat,completed):
    rows=cat["films"]
    ids=[x["id"] for x in rows]
    if len(ids)!=1202 or len(set(ids))!=1202:raise Hold("catalog_identity")
    rank={n:i for i,n in enumerate(PRIORITY)}
    for row in sorted(rows,key=lambda x:(rank.get(x["id"],len(rank)),x["id"])):
        if row["id"] not in completed:return row
    return None
def route_plan(reg):
    if not isinstance(reg.get("resources"),dict):raise Hold("resource_schema")
    return [{"id":"direct_official","status":"FREE_PUBLIC_GET","external_credits":0}]+[{"id":k,"capabilities":v["capabilities"],"historical_state":v["state"],"status":"HOLD_NO_FRESH_SHARED_QUOTA_AUTHORITY"} for k,v in sorted(reg["resources"].items())]
def reserve(ledger,organ,provider,request,units,free_remaining,cap_verified):
    # Shared policy primitive, not yet wired into legacy routes; no metered execution here.
    if type(units) is not int or units<0 or type(free_remaining) is not int or free_remaining<0 or cap_verified is not True:raise Hold("quota_unverified")
    if not re.fullmatch(r"[a-z0-9_-]+",request) or not re.fullmatch(r"[a-z0-9_-]+",organ):raise Hold("request_identity")
    if request in ledger["reservations"]:raise Hold("duplicate")
    if units>ledger["limits"].get(provider,0)-sum(v["units"] for v in ledger["reservations"].values() if v["provider"]==provider) or units>free_remaining:raise Hold("quota_exhausted")
    new=json.loads(json.dumps(ledger));new["reservations"][request]={"organ":organ,"provider":provider,"units":units,"paid_budget":0}
    return new
class Page(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.active=False;self.titles=[]
    def handle_starttag(self,t,a):
        if t=="title":self.active=True
    def handle_endtag(self,t):
        if t=="title":self.active=False
    def handle_data(self,d):
        if self.active:self.titles.append(d)
def inspect(row,raw):
    p=Page();p.feed(raw.decode("utf-8",errors="replace"));title=" ".join(" ".join(p.titles).split())
    if not title or row["title"].casefold() not in title.casefold():raise Hold("source_title_mismatch")
    return {"url":row["source_url"],"page_title":title[:240],"source_sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"scope":"OFFICIAL_PAGE_IDENTITY_ONLY","raw_persisted":False}
def main():
    rid=os.environ["GITHUB_RUN_ID"];g=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal():raise Hold("runtime_scope")
    cat=json.loads(get(CAT));reg=json.loads(get(ROUTES));completed=set()
    # One bounded batch per invocation; inspect up to 12 previous receipts.
    for _ in range(12):
        row=project(cat,completed)
        if row is None:return
        ident=row["id"]; name="cinema-r11-"+str(ident)
        u="https://raw.githubusercontent.com/Hawkar-usls/Janus-Demiurge/"+HISTORY+"/key-history/metabolism/"+name+".json"
        try:
            old=json.loads(get(u))
            digest=old.pop("receipt_sha256",None)
            if digest!=sha(old) or old.get("film",{}).get("id")!=ident:raise Hold("history_invalid")
            completed.add(ident)
        except HTTPError as e:
            if e.code==404:break
            raise
    else:raise Hold("batch_scan_limit")
    if row["source_url"]!="https://www.janusfilms.com/films/"+str(ident):raise Hold("source_identity")
    # Durable create-only reservation precedes source request, including zero-credit routes.
    ledger=reserve({"limits":{"direct_official":0},"reservations":{}},"cinema","direct_official",name,0,0,True)
    claim=write_once("reservations",name,{"schema":"janus.rowan.reservation.v1","request":name,"ledger":ledger,"run_id":rid,"no_retry":True},g)
    receipt={"schema":"janus.key.cinema.r11.receipt.v1","film":row,"run_id":rid,"catalog_sha256":sha(cat),"request":name,"reservation":claim,"routes":route_plan(reg),"provider_calls":0,"external_credits":0,"paid_budget":0,"native_training":False,"status":"HOLD","utc":datetime.now(timezone.utc).isoformat()}
    try:
        receipt["source"]=inspect(row,get(row["source_url"]));receipt["status"]="OFFICIAL_SOURCE_OBSERVED"
    except (Hold,OSError,ValueError) as e:receipt["reason"]=type(e).__name__
    receipt["receipt_sha256"]=sha(receipt)
    c=write_once("metabolism",name,receipt,g)
    print(json.dumps({"receipt":receipt,"commit":c},ensure_ascii=False))
class Tests(unittest.TestCase):
    def test_project(self):
        cat={"films":[{"id":i} for i in range(1,1203)]}
        self.assertEqual(project(cat,set())["id"],1048)
        self.assertEqual(project(cat,{1048})["id"],1015)
    def test_quota_shared(self):
        d={"limits":{"p":2},"reservations":{}}
        d=reserve(d,"cinema","p","a",1,2,True);d=reserve(d,"cosmos","p","b",1,1,True)
        with self.assertRaises(Hold):reserve(d,"cinema","p","c",1,9,True)
        with self.assertRaises(Hold):reserve(d,"cosmos","p","b",0,0,True)
    def test_unknown_cap(self):
        with self.assertRaises(Hold):reserve({"limits":{"p":2},"reservations":{}},"cinema","p","a",1,2,False)
    def test_no_metered_route(self):
        self.assertTrue(all(x["status"].startswith("HOLD") for x in route_plan({"resources":{"p":{"capabilities":[],"state":"READY"}}})[1:]))
    def test_identity(self):
        self.assertEqual(inspect({"title":"Rashomon","source_url":"https://www.janusfilms.com/films/1048"},b"<title>Janus Films - Rashomon</title>")["scope"],"OFFICIAL_PAGE_IDENTITY_ONLY")
        with self.assertRaises(Hold):inspect({"title":"Rashomon"},b"<title>Other</title>")
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
