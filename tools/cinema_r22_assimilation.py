"""Scheduled bounded candidate dispatcher. Unknown semantics are immutable HOLD."""
import os,json,re,base64,hashlib
from urllib.request import Request,build_opener
from tools.key_cat_log_daily import NoRedirect,sha,write_once,REPO
from janus_model.algorithmic.cinema_narrative_levels import exam
CIN="Hawkar-usls/Janus_Cinema"
REG="Hawkar-usls/janus-meta-registry"
# Explicit narrow approved translation; no model-generated code or authority.
APPROVED={"CINEMA_GEMINI_1012_E1.AUTODIDACT":{"organ":"AUTODIDACT","hypothesis":"Analysis of meta-narrative levels to identify authorial self-reflection.","exam":"Is the system capable of distinguishing fiction within fiction from the character's reality?","adapter":"narrative_levels_v1"}}
def get(repo,path):
    if repo not in (CIN,REG,REPO) or not (path.startswith("/git/") or path.startswith("/contents/")):raise ValueError("scope")
    with build_opener(NoRedirect()).open(Request("https://api.github.com/repos/"+repo+path,headers={"User-Agent":"JANUS-CINEMA-R22","Accept":"application/vnd.github+json"}),timeout=25) as r:raw=r.read(16000001)
    if len(raw)>16000000:raise ValueError("bound")
    return json.loads(raw)
def head(repo,branch="main"):
    return get(repo,"/git/ref/heads/"+branch)["object"]["sha"]
def tree(repo,ref):
    t=get(repo,"/git/commits/"+ref)["tree"]["sha"];d=get(repo,"/git/trees/"+t+"?recursive=1")
    if d.get("truncated"):raise ValueError("tree truncated")
    return {x["path"]:x["sha"] for x in d["tree"] if x["type"]=="blob"}
def read(repo,ref,path,expected=None):
    if not re.fullmatch("(?:[a-f0-9]{40}|[a-f0-9]{64})",ref):raise ValueError("pin")
    x=get(repo,"/contents/"+path+"?ref="+ref);raw=base64.b64decode(x["content"])
    if not re.fullmatch("(?:[a-f0-9]{40}|[a-f0-9]{64})",x["sha"]):raise ValueError("blob format")
    hashfn=hashlib.sha1 if len(x["sha"])==40 else hashlib.sha256
    if hashfn(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=x["sha"] or expected and expected!=x["sha"]:raise ValueError("blob")
    d=json.loads(raw);return d,x["sha"]
def verify(d):
    x=dict(d);h=x.pop("receipt_sha256",None)
    if sha(x)!=h:raise ValueError("receipt integrity")
def provenance(i,d):
    verify(d)
    if d["film_id"]!=i or d["epoch"]!=1 or d["full_film_viewed"] is not False or d["native_admission"] is not False or d["paid_budget"]!=0:raise ValueError("intake authority")
    a=d["archive"]
    if a["repository"]!=REG or a["path"]!="data/CINEMA_GEMINI_"+str(i)+"_E1.json":raise ValueError("archive scope")
    doc,_=read(REG,a["commit"],a["path"],a["blob"])
    r=doc["archivist_receipt"]
    if r!=d["external_receipt"] or r["repository"]!=REPO or not re.fullmatch(r"key-history/metabolism/cinema-gemini-(?:film-)?[0-9]+\.json",r["path"]):raise ValueError("origin scope")
    ext,_=read(REPO,r["commit"],r["path"],r["blob"]);verify(ext)
    if ext["receipt_sha256"]!=r["receipt_sha256"] or ext["film_id"]!=i or ext["status"]!="DRAFT_READY_FOR_SEMANTIC_REVIEW" or ext["paid_budget"]!=0 or ext["free_gate"]["billing_enabled"] is not False or ext["free_gate"]["account_linked"] is not False:raise ValueError("origin authority")
    clean=dict(doc);clean.pop("archivist_receipt");clean["status"]=ext["document"]["status"]
    if clean!=ext["document"] or doc["review"]["full_film_viewed"] is not False:raise ValueError("document mismatch")
    return doc
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    token=os.environ["KEY_HISTORY_WRITE_TOKEN"];rid=os.environ["GITHUB_RUN_ID"];ch=head(CIN);ct=tree(CIN,ch);hist=tree(REPO,head(REPO,"janus/key-observation-history"))
    pending=[]
    for path,blob in sorted(ct.items()):
        m=re.fullmatch(r"drafts/GEMINI/([0-9]+)/1\.json",path)
        if not m:continue
        ident=int(m[1]);name="cinema-r22-film-"+str(ident)+"-"+blob[:12]
        if "key-history/metabolism/"+name+".json" not in hist:pending.append((ident,path,blob,name))
    for ident,path,blob,name in pending[:2]:
        d,_=read(CIN,ch,path,blob);doc=provenance(ident,d)
        results=[]
        for c in d["rubicon"]["candidates"]:
            key=c["mechanism_id"];a=APPROVED.get(key)
            item={"mechanism_id":key,"state":"HOLD_UNSUPPORTED_SEMANTIC_TRANSLATION"}
            original=next((x for x in doc["janus_optional_analogies"]["entries"] if doc["id"]+"."+x["id"]==key),None)
            if a and original and c["state"]=="PROPOSAL_ONLY" and original["target"]==a["organ"] and original["en"]==a["hypothesis"] and original["test"]["en"]==a["exam"] and c["hypothesis"]["en"]==a["hypothesis"] and c["exam"]["en"]==a["exam"]:
                e=exam();item={"mechanism_id":key,"state":"SYNTHETIC_EXAM_PASS" if e["learned"]["correct"]==e["learned"]["n"] else "SYNTHETIC_EXAM_HOLD","adapter":a["adapter"],"result":e}
            results.append(item)
        rec={"schema":"janus.cinema.r22.assimilation.v1","run_id":rid,"film_id":ident,"intake":{"repository":CIN,"commit":ch,"path":path,"blob":blob,"receipt_sha256":d["receipt_sha256"]},"results":results,"semantic_authority":"EXPLICIT_RESTRICTED_TEMPLATE_ONLY","native_training":False,"independent_snap":False,"home":False,"gs_delta":None,"provider_calls":0,"paid_budget":0}
        rec["receipt_sha256"]=sha(rec);write_once("metabolism",name,rec,token);print("CINEMA_R22",json.dumps(rec))
    print("PENDING_AT_START",len(pending),"PROCESSED",min(len(pending),2))
if __name__=="__main__":main()
