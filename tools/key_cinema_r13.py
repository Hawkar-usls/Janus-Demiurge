"""CINEMA R1.3: source-conditioned bilingual draft, bounded semantic rules only."""
import hashlib,json,os,re,unittest
from datetime import datetime,timezone
from html.parser import HTMLParser
from urllib.request import Request,build_opener
from tools.key_cat_log_daily import Hold,NoRedirect,sha,write_once
from tools.key_cinema_r11 import CAT,get,inspect
STATE="https://raw.githubusercontent.com/Hawkar-usls/Janus_Cinema/main/state/SPIRAL.json"
REPO="Hawkar-usls/Janus-Demiurge"
class Paragraphs(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.inside=False;self.parts=[];self.rows=[]
    def handle_starttag(self,t,a):
        if t=="p":self.inside=True;self.parts=[]
    def handle_endtag(self,t):
        if t=="p" and self.inside:self.rows.append(" ".join(" ".join(self.parts).split()));self.inside=False
    def handle_data(self,d):
        if self.inside:self.parts.append(d)
def draft(row,raw,experience):
    evidence=inspect(row,raw)
    p=Paragraphs();p.feed(raw.decode("utf-8",errors="replace"))
    # Reviewed bilingual semantic rule; unknown stories remain HOLD, not invented analyses.
    hits=[s for s in p.rows if re.search(r"\bvillage\b",s,re.I) and re.search(r"\bhire\b",s,re.I) and re.search(r"\bprotect\b",s,re.I) and re.search(r"\bwarriors\b",s,re.I)]
    if len(hits)!=1 or row["id"]!=1015:raise Hold("no_unique_reviewed_semantic_rule")
    evidence["matched_paragraph_sha256"]=hashlib.sha256(hits[0].encode()).hexdigest()
    evidence["scope"]="OFFICIAL_SYNOPSIS_RULE_MATCH"
    doc={"schema_version":"1.0.0","id":"CINEMA_SEVEN_SAMURAI_E1","title":{"ru":"Семь самураев","en":row["title"]},"languages":["ru","en"],"classification":"ARCHIVAL_CULTURAL_PHILOSOPHICAL_INTERPRETATION","authority":"non_scientific_non_executable","film":{"catalog_id":row["id"],"title":{"ru":"Семь самураев","en":row["title"]},"year":row["year"],"writer_director":row["director"]},"review":{"epoch":1,"mode":"SOURCE_STUDY","full_film_viewed":False,"origin":"AUTOMATED_REVIEWED_RULE_NOT_GENERAL_SEMANTIC_MODEL","experience_refs":experience},"abstract":{"ru":"Сообщество привлекает специалистов ради общей задачи.","en":"A community recruits specialists for a shared objective."},"plot":[{"ru":"Жители деревни обращаются к воинам за защитой.","en":"Villagers recruit warriors for protection.","source_ids":["S01"]}],"characters":[],"director_intent":{"ru":"Не установлено по синопсису.","en":"Not established from synopsis."},"symbolism":[],"interpretive_tensions":[{"ru":"Коллективная задача требует координации, но художественная аналогия не доказывает эффективность алгоритма.","en":"A collective objective suggests coordination, but narrative analogy does not prove algorithmic effectiveness."}],"critical_counterreading":{"ru":"Число агентов не гарантирует разнообразие навыков или независимость.","en":"Agent count does not guarantee skill diversity or independence."},"janus_optional_analogies":{"status":"PROPOSED_NOT_IMPLEMENTED","entries":[{"id":"SKILL_COVERAGE","target":"I0 / CHRONOS","ru":"Выбирать группу специалистов по покрытию требуемых навыков и ограниченному бюджету; при невозможности сохранять HOLD.","en":"Select specialists by required skill coverage under a bounded budget; retain HOLD if infeasible.","test":{"ru":"Сравнить с жадным выбором на отложенных задачах, проверить бюджет и покрытие.","en":"Compare with greedy selection on held-out tasks; check budget and coverage."}}]},"sources":[{"id":"S01","url":row["source_url"],"evidence":evidence}],"limits":["Official synopsis only; no complete viewing, dialogue or authorial intent.","Rule is authored; no general autonomous interpretation or model training."],"status":"SOURCE_STUDY_ARCHIVED__NATIVE_HOLD"}
    return doc
def state():
    with build_opener(NoRedirect()).open(Request(STATE,headers={"User-Agent":"JANUS-CINEMA-R13"}),timeout=20) as r:raw=r.read(500001)
    if len(raw)>500000:raise Hold("state_bound")
    d=json.loads(raw);h=d.pop("state_sha256")
    if h!=sha(d):raise Hold("state_integrity")
    s=d["source_study"]
    if s["epoch"]!=1 or s["next_film_id"]!=1015 or s["completed_this_epoch"]!=2:raise Hold("unsupported_projector_frontier")
    return h
def main():
    rid=os.environ["GITHUB_RUN_ID"];g=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal():raise Hold("runtime_scope")
    h=state();cat=json.loads(get(CAT));rows=[r for r in cat["films"] if r["id"]==1015]
    if len(rows)!=1 or rows[0]["source_url"]!="https://www.janusfilms.com/films/1015":raise Hold("catalog")
    name="cinema-r13-1015-e1"
    claim=write_once("reservations",name,{"schema":"janus.rowan.reservation.v1","organ":"cinema","request":name,"credits":0,"paid_budget":0,"run_id":rid},g)
    rec={"schema":"janus.cinema.archivist.receipt.v1","run_id":rid,"reservation":claim,"source_study_state":h,"provider_calls":0,"paid_budget":0,"status":"HOLD"}
    try:
        rec["document"]=draft(rows[0],get(rows[0]["source_url"]),["spiral:"+h]);rec["status"]="DRAFT_READY"
    except (Hold,OSError,ValueError) as e:rec["reason"]=type(e).__name__
    rec["receipt_sha256"]=sha(rec)
    c=write_once("metabolism",name,rec,g);print(json.dumps({"commit":c,"status":rec["status"],"receipt_sha256":rec["receipt_sha256"]}))
class Tests(unittest.TestCase):
    def setUp(self):self.row={"id":1015,"title":"Seven Samurai","year":1954,"director":"Akira Kurosawa","source_url":"https://www.janusfilms.com/films/1015"}
    def test_match(self):
        d=draft(self.row,b"<title>Seven Samurai</title><p>People in a village hire warriors to protect them.</p>",["x"])
        self.assertFalse(d["review"]["full_film_viewed"]);self.assertEqual(len(d["janus_optional_analogies"]["entries"]),1)
    def test_missing(self):
        with self.assertRaises(Hold):draft(self.row,b"<title>Seven Samurai</title><p>Unrelated</p>",["x"])
    def test_ambiguous(self):
        with self.assertRaises(Hold):draft(self.row,b"<title>Seven Samurai</title><p>village hire protect warriors</p><p>village hire protect warriors</p>",["x"])
    def test_title(self):
        with self.assertRaises(Hold):draft(self.row,b"<title>Other</title><p>village hire protect warriors</p>",["x"])
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
