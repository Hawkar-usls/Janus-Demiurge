"""Full organ coverage admission and original SAMURAI replay.
Discovery is read-only; source matches are candidates, never execution proof.
No arbitrary source execution, no external provider calls, no paid resources.
"""
import argparse,collections,hashlib,importlib.util,json,os,pathlib,re,sys,urllib.request,urllib.error
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blob(p):
    b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def norm(x):return re.sub(r"[^a-z0-9]","",x.lower())
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
EXTRA="QATAR SELF_TACHYON LINGUA_ANIMA TRIFORCE VOCAD AKINATOR AIFC INAIHR SKINGPT JGPT_BRAIN_TRIO".split()
METRICS="INT WIS MEM SPD PRE LING ADAPT SYNC IMM ENG".split()
ALIASES={"BITMAKER":["beatmaker","bitmaker","brainwave"],"SNAP":["snap"],"HRAIN":["hrain"],"INAIHR":["inaihr"],"AI_ACADEMY":["aiacademy"],"ARMOR_OF_GOD":["armorofgod","armor"],"FLANDERS_HOUSE":["flanders"],"MCP_CORE":["mcpcore"],"META_REGISTRY":["metaregistry"],"JGPT_BRAIN_TRIO":["j gpt brain trio","braintrio"],"I0":["i0"],"DEMI_HEAD":["demihead"],"KEY":["keyfederation","keymaster"],"LINGUA_ANIMA":["linguaanima"],"SAMURAI":["samurai"]}
REPOS="Janus-Demiurge Demi_Head janus-lapis Janus_Genesis Janus-mcp-core Janus_Cinema Janus-Cosmos janus-distributed-ai-swarm The-Voice-of-Janus Janus-HELIOS janus-meta-registry TOPA aura-oracle-tg -Terminal-for-Janus Janus JANUS-MACHINE-MARKET Hrain iNaiHR SkinGPT AIFC Janus-Fundamentum janus-gateway JanusMMORPG Janus-Casino Fast-CAT-SHAiTan Janus-Portal janus-io".split()
def get(path):
    req=urllib.request.Request("https://api.github.com"+path,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    with urllib.request.urlopen(req,timeout=20) as r:return json.load(r)
def main(a):
    o=a.out;o.mkdir(parents=True,exist_ok=True)
    sam_path=a.samurai/"tools/samurai_r52_selective_intelligence.py"
    assert blob(sam_path)=="081b031c57c649201277b8aea6012a7b58609e89"
    sam=load("original_samurai",sam_path)
    tests=sam.checks()
    write(o/"samurai-selftest.json",{"original_blob":blob(sam_path),"checks":tests,"status":"PASS","scope":"original reference self-test only"})
    print("SAMURAI_ORIGINAL_SELFTEST "+str(tests),flush=True)
    pulse=a.tachyon/"tools/organism_living_pulse_r11.py";s=pulse.read_text()
    # Parse literal assignments structurally, not quote style; never execute catalog source.
    import ast
    tree=ast.parse(s)
    catalog={}
    for node in tree.body:
        if not isinstance(node,ast.Assign):continue
        for target in node.targets:
            if not isinstance(target,ast.Name) or target.id not in ("CATALOG","EXTRA"):continue
            expr=node.value
            if not isinstance(expr,ast.Call) or not isinstance(expr.func,ast.Attribute) or expr.func.attr!="split" or expr.args or expr.keywords:raise ValueError("unexpected catalog expression")
            catalog[target.id]=ast.literal_eval(expr.func.value).split()
    slots=catalog["CATALOG"]+catalog["EXTRA"]
    assert len(slots)==73 and len(set(slots))==73
    slots+=EXTRA;assert len(slots)==83 and len(set(slots))==83
    prev=a.parent;report=read(prev/"result.json");rows=read(prev/"exam.json");assert len(rows)==64 and report["status"]=="SHADOW_FAIL"
    assert sha(prev/"qatar-sense-candidate.pt")==report["qatar_candidate_sha256"]=="9c73f547de347d89f3169dc15b672fae82407bf467d790a3851a51618e98ca64"
    # Check original SAMURAI's actual three-valued lookup on local experiment facts.
    # Its source accepts only kind='synthetic'; this adapter uses explicitly scoped
    # experimental predicates, not natural-language truth or external authority.
    # Prior observed rows replayed; no claim of prospective evaluation.
    checks=[];counts=collections.Counter();routes=collections.Counter()
    for i,r in enumerate(rows):
        q=(i,"route","eligible");p=(i,"route","source_protected");u=(i,"route","unverified_truth")
        f=((q,bool(r["family"] is not None),"synthetic"),(p,True,"synthetic"),(u,True,"external"))
        queries=((q,p,u),)
        expected=sam.session(f,queries,"scan")[0];actual,rt=sam.session(f,queries,"adaptive")
        assert actual==expected and actual[2]=="UNKNOWN"
        permit=actual[:2]==["TRUE","TRUE"]
        # Actual previously selected route, then enforce an original SAMURAI guard.
        proposed=bool(r["choices"]["guarded_route"]);selected=permit and proposed
        counts["proposed"]+=int(proposed);counts["selected"]+=int(selected)
        counts["blocked"]+=int(proposed and not permit)
        for k,v in rt.items():routes[k]+=v
        # Negative injection: contradictory eligibility and unverified external facts.
        conflict=f+((q,not bool(r["family"] is not None),"synthetic"),)
        neg=sam.session(conflict,queries,"adaptive")[0];assert neg[0]=="UNKNOWN" and neg[2]=="UNKNOWN"
        assert not (neg[:2]==["TRUE","TRUE"])
        checks.append({"source":r["source"],"lang":r["lang"],"scan":expected,"adaptive":actual,"proposed":proposed,"selected":selected,"contradiction":neg,"score":r["scores"]["always_context" if selected else "direct"]})
    write(o/"samurai-replay.json",checks)
    print("SAMURAI_REPLAY "+json.dumps({"cases":len(checks),"conflict_rejections":len(checks),"counts":dict(counts)},ensure_ascii=True),flush=True)
    # Real repository discovery with immutable tree SHAs. Never execute arbitrary discovered modules.
    inventory=[];candidates={k:[] for k in slots}
    for repo in REPOS:
        try:
            base="/repos/Hawkar-usls/"+repo
            meta=get(base);ref=meta["default_branch"];head=get(base+"/commits/"+ref)["sha"]
            tree=get(base+"/git/trees/"+head+"?recursive=1")
            paths=[x["path"] for x in tree["tree"] if x["type"]=="blob" and x["path"].endswith((".py",".cpp",".h",".ino",".ts",".js",".rs",".go",".yml",".yaml",".json"))]
            inventory.append({"repo":repo,"head":head,"tree_truncated":tree.get("truncated",False),"eligible_files":len(paths),"status":"OBSERVED"})
            for k in slots:
                if k in METRICS:continue
                aa=[norm(x) for x in ALIASES.get(k,[k])]
                hits=[p for p in paths if any(z in norm(pathlib.PurePosixPath(p).stem) for z in aa if len(z)>=3)]
                # Limit displayed candidates only, not underlying count.
                if hits:candidates[k].append({"repo":repo,"commit":head,"count":len(hits),"paths":hits[:6]})
        except Exception as e:inventory.append({"repo":repo,"status":"UNKNOWN","reason":type(e).__name__})
    write(o/"repository-inventory.json",inventory)
    verified_prior={"QATAR","TACHYON","SELF_TACHYON","BITMAKER","NIMB","FLOW","ANARCHY","EGO"}
    entries=[]
    for k in slots:
        if k=="SAMURAI":
            status="EXECUTED_REPLAY";detail="original R5.2 scan/adaptive parity, conflict UNKNOWN, route guard; no fresh translation"
        elif k in verified_prior:
            status="PRIOR_EXPERIMENT_EXECUTED";detail="R1.2 evidence, not fresh live invocation in this audit"
        elif k in METRICS:
            status="METRIC_NOT_MEASURED";detail="measurement slot, not callable organ; metric-specific exam required"
        elif k=="LINGUA_ANIMA":
            status="ISOLATION_VERIFIED_PRIOR";detail="must not be translated via QATAR; native routing handshake still absent"
        else:
            status="SOURCE_CANDIDATE_ONLY" if candidates[k] else "UNKNOWN";detail="no authenticated callable adapter, no execution receipt"
        entries.append({"organ":k,"status":status,"detail":detail,"source_candidates":candidates[k]})
    # Strict admission: prior receipts and source matches cannot substitute fresh calls.
    complete=[e["organ"] for e in entries if e["status"]=="EXECUTED_REPLAY"]
    unresolved=[e["organ"] for e in entries if e["status"]!="EXECUTED_REPLAY"]
    write(o/"organ-contract.json",{"slots":entries,"unresolved":unresolved,"full_admission":False,"admission_rule":"per-slot typed interface, actual call/measurement, scoped receipt, independent validity; isolation tests for excluded routes; never pass by name or file presence"})
    result={"status":"HOLD_INCOMPLETE_FEDERATION","catalog_slots":len(slots),"repositories_observed":sum(r["status"]=="OBSERVED" for r in inventory),"repositories_total":len(inventory),"source_candidate_slots":sum(bool(x) for x in candidates.values()),"samurai_original_blob":blob(sam_path),"samurai_original_checks":tests,"samurai_replay_cases":len(checks),"samurai_conflict_rejections":len(checks),"samurai_routes":dict(routes),"samurai_selected":dict(counts),"samurai_replay_mean_char_f1":sum(c["score"] for c in checks)/len(checks),"status_counts":dict(collections.Counter(e["status"] for e in entries)),"unresolved":unresolved,"native_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0,"scope":"read-only source discovery plus original SAMURAI retrospective guard against actual R1.2 records; not all-organ execution, not a fresh cognitive exam"}
    write(o/"result.json",result);print("FULL_ORGAN_FEDERATION_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("samurai","tachyon","parent","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    main(p.parse_args())
