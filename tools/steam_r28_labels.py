"""R2.8 AION label provenance audit. Aggregate outputs only."""
import collections,csv,io,json,hashlib
from tools.steam_r27_schema import EXPECTED_SHA

def audit(z,sha):
    if sha!=EXPECTED_SHA:return {"status":"HOLD_SOURCE_DRIFT"}
    tables={}
    for f in z.infolist():
        if "/(after) " not in f.filename or not f.filename.endswith(".csv"):continue
        if f.file_size>32*1024*1024:raise ValueError("prepared table size")
        raw=z.read(f)
        reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if not {"Actor","A_Acc","Type"}<=set(reader.fieldnames or []):raise ValueError("schema")
        actors={};counts=collections.Counter();duplicates=0;blank=0
        for r in reader:
            actor=r["Actor"].strip();acc=r["A_Acc"].strip();label=r["Type"].strip().lower()
            if not actor or not acc:blank+=1
            if actor in actors:duplicates+=1
            actors[actor]=(acc,label)
            counts[label if label in ("bot","human","normal","0","1") else "OTHER"]+=1
        name=f.filename.rsplit("/",1)[-1]
        tables[name]={"actors":actors,"counts":dict(counts),"duplicates":duplicates,"blank":blank,"sha256":hashlib.sha256(raw).hexdigest()}
    if len(tables)!=5:return {"status":"HOLD_TABLE_COUNT","tables":len(tables)}
    ref=tables["(after) Player information features.csv"]["actors"]
    result={}
    for name,t in tables.items():
        a=t["actors"];common=set(a)&set(ref)
        result[name]={"unique_actors":len(a),"counts":t["counts"],"duplicates":t["duplicates"],"blank_keys":t["blank"],"common_with_player_info":len(common),"missing_vs_reference":len(set(ref)-set(a)),"extra_vs_reference":len(set(a)-set(ref)),"label_disagreements":sum(a[k][1]!=ref[k][1] for k in common),"account_disagreements":sum(a[k][0]!=ref[k][0] for k in common),"sha256":t["sha256"]}
    # Weka reported totals only, not individual predictions or feature rules.
    import re
    reports=[]
    for f in z.infolist():
        if "/1_3_Classification" not in "/"+f.filename or not f.filename.endswith(".txt") or f.file_size>1000000:continue
        s=z.read(f).decode("utf-8",errors="replace")
        total=re.findall(r"Total Number of Instances\s+(\d+)",s)
        reports.append({"file":f.filename.rsplit("/",1)[-1],"reported_instance_totals":[int(x) for x in total[:10]]})
    return {"status":"LABEL_PROVENANCE_AUDITED","tables":result,"reference_unique_accounts":len({a for a,l in ref.values()}),"weka_report_totals":reports,"published_bot_count":7702,"training_admission":False,"reason":"published label count discrepancy requires source reconciliation","identifiers_exported":False}
