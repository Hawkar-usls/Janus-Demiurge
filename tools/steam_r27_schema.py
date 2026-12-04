"""Prepared AION table schema audit; no individual records or model artifacts."""
import csv,io,re,collections,hashlib
EXPECTED_SHA="385e8969cbee47392e53d34bee22ecac742100de63a55fad54dfa03a0c5300b5"
def inspect(z,archive_sha):
    if archive_sha!=EXPECTED_SHA:return {"status":"HOLD_SOURCE_DRIFT"}
    tables=[]
    for f in z.infolist():
        if "/(after) " not in f.filename or not f.filename.endswith(".csv"):continue
        if f.file_size>32*1024*1024:raise ValueError("prepared table size")
        with z.open(f) as s:raw=s.read(32*1024*1024+1)
        if len(raw)>32*1024*1024:raise ValueError("table too large")
        reader=csv.reader(io.StringIO(raw.decode("utf-8-sig")))
        header=next(reader)
        if not header or len(header)>200:raise ValueError("header width")
        safe=all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ .()/:-]{0,120}",v) for v in header)
        norm=[re.sub(r"[^a-z0-9]","",v.lower()) for v in header]
        li=[i for i,k in enumerate(norm) if k in {"label","class","isbot","bot","botlabel","bottype","isgamebot","usertype","playertype"}]
        labels=collections.Counter();rows=bad=0
        for row in reader:
            if len(row)!=len(header):bad+=1;continue
            rows+=1
            if len(li)==1:
                v=row[li[0]].strip().lower()
                labels[v if v in {"0","1","bot","human","normal","true","false","-1","?"} else "OTHER"]+=1
        tables.append({"table":f.filename.rsplit("/",1)[-1],"sha256":hashlib.sha256(raw).hexdigest(),"columns":len(header),"rows":rows,"malformed_rows":bad,"header":header if safe else None,"label_columns":[header[i] for i in li] if safe else [],"label_value_counts_unvalidated":dict(labels)})
    return {"status":"PREPARED_ROWS_PARSED","tables":tables,"rows_across_tables":sum(t["rows"] for t in tables),"unique_characters_verified":False,"label_semantics_verified":False,"empirical_classifier_run":False}
