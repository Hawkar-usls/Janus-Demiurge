"""R27 academic archive acquisition, read only, no record redistribution."""
import hashlib,json,os, pathlib, tempfile, urllib.request,zipfile,collections
from tools.steam_r26_hcrl_probe import URL,Redirect
MAX=550*1024*1024
def run():
    try:
        with tempfile.TemporaryDirectory() as td:
            path=pathlib.Path(td)/"corpus.zip"
            h=hashlib.sha256();n=0
            with urllib.request.build_opener(Redirect()).open(urllib.request.Request(URL,headers={"User-Agent":"JANUS-academic-research/1.0"}),timeout=60) as r,path.open("wb") as f:
                size=int(r.headers.get("Content-Length") or 0)
                if size>MAX:return {"status":"HOLD_SIZE_LIMIT","reported_bytes":size,"cap":MAX}
                while True:
                    chunk=r.read(1024*1024)
                    if not chunk:break
                    n+=len(chunk)
                    if n>MAX:return {"status":"HOLD_SIZE_LIMIT","received_bytes":n,"cap":MAX}
                    h.update(chunk);f.write(chunk)
            if not zipfile.is_zipfile(path):return {"status":"HOLD_NOT_ZIP","bytes":n}
            with zipfile.ZipFile(path) as z:
                files=[f for f in z.infolist() if not f.is_dir()]
                types=collections.Counter(pathlib.PurePosixPath(f.filename).suffix.lower() for f in files)
                # Only public publisher filenames and sizes, no row contents.
                inventory=[{"name":f.filename[:300],"bytes":f.file_size} for f in files[:150]]
                result={"status":"ARCHIVE_BYTES_PASS","sha256":h.hexdigest(),"bytes":n,"file_count":len(files),"types":dict(types),"inventory":inventory,"records_parsed":0}
                # Identify tabular files without guessing the label or identity schema.
                headers=[]
                for f in files:
                    ext=pathlib.PurePosixPath(f.filename).suffix.lower()
                    if ext not in (".csv",".tsv",".arff"):continue
                    if f.file_size>512*1024*1024:continue
                    with z.open(f) as s:
                        if ext==".arff":
                            a=[]
                            for i in range(500):
                                line=s.readline(8192).decode("utf-8",errors="replace").strip()
                                if not line or line.lower().startswith("@data"):break
                                if line.lower().startswith("@attribute"):a.append(line[:200])
                            headers.append({"name":f.filename[:300],"attributes":a})
                        else:
                            # CSV first line could be data rather than schema; don't log it.
                            first=s.readline(8192)
                            headers.append({"name":f.filename[:300],"first_line_bytes":len(first),"comma_count":first.count(b","),"tab_count":first.count(b"\\t")})
                result["schema_inventory"]=headers[:100]
                from tools.steam_r27_schema import inspect
                result["prepared"]=inspect(z,h.hexdigest())
                from tools.steam_r27_empirical import evaluate
                result["empirical"]=evaluate(z,h.hexdigest())
                return result
    except Exception as e:return {"status":"HOLD","error_type":type(e).__name__}
if __name__=="__main__":print("STEAM_R27 "+json.dumps(run(),sort_keys=True),flush=True)
